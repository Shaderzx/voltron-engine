#include "scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace voltron {
namespace {
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool cancelled(const GenerationRequest& r, std::mutex& mu) {
    std::lock_guard lock(mu);
    return r.cancelled;
}
void complete(const std::shared_ptr<GenerationRequest>& r, const std::string& error) {
    {
        std::lock_guard lock(r->mu);
        r->error = error;
        r->done = true;
    }
    r->cv.notify_all();
}
void append_input(BatchInput& b, SeqState& s, const int32_t* ids, int count) {
    int index = int(b.seqs.size());
    b.seqs.push_back(&s);
    b.seq_lens_after.push_back(s.seq_len + count);
    for (int j = 0; j < count; ++j) {
        b.token_ids.push_back(ids[j]);
        b.positions.push_back(s.seq_len + j);
        b.seq_slots.push_back(s.slot_id);
        b.token_seq_idx.push_back(index);
    }
}
void record_input(SeqState& s, int start, const int32_t* ids, int n) {
    // Forward implementations may already publish the completed batch's metadata.
    if (s.token_history.size() == size_t(start))
        s.token_history.insert(s.token_history.end(), ids, ids + n);
    if (s.token_history.size() != size_t(start + n))
        throw std::runtime_error("engine token history is inconsistent with completed batch");
    s.seq_len = start + n;
}
void prefill(VoltronEngine& engine, SeqState& s, const int32_t* ids, int count) {
    const int start = s.seq_len;
    if (!engine.kv().ensure_pages(s, start + count)) throw std::runtime_error("KV pool exhausted");
    BatchInput batch;
    append_input(batch, s, ids, count);
    std::vector<float> unused;
    if (!engine.forward_logits(batch, unused)) throw std::runtime_error("prefill failed");
    record_input(s, start, ids, count);
}
} // namespace

ContinuousScheduler::ContinuousScheduler(VoltronEngine& engine, const Tokenizer& tok)
    : engine_(engine), tokenizer_(tok) {}
ContinuousScheduler::~ContinuousScheduler() { stop(); }

void ContinuousScheduler::start() {
    std::lock_guard lock(queue_mu_);
    if (running_) return;
    running_ = true;
    worker_ = std::thread(&ContinuousScheduler::loop, this);
}
void ContinuousScheduler::stop() {
    {
        std::lock_guard lock(queue_mu_);
        running_ = false;
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}
void ContinuousScheduler::submit(std::shared_ptr<GenerationRequest> r) {
    if (!r) throw std::invalid_argument("null generation request");
    {
        std::lock_guard lock(queue_mu_);
        if (!running_) { complete(r, "scheduler stopped"); return; }
        r->req_id = next_req_id_++;
        // Keep the submission timestamp until admission to include queueing in TTFT.
        r->stats.total_ms = now_s() * 1000;
        pending_.push(std::move(r));
    }
    queue_cv_.notify_one();
}
GenerationStats ContinuousScheduler::run_sync(std::shared_ptr<GenerationRequest> r) {
    submit(r);
    std::unique_lock lock(r->mu);
    r->cv.wait(lock, [&]{ return r->done; });
    if (!r->error.empty()) throw std::runtime_error(r->error);
    return r->stats;
}
bool ContinuousScheduler::check_loop_guard(const std::vector<int32_t>& ids) const {
    for (int n = 6; n <= 32 && size_t(3*n) <= ids.size(); ++n) {
        if (std::equal(ids.end()-3*n, ids.end()-n, ids.end()-2*n)) return true;
    }
    return false;
}
void ContinuousScheduler::finish_seq(ActiveSeq& a, const std::string& reason) {
    auto r = a.req;
    const auto now = now_s();
    r->stats.total_ms = (now - a.start_time_s) * 1000;
    r->stats.decode_ms = a.first_token_time_s ? (now - a.first_token_time_s) * 1000 : 0;
    r->stats.finish_reason = reason;
    if (a.state.slot_id >= 0) engine_.kv().free_slot(a.state.slot_id, a.state);
    try {
        if (r->on_token) r->on_token({0, {}, 0, true, reason});
    } catch (const std::exception& e) { r->error = e.what(); }
    complete(r, r->error);
    a.req.reset();
}

void ContinuousScheduler::loop() {
    const auto& opts = engine_.options();
    auto& kv = engine_.kv();
    std::vector<ActiveSeq> active;
    const int chunk = std::max(1, opts.prefill_chunk_size);
    size_t turn = 0;
    auto fail = [&](ActiveSeq& a, const std::string& error) {
        a.req->error = error;
        finish_seq(a, "error");
    };
    auto emit = [&](ActiveSeq& a, int id, float lp, int draft_id = -1) {
        auto& r = *a.req;
        const auto& p = r.params;
        const bool looping = p.loop_guard && check_loop_guard(r.stats.generated_ids);
        if (a.in_thinking &&
            ((p.thinking_budget > 0 && a.thinking_tokens >= p.thinking_budget) ||
             (p.thinking_reserve > 0 && p.max_tokens - a.generated_count <= p.thinking_reserve) ||
             looping)) {
            id = tokenizer_.think_end_id();
            lp = 0; // the governor selects the delimiter deterministically
        } else if (looping) {
            finish_seq(a, "stop");
            return;
        }
        if (!a.generated_count) {
            a.first_token_time_s = now_s();
            r.stats.ttft_ms = (a.first_token_time_s - a.start_time_s) * 1000;
        }
        r.stats.completion_tokens = ++a.generated_count;
        if (id == draft_id) ++r.stats.spec_accepted;
        r.stats.generated_ids.push_back(id);
        if (p.return_logprobs) r.stats.generated_logprobs.push_back(lp);
        const bool stop = id == tokenizer_.eos_id() ||
            std::find(p.stop_token_ids.begin(), p.stop_token_ids.end(), id) != p.stop_token_ids.end();
        if (id == tokenizer_.think_start_id()) { a.in_thinking = true; a.thinking_tokens = 0; }
        else if (id == tokenizer_.think_end_id()) a.in_thinking = false;
        else if (a.in_thinking) ++a.thinking_tokens;
        a.pending_decode_token.assign(1, id);
        if (!stop && r.on_token) r.on_token({id, tokenizer_.token_raw_bytes(id), lp, false, {}});
        if (stop || cancelled(r, r.mu)) finish_seq(a, "stop");
        else if (a.generated_count >= p.max_tokens ||
                 int64_t(r.stats.prompt_tokens) + a.generated_count >= opts.max_context)
            finish_seq(a, "length");
    };

    for (;;) {
        {
            std::unique_lock lock(queue_mu_);
            if (active.empty()) queue_cv_.wait(lock, [&]{ return !running_ || !pending_.empty(); });
            if (!running_) {
                while (!pending_.empty()) { complete(pending_.front(), "scheduler stopped"); pending_.pop(); }
                lock.unlock();
                for (auto& a : active) if (a.req) fail(a, "scheduler stopped");
                return;
            }
            while (int(active.size()) < opts.max_batch_size && !pending_.empty()) {
                auto r = std::move(pending_.front()); pending_.pop();
                if (r->prompt_tokens.empty() || r->prompt_tokens.size() >= size_t(opts.max_context) ||
                    r->params.max_tokens < 0 ||
                    std::any_of(r->prompt_tokens.begin(), r->prompt_tokens.end(), [&](int id) {
                        return id < 0 || id >= engine_.config().vocab_size;
                    })) {
                    complete(r, "invalid prompt or generation length"); continue;
                }
                ActiveSeq a;
                a.req = r;
                a.start_time_s = r->stats.total_ms / 1000;
                r->stats = {};
                r->stats.prompt_tokens = int(r->prompt_tokens.size());
                a.state.slot_id = kv.alloc_slot();
                if (a.state.slot_id < 0) { complete(r, "no available sequence slot"); continue; }
                active.push_back(std::move(a));
            }
        }
        if (active.empty()) continue;
        for (auto& a : active) {
            if (!a.req) continue;
            auto& r = *a.req;
            if (cancelled(r, r.mu)) { finish_seq(a, "stop"); continue; }
            if (!r.params.max_tokens) { finish_seq(a, "length"); continue; }
            // Use an empty pending token to distinguish a newly admitted slot.
            if (!a.pending_decode_token.empty() || a.prefill_done) continue;
            try {
                const auto t = now_s();
                a.pending_decode_token = {r.prompt_tokens.back()};
                for (auto i = r.prompt_tokens.rbegin(); i != r.prompt_tokens.rend(); ++i) {
                    if (*i == tokenizer_.think_start_id()) { a.in_thinking = true; break; }
                    if (*i == tokenizer_.think_end_id() || *i == tokenizer_.im_start_id()) break;
                }
                if (opts.enable_prefix_cache && r.use_prefix_cache && r.prompt_tokens.size() > 1) {
                    std::vector<int32_t> prefix(r.prompt_tokens.begin(), r.prompt_tokens.end()-1);
                    a.prefill_cursor = kv.try_restore_prefix(engine_.metal(), a.state, prefix);
                    r.stats.cached_tokens = a.prefill_cursor;
                }
                a.prefill_done = a.prefill_cursor == r.stats.prompt_tokens - 1;
                r.stats.prefill_ms += (now_s() - t) * 1000;
            } catch (const std::exception& e) { fail(a, e.what()); }
        }
        // Packed multi-sequence chunked prefill!
        // When no request is streaming yet (fresh concurrent burst), drain waiting prefills so all
        // admitted sequences decode together at full batch size; once streaming starts, limit to one
        // packed chunk per turn to keep inter-token latency smooth.
        auto run_packed_prefill = [&]() -> bool {
            BatchInput pbatch;
            struct PrefillItem { size_t idx; int start; int n; int checkpoint; bool save; };
            std::vector<PrefillItem> items;
            int budget = chunk;
            const size_t base_turn = turn;
            for (size_t j = 0; j < active.size() && budget > 0; ++j) {
                auto index = (base_turn + j) % active.size();
                auto& a = active[index];
                if (!a.req || a.prefill_done) continue;
                auto& r = *a.req;
                int end = r.stats.prompt_tokens - 1;
                const int checkpoint = end / kv.page_size() * kv.page_size();
                const bool save = r.use_prefix_cache && opts.enable_prefix_cache && r.stats.prompt_tokens >= 256;
                const int target = (save && a.prefill_cursor < checkpoint) ? checkpoint : end;
                const int need = target - a.prefill_cursor;
                if (need <= 0) {
                    a.prefill_done = (a.prefill_cursor == end);
                    continue;
                }
                const int n = std::min(budget, need);
                if (!kv.ensure_pages(a.state, a.state.seq_len + n)) {
                    fail(a, "KV pool exhausted");
                    continue;
                }
                append_input(pbatch, a.state, r.prompt_tokens.data() + a.prefill_cursor, n);
                items.push_back({index, a.state.seq_len, n, checkpoint, save});
                budget -= n;
                turn = index + 1;
            }
            if (items.empty()) return false;
            try {
                const auto t = now_s();
                std::vector<float> unused;
                if (!engine_.forward_logits(pbatch, unused)) throw std::runtime_error("prefill failed");
                const double elapsed = (now_s() - t) * 1000.0;
                for (const auto& it : items) {
                    auto& a = active[it.idx];
                    if (!a.req) continue;
                    auto& r = *a.req;
                    record_input(a.state, it.start, r.prompt_tokens.data() + a.prefill_cursor, it.n);
                    a.prefill_cursor += it.n;
                    if (it.save && a.prefill_cursor == it.checkpoint) kv.save_prefix_snapshot(engine_.metal(), a.state);
                    a.prefill_done = (a.prefill_cursor == r.stats.prompt_tokens - 1);
                    r.stats.prefill_ms += elapsed;
                }
            } catch (const std::exception& e) {
                for (const auto& it : items) if (active[it.idx].req) fail(active[it.idx], e.what());
            }
            return true;
        };

        const bool any_streaming = std::any_of(active.begin(), active.end(),
            [](const ActiveSeq& a) { return a.req && a.generated_count > 0; });
        if (!any_streaming) {
            bool did_prefill = false;
            while (run_packed_prefill()) { did_prefill = true; }
            if (did_prefill && int(active.size()) < opts.max_batch_size) {
                std::lock_guard lock(queue_mu_);
                if (!pending_.empty()) continue;
            }
        } else {
            run_packed_prefill();
        }

        bool verified = false;
        if (active.size() == 1 && active[0].req && active[0].prefill_done &&
            active[0].generated_count && opts.enable_spec_decode && active[0].req->allow_spec_decode) {
            auto& a = active[0];
            try {
                auto& r = *a.req;
                int start = a.state.seq_len;
                const int k = std::min({opts.spec_draft_tokens, opts.max_context-start-1,
                                        r.params.max_tokens-a.generated_count-1});
                auto history = a.state.token_history;
                history.push_back(a.pending_decode_token.front());
                auto draft = SuffixDrafter::propose(history, k);
                if (!draft.empty()) {
                    auto inputs = a.pending_decode_token;
                    inputs.insert(inputs.end(), draft.begin(), draft.end());
                    std::vector<float> logits;
                    if (!kv.ensure_pages(a.state, start+int(inputs.size())) ||
                        !engine_.verify_tokens_logits(a.state, inputs, start, logits) ||
                        logits.size() != inputs.size()*engine_.config().vocab_size)
                        throw std::runtime_error("speculative verification failed");
                    record_input(a.state, start, inputs.data(), int(inputs.size()));
                    auto result = verify_speculative_step(logits.data(), engine_.config().vocab_size,
                                                          draft, r.params, history, a.generated_count);
                    r.stats.spec_drafted += int(draft.size());
                    int consumed = 0;
                    for (size_t i = 0; i < result.accepted_tokens.size(); ++i) {
                        ++consumed;
                        int expected = result.accepted_tokens[i];
                        emit(a, expected, result.accepted_logprobs[i],
                             i < draft.size() ? draft[i] : -1);
                        if (!a.req || a.pending_decode_token.front() != expected) break;
                    }
                    if (a.req && size_t(consumed) < inputs.size()) {
                        kv.truncate_to(a.state, start + consumed);
                        // The public truncate API can drop pages, but has no recurrent
                        // checkpoint contract. Reconstruct the surviving hybrid state.
                        auto retained = std::move(history);
                        retained.insert(retained.end(), inputs.begin()+1, inputs.begin()+consumed);
                        kv.free_slot(a.state.slot_id, a.state);
                        a.state = {};
                        a.state.slot_id = kv.alloc_slot();
                        if (a.state.slot_id < 0) throw std::runtime_error("rollback slot unavailable");
                        if (opts.enable_prefix_cache && r.use_prefix_cache)
                            kv.try_restore_prefix(engine_.metal(), a.state, retained);
                        while (a.state.seq_len < int(retained.size())) {
                            int n = std::min(chunk, int(retained.size()) - a.state.seq_len);
                            prefill(engine_, a.state, retained.data()+a.state.seq_len, n);
                        }
                    }
                    verified = true;
                }
            } catch (const std::exception& e) { if (a.req) fail(a, e.what()); }
        }

        BatchInput batch;
        batch.is_pure_decode = true;
        std::vector<ActiveSeq*> ready;
        std::vector<SamplingParams> params;
        std::vector<uint32_t> steps;
        for (auto& a : active) {
            if (verified || !a.req || !a.prefill_done) continue;
            if (!kv.ensure_pages(a.state, a.state.seq_len+1)) { fail(a, "KV pool exhausted"); continue; }
            batch.logit_indices.push_back(int(batch.token_ids.size()));
            append_input(batch, a.state, a.pending_decode_token.data(), 1);
            params.push_back(a.req->params);
            steps.push_back(a.generated_count);
            ready.push_back(&a);
        }
        if (!ready.empty()) {
            try {
                const auto t = now_s();
                std::vector<SampleResult> samples;
                if (!engine_.decode_step_sample(batch, params, steps, samples) || samples.size() != ready.size())
                    throw std::runtime_error("batched decode failed");
                const double elapsed = (now_s()-t)*1000;
                for (size_t i=0; i<ready.size(); ++i) {
                    auto& a = *ready[i];
                    try {
                        record_input(a.state, batch.positions[i], &batch.token_ids[i], 1);
                        if (!a.generated_count) a.req->stats.prefill_ms += elapsed;
                        emit(a, samples[i].token_id, samples[i].logprob);
                    } catch (const std::exception& e) { if (a.req) fail(a, e.what()); }
                }
            } catch (const std::exception& e) {
                for (auto* a : ready) if (a->req) fail(*a, e.what());
            }
        }
        std::erase_if(active, [](const ActiveSeq& a){ return !a.req; });
    }
}
} // namespace voltron

