#include "kv_cache.hpp"

#include <algorithm>
#include <cstring>

namespace voltron {

namespace {

inline size_t slot_conv_bytes(const ModelConfig& cfg) {
    return size_t(std::max(1, cfg.num_conv_layers())) *
           size_t(cfg.hidden_size) *
           size_t(cfg.conv_L_cache) * sizeof(uint16_t);
}

inline size_t slot_swa_one_bytes(const ModelConfig& cfg) {
    return size_t(std::max(1, cfg.num_sliding_attn_layers())) *
           size_t(cfg.num_key_value_heads) *
           size_t(cfg.sliding_window) *
           size_t(cfg.head_dim) * sizeof(uint16_t);
}

inline size_t slot_ngram_hist_bytes(const ModelConfig& cfg) {
    size_t n = std::max<size_t>(1, cfg.ngram_configs.size());
    int ctx_len = cfg.ngram_configs.empty() ? 3 : cfg.ngram_configs[0].context_len();
    return n * size_t(ctx_len) * sizeof(int32_t);
}

inline size_t slot_ngram_conv_bytes(const ModelConfig& cfg) {
    size_t n = std::max<size_t>(1, cfg.ngram_configs.size());
    int pad = cfg.ngram_configs.empty() ? 6 : cfg.ngram_configs[0].conv_pad();
    return n * size_t(cfg.hidden_size) * size_t(pad) * sizeof(uint16_t);
}

} // namespace

uint64_t KVCacheManager::hash_tokens(const int32_t* toks, size_t n) {
    // 64-bit FNV-1a mixed with SplitMix finalizer
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
        h ^= v;
        h *= 1099511628211ULL;
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

bool KVCacheManager::init(MetalContext& ctx, const ModelConfig& cfg, const EngineOptions& opts, std::string& err) {
    shutdown(ctx);

    cfg_ = cfg;
    kv_dtype_ = opts.kv_dtype;
    page_size_ = std::max(1, opts.kv_page_size);
    max_batch_ = std::max(1, opts.max_batch_size);
    prefix_cache_enabled_ = opts.enable_prefix_cache;
    max_pages_per_seq_ = (opts.max_context + page_size_ - 1) / page_size_;

    full_idx_.assign(cfg_.num_hidden_layers, -1);
    swa_idx_.assign(cfg_.num_hidden_layers, -1);
    conv_idx_.assign(cfg_.num_hidden_layers, -1);

    int nf = 0, ns = 0, nc = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        switch (cfg_.layer_types[l]) {
            case LayerType::FULL_ATTENTION:    full_idx_[l] = nf++; break;
            case LayerType::SLIDING_ATTENTION: swa_idx_[l]  = ns++; break;
            case LayerType::CONV:              conv_idx_[l] = nc++; break;
        }
    }

    const size_t elem_bytes = (kv_dtype_ == KVDType::FP8_E4M3) ? 1 : 2;
    const size_t per_page_elems_one_layer = size_t(cfg_.num_key_value_heads) * size_t(page_size_) * size_t(cfg_.head_dim);
    const size_t bytes_per_page_kv = 2 * size_t(std::max(1, nf)) * per_page_elems_one_layer * elem_bytes;
    const size_t bytes_per_page_scales = (kv_dtype_ == KVDType::FP8_E4M3)
        ? 2 * size_t(std::max(1, nf)) * size_t(cfg_.num_key_value_heads) * size_t(page_size_) * sizeof(uint16_t)
        : 0;
    const size_t total_bytes_per_page = std::max<size_t>(1, bytes_per_page_kv + bytes_per_page_scales);

    // Budget physical pages intelligently:
    // - Always support at least 1 full max_context sequence.
    // - For multi-stream batches, scale up to max_batch * max_pages_per_seq capped at 25% of recommended working set.
    size_t desired_pages = size_t(max_batch_) * size_t(max_pages_per_seq_);
    if (prefix_cache_enabled_) {
        desired_pages += std::min<size_t>(max_pages_per_seq_, 256);
    }
    size_t ws_bytes = ctx.recommended_working_set_bytes();
    if (ws_bytes > 0) {
        size_t max_budget_bytes = ws_bytes / 4; // up to ~12 GB on 64 GB M5 Pro
        size_t budget_pages = max_budget_bytes / total_bytes_per_page;
        size_t floor_pages = size_t(max_pages_per_seq_);
        if (desired_pages > budget_pages) {
            desired_pages = std::max(floor_pages, budget_pages);
        }
    }
    num_pages_ = static_cast<int>(std::max<size_t>(1, desired_pages));

    // Allocate Full-Attention Paged KV pools (Private GPU memory — zero CPU copies needed)
    const size_t full_pool_bytes = size_t(std::max(1, nf)) * size_t(num_pages_) * per_page_elems_one_layer * elem_bytes;
    full_k_pool = ctx.alloc_private(full_pool_bytes);
    full_v_pool = ctx.alloc_private(full_pool_bytes);
    if (!full_k_pool.mtl_buffer || !full_v_pool.mtl_buffer) {
        err = "KVCacheManager: failed to allocate full-attention KV pools (" + std::to_string(full_pool_bytes) + " bytes)";
        shutdown(ctx);
        return false;
    }

    const size_t scale_pool_bytes = (kv_dtype_ == KVDType::FP8_E4M3)
        ? size_t(std::max(1, nf)) * size_t(num_pages_) * size_t(cfg_.num_key_value_heads) * size_t(page_size_) * sizeof(uint16_t)
        : 16;
    full_k_scales = ctx.alloc_private(scale_pool_bytes);
    full_v_scales = ctx.alloc_private(scale_pool_bytes);
    if (!full_k_scales.mtl_buffer || !full_v_scales.mtl_buffer) {
        err = "KVCacheManager: failed to allocate FP8 scale pools";
        shutdown(ctx);
        return false;
    }

    // Allocate Shared recurrent state pools (unified RAM — fast GPU access + instant prefix snapshot/restore!)
    const size_t swa_bytes = size_t(max_batch_) * slot_swa_one_bytes(cfg_);
    swa_k_pool = ctx.alloc_shared(swa_bytes);
    swa_v_pool = ctx.alloc_shared(swa_bytes);
    conv_state_pool = ctx.alloc_shared(size_t(max_batch_) * slot_conv_bytes(cfg_));
    ngram_tok_hist_pool = ctx.alloc_shared(size_t(max_batch_) * slot_ngram_hist_bytes(cfg_));
    ngram_conv_state_pool = ctx.alloc_shared(size_t(max_batch_) * slot_ngram_conv_bytes(cfg_));
    page_table_buf = ctx.alloc_shared(size_t(max_batch_) * size_t(max_pages_per_seq_) * sizeof(int32_t));

    if (!swa_k_pool.mtl_buffer || !swa_v_pool.mtl_buffer || !conv_state_pool.mtl_buffer ||
        !ngram_tok_hist_pool.mtl_buffer || !ngram_conv_state_pool.mtl_buffer || !page_table_buf.mtl_buffer) {
        err = "KVCacheManager: failed to allocate recurrent/page-table pools";
        shutdown(ctx);
        return false;
    }

    std::memset(swa_k_pool.cpu_ptr, 0, swa_k_pool.length);
    std::memset(swa_v_pool.cpu_ptr, 0, swa_v_pool.length);
    std::memset(conv_state_pool.cpu_ptr, 0, conv_state_pool.length);
    std::memset(ngram_conv_state_pool.cpu_ptr, 0, ngram_conv_state_pool.length);
    std::memset(page_table_buf.cpu_ptr, 0, page_table_buf.length);

    slot_used_.assign(max_batch_, false);
    page_refcounts_.assign(num_pages_, 0);
    free_pages_.resize(num_pages_);
    for (int i = 0; i < num_pages_; ++i) {
        free_pages_[i] = num_pages_ - 1 - i; // pop from back gives 0, 1, 2, ...
    }
    prefix_lru_.clear();

    ctx.commit_residency();
    return true;
}

void KVCacheManager::shutdown(MetalContext& ctx) {
    prefix_lru_.clear();
    free_pages_.clear();
    page_refcounts_.clear();
    slot_used_.clear();
    ctx.free_buffer(full_k_pool);
    ctx.free_buffer(full_v_pool);
    ctx.free_buffer(full_k_scales);
    ctx.free_buffer(full_v_scales);
    ctx.free_buffer(swa_k_pool);
    ctx.free_buffer(swa_v_pool);
    ctx.free_buffer(conv_state_pool);
    ctx.free_buffer(ngram_tok_hist_pool);
    ctx.free_buffer(ngram_conv_state_pool);
    ctx.free_buffer(page_table_buf);
}

void KVCacheManager::retain_page(int32_t pid) {
    if (pid >= 0 && pid < num_pages_) {
        page_refcounts_[pid] += 1;
    }
}

void KVCacheManager::release_page(int32_t pid) {
    if (pid < 0 || pid >= num_pages_) return;
    if (page_refcounts_[pid] > 0) {
        page_refcounts_[pid] -= 1;
        if (page_refcounts_[pid] == 0) {
            free_pages_.push_back(pid);
        }
    }
}

int KVCacheManager::alloc_slot() {
    for (int s = 0; s < max_batch_; ++s) {
        if (!slot_used_[s]) {
            slot_used_[s] = true;

            // Zero all recurrent states for slot s
            const size_t c_bytes = slot_conv_bytes(cfg_);
            std::memset(static_cast<uint8_t*>(conv_state_pool.cpu_ptr) + size_t(s) * c_bytes, 0, c_bytes);

            const size_t swa_bytes = slot_swa_one_bytes(cfg_);
            std::memset(static_cast<uint8_t*>(swa_k_pool.cpu_ptr) + size_t(s) * swa_bytes, 0, swa_bytes);
            std::memset(static_cast<uint8_t*>(swa_v_pool.cpu_ptr) + size_t(s) * swa_bytes, 0, swa_bytes);

            const size_t nc_bytes = slot_ngram_conv_bytes(cfg_);
            std::memset(static_cast<uint8_t*>(ngram_conv_state_pool.cpu_ptr) + size_t(s) * nc_bytes, 0, nc_bytes);

            // Initialize N-gram token history to eos_token_id per N-gram layer
            const size_t n_ng = std::max<size_t>(1, cfg_.ngram_configs.size());
            const int ctx_len = cfg_.ngram_configs.empty() ? 3 : cfg_.ngram_configs[0].context_len();
            int32_t* hist = static_cast<int32_t*>(ngram_tok_hist_pool.cpu_ptr) + size_t(s) * n_ng * size_t(ctx_len);
            for (size_t i = 0; i < n_ng; ++i) {
                int32_t eos = i < cfg_.ngram_configs.size() ? cfg_.ngram_configs[i].eos_token_id : cfg_.eos_token_id;
                for (int k = 0; k < ctx_len; ++k) {
                    hist[i * size_t(ctx_len) + size_t(k)] = eos;
                }
            }
            return s;
        }
    }
    return -1;
}

void KVCacheManager::free_slot(int slot_id, SeqState& state) {
    for (int32_t pid : state.pages) {
        release_page(pid);
    }
    state.pages.clear();
    state.token_history.clear();
    state.seq_len = 0;
    if (slot_id >= 0 && slot_id < max_batch_) {
        slot_used_[slot_id] = false;
    }
    state.slot_id = -1;
}

bool KVCacheManager::ensure_pages(SeqState& state, int needed_total_tokens) {
    if (needed_total_tokens <= 0) return true;
    int need_pages = (needed_total_tokens + page_size_ - 1) / page_size_;
    if (need_pages > max_pages_per_seq_) return false;

    while (static_cast<int>(state.pages.size()) < need_pages) {
        while (free_pages_.empty() && !prefix_lru_.empty()) {
            // Evict least-recently-used prefix cache snapshot to reclaim physical pages
            const auto& victim = prefix_lru_.back();
            for (int32_t pid : victim.pages) {
                release_page(pid);
            }
            prefix_lru_.pop_back();
        }
        if (free_pages_.empty()) {
            return false;
        }
        int32_t pid = free_pages_.back();
        free_pages_.pop_back();
        page_refcounts_[pid] = 1;
        state.pages.push_back(pid);
    }
    return true;
}

void KVCacheManager::truncate_to(SeqState& state, int new_len) {
    new_len = std::max(0, new_len);
    int keep_pages = (new_len + page_size_ - 1) / page_size_;
    while (static_cast<int>(state.pages.size()) > keep_pages) {
        release_page(state.pages.back());
        state.pages.pop_back();
    }
    if (state.token_history.size() > static_cast<size_t>(new_len)) {
        state.token_history.resize(static_cast<size_t>(new_len));
    }
    state.seq_len = new_len;
}

int KVCacheManager::try_restore_prefix(MetalContext& /*ctx*/, SeqState& state, const std::vector<int32_t>& prompt_tokens) {
    if (!prefix_cache_enabled_ || state.slot_id < 0 || state.slot_id >= max_batch_ || prompt_tokens.empty()) {
        return 0;
    }

    auto best_it = prefix_lru_.end();
    size_t best_len = 0;

    for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
        const size_t n = it->tokens.size();
        if (n <= best_len || n > prompt_tokens.size()) continue;
        if (std::memcmp(it->tokens.data(), prompt_tokens.data(), n * sizeof(int32_t)) == 0) {
            best_len = n;
            best_it = it;
        }
    }

    if (best_it == prefix_lru_.end()) {
        return 0;
    }

    // Move hit to MRU front
    if (best_it != prefix_lru_.begin()) {
        prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, best_it);
    }
    const PrefixSnapshot& snap = prefix_lru_.front();

    // Release any prior pages on state and retain shared checkpoint pages
    for (int32_t pid : state.pages) {
        release_page(pid);
    }
    state.pages.clear();
    state.pages.reserve(snap.pages.size());
    for (int32_t pid : snap.pages) {
        retain_page(pid);
        state.pages.push_back(pid);
    }

    state.token_history = snap.tokens;
    state.seq_len = static_cast<int>(snap.tokens.size());

    // Restore compact recurrent states directly into slot_id's shared GPU slices
    const size_t s = static_cast<size_t>(state.slot_id);
    const size_t c_bytes = slot_conv_bytes(cfg_);
    const size_t swa_bytes = slot_swa_one_bytes(cfg_);
    const size_t nh_bytes = slot_ngram_hist_bytes(cfg_);
    const size_t nc_bytes = slot_ngram_conv_bytes(cfg_);

    std::memcpy(static_cast<uint8_t*>(conv_state_pool.cpu_ptr) + s * c_bytes,
                snap.conv_snapshot.data(), c_bytes);
    std::memcpy(static_cast<uint8_t*>(swa_k_pool.cpu_ptr) + s * swa_bytes,
                snap.swa_k_snapshot.data(), swa_bytes);
    std::memcpy(static_cast<uint8_t*>(swa_v_pool.cpu_ptr) + s * swa_bytes,
                snap.swa_v_snapshot.data(), swa_bytes);
    std::memcpy(static_cast<uint8_t*>(ngram_tok_hist_pool.cpu_ptr) + s * nh_bytes,
                snap.ngram_tok_hist_snapshot.data(), nh_bytes);
    std::memcpy(static_cast<uint8_t*>(ngram_conv_state_pool.cpu_ptr) + s * nc_bytes,
                snap.ngram_conv_snapshot.data(), nc_bytes);

    return state.seq_len;
}

void KVCacheManager::save_prefix_snapshot(MetalContext& /*ctx*/, const SeqState& state) {
    if (!prefix_cache_enabled_ || state.slot_id < 0 || state.slot_id >= max_batch_) return;
    if (state.seq_len <= 0 || (state.seq_len % page_size_) != 0) return;
    if (static_cast<int>(state.token_history.size()) != state.seq_len) return;
    const int expected_pages = state.seq_len / page_size_;
    if (static_cast<int>(state.pages.size()) < expected_pages) return;

    const uint64_t h = hash_tokens(state.token_history.data(), state.token_history.size());
    for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
        if (it->hash == h && it->tokens == state.token_history) {
            if (it != prefix_lru_.begin()) {
                prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
            }
            return;
        }
    }

    while (prefix_lru_.size() >= max_prefix_entries_) {
        const auto& victim = prefix_lru_.back();
        for (int32_t pid : victim.pages) {
            release_page(pid);
        }
        prefix_lru_.pop_back();
    }

    PrefixSnapshot snap;
    snap.hash = h;
    snap.tokens = state.token_history;
    snap.pages.assign(state.pages.begin(), state.pages.begin() + expected_pages);
    for (int32_t pid : snap.pages) {
        retain_page(pid);
    }

    const size_t s = static_cast<size_t>(state.slot_id);
    const size_t c_bytes = slot_conv_bytes(cfg_);
    const size_t swa_bytes = slot_swa_one_bytes(cfg_);
    const size_t nh_bytes = slot_ngram_hist_bytes(cfg_);
    const size_t nc_bytes = slot_ngram_conv_bytes(cfg_);

    snap.conv_snapshot.resize(c_bytes);
    snap.swa_k_snapshot.resize(swa_bytes);
    snap.swa_v_snapshot.resize(swa_bytes);
    snap.ngram_tok_hist_snapshot.resize(nh_bytes);
    snap.ngram_conv_snapshot.resize(nc_bytes);

    std::memcpy(snap.conv_snapshot.data(),
                static_cast<const uint8_t*>(conv_state_pool.cpu_ptr) + s * c_bytes, c_bytes);
    std::memcpy(snap.swa_k_snapshot.data(),
                static_cast<const uint8_t*>(swa_k_pool.cpu_ptr) + s * swa_bytes, swa_bytes);
    std::memcpy(snap.swa_v_snapshot.data(),
                static_cast<const uint8_t*>(swa_v_pool.cpu_ptr) + s * swa_bytes, swa_bytes);
    std::memcpy(snap.ngram_tok_hist_snapshot.data(),
                static_cast<const uint8_t*>(ngram_tok_hist_pool.cpu_ptr) + s * nh_bytes, nh_bytes);
    std::memcpy(snap.ngram_conv_snapshot.data(),
                static_cast<const uint8_t*>(ngram_conv_state_pool.cpu_ptr) + s * nc_bytes, nc_bytes);

    prefix_lru_.push_front(std::move(snap));
}

} // namespace voltron
