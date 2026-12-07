#include "spec_decode.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>

// Philox-4x32-10: MUL0=0xD2511F53u, MUL1=0xCD9E8D57u,
// WEYL0=0x9E3779B9u, WEYL1=0xBB67AE85u. Counter=(step,stream_id,0,0).
// Return lane zero. The uniform uses its upper 24 bits times 2^-24, exactly
// representable in binary32 and strictly below one on both CPU and Metal.
namespace voltron {

namespace {

inline uint32_t float_to_ordered(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

inline float ordered_to_float(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return std::bit_cast<float>(u ^ mask);
}

// Mirror GPU sample_logits_kernel's exact 256-thread (8 simdgroups x 32 lanes) float32 reduction
template <typename Pred>
float reduce_256_mass_f32(const float* logits, const float* weights, int vocab, Pred pred, int* out_count = nullptr) {
    float sg_sums[8] = {};
    int total_cnt = 0;
    for (int sg = 0; sg < 8; ++sg) {
        float sg_s = 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            int tid = sg * 32 + lane;
            float lsum = 0.0f;
            for (int i = tid; i < vocab; i += 256) {
                if (pred(logits[i])) {
                    lsum += weights[i];
                    ++total_cnt;
                }
            }
            sg_s += lsum;
        }
        sg_sums[sg] = sg_s;
    }
    float total = 0.0f;
    for (int sg = 0; sg < 8; ++sg) total += sg_sums[sg];
    if (out_count) *out_count = total_cnt;
    return total;
}

} // namespace

uint32_t philox_u32(uint64_t seed, uint32_t step, uint32_t stream_id) {
    uint32_t a = step, b = stream_id, c = 0, d = 0;
    uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        uint64_t ac = uint64_t(a) * 0xD2511F53u;
        uint64_t cc = uint64_t(c) * 0xCD9E8D57u;
        a = uint32_t(cc >> 32) ^ b ^ k0;
        b = uint32_t(cc);
        c = uint32_t(ac >> 32) ^ d ^ k1;
        d = uint32_t(ac);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return a;
}

float philox_uniform(uint64_t seed, uint32_t step, uint32_t stream_id) {
    return float(philox_u32(seed, step, stream_id) >> 8) * 0x1p-24f;
}

int32_t sample_logits_exact(const float* logits, int vocab, const SamplingParams& p,
                            const std::vector<int32_t>& history, uint32_t step, float* lp) {
    if (!logits || vocab < 1 || !(p.repetition_penalty > 0) || !std::isfinite(p.temperature))
        throw std::invalid_argument("invalid sampler inputs");
    std::vector<float> adjusted;
    if (p.repetition_penalty != 1) {
        adjusted.assign(logits, logits + vocab);
        std::vector<bool> seen(vocab);
        for (auto id : history) {
            if (id < 0 || id >= vocab || seen[id]) continue;
            seen[id] = true;
            float& x = adjusted[id];
            x = x > 0 ? x / p.repetition_penalty : x * p.repetition_penalty;
        }
        logits = adjusted.data();
    }
    int best = 0;
    float peak_f = -std::numeric_limits<float>::infinity();
    float min_logit = std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (v > peak_f) {
            peak_f = v;
            best = i;
        }
        if (v < min_logit) min_logit = v;
    }
    if (!std::isfinite(peak_f)) throw std::runtime_error("non-finite peak logit");
    if (p.temperature <= 1e-6f) {
        if (lp) {
            double sum = 0;
            for (int i = 0; i < vocab; ++i) sum += std::exp(double(logits[i]) - double(peak_f));
            *lp = float(-std::log(sum));
        }
        return best;
    }

    const float inv_temp = 1.0f / p.temperature;
    const bool use_topk = (p.top_k > 0 && p.top_k < vocab);
    const bool use_topp = (p.top_p < 1.0f);

    // Pure temperature path (top_k <= 0 && top_p >= 1): match GPU sample_logits_kernel float32 256-chunk scan bit-for-bit!
    if (!use_topk && !use_topp) {
        const int chunk = (vocab + 255) / 256;
        float chunk_sums[256];
        float total = 0.0f;
        for (int t = 0; t < 256; ++t) {
            int s0 = t * chunk;
            int e0 = std::min(vocab, s0 + chunk);
            float csum = 0.0f;
            for (int i = s0; i < e0; ++i) {
                csum += std::exp((logits[i] - peak_f) * inv_temp);
            }
            chunk_sums[t] = csum;
            total += csum;
        }
        const float draw = philox_uniform(p.seed, step, 0) * total;
        float cum = 0.0f;
        int target_t = 255;
        for (int t = 0; t < 256; ++t) {
            if (draw < cum + chunk_sums[t] || t == 255) {
                target_t = t;
                break;
            }
            cum += chunk_sums[t];
        }
        const int s0 = target_t * chunk;
        const int e0 = std::min(vocab, s0 + chunk);
        int chosen = e0 - 1;
        for (int i = s0; i < e0; ++i) {
            cum += std::exp((logits[i] - peak_f) * inv_temp);
            if (draw < cum) {
                chosen = i;
                break;
            }
        }
        if (lp) *lp = (logits[chosen] - peak_f) * inv_temp - std::log(total);
        return chosen;
    }

    // Filtered path (top_k / top_p): mirror GPU shaders/sampling.metal:sample_logits_kernel bit-for-bit,
    // including the ordered-uint32 threshold search, <=512 sorted descending path, and >512 256-chunk ascending fallback!
    const uint32_t lo = float_to_ordered(min_logit);
    const uint32_t hi = float_to_ordered(peak_f);

    float tau_k = min_logit;
    if (use_topk) {
        uint32_t klo = lo, khi = hi;
        for (int iter = 0; iter < 32; ++iter) {
            uint32_t mid = klo + ((khi - klo) >> 1);
            float thr = ordered_to_float(mid);
            int cnt = 0;
            for (int i = 0; i < vocab; ++i) {
                if (logits[i] > thr) ++cnt;
            }
            if (cnt >= p.top_k) {
                klo = mid + 1u;
            } else {
                khi = mid;
            }
        }
        if (klo > hi) klo = hi;
        tau_k = ordered_to_float(klo);
    }

    std::vector<float> weights(vocab);
    for (int i = 0; i < vocab; ++i) {
        weights[i] = std::exp((logits[i] - peak_f) * inv_temp);
    }

    int gt_count = 0;
    float total_mass = reduce_256_mass_f32(
        logits, weights.data(), vocab,
        [&](float v) { return !use_topk || v > tau_k; },
        &gt_count);
    const int eq_needed = use_topk ? std::max(0, p.top_k - gt_count) : 0;
    if (use_topk && eq_needed > 0) {
        total_mass += float(eq_needed) * std::exp((tau_k - peak_f) * inv_temp);
    }

    float tau = tau_k;
    if (use_topp) {
        const float target_mass = p.top_p * total_mass;
        uint32_t plo = float_to_ordered(tau_k);
        uint32_t phi = hi;
        for (int iter = 0; iter < 32; ++iter) {
            uint32_t mid = plo + ((phi - plo) >> 1);
            float thr = ordered_to_float(mid);
            float msum = reduce_256_mass_f32(
                logits, weights.data(), vocab,
                [&](float v) { return v > thr; });
            if (msum >= target_mass) {
                plo = mid + 1u;
            } else {
                phi = mid;
            }
        }
        if (plo > hi) plo = hi;
        tau = ordered_to_float(plo);
    }

    // Collect surviving candidates {v >= tau}; mirror GPU <=512 sorted vs >512 chunked ascending scan
    std::vector<int32_t> cand_idx;
    cand_idx.reserve(513);
    for (int i = 0; i < vocab; ++i) {
        if (logits[i] >= tau) {
            cand_idx.push_back(i);
            if (cand_idx.size() > 512) break;
        }
    }

    if (!cand_idx.empty() && cand_idx.size() <= 512) {
        std::sort(cand_idx.begin(), cand_idx.end(), [&](int32_t a, int32_t b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        size_t limit = cand_idx.size();
        if (use_topk && size_t(p.top_k) < limit) limit = size_t(p.top_k);
        float kept_sum = 0.0f;
        size_t kept_n = 0;
        if (use_topp) {
            const float target = p.top_p * total_mass;
            do {
                kept_sum += weights[cand_idx[kept_n]];
                ++kept_n;
            } while (kept_n < limit && kept_sum < target);
        } else {
            for (size_t i = 0; i < limit; ++i) {
                kept_sum += weights[cand_idx[i]];
            }
            kept_n = limit;
        }
        const float draw = philox_uniform(p.seed, step, 0) * kept_sum;
        float cum = 0.0f;
        size_t chosen = kept_n - 1;
        for (size_t i = 0; i + 1 < kept_n; ++i) {
            cum += weights[cand_idx[i]];
            if (draw < cum) {
                chosen = i;
                break;
            }
        }
        const int tok_id = cand_idx[chosen];
        if (lp) *lp = (logits[tok_id] - peak_f) * inv_temp - std::log(kept_sum);
        return tok_id;
    }

    // Fallback when >512 tokens survive threshold (matches shaders/sampling.metal lines 391-429 bit-for-bit)
    const int chunk = (vocab + 255) / 256;
    float chunk_sums[256];
    float total = 0.0f;
    for (int t = 0; t < 256; ++t) {
        int s0 = t * chunk;
        int e0 = std::min(vocab, s0 + chunk);
        float csum = 0.0f;
        for (int i = s0; i < e0; ++i) {
            if (logits[i] >= tau) csum += weights[i];
        }
        chunk_sums[t] = csum;
        total += csum;
    }
    const float draw = philox_uniform(p.seed, step, 0) * total;
    float cum = 0.0f;
    int target_t = 255;
    for (int t = 0; t < 256; ++t) {
        if (draw < cum + chunk_sums[t] || t == 255) {
            target_t = t;
            break;
        }
        cum += chunk_sums[t];
    }
    const int s0 = target_t * chunk;
    const int e0 = std::min(vocab, s0 + chunk);
    int chosen = best;
    for (int i = s0; i < e0; ++i) {
        if (logits[i] >= tau) {
            chosen = i;
            cum += weights[i];
            if (draw < cum) break;
        }
    }
    if (lp) *lp = (logits[chosen] - peak_f) * inv_temp - std::log(total);
    return chosen;
}

std::vector<int32_t> SuffixDrafter::propose(const std::vector<int32_t>& h, int max_draft,
                                            int min_len, int max_len) {
    if (max_draft <= 0 || min_len < 1 || max_len < min_len || h.size() <= size_t(min_len))
        return {};
    size_t best = size_t(min_len) - 1, continuation = 0;
    // Scan preceding endpoints newest first. A tie keeps the most recent continuation.
    for (size_t end = h.size() - 1; end > best; --end) {
        size_t match = 0;
        while (match < end && match < size_t(max_len) &&
               h[end - 1 - match] == h[h.size() - 1 - match]) ++match;
        if (match <= best) continue;
        best = match;
        continuation = end;
        if (match == size_t(max_len)) break;
    }
    if (!continuation) return {};
    return {h.begin() + continuation, h.begin() + std::min(h.size(), continuation + max_draft)};
}

VerifyResult verify_speculative_step(const float* logits, int vocab, const std::vector<int32_t>& draft,
                                     const SamplingParams& p, const std::vector<int32_t>& history,
                                     uint32_t step) {
    VerifyResult result;
    result.num_drafted = int(draft.size());
    auto running = history;
    for (size_t i = 0; i <= draft.size(); ++i) {
        float lp = 0;
        int id = sample_logits_exact(logits + i * vocab, vocab, p, running, step + uint32_t(i), &lp);
        result.accepted_tokens.push_back(id);
        result.accepted_logprobs.push_back(lp);
        if (i == draft.size() || id != draft[i]) break;
        ++result.num_accepted_drafts;
        running.push_back(id);
    }
    return result;
}
} // namespace voltron

