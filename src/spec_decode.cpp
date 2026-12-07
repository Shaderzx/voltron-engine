#include "spec_decode.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

// Philox-4x32-10: MUL0=0xD2511F53u, MUL1=0xCD9E8D57u,
// WEYL0=0x9E3779B9u, WEYL1=0xBB67AE85u. Counter=(step,stream_id,0,0).
// Return lane zero. The uniform uses its upper 24 bits times 2^-24, exactly
// representable in binary32 and strictly below one on both CPU and Metal.
namespace voltron {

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
    const auto best = int(std::max_element(logits, logits + vocab) - logits);
    const double peak = logits[best];
    if (!std::isfinite(peak)) throw std::runtime_error("non-finite peak logit");
    if (p.temperature <= 1e-6f) {
        if (lp) {
            double sum = 0;
            for (int i = 0; i < vocab; ++i) sum += std::exp(double(logits[i]) - peak);
            *lp = float(-std::log(sum));
        }
        return best;
    }
    // Pure temperature path (top_k <= 0 && top_p >= 1): match GPU sample_logits_kernel float32 256-chunk scan bit-for-bit!
    if ((p.top_k <= 0 || p.top_k >= vocab) && p.top_p >= 1.0f) {
        const float peak_f = logits[best];
        const float inv_temp = 1.0f / p.temperature;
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
    std::vector<int32_t> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    const auto higher = [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    if (p.top_k > 0 && p.top_k < vocab) {
        std::partial_sort(ids.begin(), ids.begin() + p.top_k, ids.end(), higher);
        ids.resize(p.top_k);
    } else if (p.top_p < 1) {
        std::sort(ids.begin(), ids.end(), higher);
    }
    std::vector<double> mass;
    mass.reserve(ids.size());
    double sum = 0;
    for (int id : ids) {
        mass.push_back(std::exp((double(logits[id]) - peak) / p.temperature));
        sum += mass.back();
    }
    if (p.top_p < 1) {
        double kept = 0;
        size_t n = 0;
        do { kept += mass[n++]; } while (n < ids.size() && kept < p.top_p * sum);
        ids.resize(n);
        sum = kept;
    }
    const double draw = philox_uniform(p.seed, step, 0) * sum;
    double cumulative = 0;
    size_t i = 0;
    for (; i + 1 < ids.size(); ++i) {
        cumulative += mass[i];
        if (draw < cumulative) break;
    }
    if (lp) *lp = float((double(logits[ids[i]]) - peak) / p.temperature - std::log(sum));
    return ids[i];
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

