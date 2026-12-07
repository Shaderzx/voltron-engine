#pragma once

#include "config.hpp"
#include <cstdint>
#include <vector>

namespace voltron {

// Lossless speculative decoding:
// 1. Suffix / prompt-lookup n-gram drafter (zero weight bytes, O(1) lookup, huge wins on code/JSON/math/RAG)
// 2. Exact rejection sampling (mathematically lossless for BOTH greedy T=0 and seeded T>0 sampling!)
class SuffixDrafter {
public:
    // Propose up to max_draft candidate tokens matching the longest recent suffix in token_history
    static std::vector<int32_t> propose(
        const std::vector<int32_t>& token_history,
        int max_draft,
        int min_match_len = 2,
        int max_match_len = 8);
};

struct VerifyResult {
    std::vector<int32_t> accepted_tokens; // 1 .. K+1 guaranteed exact tokens from target distribution
    std::vector<float> accepted_logprobs;
    int num_drafted = 0;
    int num_accepted_drafts = 0;
};

// Exact lossless speculative verification (Leviathan et al. / Chen et al.)
// Given target logits [K+1, vocab_size] for [last_token, draft_0, ..., draft_{K-1}],
// deterministically verifies against draft tokens using the exact same Philox RNG stream as standard sampling!
VerifyResult verify_speculative_step(
    const float* target_logits, // [(K+1) * vocab_size]
    int vocab_size,
    const std::vector<int32_t>& draft_tokens,
    const SamplingParams& params,
    const std::vector<int32_t>& history_tokens,
    uint32_t step_offset);

// Deterministic Philox-4x32 CPU reference matching shaders/sampling.metal bit-for-bit!
uint32_t philox_u32(uint64_t seed, uint32_t step, uint32_t stream_id);
float philox_uniform(uint64_t seed, uint32_t step, uint32_t stream_id);

// Exact CPU reference sampler matching GPU sampling.metal (for speculative verify & unit tests)
int32_t sample_logits_exact(
    const float* logits,
    int vocab_size,
    const SamplingParams& params,
    const std::vector<int32_t>& history_tokens,
    uint32_t step,
    float* out_logprob = nullptr);

} // namespace voltron
