#pragma once

#include "config.hpp"
#include "kv_cache.hpp"
#include "metal_ctx.hpp"
#include "vbin_format.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace voltron {

struct BatchInput {
    // Packed variable-length tokens across active sequences (handles prefill, c1 decode, cN decode, and k-token verify!)
    std::vector<int32_t> token_ids;   // length T_total
    std::vector<int32_t> positions;   // length T_total (position_id of each token)
    std::vector<int32_t> seq_slots;   // length T_total (slot_id in KVCacheManager)
    std::vector<int32_t> seq_lens_after; // length B_seqs (new seq_len per unique seq in batch)
    std::vector<SeqState*> seqs;      // length B_seqs
    std::vector<int32_t> token_seq_idx; // length T_total -> index in [0, B_seqs)
    std::vector<int32_t> logit_indices; // which token positions in [0, T_total) need LM head logits
    bool is_pure_decode = false;      // true when every sequence has exactly 1 token (fast c1 / cN decode path!)
};

struct LayerDump {
    std::vector<float> embed_head;                      // first 16 values + l2 norm
    std::vector<std::vector<float>> pre_ngram_layers;   // [24][17] (16 values + norm)
    std::vector<std::vector<float>> post_ngram_layers;  // [24][17]
    std::vector<float> final_norm_head;                 // [17]
    std::vector<float> logits;                          // [vocab_size] for last token
};

struct SampleResult {
    int32_t token_id = 0;
    float logprob = 0.0f;
};

class VoltronEngine {
public:
    VoltronEngine() = default;
    ~VoltronEngine();
    VoltronEngine(const VoltronEngine&) = delete;
    VoltronEngine& operator=(const VoltronEngine&) = delete;

    bool init(const EngineOptions& opts, std::string& err);
    void shutdown();

    const ModelConfig& config() const { return weights_.config; }
    const EngineOptions& options() const { return opts_; }
    const MappedWeights& weights() const { return weights_; }
    MetalContext& metal() { return metal_; }
    KVCacheManager& kv() { return kv_; }

    // General forward pass returning logits [logit_indices.size(), vocab_size] in float32 (CPU readable)
    bool forward_logits(const BatchInput& batch, std::vector<float>& out_logits, LayerDump* dump = nullptr);

    // Fast GPU-resident c1 / cN decode step: runs entire 24-layer + 6-Ngram forward + GPU sampling in ONE command buffer!
    // Returns 1 sampled token per sequence in batch.seqs
    bool decode_step_sample(
        const BatchInput& batch,
        const std::vector<SamplingParams>& params,
        const std::vector<uint32_t>& step_counters,
        std::vector<SampleResult>& out_samples);

    // Multi-token forward + logits for speculative verification (1 sequence, K+1 tokens verified in parallel!)
    bool verify_tokens_logits(
        SeqState& seq,
        const std::vector<int32_t>& tokens,
        int start_pos,
        std::vector<float>& out_logits);

    // Performance stats
    double last_gpu_ms() const { return last_gpu_ms_; }
    size_t weight_bytes() const { return weights_.file_size; }
    size_t metal_allocated_bytes() const { return metal_.current_allocated_bytes(); }

private:
    EngineOptions opts_;
    MappedWeights weights_;
    MetalContext metal_;
    KVCacheManager kv_;
    MetalBufferHandle weight_buf_; // zero-copy NoCopy MTLBuffer over the entire mmap'd .vbin/.safetensors!

    // Reusable scratch buffers (sized for max_tokens_per_batch = max(prefill_chunk, max_batch * (spec_k+1)))
    int max_tokens_ = 1024;
    MetalBufferHandle x_buf_;         // [max_tokens, hidden] bf16
    MetalBufferHandle norm_buf_;      // [max_tokens, hidden] bf16
    MetalBufferHandle q_buf_;         // [max_tokens, 2048] bf16
    MetalBufferHandle k_buf_;         // [max_tokens, 512] bf16
    MetalBufferHandle v_buf_;         // [max_tokens, 512] bf16
    MetalBufferHandle attn_out_buf_;  // [max_tokens, 2048] bf16
    MetalBufferHandle gate_buf_;      // [max_tokens, 16] fp32
    MetalBufferHandle bcx_buf_;       // [max_tokens, 6144] bf16
    MetalBufferHandle conv_out_buf_;  // [max_tokens, 2048] bf16
    MetalBufferHandle mlp_gate_buf_;  // [max_tokens, 7680] bf16
    MetalBufferHandle mlp_up_buf_;    // [max_tokens, 7680] bf16
    MetalBufferHandle mlp_out_buf_;   // [max_tokens, 2048] bf16
    MetalBufferHandle ngram_emb_buf_; // [max_tokens, 3072] bf16
    MetalBufferHandle ngram_k_buf_;   // [max_tokens, 2048] bf16
    MetalBufferHandle ngram_v_buf_;   // [max_tokens, 2048] bf16
    MetalBufferHandle ngram_out_buf_; // [max_tokens, 2048] bf16
    MetalBufferHandle logits_buf_;    // [max_batch_logits, vocab_size] fp32
    MetalBufferHandle attn_split_buf_;// split-K partial accumulators for long-context flash decoding
    MetalBufferHandle meta_buf_;      // shared per-step metadata (token_ids, pos, slots, sampling args, sampled out)

    // Precomputed RoPE inv_freq buffers (full_attention & sliding_attention)
    MetalBufferHandle rope_full_inv_freq_;
    MetalBufferHandle rope_swa_inv_freq_;

    // Quick layer -> ngram index (-1 if none)
    std::vector<int> layer_to_ngram_;

    double last_gpu_ms_ = 0.0;

    bool alloc_scratch(std::string& err);
    bool build_rope_tables(std::string& err);
    void encode_linear(void* enc, const std::string& weight_name,
                       MetalBufferHandle& in_buf, size_t in_off,
                       MetalBufferHandle& out_buf, size_t out_off,
                       int M, int N, int K, bool out_fp32 = false);
    void encode_swiglu_up_gate(void* enc, const std::string& w1_name, const std::string& w3_name,
                               MetalBufferHandle& in_buf, MetalBufferHandle& act_out_buf,
                               int M, int inter, int hidden);
};

} // namespace voltron
