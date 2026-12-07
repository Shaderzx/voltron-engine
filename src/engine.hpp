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
    // When sample_params/step_counters/out_samples are provided, runs GPU sampling in the same command buffer
    // (skipping the CPU logits readback) so speculative verification uses the exact same Metal sampling kernel.
    bool forward_logits(const BatchInput& batch, std::vector<float>& out_logits, LayerDump* dump = nullptr,
                        bool record_spec_trace = false,
                        const std::vector<SamplingParams>* sample_params = nullptr,
                        const std::vector<uint32_t>* step_counters = nullptr,
                        std::vector<SampleResult>* out_samples = nullptr);

    // Fast GPU-resident c1 / cN decode step: runs entire 24-layer + 6-Ngram forward + GPU sampling in ONE command buffer!
    // Returns 1 sampled token per sequence in batch.seqs
    bool decode_step_sample(
        const BatchInput& batch,
        const std::vector<SamplingParams>& params,
        const std::vector<uint32_t>& step_counters,
        std::vector<SampleResult>& out_samples);

    // Multi-token forward + logits for speculative verification (1 sequence, K+1 tokens verified in parallel!)
    // Captures O(1) GPU recurrent-state traces (conv + N-gram conv) & SWA ring backup for ~3.5 us exact rollback!
    bool verify_tokens_logits(
        SeqState& seq,
        const std::vector<int32_t>& tokens,
        int start_pos,
        std::vector<float>& out_logits);

    // Multi-token forward + GPU-side exact sampling for speculative verification (1 sequence, K+1 tokens in 1 CB!)
    // Runs the exact same Metal apply_rep_penalty_fp32 + sample_logits_kernel/argmax path as decode_step_sample,
    // guaranteeing bit-for-bit identical sampling across greedy, temperature, top_k, top_p, and repetition_penalty.
    bool verify_tokens_sample(
        SeqState& seq,
        const std::vector<int32_t>& tokens,
        int start_pos,
        const SamplingParams& params,
        uint32_t base_step,
        std::vector<SampleResult>& out_samples);

    // O(1) exact hybrid-state rollback after partial speculative draft acceptance (1 <= consumed < total_k).
    // Restores full KV pages, short-conv shift windows, N-gram dilated-conv windows, SWA ring slots, and N-gram token history!
    bool rollback_speculative(SeqState& seq, int start_pos, int consumed, int total_k);

    // Performance stats
    double last_gpu_ms() const { return last_gpu_ms_; }
    size_t weight_bytes() const { return weights_.file_size; }
    size_t metal_allocated_bytes() const { return metal_.current_allocated_bytes(); }

private:
    EngineOptions opts_;
    MappedWeights weights_;
    MetalContext metal_;
    KVCacheManager kv_;
    MetalBufferHandle weight_buf_;        // zero-copy NoCopy MTLBuffer over the entire mmap'd .vbin/.safetensors!
    MetalBufferHandle active_weight_buf_; // compact Private GPU-only copy of dense streaming weights (excl. 6GB sparse ngram tables & embed)
    std::vector<TensorEntry> active_entries_;

    // Reusable scratch buffers (sized for max_tokens_per_batch = max(prefill_chunk, max_batch * (spec_k+1)))
    int max_tokens_ = 1024;
    int max_logit_rows_ = 0;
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

    // Pre-resolved weight pointers & PSOs (zero per-token string/hash lookups!)
    struct ResolvedLayer {
        const TensorEntry* operator_norm = nullptr;
        const TensorEntry* post_operator_norm = nullptr;
        const TensorEntry* ffn_norm = nullptr;
        const TensorEntry* post_ffn_norm = nullptr;
        const TensorEntry* conv_in_proj = nullptr;
        const TensorEntry* conv_weight = nullptr;
        const TensorEntry* conv_out_proj = nullptr;
        const TensorEntry* q_proj = nullptr;
        const TensorEntry* k_proj = nullptr;
        const TensorEntry* v_proj = nullptr;
        const TensorEntry* o_proj = nullptr;
        const TensorEntry* gate_proj = nullptr;
        const TensorEntry* q_norm = nullptr;
        const TensorEntry* k_norm = nullptr;
        const TensorEntry* w1 = nullptr;
        const TensorEntry* w2 = nullptr;
        const TensorEntry* w3 = nullptr;
    };
    struct ResolvedNgram {
        const TensorEntry* table = nullptr;
        const TensorEntry* multipliers = nullptr;
        const TensorEntry* vocab_sizes = nullptr;
        const TensorEntry* head_offsets = nullptr;
        const TensorEntry* key_proj = nullptr;
        const TensorEntry* value_proj = nullptr;
        const TensorEntry* norm_key = nullptr;
        const TensorEntry* norm_query = nullptr;
        const TensorEntry* domain_norm = nullptr;
        const TensorEntry* domain_gate_w = nullptr;
        const TensorEntry* domain_gate_b = nullptr;
        const TensorEntry* conv_weight = nullptr;
    };
    struct ResolvedPSOs {
        void* embed_lookup_bf16 = nullptr;
        void* rms_norm_bf16 = nullptr;
        void* rms_norm_residual_add_bf16 = nullptr;
        void* rms_norm_res_add_norm_bf16 = nullptr;
        void* gather_rms_norm_bf16 = nullptr;
        void* swiglu_elem_bf16 = nullptr;
        void* gemv_bf16_m1_bf16 = nullptr;
        void* gemv_bf16_m1_fp32 = nullptr;
        void* gemv_bf16_smallm_bf16 = nullptr;
        void* gemv_bf16_smallm_fp32 = nullptr;
        void* gemv_swiglu_bf16 = nullptr;
        void* gemv_q8_g64_m1_bf16 = nullptr;
        void* gemv_q8_g64_m1_fp32 = nullptr;
        void* gemv_q8_g64_bf16 = nullptr;
        void* gemv_q8_g64_fp32 = nullptr;
        void* gemv_q4_m1_bf16 = nullptr;
        void* gemv_q4_m1_fp32 = nullptr;
        void* gemv_q4_m1_qkvg = nullptr;
        void* gemv_q4_m1_pair = nullptr;
        void* gemv_q4_bf16 = nullptr;
        void* gemv_q4_fp32 = nullptr;
        void* gemv_q6_g64_m1_bf16 = nullptr;
        void* gemv_q6_g64_m1_fp32 = nullptr;
        void* gemv_q6_g64_bf16 = nullptr;
        void* gemv_q6_g64_fp32 = nullptr;
        void* gemv_swiglu_q8_g64_m1 = nullptr;
        void* gemv_swiglu_q4_m1 = nullptr;
        void* gemv_swiglu_q6_g64_m1 = nullptr;
        void* gemv_swiglu_q8_g64 = nullptr;
        void* gemv_swiglu_q4 = nullptr;
        void* gemv_swiglu_q6_g64 = nullptr;
        void* gemm_m4_bf16_64x128_bf16 = nullptr;
        void* gemm_m4_bf16_64x128_fp32 = nullptr;
        void* gemm_m4_bf16_64x64_bf16 = nullptr;
        void* gemm_m4_bf16_32x64_bf16 = nullptr;
        void* gemm_m4_bf16_64x64_fp32 = nullptr;
        void* gemm_m4_bf16_32x64_fp32 = nullptr;
        void* gemm_m4_q8_g64_bf16 = nullptr;
        void* gemm_m4_q8_g64_fp32 = nullptr;
        void* gemm_m4_q8_g64_64x64_bf16 = nullptr;
        void* gemm_m4_q8_g64_64x64_fp32 = nullptr;
        void* gemm_m4_q4_bf16 = nullptr;
        void* gemm_m4_q4_fp32 = nullptr;
        void* gemm_m4_q4_64x64_bf16 = nullptr;
        void* gemm_m4_q4_64x64_fp32 = nullptr;
        void* gemm_m4_q6_g64_bf16 = nullptr;
        void* gemm_m4_q6_g64_fp32 = nullptr;
        void* gemm_m4_q6_g64_64x64_bf16 = nullptr;
        void* gemm_m4_q6_g64_64x64_fp32 = nullptr;
        void* qk_norm_rope_kv_store = nullptr;
        void* swa_commit_ring_fp16 = nullptr;
        void* attn_full_single = nullptr;
        void* attn_full_prefill_gqa = nullptr;
        void* attn_full_prefill_m4 = nullptr;
        void* attn_full_splitk_pass1 = nullptr;
        void* attn_full_splitk_reduce = nullptr;
        void* attn_swa_decode = nullptr;
        void* attn_swa_prefill = nullptr;
        void* short_conv_fused_bf16 = nullptr;
        void* ngram_hash_lookup = nullptr;
        void* ngram_update_tok_hist = nullptr;
        void* ngram_gate_scale_bf16 = nullptr;
        void* ngram_dilated_conv_silu_add_bf16 = nullptr;
        void* apply_rep_penalty_fp32 = nullptr;
        void* sample_logits_kernel = nullptr;
        void* sample_argmax_pass1 = nullptr;
        void* sample_argmax_pass2 = nullptr;
    };

    const TensorEntry* w_embed_ = nullptr;
    const TensorEntry* w_final_norm_ = nullptr;
    const TensorEntry* w_lm_head_ = nullptr;
    std::vector<ResolvedLayer> resolved_layers_;
    std::vector<ResolvedNgram> resolved_ngrams_;
    ResolvedPSOs psos_{};
    MetalBufferHandle dump_row_buf_;   // tiny shared staging row used ONLY when dump != nullptr
    MetalBufferHandle argmax_tmp_buf_; // tiny private scratch [max_batch * 64 * 8B] for 2-stage greedy argmax

    // O(1) Speculative decoding recurrent-state trace & SWA ring backup
    int spec_trace_cap_ = 0;
    MetalBufferHandle spec_conv_trace_;       // [spec_trace_cap, num_conv, hidden, conv_L_cache] bf16 shared
    MetalBufferHandle spec_ngram_conv_trace_; // [spec_trace_cap, num_ngram, hidden, conv_pad] bf16 shared
    std::vector<uint16_t> spec_swa_k_backup_; // [spec_trace_cap * num_swa * num_kv_heads * head_dim] fp16 host
    std::vector<uint16_t> spec_swa_v_backup_;
    int spec_backup_slot_ = -1;
    int spec_backup_start_pos_ = -1;
    int spec_backup_k_ = 0;

    // Quick layer -> ngram index (-1 if none)
    std::vector<int> layer_to_ngram_;

    double last_gpu_ms_ = 0.0;

    bool alloc_scratch(std::string& err);
    bool build_rope_tables(std::string& err);
    bool resolve_weights_and_psos(std::string& err);
    bool pack_private_active_weights(std::string& err);
    const MetalBufferHandle& dense_weight_buf() const {
        return active_weight_buf_.mtl_buffer ? active_weight_buf_ : weight_buf_;
    }
    void encode_linear(void* enc, const TensorEntry* w,
                       MetalBufferHandle& in_buf, size_t in_off,
                       MetalBufferHandle& out_buf, size_t out_off,
                       int M, int N, int K, bool out_fp32 = false);
    void encode_swiglu_up_gate(void* enc, const TensorEntry* w1, const TensorEntry* w3,
                               MetalBufferHandle& in_buf, MetalBufferHandle& act_out_buf,
                               int M, int inter, int hidden, bool is_concurrent = false);
};

} // namespace voltron
