#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <unordered_map>
#include <unordered_set>

namespace voltron {

namespace {

// Must match structs in shaders/common.metal, attention.metal, short_conv.metal,
// ngram_engram.metal, and sampling.metal byte-for-byte!
struct SeqSpan {
    int32_t tok_start;
    int32_t tok_count;
    int32_t start_pos;
    int32_t slot_id;
};

struct AttnNormRopeParams {
    int32_t T;
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    float eps;
    int32_t layer_dense_idx;
    int32_t num_type_layers;
    int32_t num_pages;
    int32_t page_size;
    int32_t max_pages_per_seq;
    int32_t sliding_window;
    int32_t store_mode;
};

struct AttnParams {
    int32_t T;
    int32_t B_seqs;
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    float scale;
    int32_t layer_dense_idx;
    int32_t num_type_layers;
    int32_t num_pages;
    int32_t page_size;
    int32_t max_pages_per_seq;
    int32_t sliding_window;
    int32_t num_splits;
    int32_t is_fp8;
};

struct ShortConvParams {
    int32_t hidden;
    int32_t conv_idx;
    int32_t num_conv_layers;
    int32_t conv_L_cache;
    int32_t B_seqs;
    int32_t record_trace;
    int32_t trace_cap;
};

struct NgramHashParams {
    int32_t T;
    int32_t B_seqs;
    int32_t ngram_idx;
    int32_t num_ngram;
    int32_t n_heads;
    int32_t heads_per_ngram;
    int32_t head_dim;
    int32_t embed_dim;
    int32_t eos_token_id;
    int32_t pad_token_id;
    int32_t is_int8_row;
};

struct NgramGateParams {
    int32_t T;
    int32_t hidden;
    float eps;
    int32_t pad_token_id;
    int32_t use_domain_gate;
};

struct NgramConvParams {
    int32_t hidden;
    int32_t ngram_idx;
    int32_t num_ngram;
    int32_t conv_pad;
    int32_t B_seqs;
    int32_t record_trace;
    int32_t trace_cap;
};

struct GpuSampleParam {
    float temperature;
    float top_p;
    int32_t top_k;
    uint32_t step;
    uint64_t seed;
    int32_t return_logprobs;
    int32_t pad;
};

struct GpuSampleOut {
    int32_t token_id;
    float logprob;
};

struct RepPenaltySpan {
    int32_t hist_offset;
    int32_t hist_count;
    float penalty;
    int32_t pad;
};

struct QkvgQ4Desc {
    uint64_t data_off[4];
    uint64_t scales_off[4];
    uint64_t biases_off[4];
    int32_t  n_rows[4];
    int32_t  K;
    int32_t  group_shift;
};

struct PairQ4Desc {
    uint64_t data_off[2];
    uint64_t scales_off[2];
    uint64_t biases_off[2];
    int32_t  n_rows[2];
    int32_t  K;
    int32_t  group_shift;
};

constexpr int MAX_ATTN_SPLITS = 64;
constexpr int SPLIT_STRIDE_F  = 132;
constexpr size_t META_ALIGN   = 256;

inline size_t align_up(size_t v, size_t a = META_ALIGN) {
    return (v + a - 1) & ~(a - 1);
}

inline id<MTLBuffer> mtl_buf(const MetalBufferHandle& h) {
    return (__bridge id<MTLBuffer>)h.mtl_buffer;
}

inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return std::bit_cast<float>(u);
}

// Capture [first 16 floats, L2 norm] of a BF16 row from a shared Metal buffer
std::vector<float> capture_bf16_row_snap(const MetalBufferHandle& buf, int row, int hidden) {
    const uint16_t* ptr = static_cast<const uint16_t*>(buf.cpu_ptr) + size_t(row) * size_t(hidden);
    std::vector<float> snap(17, 0.0f);
    double sum_sq = 0.0;
    for (int d = 0; d < hidden; ++d) {
        float v = bf16_to_f32(ptr[d]);
        if (d < 16) snap[d] = v;
        sum_sq += double(v) * double(v);
    }
    snap[16] = static_cast<float>(std::sqrt(sum_sq));
    return snap;
}

// Sub-allocations packed inside meta_buf_ for a single forward/decode step
struct StepMetaLayout {
    size_t tok_ids_off = 0;
    size_t pos_off = 0;
    size_t slots_off = 0;
    size_t tok_seq_off = 0;
    size_t logit_idx_off = 0;
    size_t spans_off = 0;
    size_t sample_params_off = 0;
    size_t sample_out_off = 0;
    size_t rep_spans_off = 0;
    size_t rep_hist_off = 0;
    size_t total_bytes = 0;
};

inline id<MTLComputePipelineState> as_pso(void* p) {
    return (__bridge id<MTLComputePipelineState>)p;
}

} // namespace

VoltronEngine::~VoltronEngine() {
    shutdown();
}

bool VoltronEngine::init(const EngineOptions& opts, std::string& err) {
    shutdown();
    opts_ = opts;

    if (!weights_.load(opts_.model_path, err)) {
        return false;
    }
    if (!metal_.init(opts_.metallib_path, err)) {
        shutdown();
        return false;
    }

    weight_buf_ = metal_.wrap_nocopy_shared(weights_.base_ptr, weights_.mapped_size);
    if (!weight_buf_.mtl_buffer) {
        err = "VoltronEngine: failed to wrap mmap weights as zero-copy MTLBuffer";
        shutdown();
        return false;
    }

    if (!kv_.init(metal_, weights_.config, opts_, err)) {
        shutdown();
        return false;
    }

    const auto& cfg = weights_.config;
    layer_to_ngram_.assign(cfg.num_hidden_layers, -1);
    for (int i = 0; i < static_cast<int>(cfg.ngram_configs.size()); ++i) {
        int inj = cfg.ngram_configs[i].inject_layer;
        if (inj >= 0 && inj < cfg.num_hidden_layers) {
            layer_to_ngram_[inj] = i;
        }
    }

    if (!alloc_scratch(err)) {
        shutdown();
        return false;
    }
    if (!build_rope_tables(err)) {
        shutdown();
        return false;
    }
    if (!resolve_weights_and_psos(err)) {
        shutdown();
        return false;
    }
    if (!pack_private_active_weights(err)) {
        shutdown();
        return false;
    }

    metal_.save_pipeline_cache();
    metal_.commit_residency();
    return true;
}

bool VoltronEngine::pack_private_active_weights(std::string& err) {
    (void)err;
    // Collect every unique dense streaming weight tensor (excluding embed_tokens and sparse N-gram tables)
    std::vector<const TensorEntry*> uniq;
    std::unordered_map<const TensorEntry*, size_t> ptr_to_idx;
    auto collect = [&](const TensorEntry* t) {
        if (!t) return;
        if (ptr_to_idx.find(t) == ptr_to_idx.end()) {
            ptr_to_idx[t] = uniq.size();
            uniq.push_back(t);
        }
    };

    collect(w_final_norm_);
    collect(w_lm_head_);
    for (const auto& rl : resolved_layers_) {
        collect(rl.operator_norm);
        collect(rl.post_operator_norm);
        collect(rl.ffn_norm);
        collect(rl.post_ffn_norm);
        collect(rl.conv_in_proj);
        collect(rl.conv_weight);
        collect(rl.conv_out_proj);
        collect(rl.q_proj);
        collect(rl.k_proj);
        collect(rl.v_proj);
        collect(rl.o_proj);
        collect(rl.gate_proj);
        collect(rl.q_norm);
        collect(rl.k_norm);
        collect(rl.w1);
        collect(rl.w2);
        collect(rl.w3);
    }
    for (const auto& rn : resolved_ngrams_) {
        if (!rn.table) continue;
        collect(rn.key_proj);
        collect(rn.value_proj);
        collect(rn.norm_key);
        collect(rn.norm_query);
        collect(rn.domain_norm);
        collect(rn.domain_gate_w);
        collect(rn.domain_gate_b);
        collect(rn.conv_weight);
    }

    size_t total_bytes = 0;
    for (const TensorEntry* t : uniq) {
        total_bytes = align_up(total_bytes + t->data_bytes);
        if (t->scales_bytes) total_bytes = align_up(total_bytes + t->scales_bytes);
        if (t->biases_bytes) total_bytes = align_up(total_bytes + t->biases_bytes);
        if (t->extra_bytes)  total_bytes = align_up(total_bytes + t->extra_bytes);
    }

    // Keep well within working set (covers all 7 profiles: 1.0 GB Q4 up to 3.55 GB BF16)
    constexpr size_t MAX_PRIVATE_ACTIVE_BYTES = 4500ULL * 1024ULL * 1024ULL;
    if (total_bytes == 0 || total_bytes > MAX_PRIVATE_ACTIVE_BYTES) {
        return true; // fall back cleanly to zero-copy weight_buf_
    }

    active_weight_buf_ = metal_.alloc_private(total_bytes);
    if (!active_weight_buf_.mtl_buffer) {
        return true; // fall back cleanly to zero-copy weight_buf_
    }

    active_entries_.resize(uniq.size());
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_.raw_queue();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        id<MTLBuffer> src = mtl_buf(weight_buf_);
        id<MTLBuffer> dst = mtl_buf(active_weight_buf_);

        size_t off = 0;
        for (size_t i = 0; i < uniq.size(); ++i) {
            const TensorEntry* s = uniq[i];
            TensorEntry copy = *s;
            copy.data_offset = off;
            if (s->data_bytes) {
                [bl copyFromBuffer:src sourceOffset:s->data_offset toBuffer:dst destinationOffset:off size:s->data_bytes];
                off = align_up(off + s->data_bytes);
            }
            if (s->scales_bytes) {
                copy.scales_offset = off;
                [bl copyFromBuffer:src sourceOffset:s->scales_offset toBuffer:dst destinationOffset:off size:s->scales_bytes];
                off = align_up(off + s->scales_bytes);
            }
            if (s->biases_bytes) {
                copy.biases_offset = off;
                [bl copyFromBuffer:src sourceOffset:s->biases_offset toBuffer:dst destinationOffset:off size:s->biases_bytes];
                off = align_up(off + s->biases_bytes);
            }
            if (s->extra_bytes) {
                copy.extra_offset = off;
                [bl copyFromBuffer:src sourceOffset:s->extra_offset toBuffer:dst destinationOffset:off size:s->extra_bytes];
                off = align_up(off + s->extra_bytes);
            }
            active_entries_[i] = std::move(copy);
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    auto remap = [&](const TensorEntry*& p) {
        if (!p) return;
        auto it = ptr_to_idx.find(p);
        if (it != ptr_to_idx.end()) p = &active_entries_[it->second];
    };
    remap(w_final_norm_);
    remap(w_lm_head_);
    for (auto& rl : resolved_layers_) {
        remap(rl.operator_norm);
        remap(rl.post_operator_norm);
        remap(rl.ffn_norm);
        remap(rl.post_ffn_norm);
        remap(rl.conv_in_proj);
        remap(rl.conv_weight);
        remap(rl.conv_out_proj);
        remap(rl.q_proj);
        remap(rl.k_proj);
        remap(rl.v_proj);
        remap(rl.o_proj);
        remap(rl.gate_proj);
        remap(rl.q_norm);
        remap(rl.k_norm);
        remap(rl.w1);
        remap(rl.w2);
        remap(rl.w3);
    }
    for (auto& rn : resolved_ngrams_) {
        if (!rn.table) continue;
        remap(rn.key_proj);
        remap(rn.value_proj);
        remap(rn.norm_key);
        remap(rn.norm_query);
        remap(rn.domain_norm);
        remap(rn.domain_gate_w);
        remap(rn.domain_gate_b);
        remap(rn.conv_weight);
    }
    return true;
}

bool VoltronEngine::resolve_weights_and_psos(std::string& err) {
    const auto& cfg = weights_.config;
    auto req_w = [&](const std::string& name) -> const TensorEntry* {
        const TensorEntry* t = weights_.find(name);
        if (!t) err = "VoltronEngine: missing required weight tensor " + name;
        return t;
    };

    w_embed_ = req_w("model.embed_tokens.weight");
    w_final_norm_ = req_w("model.embedding_norm.weight");
    const std::string lm_name = (cfg.tie_word_embeddings || !weights_.has("lm_head.weight"))
        ? "model.embed_tokens.weight" : "lm_head.weight";
    w_lm_head_ = req_w(lm_name);
    if (!w_embed_ || !w_final_norm_ || !w_lm_head_) return false;

    bool has_bf16 = false, has_q8 = false, has_q4 = false, has_q6 = false;
    auto mark_dt = [&](const TensorEntry* t) {
        if (!t) return;
        if (t->dtype == DType::BF16) has_bf16 = true;
        else if (t->dtype == DType::Q8_G64) has_q8 = true;
        else if (t->dtype == DType::Q4_G64 || t->dtype == DType::Q4_G32) has_q4 = true;
        else if (t->dtype == DType::Q6_G64) has_q6 = true;
    };
    mark_dt(w_lm_head_);

    resolved_layers_.assign(cfg.num_hidden_layers, ResolvedLayer{});
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l) + ".";
        auto& rl = resolved_layers_[l];
        rl.operator_norm = req_w(lp + "operator_norm.weight");
        rl.post_operator_norm = weights_.find(lp + "post_operator_norm.weight");
        if (!rl.post_operator_norm) rl.post_operator_norm = rl.operator_norm;
        rl.ffn_norm = req_w(lp + "ffn_norm.weight");
        rl.post_ffn_norm = weights_.find(lp + "post_ffn_norm.weight");
        if (!rl.post_ffn_norm) rl.post_ffn_norm = rl.ffn_norm;
        rl.w1 = req_w(lp + "feed_forward.w1.weight");
        rl.w2 = req_w(lp + "feed_forward.w2.weight");
        rl.w3 = req_w(lp + "feed_forward.w3.weight");
        if (!rl.operator_norm || !rl.ffn_norm || !rl.w1 || !rl.w2 || !rl.w3) return false;
        mark_dt(rl.w1); mark_dt(rl.w2); mark_dt(rl.w3);

        if (cfg.layer_types[l] == LayerType::CONV) {
            rl.conv_in_proj = req_w(lp + "conv.in_proj.weight");
            rl.conv_weight = req_w(lp + "conv.conv.weight");
            rl.conv_out_proj = req_w(lp + "conv.out_proj.weight");
            if (!rl.conv_in_proj || !rl.conv_weight || !rl.conv_out_proj) return false;
            mark_dt(rl.conv_in_proj); mark_dt(rl.conv_out_proj);
        } else {
            rl.q_proj = req_w(lp + "self_attn.q_proj.weight");
            rl.k_proj = req_w(lp + "self_attn.k_proj.weight");
            rl.v_proj = req_w(lp + "self_attn.v_proj.weight");
            rl.o_proj = req_w(lp + "self_attn.o_proj.weight");
            rl.gate_proj = req_w(lp + "self_attn.gate_proj.weight");
            rl.q_norm = req_w(lp + "self_attn.q_norm.weight");
            rl.k_norm = req_w(lp + "self_attn.k_norm.weight");
            if (!rl.q_proj || !rl.k_proj || !rl.v_proj || !rl.o_proj ||
                !rl.gate_proj || !rl.q_norm || !rl.k_norm) return false;
            mark_dt(rl.q_proj); mark_dt(rl.k_proj); mark_dt(rl.v_proj);
            mark_dt(rl.o_proj); mark_dt(rl.gate_proj);
        }
    }

    resolved_ngrams_.assign(cfg.ngram_configs.size(), ResolvedNgram{});
    bool any_ngram = false;
    if (opts_.enable_ngram) {
        for (int i = 0; i < static_cast<int>(cfg.ngram_configs.size()); ++i) {
            const auto& nc = cfg.ngram_configs[i];
            const std::string np = "ngram." + std::to_string(nc.layer_index) + ".";
            auto& rn = resolved_ngrams_[i];
            rn.table = req_w(np + "table.weight");
            if (!rn.table) return false;
            any_ngram = true;
            rn.multipliers = req_w(np + "layer_multipliers");
            rn.vocab_sizes = req_w(np + "head_vocab_sizes");
            rn.head_offsets = req_w(np + "head_offsets");
            rn.key_proj = req_w(np + "key_proj.weight");
            rn.value_proj = req_w(np + "value_proj.weight");
            rn.norm_key = req_w(np + "norm_key.weight");
            rn.norm_query = req_w(np + "norm_query.weight");
            rn.conv_weight = req_w(np + "conv.weight");
            if (!rn.multipliers || !rn.vocab_sizes || !rn.head_offsets ||
                !rn.key_proj || !rn.value_proj || !rn.norm_key || !rn.norm_query || !rn.conv_weight) return false;
            rn.domain_norm = nc.use_domain_gate ? req_w(np + "domain_norm.weight") : rn.norm_query;
            rn.domain_gate_w = nc.use_domain_gate ? req_w(np + "domain_gate.weight") : rn.norm_query;
            rn.domain_gate_b = nc.use_domain_gate ? req_w(np + "domain_gate.bias") : rn.norm_query;
            if (!rn.domain_norm || !rn.domain_gate_w || !rn.domain_gate_b) return false;
            mark_dt(rn.key_proj); mark_dt(rn.value_proj);
        }
    }

    auto load_pso = [&](void*& slot, const char* fn) -> bool {
        slot = metal_.get_pipeline(fn, err);
        return slot != nullptr;
    };

    // Core pipelines always needed
    if (!load_pso(psos_.embed_lookup_bf16, "embed_lookup_bf16") ||
        !load_pso(psos_.rms_norm_bf16, "rms_norm_bf16") ||
        !load_pso(psos_.rms_norm_residual_add_bf16, "rms_norm_residual_add_bf16") ||
        !load_pso(psos_.rms_norm_res_add_norm_bf16, "rms_norm_res_add_norm_bf16") ||
        !load_pso(psos_.gather_rms_norm_bf16, "gather_rms_norm_bf16") ||
        !load_pso(psos_.swiglu_elem_bf16, "swiglu_elem_bf16") ||
        !load_pso(psos_.qk_norm_rope_kv_store, "qk_norm_rope_kv_store") ||
        !load_pso(psos_.swa_commit_ring_fp16, "swa_commit_ring_fp16") ||
        !load_pso(psos_.attn_full_single, "attn_full_single") ||
        !load_pso(psos_.attn_full_prefill_gqa, "attn_full_prefill_gqa") ||
        (opts_.use_metal4_gemm && metal_.supports_metal4() && !load_pso(psos_.attn_full_prefill_m4, "attn_full_prefill_m4")) ||
        !load_pso(psos_.attn_full_splitk_pass1, "attn_full_splitk_pass1") ||
        !load_pso(psos_.attn_full_splitk_reduce, "attn_full_splitk_reduce") ||
        !load_pso(psos_.attn_swa_decode, "attn_swa_decode") ||
        !load_pso(psos_.attn_swa_prefill, "attn_swa_prefill") ||
        !load_pso(psos_.short_conv_fused_bf16, "short_conv_fused_bf16") ||
        !load_pso(psos_.apply_rep_penalty_fp32, "apply_rep_penalty_fp32") ||
        !load_pso(psos_.sample_logits_kernel, "sample_logits_kernel") ||
        !load_pso(psos_.sample_argmax_pass1, "sample_argmax_pass1") ||
        !load_pso(psos_.sample_argmax_pass2, "sample_argmax_pass2")) {
        return false;
    }
    if (any_ngram && opts_.enable_ngram) {
        if (!load_pso(psos_.ngram_hash_lookup, "ngram_hash_lookup") ||
            !load_pso(psos_.ngram_update_tok_hist, "ngram_update_tok_hist") ||
            !load_pso(psos_.ngram_gate_scale_bf16, "ngram_gate_scale_bf16") ||
            !load_pso(psos_.ngram_dilated_conv_silu_add_bf16, "ngram_dilated_conv_silu_add_bf16")) {
            return false;
        }
    }
    // Only compile linear/GEMM pipelines for dtypes actually present in this checkpoint!
    const bool allow_m4 = opts_.use_metal4_gemm && metal_.supports_metal4();
    if (has_bf16) {
        if (!load_pso(psos_.gemv_bf16_m1_bf16, "gemv_bf16_m1_bf16") ||
            !load_pso(psos_.gemv_bf16_m1_fp32, "gemv_bf16_m1_fp32") ||
            !load_pso(psos_.gemv_bf16_smallm_bf16, "gemv_bf16_smallm_bf16") ||
            !load_pso(psos_.gemv_bf16_smallm_fp32, "gemv_bf16_smallm_fp32") ||
            !load_pso(psos_.gemv_swiglu_bf16, "gemv_swiglu_bf16")) return false;
        if (allow_m4) {
            if (!load_pso(psos_.gemm_m4_bf16_64x128_bf16, "gemm_m4_bf16_64x128_bf16") ||
                !load_pso(psos_.gemm_m4_bf16_64x128_fp32, "gemm_m4_bf16_64x128_fp32") ||
                !load_pso(psos_.gemm_m4_bf16_64x64_bf16, "gemm_m4_bf16_64x64_bf16") ||
                !load_pso(psos_.gemm_m4_bf16_32x64_bf16, "gemm_m4_bf16_32x64_bf16") ||
                !load_pso(psos_.gemm_m4_bf16_64x64_fp32, "gemm_m4_bf16_64x64_fp32") ||
                !load_pso(psos_.gemm_m4_bf16_32x64_fp32, "gemm_m4_bf16_32x64_fp32")) return false;
        }
    }
    if (has_q8) {
        if (!load_pso(psos_.gemv_q8_g64_m1_bf16, "gemv_q8_g64_m1_bf16") ||
            !load_pso(psos_.gemv_q8_g64_m1_fp32, "gemv_q8_g64_m1_fp32") ||
            !load_pso(psos_.gemv_q8_g64_bf16, "gemv_q8_g64_bf16") ||
            !load_pso(psos_.gemv_q8_g64_fp32, "gemv_q8_g64_fp32") ||
            !load_pso(psos_.gemv_swiglu_q8_g64_m1, "gemv_swiglu_q8_g64_m1") ||
            !load_pso(psos_.gemv_swiglu_q8_g64, "gemv_swiglu_q8_g64")) return false;
        if (allow_m4) {
            if (!load_pso(psos_.gemm_m4_q8_g64_bf16, "gemm_m4_q8_g64_bf16") ||
                !load_pso(psos_.gemm_m4_q8_g64_fp32, "gemm_m4_q8_g64_fp32") ||
                !load_pso(psos_.gemm_m4_q8_g64_64x64_bf16, "gemm_m4_q8_g64_64x64_bf16") ||
                !load_pso(psos_.gemm_m4_q8_g64_64x64_fp32, "gemm_m4_q8_g64_64x64_fp32")) return false;
        }
    }
    if (has_q4) {
        if (!load_pso(psos_.gemv_q4_m1_bf16, "gemv_q4_m1_bf16") ||
            !load_pso(psos_.gemv_q4_m1_fp32, "gemv_q4_m1_fp32") ||
            !load_pso(psos_.gemv_q4_m1_qkvg, "gemv_q4_m1_qkvg") ||
            !load_pso(psos_.gemv_q4_m1_pair, "gemv_q4_m1_pair") ||
            !load_pso(psos_.gemv_q4_bf16, "gemv_q4_bf16") ||
            !load_pso(psos_.gemv_q4_fp32, "gemv_q4_fp32") ||
            !load_pso(psos_.gemv_swiglu_q4_m1, "gemv_swiglu_q4_m1") ||
            !load_pso(psos_.gemv_swiglu_q4, "gemv_swiglu_q4")) return false;
        if (allow_m4) {
            if (!load_pso(psos_.gemm_m4_q4_bf16, "gemm_m4_q4_bf16") ||
                !load_pso(psos_.gemm_m4_q4_fp32, "gemm_m4_q4_fp32") ||
                !load_pso(psos_.gemm_m4_q4_64x64_bf16, "gemm_m4_q4_64x64_bf16") ||
                !load_pso(psos_.gemm_m4_q4_64x64_fp32, "gemm_m4_q4_64x64_fp32")) return false;
        }
    }
    if (has_q6) {
        if (!load_pso(psos_.gemv_q6_g64_m1_bf16, "gemv_q6_g64_m1_bf16") ||
            !load_pso(psos_.gemv_q6_g64_m1_fp32, "gemv_q6_g64_m1_fp32") ||
            !load_pso(psos_.gemv_q6_g64_bf16, "gemv_q6_g64_bf16") ||
            !load_pso(psos_.gemv_q6_g64_fp32, "gemv_q6_g64_fp32") ||
            !load_pso(psos_.gemv_swiglu_q6_g64_m1, "gemv_swiglu_q6_g64_m1") ||
            !load_pso(psos_.gemv_swiglu_q6_g64, "gemv_swiglu_q6_g64")) return false;
        if (allow_m4) {
            if (!load_pso(psos_.gemm_m4_q6_g64_bf16, "gemm_m4_q6_g64_bf16") ||
                !load_pso(psos_.gemm_m4_q6_g64_fp32, "gemm_m4_q6_g64_fp32") ||
                !load_pso(psos_.gemm_m4_q6_g64_64x64_bf16, "gemm_m4_q6_g64_64x64_bf16") ||
                !load_pso(psos_.gemm_m4_q6_g64_64x64_fp32, "gemm_m4_q6_g64_64x64_fp32")) return false;
        }
    }
    return true;
}

void VoltronEngine::shutdown() {
    kv_.shutdown(metal_);
    metal_.free_buffer(x_buf_);
    metal_.free_buffer(norm_buf_);
    metal_.free_buffer(q_buf_);
    metal_.free_buffer(k_buf_);
    metal_.free_buffer(v_buf_);
    metal_.free_buffer(attn_out_buf_);
    metal_.free_buffer(gate_buf_);
    metal_.free_buffer(bcx_buf_);
    metal_.free_buffer(conv_out_buf_);
    metal_.free_buffer(mlp_gate_buf_);
    metal_.free_buffer(mlp_up_buf_);
    metal_.free_buffer(mlp_out_buf_);
    metal_.free_buffer(ngram_emb_buf_);
    metal_.free_buffer(ngram_k_buf_);
    metal_.free_buffer(ngram_v_buf_);
    metal_.free_buffer(ngram_out_buf_);
    metal_.free_buffer(logits_buf_);
    metal_.free_buffer(attn_split_buf_);
    metal_.free_buffer(meta_buf_);
    metal_.free_buffer(dump_row_buf_);
    metal_.free_buffer(argmax_tmp_buf_);
    metal_.free_buffer(spec_conv_trace_);
    metal_.free_buffer(spec_ngram_conv_trace_);
    spec_swa_k_backup_.clear();
    spec_swa_v_backup_.clear();
    spec_trace_cap_ = 0;
    spec_backup_slot_ = -1;
    spec_backup_start_pos_ = -1;
    spec_backup_k_ = 0;
    metal_.free_buffer(rope_full_inv_freq_);
    metal_.free_buffer(rope_swa_inv_freq_);
    metal_.free_buffer(active_weight_buf_);
    metal_.free_buffer(weight_buf_);
    metal_.shutdown();
    weights_.unload();
    layer_to_ngram_.clear();
    resolved_layers_.clear();
    resolved_ngrams_.clear();
    active_entries_.clear();
    psos_ = {};
}

bool VoltronEngine::alloc_scratch(std::string& err) {
    const auto& cfg = weights_.config;
    max_tokens_ = std::max({opts_.prefill_chunk_size,
                            opts_.max_batch_size * (opts_.spec_draft_tokens + 1),
                            opts_.max_batch_size,
                            64});

    int max_ngram_emb = 3072;
    for (const auto& nc : cfg.ngram_configs) {
        max_ngram_emb = std::max(max_ngram_emb, nc.embed_dim);
    }

    const size_t T = static_cast<size_t>(max_tokens_);
    const size_t H = static_cast<size_t>(cfg.hidden_size);
    const size_t Q_dim = static_cast<size_t>(cfg.num_attention_heads) * size_t(cfg.head_dim);
    const size_t KV_dim = static_cast<size_t>(cfg.num_key_value_heads) * size_t(cfg.head_dim);
    const size_t inter = static_cast<size_t>(cfg.intermediate_size);

    // Private GPU-only scratch buffers (tiny dump_row_buf_ staged via blit ONLY when dump != nullptr!)
    x_buf_        = metal_.alloc_private(T * H * 2);
    norm_buf_     = metal_.alloc_private(T * H * 2);
    dump_row_buf_ = metal_.alloc_shared(H * 2);
    q_buf_        = metal_.alloc_private(T * Q_dim * 2);
    k_buf_        = metal_.alloc_private(T * KV_dim * 2);
    v_buf_        = metal_.alloc_private(T * KV_dim * 2);
    attn_out_buf_ = metal_.alloc_private(T * Q_dim * 2);
    gate_buf_     = metal_.alloc_private(T * size_t(cfg.num_attention_heads) * sizeof(float));
    bcx_buf_      = metal_.alloc_private(T * 3 * H * 2);
    conv_out_buf_ = metal_.alloc_private(T * H * 2);
    mlp_gate_buf_ = metal_.alloc_private(T * inter * 2);
    mlp_up_buf_   = metal_.alloc_private(T * inter * 2);
    mlp_out_buf_  = metal_.alloc_private(T * H * 2);
    ngram_emb_buf_= metal_.alloc_private(T * size_t(max_ngram_emb) * 2);
    ngram_k_buf_  = metal_.alloc_private(T * H * 2);
    ngram_v_buf_  = metal_.alloc_private(T * H * 2);
    ngram_out_buf_= metal_.alloc_private(T * H * 2);

    // O(1) Speculative decoding trace buffers (shared for instant ~3 us rollback memcpy)
    spec_trace_cap_ = std::max(17, opts_.spec_draft_tokens + 2);
    max_logit_rows_ = std::max({opts_.max_batch_size, spec_trace_cap_, 16});
    const size_t max_logit_rows = static_cast<size_t>(max_logit_rows_);
    logits_buf_   = metal_.alloc_shared(max_logit_rows * size_t(cfg.vocab_size) * sizeof(float));

    const size_t split_bytes = max_logit_rows * size_t(cfg.num_attention_heads) *
                               size_t(MAX_ATTN_SPLITS) * size_t(SPLIT_STRIDE_F) * sizeof(float);
    attn_split_buf_ = metal_.alloc_private(split_bytes);

    // 8 MB initial shared metadata staging buffer (grows dynamically if needed for large rep-penalty batches)
    meta_buf_ = metal_.alloc_shared(8 * 1024 * 1024);
    argmax_tmp_buf_ = metal_.alloc_private(max_logit_rows * 64 * 8);

    const size_t spec_conv_slot_bytes = size_t(std::max(1, cfg.num_conv_layers())) *
                                        size_t(cfg.hidden_size) * size_t(cfg.conv_L_cache) * sizeof(uint16_t);
    const size_t spec_ng_slot_bytes = size_t(std::max<size_t>(1, cfg.ngram_configs.size())) *
                                      size_t(cfg.hidden_size) *
                                      size_t(cfg.ngram_configs.empty() ? 6 : cfg.ngram_configs[0].conv_pad()) * sizeof(uint16_t);
    spec_conv_trace_ = metal_.alloc_shared(size_t(spec_trace_cap_) * spec_conv_slot_bytes);
    spec_ngram_conv_trace_ = metal_.alloc_shared(size_t(spec_trace_cap_) * spec_ng_slot_bytes);
    if (spec_conv_trace_.cpu_ptr) std::memset(spec_conv_trace_.cpu_ptr, 0, spec_conv_trace_.length);
    if (spec_ngram_conv_trace_.cpu_ptr) std::memset(spec_ngram_conv_trace_.cpu_ptr, 0, spec_ngram_conv_trace_.length);
    const size_t swa_step_elems = size_t(std::max(1, cfg.num_sliding_attn_layers())) *
                                  size_t(cfg.num_key_value_heads) * size_t(cfg.head_dim);
    spec_swa_k_backup_.assign(size_t(spec_trace_cap_) * swa_step_elems, 0);
    spec_swa_v_backup_.assign(size_t(spec_trace_cap_) * swa_step_elems, 0);
    spec_backup_slot_ = -1;
    spec_backup_start_pos_ = -1;
    spec_backup_k_ = 0;

    if (!x_buf_.mtl_buffer || !norm_buf_.mtl_buffer || !dump_row_buf_.mtl_buffer || !argmax_tmp_buf_.mtl_buffer ||
        !spec_conv_trace_.mtl_buffer || !spec_ngram_conv_trace_.mtl_buffer || !q_buf_.mtl_buffer || !k_buf_.mtl_buffer ||
        !v_buf_.mtl_buffer || !attn_out_buf_.mtl_buffer || !gate_buf_.mtl_buffer || !bcx_buf_.mtl_buffer ||
        !conv_out_buf_.mtl_buffer || !mlp_gate_buf_.mtl_buffer || !mlp_up_buf_.mtl_buffer ||
        !mlp_out_buf_.mtl_buffer || !ngram_emb_buf_.mtl_buffer || !ngram_k_buf_.mtl_buffer ||
        !ngram_v_buf_.mtl_buffer || !ngram_out_buf_.mtl_buffer || !logits_buf_.mtl_buffer ||
        !attn_split_buf_.mtl_buffer || !meta_buf_.mtl_buffer) {
        err = "VoltronEngine: failed to allocate scratch buffers";
        return false;
    }
    return true;
}

bool VoltronEngine::build_rope_tables(std::string& err) {
    const auto& cfg = weights_.config;
    const int half_dim = cfg.head_dim / 2;

    rope_full_inv_freq_ = metal_.alloc_shared(size_t(half_dim) * sizeof(float));
    rope_swa_inv_freq_  = metal_.alloc_shared(size_t(half_dim) * sizeof(float));
    if (!rope_full_inv_freq_.mtl_buffer || !rope_swa_inv_freq_.mtl_buffer) {
        err = "VoltronEngine: failed to allocate RoPE inv_freq tables";
        return false;
    }

    auto fill_inv_freq = [&](float* dst, float theta, float partial_factor) {
        int rope_angles = static_cast<int>(partial_factor * cfg.head_dim) / 2;
        for (int i = 0; i < half_dim; ++i) {
            if (i < rope_angles) {
                dst[i] = static_cast<float>(1.0 / std::pow(double(theta), double(2 * i) / double(cfg.head_dim)));
            } else {
                dst[i] = 0.0f;
            }
        }
    };

    fill_inv_freq(static_cast<float*>(rope_full_inv_freq_.cpu_ptr),
                  cfg.full_rope_theta, cfg.full_partial_rotary_factor);
    fill_inv_freq(static_cast<float*>(rope_swa_inv_freq_.cpu_ptr),
                  cfg.sliding_rope_theta, cfg.sliding_partial_rotary_factor);
    return true;
}

void VoltronEngine::encode_linear(
    void* enc_ptr,
    const TensorEntry* w,
    MetalBufferHandle& in_buf, size_t in_off,
    MetalBufferHandle& out_buf, size_t out_off,
    int M, int N, int K,
    bool out_fp32)
{
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    id<MTLBuffer> wbuf = mtl_buf(dense_weight_buf());
    id<MTLBuffer> ibuf = mtl_buf(in_buf);
    id<MTLBuffer> obuf = mtl_buf(out_buf);
    const size_t out_elem_sz = out_fp32 ? sizeof(float) : sizeof(uint16_t);
    const bool allow_m4 = opts_.use_metal4_gemm && metal_.supports_metal4();

    if (w->dtype == DType::BF16) {
        if (M == 1) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_bf16_m1_fp32 : psos_.gemv_bf16_m1_bf16);
            [enc setComputePipelineState:pso];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:obuf offset:out_off atIndex:2];
            [enc setBytes:&N length:sizeof(N) atIndex:3];
            [enc setBytes:&K length:sizeof(K) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 4 || !allow_m4) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_bf16_smallm_fp32 : psos_.gemv_bf16_smallm_bf16);
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:in_off + size_t(m0) * size_t(K) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
                [enc setBuffer:obuf offset:out_off + size_t(m0) * size_t(N) * out_elem_sz atIndex:2];
                [enc setBytes:&mc length:sizeof(mc) atIndex:3];
                [enc setBytes:&N length:sizeof(N) atIndex:4];
                [enc setBytes:&K length:sizeof(K) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (M >= 64 && N >= 256) {
            void* p = out_fp32 ? psos_.gemm_m4_bf16_64x128_fp32 : psos_.gemm_m4_bf16_64x128_bf16;
            [enc setComputePipelineState:as_pso(p)];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:obuf offset:out_off atIndex:2];
            [enc setBytes:&M length:sizeof(M) atIndex:3];
            [enc setBytes:&N length:sizeof(N) atIndex:4];
            [enc setBytes:&K length:sizeof(K) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 127) / 128, (M + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const bool use64 = (M > 32);
            void* p = use64
                ? (out_fp32 ? psos_.gemm_m4_bf16_64x64_fp32 : psos_.gemm_m4_bf16_64x64_bf16)
                : (out_fp32 ? psos_.gemm_m4_bf16_32x64_fp32 : psos_.gemm_m4_bf16_32x64_bf16);
            const int bm = use64 ? 64 : 32;
            [enc setComputePipelineState:as_pso(p)];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:obuf offset:out_off atIndex:2];
            [enc setBytes:&M length:sizeof(M) atIndex:3];
            [enc setBytes:&N length:sizeof(N) atIndex:4];
            [enc setBytes:&K length:sizeof(K) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + bm - 1) / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (w->dtype == DType::Q8_G64) {
        if (M == 1) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_q8_g64_m1_fp32 : psos_.gemv_q8_g64_m1_bf16);
            [enc setComputePipelineState:pso];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:wbuf offset:w->scales_offset atIndex:2];
            [enc setBuffer:obuf offset:out_off atIndex:3];
            [enc setBytes:&N length:sizeof(N) atIndex:4];
            [enc setBytes:&K length:sizeof(K) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (M <= 4 || !allow_m4) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_q8_g64_fp32 : psos_.gemv_q8_g64_bf16);
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:in_off + size_t(m0) * size_t(K) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w->scales_offset atIndex:2];
                [enc setBuffer:obuf offset:out_off + size_t(m0) * size_t(N) * out_elem_sz atIndex:3];
                [enc setBytes:&mc length:sizeof(mc) atIndex:4];
                [enc setBytes:&N length:sizeof(N) atIndex:5];
                [enc setBytes:&K length:sizeof(K) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            const bool use64 = (M > 32);
            void* p = use64
                ? (out_fp32 ? psos_.gemm_m4_q8_g64_64x64_fp32 : psos_.gemm_m4_q8_g64_64x64_bf16)
                : (out_fp32 ? psos_.gemm_m4_q8_g64_fp32 : psos_.gemm_m4_q8_g64_bf16);
            const int bm = use64 ? 64 : 32;
            [enc setComputePipelineState:as_pso(p)];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:wbuf offset:w->scales_offset atIndex:2];
            [enc setBuffer:obuf offset:out_off atIndex:3];
            [enc setBytes:&M length:sizeof(M) atIndex:4];
            [enc setBytes:&N length:sizeof(N) atIndex:5];
            [enc setBytes:&K length:sizeof(K) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + bm - 1) / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (w->dtype == DType::Q4_G64 || w->dtype == DType::Q4_G32) {
        const int gsize = (w->dtype == DType::Q4_G32) ? 32 : 64;
        const int gshift = (w->dtype == DType::Q4_G32) ? 2 : 3;
        if (M == 1) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_q4_m1_fp32 : psos_.gemv_q4_m1_bf16);
            [enc setComputePipelineState:pso];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:wbuf offset:w->scales_offset atIndex:2];
            [enc setBuffer:wbuf offset:w->biases_offset atIndex:3];
            [enc setBuffer:obuf offset:out_off atIndex:4];
            [enc setBytes:&N length:sizeof(N) atIndex:5];
            [enc setBytes:&K length:sizeof(K) atIndex:6];
            [enc setBytes:&gshift length:sizeof(gshift) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (M <= 4 || !allow_m4) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_q4_fp32 : psos_.gemv_q4_bf16);
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:in_off + size_t(m0) * size_t(K) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w->scales_offset atIndex:2];
                [enc setBuffer:wbuf offset:w->biases_offset atIndex:3];
                [enc setBuffer:obuf offset:out_off + size_t(m0) * size_t(N) * out_elem_sz atIndex:4];
                [enc setBytes:&mc length:sizeof(mc) atIndex:5];
                [enc setBytes:&N length:sizeof(N) atIndex:6];
                [enc setBytes:&K length:sizeof(K) atIndex:7];
                [enc setBytes:&gshift length:sizeof(gshift) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            const bool use64 = (M > 32);
            void* p = use64
                ? (out_fp32 ? psos_.gemm_m4_q4_64x64_fp32 : psos_.gemm_m4_q4_64x64_bf16)
                : (out_fp32 ? psos_.gemm_m4_q4_fp32 : psos_.gemm_m4_q4_bf16);
            const int bm = use64 ? 64 : 32;
            [enc setComputePipelineState:as_pso(p)];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:wbuf offset:w->scales_offset atIndex:2];
            [enc setBuffer:wbuf offset:w->biases_offset atIndex:3];
            [enc setBuffer:obuf offset:out_off atIndex:4];
            [enc setBytes:&M length:sizeof(M) atIndex:5];
            [enc setBytes:&N length:sizeof(N) atIndex:6];
            [enc setBytes:&K length:sizeof(K) atIndex:7];
            [enc setBytes:&gsize length:sizeof(gsize) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + bm - 1) / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    if (w->dtype == DType::Q6_G64) {
        if (M == 1) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_q6_g64_m1_fp32 : psos_.gemv_q6_g64_m1_bf16);
            [enc setComputePipelineState:pso];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:wbuf offset:w->extra_offset atIndex:2];
            [enc setBuffer:wbuf offset:w->scales_offset atIndex:3];
            [enc setBuffer:wbuf offset:w->biases_offset atIndex:4];
            [enc setBuffer:obuf offset:out_off atIndex:5];
            [enc setBytes:&N length:sizeof(N) atIndex:6];
            [enc setBytes:&K length:sizeof(K) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 4 || !allow_m4) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(out_fp32 ? psos_.gemv_q6_g64_fp32 : psos_.gemv_q6_g64_bf16);
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:in_off + size_t(m0) * size_t(K) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w->extra_offset atIndex:2];
                [enc setBuffer:wbuf offset:w->scales_offset atIndex:3];
                [enc setBuffer:wbuf offset:w->biases_offset atIndex:4];
                [enc setBuffer:obuf offset:out_off + size_t(m0) * size_t(N) * out_elem_sz atIndex:5];
                [enc setBytes:&mc length:sizeof(mc) atIndex:6];
                [enc setBytes:&N length:sizeof(N) atIndex:7];
                [enc setBytes:&K length:sizeof(K) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            const bool use64 = (M > 32);
            void* p = use64
                ? (out_fp32 ? psos_.gemm_m4_q6_g64_64x64_fp32 : psos_.gemm_m4_q6_g64_64x64_bf16)
                : (out_fp32 ? psos_.gemm_m4_q6_g64_fp32 : psos_.gemm_m4_q6_g64_bf16);
            const int bm = use64 ? 64 : 32;
            [enc setComputePipelineState:as_pso(p)];
            [enc setBuffer:ibuf offset:in_off atIndex:0];
            [enc setBuffer:wbuf offset:w->data_offset atIndex:1];
            [enc setBuffer:wbuf offset:w->extra_offset atIndex:2];
            [enc setBuffer:wbuf offset:w->scales_offset atIndex:3];
            [enc setBuffer:wbuf offset:w->biases_offset atIndex:4];
            [enc setBuffer:obuf offset:out_off atIndex:5];
            [enc setBytes:&M length:sizeof(M) atIndex:6];
            [enc setBytes:&N length:sizeof(N) atIndex:7];
            [enc setBytes:&K length:sizeof(K) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + bm - 1) / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    throw std::runtime_error("VoltronEngine: unsupported linear weight dtype for " + w->name);
}

void VoltronEngine::encode_swiglu_up_gate(
    void* enc_ptr,
    const TensorEntry* w1,
    const TensorEntry* w3,
    MetalBufferHandle& in_buf,
    MetalBufferHandle& act_out_buf,
    int M, int inter, int hidden,
    bool is_concurrent)
{
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    const bool allow_m4 = opts_.use_metal4_gemm && metal_.supports_metal4();
    if ((M <= 4 || !allow_m4) && w1->dtype == w3->dtype) {
        id<MTLBuffer> wbuf = mtl_buf(dense_weight_buf());
        id<MTLBuffer> ibuf = mtl_buf(in_buf);
        id<MTLBuffer> obuf = mtl_buf(act_out_buf);
        if (w1->dtype == DType::BF16) {
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)psos_.gemv_swiglu_bf16;
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:size_t(m0) * size_t(hidden) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:2];
                [enc setBuffer:obuf offset:size_t(m0) * size_t(inter) * 2 atIndex:3];
                [enc setBytes:&mc length:sizeof(mc) atIndex:4];
                [enc setBytes:&inter length:sizeof(inter) atIndex:5];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (w1->dtype == DType::Q8_G64) {
            if (M == 1) {
                [enc setComputePipelineState:as_pso(psos_.gemv_swiglu_q8_g64_m1)];
                [enc setBuffer:ibuf offset:0 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w1->scales_offset atIndex:2];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:3];
                [enc setBuffer:wbuf offset:w3->scales_offset atIndex:4];
                [enc setBuffer:obuf offset:0 atIndex:5];
                [enc setBytes:&inter length:sizeof(inter) atIndex:6];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)psos_.gemv_swiglu_q8_g64;
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:size_t(m0) * size_t(hidden) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w1->scales_offset atIndex:2];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:3];
                [enc setBuffer:wbuf offset:w3->scales_offset atIndex:4];
                [enc setBuffer:obuf offset:size_t(m0) * size_t(inter) * 2 atIndex:5];
                [enc setBytes:&mc length:sizeof(mc) atIndex:6];
                [enc setBytes:&inter length:sizeof(inter) atIndex:7];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (w1->dtype == DType::Q4_G64 || w1->dtype == DType::Q4_G32) {
            const int gshift = (w1->dtype == DType::Q4_G32) ? 2 : 3;
            if (M == 1) {
                [enc setComputePipelineState:as_pso(psos_.gemv_swiglu_q4_m1)];
                [enc setBuffer:ibuf offset:0 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w1->scales_offset atIndex:2];
                [enc setBuffer:wbuf offset:w1->biases_offset atIndex:3];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:4];
                [enc setBuffer:wbuf offset:w3->scales_offset atIndex:5];
                [enc setBuffer:wbuf offset:w3->biases_offset atIndex:6];
                [enc setBuffer:obuf offset:0 atIndex:7];
                [enc setBytes:&inter length:sizeof(inter) atIndex:8];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:9];
                [enc setBytes:&gshift length:sizeof(gshift) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)psos_.gemv_swiglu_q4;
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:size_t(m0) * size_t(hidden) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w1->scales_offset atIndex:2];
                [enc setBuffer:wbuf offset:w1->biases_offset atIndex:3];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:4];
                [enc setBuffer:wbuf offset:w3->scales_offset atIndex:5];
                [enc setBuffer:wbuf offset:w3->biases_offset atIndex:6];
                [enc setBuffer:obuf offset:size_t(m0) * size_t(inter) * 2 atIndex:7];
                [enc setBytes:&mc length:sizeof(mc) atIndex:8];
                [enc setBytes:&inter length:sizeof(inter) atIndex:9];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:10];
                [enc setBytes:&gshift length:sizeof(gshift) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (w1->dtype == DType::Q6_G64) {
            if (M == 1) {
                [enc setComputePipelineState:as_pso(psos_.gemv_swiglu_q6_g64_m1)];
                [enc setBuffer:ibuf offset:0 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w1->extra_offset atIndex:2];
                [enc setBuffer:wbuf offset:w1->scales_offset atIndex:3];
                [enc setBuffer:wbuf offset:w1->biases_offset atIndex:4];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:5];
                [enc setBuffer:wbuf offset:w3->extra_offset atIndex:6];
                [enc setBuffer:wbuf offset:w3->scales_offset atIndex:7];
                [enc setBuffer:wbuf offset:w3->biases_offset atIndex:8];
                [enc setBuffer:obuf offset:0 atIndex:9];
                [enc setBytes:&inter length:sizeof(inter) atIndex:10];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)psos_.gemv_swiglu_q6_g64;
            [enc setComputePipelineState:pso];
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mc = std::min(4, M - m0);
                [enc setBuffer:ibuf offset:size_t(m0) * size_t(hidden) * 2 atIndex:0];
                [enc setBuffer:wbuf offset:w1->data_offset atIndex:1];
                [enc setBuffer:wbuf offset:w1->extra_offset atIndex:2];
                [enc setBuffer:wbuf offset:w1->scales_offset atIndex:3];
                [enc setBuffer:wbuf offset:w1->biases_offset atIndex:4];
                [enc setBuffer:wbuf offset:w3->data_offset atIndex:5];
                [enc setBuffer:wbuf offset:w3->extra_offset atIndex:6];
                [enc setBuffer:wbuf offset:w3->scales_offset atIndex:7];
                [enc setBuffer:wbuf offset:w3->biases_offset atIndex:8];
                [enc setBuffer:obuf offset:size_t(m0) * size_t(inter) * 2 atIndex:9];
                [enc setBytes:&mc length:sizeof(mc) atIndex:10];
                [enc setBytes:&inter length:sizeof(inter) atIndex:11];
                [enc setBytes:&hidden length:sizeof(hidden) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
    }

    encode_linear(enc_ptr, w1, in_buf, 0, act_out_buf, 0, M, inter, hidden, false);
    encode_linear(enc_ptr, w3, in_buf, 0, mlp_up_buf_, 0, M, inter, hidden, false);
    if (is_concurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    int total = M * inter;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)psos_.swiglu_elem_bf16;
    [enc setComputePipelineState:pso];
    [enc setBuffer:mtl_buf(act_out_buf) offset:0 atIndex:0];
    [enc setBuffer:mtl_buf(mlp_up_buf_) offset:0 atIndex:1];
    [enc setBytes:&total length:sizeof(total) atIndex:2];
    int n_threads = (total + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake((n_threads + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

namespace {

// Upload per-step metadata into meta_buf_ and page table into kv.page_table_buf
StepMetaLayout upload_batch_meta(
    MetalContext& metal,
    const BatchInput& batch,
    KVCacheManager& kv,
    MetalBufferHandle& meta_buf,
    const std::vector<SamplingParams>* sample_params,
    const std::vector<uint32_t>* step_counters,
    bool& out_has_rep_penalty,
    int& out_max_rep_hist)
{
    const int T = static_cast<int>(batch.token_ids.size());
    const int B = static_cast<int>(batch.seqs.size());
    const int L = static_cast<int>(batch.logit_indices.size());

    // Build contiguous per-sequence spans
    std::vector<SeqSpan> spans(B);
    for (int b = 0; b < B; ++b) {
        spans[b] = {-1, 0, 0, batch.seqs[b]->slot_id};
    }
    for (int t = 0; t < T; ++t) {
        int b = batch.token_seq_idx[t];
        if (spans[b].tok_start < 0) {
            spans[b].tok_start = t;
            spans[b].start_pos = batch.positions[t];
            spans[b].slot_id   = batch.seq_slots[t];
        }
        spans[b].tok_count += 1;
    }

    // Upload page tables for active sequences
    int32_t* pt_cpu = static_cast<int32_t*>(kv.page_table_buf.cpu_ptr);
    const int max_pages = kv.max_pages_per_seq();
    for (int b = 0; b < B; ++b) {
        const SeqState* s = batch.seqs[b];
        int32_t* row = pt_cpu + size_t(s->slot_id) * size_t(max_pages);
        if (!s->pages.empty()) {
            std::memcpy(row, s->pages.data(), s->pages.size() * sizeof(int32_t));
        }
    }

    // Deduplicate history IDs if any sampled row requests repetition_penalty != 1.0f
    const int S = sample_params ? static_cast<int>(sample_params->size()) : 0;
    out_has_rep_penalty = false;
    out_max_rep_hist = 0;
    std::vector<RepPenaltySpan> rep_spans;
    std::vector<int32_t> rep_hist_packed;
    if (sample_params) {
        rep_spans.resize(S);
        bool shared_spec_prefix = (B == 1 && S > 1 && L == S);
        if (shared_spec_prefix) {
            for (int s = 0; s < S; ++s) {
                if (batch.logit_indices[s] != spans[0].tok_start + s) {
                    shared_spec_prefix = false;
                    break;
                }
            }
        }
        if (shared_spec_prefix) {
            // Single sequence speculative verify: all S rows share one deduplicated history prefix,
            // with row s extending [base_off, base_off + count_s) by at most one new token.
            bool any_rp = false;
            for (int s = 0; s < S; ++s) {
                if ((*sample_params)[s].repetition_penalty != 1.0f) { any_rp = true; break; }
            }
            const int32_t base_off = static_cast<int32_t>(rep_hist_packed.size());
            std::unordered_set<int32_t> seen;
            if (any_rp) {
                out_has_rep_penalty = true;
                const auto& hist = batch.seqs[0]->token_history;
                seen.reserve(hist.size() + size_t(T));
                for (int32_t id : hist) {
                    if (seen.insert(id).second) rep_hist_packed.push_back(id);
                }
            }
            for (int s = 0; s < S; ++s) {
                float rp = (*sample_params)[s].repetition_penalty;
                rep_spans[s].hist_offset = base_off;
                rep_spans[s].penalty = rp;
                rep_spans[s].pad = 0;
                if (any_rp) {
                    int32_t cur_tok = batch.token_ids[spans[0].tok_start + s];
                    if (seen.insert(cur_tok).second) rep_hist_packed.push_back(cur_tok);
                    rep_spans[s].hist_count = (rp != 1.0f)
                        ? static_cast<int32_t>(rep_hist_packed.size()) - base_off
                        : 0;
                } else {
                    rep_spans[s].hist_count = 0;
                }
                out_max_rep_hist = std::max(out_max_rep_hist, rep_spans[s].hist_count);
            }
        } else {
            for (int s = 0; s < S; ++s) {
                float rp = (*sample_params)[s].repetition_penalty;
                rep_spans[s].hist_offset = static_cast<int32_t>(rep_hist_packed.size());
                rep_spans[s].penalty = rp;
                rep_spans[s].pad = 0;
                if (rp != 1.0f) {
                    out_has_rep_penalty = true;
                    const int tok_idx = (s < L) ? batch.logit_indices[s] : spans[s].tok_start;
                    const int seq_idx = (S == B && L == 0) ? s : batch.token_seq_idx[tok_idx];
                    std::unordered_set<int32_t> seen;
                    const auto& hist = batch.seqs[seq_idx]->token_history;
                    const int tok_start = spans[seq_idx].tok_start;
                    seen.reserve(hist.size() + size_t(tok_idx - tok_start + 1));
                    for (int32_t id : hist) {
                        if (seen.insert(id).second) rep_hist_packed.push_back(id);
                    }
                    // Include cumulative input tokens up through tok_idx (matches plain decode & speculative prefix history!)
                    for (int t = tok_start; t <= tok_idx; ++t) {
                        int32_t cur_tok = batch.token_ids[t];
                        if (seen.insert(cur_tok).second) rep_hist_packed.push_back(cur_tok);
                    }
                }
                rep_spans[s].hist_count = static_cast<int32_t>(rep_hist_packed.size()) - rep_spans[s].hist_offset;
                out_max_rep_hist = std::max(out_max_rep_hist, rep_spans[s].hist_count);
            }
        }
    }

    // Lay out subregions in meta_buf_ with 256-byte alignment
    StepMetaLayout lay;
    size_t off = 0;
    lay.tok_ids_off = off;       off = align_up(off + std::max(1, T) * sizeof(int32_t));
    lay.pos_off = off;           off = align_up(off + std::max(1, T) * sizeof(int32_t));
    lay.slots_off = off;         off = align_up(off + std::max(1, T) * sizeof(int32_t));
    lay.tok_seq_off = off;       off = align_up(off + std::max(1, T) * sizeof(int32_t));
    lay.logit_idx_off = off;     off = align_up(off + std::max(1, L) * sizeof(int32_t));
    lay.spans_off = off;         off = align_up(off + std::max(1, B) * sizeof(SeqSpan));
    lay.sample_params_off = off; off = align_up(off + std::max(1, S) * sizeof(GpuSampleParam));
    lay.sample_out_off = off;    off = align_up(off + std::max(1, S) * sizeof(GpuSampleOut));
    lay.rep_spans_off = off;     off = align_up(off + std::max(1, S) * sizeof(RepPenaltySpan));
    lay.rep_hist_off = off;      off = align_up(off + std::max<size_t>(1, rep_hist_packed.size()) * sizeof(int32_t));
    lay.total_bytes = off;

    if (lay.total_bytes > meta_buf.length) {
        const size_t new_cap = align_up(std::max(meta_buf.length * 2, lay.total_bytes), 65536);
        MetalBufferHandle grown = metal.alloc_shared(new_cap);
        if (!grown.mtl_buffer) {
            throw std::runtime_error("VoltronEngine: failed to grow step metadata buffer");
        }
        metal.free_buffer(meta_buf);
        meta_buf = grown;
    }

    uint8_t* base = static_cast<uint8_t*>(meta_buf.cpu_ptr);
    if (T > 0) {
        std::memcpy(base + lay.tok_ids_off, batch.token_ids.data(), size_t(T) * sizeof(int32_t));
        std::memcpy(base + lay.pos_off, batch.positions.data(), size_t(T) * sizeof(int32_t));
        std::memcpy(base + lay.slots_off, batch.seq_slots.data(), size_t(T) * sizeof(int32_t));
        std::memcpy(base + lay.tok_seq_off, batch.token_seq_idx.data(), size_t(T) * sizeof(int32_t));
    }
    if (L > 0) {
        std::memcpy(base + lay.logit_idx_off, batch.logit_indices.data(), size_t(L) * sizeof(int32_t));
    }
    if (B > 0) {
        std::memcpy(base + lay.spans_off, spans.data(), size_t(B) * sizeof(SeqSpan));
    }
    if (sample_params && step_counters) {
        auto* gp = reinterpret_cast<GpuSampleParam*>(base + lay.sample_params_off);
        for (int s = 0; s < S; ++s) {
            const auto& sp = (*sample_params)[s];
            gp[s].temperature     = sp.temperature;
            gp[s].top_p           = sp.top_p;
            gp[s].top_k           = sp.top_k;
            gp[s].step            = (*step_counters)[s];
            gp[s].seed            = sp.seed;
            gp[s].return_logprobs = sp.return_logprobs ? 1 : 0;
            gp[s].pad             = 0;
        }
        std::memcpy(base + lay.rep_spans_off, rep_spans.data(), size_t(S) * sizeof(RepPenaltySpan));
        if (!rep_hist_packed.empty()) {
            std::memcpy(base + lay.rep_hist_off, rep_hist_packed.data(), rep_hist_packed.size() * sizeof(int32_t));
        }
    }
    return lay;
}

} // namespace

// Helper: run full 24-layer + 6-Ngram + final norm + LM head (+ optional GPU sampling)
// When dump == nullptr, executes in ONE SINGLE MTLCommandBuffer with ZERO mid-pass syncs!
bool VoltronEngine::forward_logits(const BatchInput& batch, std::vector<float>& out_logits, LayerDump* dump,
                                   bool record_spec_trace,
                                   const std::vector<SamplingParams>* sample_params,
                                   const std::vector<uint32_t>* step_counters,
                                   std::vector<SampleResult>* out_samples) {
    @autoreleasepool {
        const auto& cfg = weights_.config;
        const int T = static_cast<int>(batch.token_ids.size());
        const int B = static_cast<int>(batch.seqs.size());
        const int num_logits = static_cast<int>(batch.logit_indices.size());
        if (T <= 0 || B <= 0 || T > max_tokens_ || num_logits > max_logit_rows_) return false;
        const bool gpu_sample = (sample_params && step_counters && out_samples);
        if (gpu_sample && (num_logits <= 0 ||
                           static_cast<int>(sample_params->size()) != num_logits ||
                           static_cast<int>(step_counters->size()) != num_logits)) {
            return false;
        }

        bool has_rep = false;
        int max_rep = 0;
        StepMetaLayout meta = upload_batch_meta(metal_, batch, kv_, meta_buf_,
                                                gpu_sample ? sample_params : nullptr,
                                                gpu_sample ? step_counters : nullptr,
                                                has_rep, max_rep);

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_.raw_queue();
        id<MTLBuffer> wbuf  = mtl_buf(weight_buf_);
        id<MTLBuffer> dwbuf = mtl_buf(dense_weight_buf());
        id<MTLBuffer> mbuf  = mtl_buf(meta_buf_);

        const bool use_conc = false;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const bool allow_fused_norm = (dump == nullptr);

        auto barrier = [&]() {};

        const int H = cfg.hidden_size;
        const int Q_dim = cfg.num_attention_heads * cfg.head_dim;
        const int KV_dim = cfg.num_key_value_heads * cfg.head_dim;
        const int inter = cfg.intermediate_size;
        const float eps = cfg.norm_eps;
        const int use_sandwich = cfg.use_sandwich_norm ? 1 : 0;

        auto dump_bf16_row = [&](const MetalBufferHandle& src, int row) -> std::vector<float> {
            [enc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:mtl_buf(src)
                    sourceOffset:size_t(row) * size_t(H) * 2
                        toBuffer:mtl_buf(dump_row_buf_)
               destinationOffset:0
                            size:size_t(H) * 2];
            [blit endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            auto snap = capture_bf16_row_snap(dump_row_buf_, 0, H);
            cmd = [queue commandBuffer];
            enc = [cmd computeCommandEncoder];
            return snap;
        };

        // 1. Embedding lookup
        {
            [enc setComputePipelineState:as_pso(psos_.embed_lookup_bf16)];
            [enc setBuffer:wbuf offset:w_embed_->data_offset atIndex:0];
            [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:1];
            [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:2];
            [enc setBytes:&H length:sizeof(H) atIndex:3];
            [enc setBytes:&T length:sizeof(T) atIndex:4];
            int h4 = H / 4;
            [enc dispatchThreadgroups:MTLSizeMake((h4 + 255) / 256, T, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        if (dump) {
            dump->embed_head = dump_bf16_row(x_buf_, T - 1);
            dump->pre_ngram_layers.resize(cfg.num_hidden_layers);
            dump->post_ngram_layers.resize(cfg.num_hidden_layers);
        }

        const bool is_fp8_kv = (kv_.kv_dtype() == KVDType::FP8_E4M3);
        int max_pos = 0;
        for (int p : batch.positions) max_pos = std::max(max_pos, p);

        bool norm_ready = false;

        // 2. 24-layer LFM3 Tri-Hybrid Backbone + 6 Domain-Gated N-gram Layers
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& rl = resolved_layers_[l];
            const LayerType ltype = cfg.layer_types[l];

            // Pre-operator RMSNorm (skipped when fused into previous layer's post_ffn_norm!)
            if (!norm_ready) {
                [enc setComputePipelineState:as_pso(psos_.rms_norm_bf16)];
                [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                [enc setBuffer:dwbuf offset:rl.operator_norm->data_offset atIndex:1];
                [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:2];
                [enc setBytes:&H length:sizeof(H) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            norm_ready = false;

            if (ltype == LayerType::CONV) {
                encode_linear((__bridge void*)enc, rl.conv_in_proj,
                              norm_buf_, 0, bcx_buf_, 0, T, 3 * H, H, false);
                barrier();
                {
                    ShortConvParams cp{H, kv_.conv_idx(l), cfg.num_conv_layers(), cfg.conv_L_cache, B,
                                       record_spec_trace ? 1 : 0, spec_trace_cap_};
                    [enc setComputePipelineState:as_pso(psos_.short_conv_fused_bf16)];
                    [enc setBuffer:mtl_buf(bcx_buf_) offset:0 atIndex:0];
                    [enc setBuffer:dwbuf offset:rl.conv_weight->data_offset atIndex:1];
                    [enc setBuffer:mtl_buf(kv_.conv_state_pool) offset:0 atIndex:2];
                    [enc setBuffer:mtl_buf(conv_out_buf_) offset:0 atIndex:3];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc setBuffer:mtl_buf(spec_conv_trace_) offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 127) / 128, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();
                encode_linear((__bridge void*)enc, rl.conv_out_proj,
                              conv_out_buf_, 0, mlp_out_buf_, 0, T, H, H, false);
                barrier();
            } else {
                const bool is_full = (ltype == LayerType::FULL_ATTENTION);
                const bool can_fuse_qkvg = (T == 1) &&
                    (rl.q_proj->dtype == DType::Q4_G64 || rl.q_proj->dtype == DType::Q4_G32) &&
                    (rl.k_proj->dtype == rl.q_proj->dtype) &&
                    (rl.v_proj->dtype == rl.q_proj->dtype) &&
                    (rl.gate_proj->dtype == rl.q_proj->dtype) &&
                    (Q_dim % 8 == 0) && (KV_dim % 8 == 0) && (cfg.num_attention_heads % 8 == 0);
                if (can_fuse_qkvg) {
                    QkvgQ4Desc qd{};
                    qd.data_off[0] = rl.q_proj->data_offset;   qd.scales_off[0] = rl.q_proj->scales_offset;   qd.biases_off[0] = rl.q_proj->biases_offset;   qd.n_rows[0] = Q_dim;
                    qd.data_off[1] = rl.k_proj->data_offset;   qd.scales_off[1] = rl.k_proj->scales_offset;   qd.biases_off[1] = rl.k_proj->biases_offset;   qd.n_rows[1] = KV_dim;
                    qd.data_off[2] = rl.v_proj->data_offset;   qd.scales_off[2] = rl.v_proj->scales_offset;   qd.biases_off[2] = rl.v_proj->biases_offset;   qd.n_rows[2] = KV_dim;
                    qd.data_off[3] = rl.gate_proj->data_offset; qd.scales_off[3] = rl.gate_proj->scales_offset; qd.biases_off[3] = rl.gate_proj->biases_offset; qd.n_rows[3] = cfg.num_attention_heads;
                    qd.K = H;
                    qd.group_shift = (rl.q_proj->dtype == DType::Q4_G32) ? 2 : 3;
                    int total_rows = Q_dim + KV_dim + KV_dim + cfg.num_attention_heads;
                    [enc setComputePipelineState:as_pso(psos_.gemv_q4_m1_qkvg)];
                    [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:0];
                    [enc setBuffer:dwbuf offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:2];
                    [enc setBuffer:mtl_buf(k_buf_) offset:0 atIndex:3];
                    [enc setBuffer:mtl_buf(v_buf_) offset:0 atIndex:4];
                    [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:5];
                    [enc setBytes:&qd length:sizeof(qd) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(total_rows / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    encode_linear((__bridge void*)enc, rl.q_proj,
                                  norm_buf_, 0, q_buf_, 0, T, Q_dim, H, false);
                    encode_linear((__bridge void*)enc, rl.k_proj,
                                  norm_buf_, 0, k_buf_, 0, T, KV_dim, H, false);
                    encode_linear((__bridge void*)enc, rl.v_proj,
                                  norm_buf_, 0, v_buf_, 0, T, KV_dim, H, false);
                    encode_linear((__bridge void*)enc, rl.gate_proj,
                                  norm_buf_, 0, gate_buf_, 0, T, cfg.num_attention_heads, H, true);
                }
                barrier();

                AttnNormRopeParams nrp{};
                nrp.T = T;
                nrp.num_q_heads = cfg.num_attention_heads;
                nrp.num_kv_heads = cfg.num_key_value_heads;
                nrp.head_dim = cfg.head_dim;
                nrp.eps = eps;
                nrp.layer_dense_idx = is_full ? kv_.full_idx(l) : kv_.swa_idx(l);
                nrp.num_type_layers = is_full ? cfg.num_full_attn_layers() : cfg.num_sliding_attn_layers();
                nrp.num_pages = kv_.num_pages_total();
                nrp.page_size = kv_.page_size();
                nrp.max_pages_per_seq = kv_.max_pages_per_seq();
                nrp.sliding_window = cfg.sliding_window;
                if (is_full) {
                    nrp.store_mode = is_fp8_kv ? 2 : 1;
                } else {
                    nrp.store_mode = batch.is_pure_decode ? 3 : 0;
                }

                {
                    [enc setComputePipelineState:as_pso(psos_.qk_norm_rope_kv_store)];
                    [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(k_buf_) offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(v_buf_) offset:0 atIndex:2];
                    [enc setBuffer:dwbuf offset:rl.q_norm->data_offset atIndex:3];
                    [enc setBuffer:dwbuf offset:rl.k_norm->data_offset atIndex:4];
                    [enc setBuffer:mtl_buf(is_full ? rope_full_inv_freq_ : rope_swa_inv_freq_) offset:0 atIndex:5];
                    [enc setBuffer:mbuf offset:meta.pos_off atIndex:6];
                    [enc setBuffer:mbuf offset:meta.slots_off atIndex:7];
                    [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:8];
                    [enc setBuffer:mtl_buf(is_full ? kv_.full_k_pool : kv_.swa_k_pool) offset:0 atIndex:9];
                    [enc setBuffer:mtl_buf(is_full ? kv_.full_v_pool : kv_.swa_v_pool) offset:0 atIndex:10];
                    [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:11];
                    [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:12];
                    [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:13];
                    [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:14];
                    [enc setBytes:&nrp length:sizeof(nrp) atIndex:15];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads + cfg.num_key_value_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                barrier();

                AttnParams ap{};
                ap.T = T;
                ap.B_seqs = B;
                ap.num_q_heads = cfg.num_attention_heads;
                ap.num_kv_heads = cfg.num_key_value_heads;
                ap.head_dim = cfg.head_dim;
                ap.scale = 1.0f / std::sqrt(float(cfg.head_dim));
                ap.layer_dense_idx = nrp.layer_dense_idx;
                ap.num_type_layers = nrp.num_type_layers;
                ap.num_pages = kv_.num_pages_total();
                ap.page_size = kv_.page_size();
                ap.max_pages_per_seq = kv_.max_pages_per_seq();
                ap.sliding_window = cfg.sliding_window;
                ap.is_fp8 = is_fp8_kv ? 1 : 0;

                bool swa_needs_commit = false;
                if (is_full) {
                    const bool use_splitk = (batch.is_pure_decode || (record_spec_trace && T <= opts_.max_batch_size)) &&
                                            (max_pos + 1) >= 256;
                    const bool use_m4_prefill = !batch.is_pure_decode && !record_spec_trace &&
                        (psos_.attn_full_prefill_m4 != nullptr) && (cfg.head_dim == 128) &&
                        (kv_.page_size() == 16) && (cfg.num_attention_heads == cfg.num_key_value_heads * 4);
                    const bool use_tiled_prefill = !batch.is_pure_decode && !record_spec_trace &&
                        (B == 1) && (T >= 16) && (cfg.head_dim == 128) && (kv_.page_size() == 16) &&
                        (cfg.num_attention_heads == cfg.num_key_value_heads * 4);
                    if (use_splitk) {
                        int n_splits = std::min(MAX_ATTN_SPLITS, std::max(4, (max_pos + 1 + 63) / 64));
                        ap.B_seqs = T;
                        ap.num_splits = n_splits;
                        [enc setComputePipelineState:as_pso(psos_.attn_full_splitk_pass1)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:1];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:2];
                        [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:9];
                        [enc setBuffer:mtl_buf(attn_split_buf_) offset:0 atIndex:10];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(n_splits, cfg.num_attention_heads, T)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();

                        [enc setComputePipelineState:as_pso(psos_.attn_full_splitk_reduce)];
                        [enc setBuffer:mtl_buf(attn_split_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, T, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (use_m4_prefill) {
                        int max_span_toks = 0;
                        const auto* sp_cpu = reinterpret_cast<const SeqSpan*>(
                            static_cast<const uint8_t*>(meta_buf_.cpu_ptr) + meta.spans_off);
                        for (int b = 0; b < B; ++b) {
                            max_span_toks = std::max(max_span_toks, sp_cpu[b].tok_count);
                        }
                        [enc setComputePipelineState:as_pso(psos_.attn_full_prefill_m4)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:2];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:9];
                        [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:10];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:11];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:12];
                        [enc setBuffer:mbuf offset:meta.spans_off atIndex:13];
                        [enc dispatchThreadgroups:MTLSizeMake((max_span_toks + 7) / 8, cfg.num_key_value_heads, B)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (use_tiled_prefill) {
                        [enc setComputePipelineState:as_pso(psos_.attn_full_prefill_gqa)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:2];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:9];
                        [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:10];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:11];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:12];
                        [enc dispatchThreadgroups:MTLSizeMake((T + 15) / 16, cfg.num_key_value_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:as_pso(psos_.attn_full_single)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:2];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:9];
                        [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:10];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:11];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:12];
                        [enc dispatchThreadgroups:MTLSizeMake(T, cfg.num_attention_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    if (batch.is_pure_decode) {
                        [enc setComputePipelineState:as_pso(psos_.attn_swa_decode)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:2];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.swa_k_pool) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.swa_v_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(B, cfg.num_attention_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:as_pso(psos_.attn_swa_prefill)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(k_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mtl_buf(v_buf_) offset:0 atIndex:2];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:3];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:4];
                        [enc setBuffer:mbuf offset:meta.tok_seq_off atIndex:5];
                        [enc setBuffer:mbuf offset:meta.spans_off atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.swa_k_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.swa_v_pool) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(T, cfg.num_attention_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        swa_needs_commit = true;
                    }
                }
                barrier();

                // Overlap SWA ring commit with o_proj (disjoint buffers!)
                if (swa_needs_commit) {
                    [enc setComputePipelineState:as_pso(psos_.swa_commit_ring_fp16)];
                    [enc setBuffer:mtl_buf(k_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(v_buf_) offset:0 atIndex:1];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:2];
                    [enc setBuffer:mtl_buf(kv_.swa_k_pool) offset:0 atIndex:3];
                    [enc setBuffer:mtl_buf(kv_.swa_v_pool) offset:0 atIndex:4];
                    [enc setBytes:&nrp length:sizeof(nrp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.num_key_value_heads, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(cfg.head_dim, 1, 1)];
                }
                encode_linear((__bridge void*)enc, rl.o_proj,
                              attn_out_buf_, 0, mlp_out_buf_, 0, T, H, Q_dim, false);
                barrier();
            }

            // FUSED post_operator_norm + residual add + pre-FFN RMSNorm!
            {
                [enc setComputePipelineState:as_pso(psos_.rms_norm_res_add_norm_bf16)];
                [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                [enc setBuffer:dwbuf offset:rl.post_operator_norm->data_offset atIndex:2];
                [enc setBuffer:dwbuf offset:rl.ffn_norm->data_offset atIndex:3];
                [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:4];
                [enc setBytes:&H length:sizeof(H) atIndex:5];
                [enc setBytes:&eps length:sizeof(eps) atIndex:6];
                [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            // SwiGLU MLP: w1 + w3 + SiLU * mul -> w2
            encode_swiglu_up_gate((__bridge void*)enc, rl.w1, rl.w3,
                                  norm_buf_, mlp_gate_buf_, T, inter, H, use_conc);
            barrier();

            const int ng_idx = layer_to_ngram_[l];
            const bool has_ng = opts_.enable_ngram && ng_idx >= 0 && resolved_ngrams_[ng_idx].table != nullptr;

            if (has_ng && allow_fused_norm) {
                const auto& nc = cfg.ngram_configs[ng_idx];
                const auto& rn = resolved_ngrams_[ng_idx];
                const bool is_i8 = (rn.table->dtype == DType::INT8_ROW);

                NgramHashParams hp{};
                hp.T = T;
                hp.B_seqs = B;
                hp.ngram_idx = ng_idx;
                hp.num_ngram = static_cast<int>(cfg.ngram_configs.size());
                hp.n_heads = nc.n_heads();
                hp.heads_per_ngram = nc.heads_per_ngram;
                hp.head_dim = nc.head_dim();
                hp.embed_dim = nc.embed_dim;
                hp.eos_token_id = nc.eos_token_id;
                hp.pad_token_id = nc.pad_token_id;
                hp.is_int8_row = is_i8 ? 1 : 0;

                // Concurrent wave 1: w2 + ngram_hash_lookup (disjoint buffers!)
                encode_linear((__bridge void*)enc, rl.w2,
                              mlp_gate_buf_, 0, mlp_out_buf_, 0, T, H, inter, false);
                {
                    [enc setComputePipelineState:as_pso(psos_.ngram_hash_lookup)];
                    [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:0];
                    [enc setBuffer:mbuf offset:meta.tok_seq_off atIndex:1];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:2];
                    [enc setBuffer:mtl_buf(kv_.ngram_tok_hist_pool) offset:0 atIndex:3];
                    [enc setBuffer:wbuf offset:rn.multipliers->data_offset atIndex:4];
                    [enc setBuffer:wbuf offset:rn.vocab_sizes->data_offset atIndex:5];
                    [enc setBuffer:wbuf offset:rn.head_offsets->data_offset atIndex:6];
                    [enc setBuffer:wbuf offset:rn.table->data_offset atIndex:7];
                    [enc setBuffer:wbuf offset:rn.table->data_offset atIndex:8];
                    [enc setBuffer:wbuf offset:(is_i8 ? rn.table->scales_offset : rn.table->data_offset) atIndex:9];
                    [enc setBuffer:mtl_buf(ngram_emb_buf_) offset:0 atIndex:10];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.n_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                barrier();

                // Concurrent wave 2: post_ffn_norm_add + ngram_update_tok_hist + key_proj + value_proj!
                {
                    [enc setComputePipelineState:as_pso(psos_.rms_norm_residual_add_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                    [enc setBuffer:dwbuf offset:rl.post_ffn_norm->data_offset atIndex:2];
                    [enc setBytes:&H length:sizeof(H) atIndex:3];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                    [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    [enc setComputePipelineState:as_pso(psos_.ngram_update_tok_hist)];
                    [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:0];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:1];
                    [enc setBuffer:mtl_buf(kv_.ngram_tok_hist_pool) offset:0 atIndex:2];
                    [enc setBytes:&hp.ngram_idx length:sizeof(hp.ngram_idx) atIndex:3];
                    [enc setBytes:&hp.num_ngram length:sizeof(hp.num_ngram) atIndex:4];
                    [enc setBytes:&B length:sizeof(B) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                if (T == 1 && (rn.key_proj->dtype == DType::Q4_G64 || rn.key_proj->dtype == DType::Q4_G32) &&
                    rn.value_proj->dtype == rn.key_proj->dtype && (H % 8 == 0)) {
                    PairQ4Desc pd{};
                    pd.data_off[0] = rn.key_proj->data_offset;   pd.scales_off[0] = rn.key_proj->scales_offset;   pd.biases_off[0] = rn.key_proj->biases_offset;   pd.n_rows[0] = H;
                    pd.data_off[1] = rn.value_proj->data_offset; pd.scales_off[1] = rn.value_proj->scales_offset; pd.biases_off[1] = rn.value_proj->biases_offset; pd.n_rows[1] = H;
                    pd.K = nc.embed_dim;
                    pd.group_shift = (rn.key_proj->dtype == DType::Q4_G32) ? 2 : 3;
                    [enc setComputePipelineState:as_pso(psos_.gemv_q4_m1_pair)];
                    [enc setBuffer:mtl_buf(ngram_emb_buf_) offset:0 atIndex:0];
                    [enc setBuffer:dwbuf offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(ngram_k_buf_) offset:0 atIndex:2];
                    [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:3];
                    [enc setBytes:&pd length:sizeof(pd) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((2 * H) / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    encode_linear((__bridge void*)enc, rn.key_proj,
                                  ngram_emb_buf_, 0, ngram_k_buf_, 0, T, H, nc.embed_dim, false);
                    encode_linear((__bridge void*)enc, rn.value_proj,
                                  ngram_emb_buf_, 0, ngram_v_buf_, 0, T, H, nc.embed_dim, false);
                }
                barrier();

                {
                    NgramGateParams gp{T, H, nc.norm_eps, nc.pad_token_id, nc.use_domain_gate ? 1 : 0};
                    [enc setComputePipelineState:as_pso(psos_.ngram_gate_scale_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(ngram_k_buf_) offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:2];
                    [enc setBuffer:dwbuf offset:rn.norm_key->data_offset atIndex:3];
                    [enc setBuffer:dwbuf offset:rn.norm_query->data_offset atIndex:4];
                    [enc setBuffer:dwbuf offset:rn.domain_norm->data_offset atIndex:5];
                    [enc setBuffer:dwbuf offset:rn.domain_gate_w->data_offset atIndex:6];
                    [enc setBuffer:dwbuf offset:rn.domain_gate_b->data_offset atIndex:7];
                    [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                {
                    NgramConvParams ncp{H, ng_idx, static_cast<int>(cfg.ngram_configs.size()), nc.conv_pad(), B,
                                        record_spec_trace ? 1 : 0, spec_trace_cap_};
                    [enc setComputePipelineState:as_pso(psos_.ngram_dilated_conv_silu_add_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:1];
                    [enc setBuffer:dwbuf offset:rn.conv_weight->data_offset atIndex:2];
                    [enc setBuffer:mtl_buf(kv_.ngram_conv_state_pool) offset:0 atIndex:3];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:4];
                    [enc setBytes:&ncp length:sizeof(ncp) atIndex:5];
                    [enc setBuffer:mtl_buf(spec_ngram_conv_trace_) offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 127) / 128, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();
            } else {
                encode_linear((__bridge void*)enc, rl.w2,
                              mlp_gate_buf_, 0, mlp_out_buf_, 0, T, H, inter, false);
                barrier();

                if (!has_ng && allow_fused_norm && (l + 1) < cfg.num_hidden_layers) {
                    // FUSED post_ffn_norm + residual add + NEXT layer's pre-operator RMSNorm!
                    [enc setComputePipelineState:as_pso(psos_.rms_norm_res_add_norm_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                    [enc setBuffer:dwbuf offset:rl.post_ffn_norm->data_offset atIndex:2];
                    [enc setBuffer:dwbuf offset:resolved_layers_[l + 1].operator_norm->data_offset atIndex:3];
                    [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:4];
                    [enc setBytes:&H length:sizeof(H) atIndex:5];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:6];
                    [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    norm_ready = true;
                } else {
                    [enc setComputePipelineState:as_pso(psos_.rms_norm_residual_add_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                    [enc setBuffer:dwbuf offset:rl.post_ffn_norm->data_offset atIndex:2];
                    [enc setBytes:&H length:sizeof(H) atIndex:3];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                    [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                if (dump) {
                    dump->pre_ngram_layers[l] = dump_bf16_row(x_buf_, T - 1);
                }

                if (has_ng) {
                    const auto& nc = cfg.ngram_configs[ng_idx];
                    const auto& rn = resolved_ngrams_[ng_idx];
                    const bool is_i8 = (rn.table->dtype == DType::INT8_ROW);

                    NgramHashParams hp{};
                    hp.T = T;
                    hp.B_seqs = B;
                    hp.ngram_idx = ng_idx;
                    hp.num_ngram = static_cast<int>(cfg.ngram_configs.size());
                    hp.n_heads = nc.n_heads();
                    hp.heads_per_ngram = nc.heads_per_ngram;
                    hp.head_dim = nc.head_dim();
                    hp.embed_dim = nc.embed_dim;
                    hp.eos_token_id = nc.eos_token_id;
                    hp.pad_token_id = nc.pad_token_id;
                    hp.is_int8_row = is_i8 ? 1 : 0;

                    {
                        [enc setComputePipelineState:as_pso(psos_.ngram_hash_lookup)];
                        [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:0];
                        [enc setBuffer:mbuf offset:meta.tok_seq_off atIndex:1];
                        [enc setBuffer:mbuf offset:meta.spans_off atIndex:2];
                        [enc setBuffer:mtl_buf(kv_.ngram_tok_hist_pool) offset:0 atIndex:3];
                        [enc setBuffer:wbuf offset:rn.multipliers->data_offset atIndex:4];
                        [enc setBuffer:wbuf offset:rn.vocab_sizes->data_offset atIndex:5];
                        [enc setBuffer:wbuf offset:rn.head_offsets->data_offset atIndex:6];
                        [enc setBuffer:wbuf offset:rn.table->data_offset atIndex:7];
                        [enc setBuffer:wbuf offset:rn.table->data_offset atIndex:8];
                        [enc setBuffer:wbuf offset:(is_i8 ? rn.table->scales_offset : rn.table->data_offset) atIndex:9];
                        [enc setBuffer:mtl_buf(ngram_emb_buf_) offset:0 atIndex:10];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(hp.n_heads, T, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    {
                        [enc setComputePipelineState:as_pso(psos_.ngram_update_tok_hist)];
                        [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:0];
                        [enc setBuffer:mbuf offset:meta.spans_off atIndex:1];
                        [enc setBuffer:mtl_buf(kv_.ngram_tok_hist_pool) offset:0 atIndex:2];
                        [enc setBytes:&hp.ngram_idx length:sizeof(hp.ngram_idx) atIndex:3];
                        [enc setBytes:&hp.num_ngram length:sizeof(hp.num_ngram) atIndex:4];
                        [enc setBytes:&B length:sizeof(B) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }
                    encode_linear((__bridge void*)enc, rn.key_proj,
                                  ngram_emb_buf_, 0, ngram_k_buf_, 0, T, H, nc.embed_dim, false);
                    encode_linear((__bridge void*)enc, rn.value_proj,
                                  ngram_emb_buf_, 0, ngram_v_buf_, 0, T, H, nc.embed_dim, false);
                    {
                        NgramGateParams gp{T, H, nc.norm_eps, nc.pad_token_id, nc.use_domain_gate ? 1 : 0};
                        [enc setComputePipelineState:as_pso(psos_.ngram_gate_scale_bf16)];
                        [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(ngram_k_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:2];
                        [enc setBuffer:dwbuf offset:rn.norm_key->data_offset atIndex:3];
                        [enc setBuffer:dwbuf offset:rn.norm_query->data_offset atIndex:4];
                        [enc setBuffer:dwbuf offset:rn.domain_norm->data_offset atIndex:5];
                        [enc setBuffer:dwbuf offset:rn.domain_gate_w->data_offset atIndex:6];
                        [enc setBuffer:dwbuf offset:rn.domain_gate_b->data_offset atIndex:7];
                        [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:8];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    {
                        NgramConvParams ncp{H, ng_idx, static_cast<int>(cfg.ngram_configs.size()), nc.conv_pad(), B,
                                            record_spec_trace ? 1 : 0, spec_trace_cap_};
                        [enc setComputePipelineState:as_pso(psos_.ngram_dilated_conv_silu_add_bf16)];
                        [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:1];
                        [enc setBuffer:dwbuf offset:rn.conv_weight->data_offset atIndex:2];
                        [enc setBuffer:mtl_buf(kv_.ngram_conv_state_pool) offset:0 atIndex:3];
                        [enc setBuffer:mbuf offset:meta.spans_off atIndex:4];
                        [enc setBytes:&ncp length:sizeof(ncp) atIndex:5];
                        [enc setBuffer:mtl_buf(spec_ngram_conv_trace_) offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 127) / 128, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }

                if (dump) {
                    dump->post_ngram_layers[l] = dump_bf16_row(x_buf_, T - 1);
                }
            }
        }

        // 3. Final RMSNorm + LM Head (only for requested logit_indices!)
        if (num_logits > 0) {
            {
                [enc setComputePipelineState:as_pso(psos_.gather_rms_norm_bf16)];
                [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                [enc setBuffer:dwbuf offset:w_final_norm_->data_offset atIndex:1];
                [enc setBuffer:mbuf offset:meta.logit_idx_off atIndex:2];
                [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:3];
                [enc setBytes:&H length:sizeof(H) atIndex:4];
                [enc setBytes:&eps length:sizeof(eps) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(num_logits, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            if (dump) {
                dump->final_norm_head = dump_bf16_row(norm_buf_, num_logits - 1);
            }

            encode_linear((__bridge void*)enc, w_lm_head_,
                          norm_buf_, 0, logits_buf_, 0, num_logits, cfg.vocab_size, H, true);
            barrier();

            if (gpu_sample) {
                const int vocab = cfg.vocab_size;
                if (has_rep && max_rep > 0) {
                    [enc setComputePipelineState:as_pso(psos_.apply_rep_penalty_fp32)];
                    [enc setBuffer:mtl_buf(logits_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mbuf offset:meta.rep_hist_off atIndex:1];
                    [enc setBuffer:mbuf offset:meta.rep_spans_off atIndex:2];
                    [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((max_rep + 255) / 256, num_logits, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                bool all_fast_greedy = true;
                for (int s = 0; s < num_logits; ++s) {
                    if ((*sample_params)[s].temperature > 1e-6f || (*sample_params)[s].return_logprobs) {
                        all_fast_greedy = false;
                        break;
                    }
                }

                if (all_fast_greedy) {
                    [enc setComputePipelineState:as_pso(psos_.sample_argmax_pass1)];
                    [enc setBuffer:mtl_buf(logits_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(argmax_tmp_buf_) offset:0 atIndex:1];
                    [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(64, num_logits, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:as_pso(psos_.sample_argmax_pass2)];
                    [enc setBuffer:mtl_buf(argmax_tmp_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mbuf offset:meta.sample_out_off atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(num_logits, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:as_pso(psos_.sample_logits_kernel)];
                    [enc setBuffer:mtl_buf(logits_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mbuf offset:meta.sample_params_off atIndex:1];
                    [enc setBuffer:mbuf offset:meta.sample_out_off atIndex:2];
                    [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(num_logits, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] == MTLCommandBufferStatusError) {
            std::cerr << "Metal command buffer error: "
                      << ([[cmd error] localizedDescription] ? [[[cmd error] localizedDescription] UTF8String] : "unknown")
                      << "\n";
            return false;
        }

        double gpu_start = [cmd GPUStartTime];
        double gpu_end = [cmd GPUEndTime];
        if (gpu_end > gpu_start) {
            last_gpu_ms_ = (gpu_end - gpu_start) * 1000.0;
        }

        if (gpu_sample) {
            const auto* res = reinterpret_cast<const GpuSampleOut*>(
                static_cast<const uint8_t*>(meta_buf_.cpu_ptr) + meta.sample_out_off);
            out_samples->resize(num_logits);
            for (int s = 0; s < num_logits; ++s) {
                (*out_samples)[s].token_id = res[s].token_id;
                (*out_samples)[s].logprob  = res[s].logprob;
            }
            out_logits.clear();
        } else if (num_logits > 0) {
            const size_t total_f = size_t(num_logits) * size_t(cfg.vocab_size);
            out_logits.resize(total_f);
            std::memcpy(out_logits.data(), logits_buf_.cpu_ptr, total_f * sizeof(float));
            if (dump) {
                const float* last_row = out_logits.data() + size_t(num_logits - 1) * size_t(cfg.vocab_size);
                dump->logits.assign(last_row, last_row + cfg.vocab_size);
            }
        } else {
            out_logits.clear();
        }
        return true;
    }
}

// Fast GPU-resident c1 / cN decode step: ENTIRE 24-layer + 6-Ngram + LM Head + GPU Sampling in ONE MTLCommandBuffer!
// Reads back only 8 * B bytes (token_id + logprob per sequence)!
bool VoltronEngine::decode_step_sample(
    const BatchInput& batch,
    const std::vector<SamplingParams>& params,
    const std::vector<uint32_t>& step_counters,
    std::vector<SampleResult>& out_samples)
{
    @autoreleasepool {
        const auto& cfg = weights_.config;
        const int T = static_cast<int>(batch.token_ids.size());
        const int B = static_cast<int>(batch.seqs.size());
        if (T != B || B <= 0 || T > max_tokens_ ||
            static_cast<int>(params.size()) != B ||
            static_cast<int>(step_counters.size()) != B) {
            return false;
        }

        bool has_rep = false;
        int max_rep = 0;
        StepMetaLayout meta = upload_batch_meta(metal_, batch, kv_, meta_buf_, &params, &step_counters, has_rep, max_rep);

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_.raw_queue();
        id<MTLBuffer> wbuf  = mtl_buf(weight_buf_);
        id<MTLBuffer> dwbuf = mtl_buf(dense_weight_buf());
        id<MTLBuffer> mbuf  = mtl_buf(meta_buf_);

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        auto barrier = [&]() {};

        const int H = cfg.hidden_size;
        const int Q_dim = cfg.num_attention_heads * cfg.head_dim;
        const int KV_dim = cfg.num_key_value_heads * cfg.head_dim;
        const int inter = cfg.intermediate_size;
        const float eps = cfg.norm_eps;
        const int use_sandwich = cfg.use_sandwich_norm ? 1 : 0;
        const bool is_fp8_kv = (kv_.kv_dtype() == KVDType::FP8_E4M3);

        int max_pos = 0;
        for (int p : batch.positions) max_pos = std::max(max_pos, p);

        // 1. Embedding lookup
        {
            [enc setComputePipelineState:as_pso(psos_.embed_lookup_bf16)];
            [enc setBuffer:wbuf offset:w_embed_->data_offset atIndex:0];
            [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:1];
            [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:2];
            [enc setBytes:&H length:sizeof(H) atIndex:3];
            [enc setBytes:&T length:sizeof(T) atIndex:4];
            int h4 = H / 4;
            [enc dispatchThreadgroups:MTLSizeMake((h4 + 255) / 256, T, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        bool norm_ready = false;
        bool final_norm_ready = false;

        // 2. 24 layers + 6 N-gram layers (concurrent waves + fused sandwich norms!)
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& rl = resolved_layers_[l];
            const LayerType ltype = cfg.layer_types[l];

            // Pre-operator RMSNorm (skipped when fused into previous layer!)
            if (!norm_ready) {
                [enc setComputePipelineState:as_pso(psos_.rms_norm_bf16)];
                [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                [enc setBuffer:dwbuf offset:rl.operator_norm->data_offset atIndex:1];
                [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:2];
                [enc setBytes:&H length:sizeof(H) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            norm_ready = false;

            if (ltype == LayerType::CONV) {
                encode_linear((__bridge void*)enc, rl.conv_in_proj,
                              norm_buf_, 0, bcx_buf_, 0, T, 3 * H, H, false);
                barrier();
                {
                    ShortConvParams cp{H, kv_.conv_idx(l), cfg.num_conv_layers(), cfg.conv_L_cache, B, 0, 0};
                    [enc setComputePipelineState:as_pso(psos_.short_conv_fused_bf16)];
                    [enc setBuffer:mtl_buf(bcx_buf_) offset:0 atIndex:0];
                    [enc setBuffer:dwbuf offset:rl.conv_weight->data_offset atIndex:1];
                    [enc setBuffer:mtl_buf(kv_.conv_state_pool) offset:0 atIndex:2];
                    [enc setBuffer:mtl_buf(conv_out_buf_) offset:0 atIndex:3];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc setBuffer:mtl_buf(spec_conv_trace_) offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 127) / 128, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();
                encode_linear((__bridge void*)enc, rl.conv_out_proj,
                              conv_out_buf_, 0, mlp_out_buf_, 0, T, H, H, false);
                barrier();
            } else {
                const bool is_full = (ltype == LayerType::FULL_ATTENTION);
                const bool can_fuse_qkvg = (T == 1) &&
                    (rl.q_proj->dtype == DType::Q4_G64 || rl.q_proj->dtype == DType::Q4_G32) &&
                    (rl.k_proj->dtype == rl.q_proj->dtype) &&
                    (rl.v_proj->dtype == rl.q_proj->dtype) &&
                    (rl.gate_proj->dtype == rl.q_proj->dtype) &&
                    (Q_dim % 8 == 0) && (KV_dim % 8 == 0) && (cfg.num_attention_heads % 8 == 0);
                if (can_fuse_qkvg) {
                    QkvgQ4Desc qd{};
                    qd.data_off[0] = rl.q_proj->data_offset;   qd.scales_off[0] = rl.q_proj->scales_offset;   qd.biases_off[0] = rl.q_proj->biases_offset;   qd.n_rows[0] = Q_dim;
                    qd.data_off[1] = rl.k_proj->data_offset;   qd.scales_off[1] = rl.k_proj->scales_offset;   qd.biases_off[1] = rl.k_proj->biases_offset;   qd.n_rows[1] = KV_dim;
                    qd.data_off[2] = rl.v_proj->data_offset;   qd.scales_off[2] = rl.v_proj->scales_offset;   qd.biases_off[2] = rl.v_proj->biases_offset;   qd.n_rows[2] = KV_dim;
                    qd.data_off[3] = rl.gate_proj->data_offset; qd.scales_off[3] = rl.gate_proj->scales_offset; qd.biases_off[3] = rl.gate_proj->biases_offset; qd.n_rows[3] = cfg.num_attention_heads;
                    qd.K = H;
                    qd.group_shift = (rl.q_proj->dtype == DType::Q4_G32) ? 2 : 3;
                    int total_rows = Q_dim + KV_dim + KV_dim + cfg.num_attention_heads;
                    [enc setComputePipelineState:as_pso(psos_.gemv_q4_m1_qkvg)];
                    [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:0];
                    [enc setBuffer:dwbuf offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:2];
                    [enc setBuffer:mtl_buf(k_buf_) offset:0 atIndex:3];
                    [enc setBuffer:mtl_buf(v_buf_) offset:0 atIndex:4];
                    [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:5];
                    [enc setBytes:&qd length:sizeof(qd) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(total_rows / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    encode_linear((__bridge void*)enc, rl.q_proj,
                                  norm_buf_, 0, q_buf_, 0, T, Q_dim, H, false);
                    encode_linear((__bridge void*)enc, rl.k_proj,
                                  norm_buf_, 0, k_buf_, 0, T, KV_dim, H, false);
                    encode_linear((__bridge void*)enc, rl.v_proj,
                                  norm_buf_, 0, v_buf_, 0, T, KV_dim, H, false);
                    encode_linear((__bridge void*)enc, rl.gate_proj,
                                  norm_buf_, 0, gate_buf_, 0, T, cfg.num_attention_heads, H, true);
                }
                barrier();

                AttnNormRopeParams nrp{};
                nrp.T = T;
                nrp.num_q_heads = cfg.num_attention_heads;
                nrp.num_kv_heads = cfg.num_key_value_heads;
                nrp.head_dim = cfg.head_dim;
                nrp.eps = eps;
                nrp.layer_dense_idx = is_full ? kv_.full_idx(l) : kv_.swa_idx(l);
                nrp.num_type_layers = is_full ? cfg.num_full_attn_layers() : cfg.num_sliding_attn_layers();
                nrp.num_pages = kv_.num_pages_total();
                nrp.page_size = kv_.page_size();
                nrp.max_pages_per_seq = kv_.max_pages_per_seq();
                nrp.sliding_window = cfg.sliding_window;
                nrp.store_mode = is_full ? (is_fp8_kv ? 2 : 1) : 3;

                {
                    [enc setComputePipelineState:as_pso(psos_.qk_norm_rope_kv_store)];
                    [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(k_buf_) offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(v_buf_) offset:0 atIndex:2];
                    [enc setBuffer:dwbuf offset:rl.q_norm->data_offset atIndex:3];
                    [enc setBuffer:dwbuf offset:rl.k_norm->data_offset atIndex:4];
                    [enc setBuffer:mtl_buf(is_full ? rope_full_inv_freq_ : rope_swa_inv_freq_) offset:0 atIndex:5];
                    [enc setBuffer:mbuf offset:meta.pos_off atIndex:6];
                    [enc setBuffer:mbuf offset:meta.slots_off atIndex:7];
                    [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:8];
                    [enc setBuffer:mtl_buf(is_full ? kv_.full_k_pool : kv_.swa_k_pool) offset:0 atIndex:9];
                    [enc setBuffer:mtl_buf(is_full ? kv_.full_v_pool : kv_.swa_v_pool) offset:0 atIndex:10];
                    [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:11];
                    [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:12];
                    [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:13];
                    [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:14];
                    [enc setBytes:&nrp length:sizeof(nrp) atIndex:15];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads + cfg.num_key_value_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                barrier();

                AttnParams ap{};
                ap.T = T;
                ap.B_seqs = B;
                ap.num_q_heads = cfg.num_attention_heads;
                ap.num_kv_heads = cfg.num_key_value_heads;
                ap.head_dim = cfg.head_dim;
                ap.scale = 1.0f / std::sqrt(float(cfg.head_dim));
                ap.layer_dense_idx = nrp.layer_dense_idx;
                ap.num_type_layers = nrp.num_type_layers;
                ap.num_pages = kv_.num_pages_total();
                ap.page_size = kv_.page_size();
                ap.max_pages_per_seq = kv_.max_pages_per_seq();
                ap.sliding_window = cfg.sliding_window;
                ap.is_fp8 = is_fp8_kv ? 1 : 0;

                if (is_full) {
                    if ((max_pos + 1) >= 256) {
                        int n_splits = std::min(MAX_ATTN_SPLITS, std::max(4, (max_pos + 1 + 63) / 64));
                        ap.num_splits = n_splits;
                        [enc setComputePipelineState:as_pso(psos_.attn_full_splitk_pass1)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:1];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:2];
                        [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:9];
                        [enc setBuffer:mtl_buf(attn_split_buf_) offset:0 atIndex:10];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(n_splits, cfg.num_attention_heads, B)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();

                        [enc setComputePipelineState:as_pso(psos_.attn_full_splitk_reduce)];
                        [enc setBuffer:mtl_buf(attn_split_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:as_pso(psos_.attn_full_single)];
                        [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                        [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                        [enc setBuffer:mbuf offset:meta.pos_off atIndex:2];
                        [enc setBuffer:mbuf offset:meta.slots_off atIndex:3];
                        [enc setBuffer:mtl_buf(kv_.page_table_buf) offset:0 atIndex:4];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:5];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:6];
                        [enc setBuffer:mtl_buf(kv_.full_k_pool) offset:0 atIndex:7];
                        [enc setBuffer:mtl_buf(kv_.full_v_pool) offset:0 atIndex:8];
                        [enc setBuffer:mtl_buf(kv_.full_k_scales) offset:0 atIndex:9];
                        [enc setBuffer:mtl_buf(kv_.full_v_scales) offset:0 atIndex:10];
                        [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:11];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:12];
                        [enc dispatchThreadgroups:MTLSizeMake(T, cfg.num_attention_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    [enc setComputePipelineState:as_pso(psos_.attn_swa_decode)];
                    [enc setBuffer:mtl_buf(q_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(gate_buf_) offset:0 atIndex:1];
                    [enc setBuffer:mbuf offset:meta.pos_off atIndex:2];
                    [enc setBuffer:mbuf offset:meta.slots_off atIndex:3];
                    [enc setBuffer:mtl_buf(kv_.swa_k_pool) offset:0 atIndex:4];
                    [enc setBuffer:mtl_buf(kv_.swa_v_pool) offset:0 atIndex:5];
                    [enc setBuffer:mtl_buf(attn_out_buf_) offset:0 atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(B, cfg.num_attention_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                encode_linear((__bridge void*)enc, rl.o_proj,
                              attn_out_buf_, 0, mlp_out_buf_, 0, T, H, Q_dim, false);
                barrier();
            }

            // FUSED post_operator_norm + residual add + pre-FFN RMSNorm!
            {
                [enc setComputePipelineState:as_pso(psos_.rms_norm_res_add_norm_bf16)];
                [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                [enc setBuffer:dwbuf offset:rl.post_operator_norm->data_offset atIndex:2];
                [enc setBuffer:dwbuf offset:rl.ffn_norm->data_offset atIndex:3];
                [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:4];
                [enc setBytes:&H length:sizeof(H) atIndex:5];
                [enc setBytes:&eps length:sizeof(eps) atIndex:6];
                [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            encode_swiglu_up_gate((__bridge void*)enc, rl.w1, rl.w3,
                                  norm_buf_, mlp_gate_buf_, T, inter, H, false);
            barrier();

            const int ng_idx = layer_to_ngram_[l];
            const bool has_ng = opts_.enable_ngram && ng_idx >= 0 && resolved_ngrams_[ng_idx].table != nullptr;

            if (has_ng) {
                const auto& nc = cfg.ngram_configs[ng_idx];
                const auto& rn = resolved_ngrams_[ng_idx];
                const bool is_i8 = (rn.table->dtype == DType::INT8_ROW);

                NgramHashParams hp{};
                hp.T = T;
                hp.B_seqs = B;
                hp.ngram_idx = ng_idx;
                hp.num_ngram = static_cast<int>(cfg.ngram_configs.size());
                hp.n_heads = nc.n_heads();
                hp.heads_per_ngram = nc.heads_per_ngram;
                hp.head_dim = nc.head_dim();
                hp.embed_dim = nc.embed_dim;
                hp.eos_token_id = nc.eos_token_id;
                hp.pad_token_id = nc.pad_token_id;
                hp.is_int8_row = is_i8 ? 1 : 0;

                // Concurrent wave 1: w2 + ngram_hash_lookup (disjoint buffers!)
                encode_linear((__bridge void*)enc, rl.w2,
                              mlp_gate_buf_, 0, mlp_out_buf_, 0, T, H, inter, false);
                {
                    [enc setComputePipelineState:as_pso(psos_.ngram_hash_lookup)];
                    [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:0];
                    [enc setBuffer:mbuf offset:meta.tok_seq_off atIndex:1];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:2];
                    [enc setBuffer:mtl_buf(kv_.ngram_tok_hist_pool) offset:0 atIndex:3];
                    [enc setBuffer:wbuf offset:rn.multipliers->data_offset atIndex:4];
                    [enc setBuffer:wbuf offset:rn.vocab_sizes->data_offset atIndex:5];
                    [enc setBuffer:wbuf offset:rn.head_offsets->data_offset atIndex:6];
                    [enc setBuffer:wbuf offset:rn.table->data_offset atIndex:7];
                    [enc setBuffer:wbuf offset:rn.table->data_offset atIndex:8];
                    [enc setBuffer:wbuf offset:(is_i8 ? rn.table->scales_offset : rn.table->data_offset) atIndex:9];
                    [enc setBuffer:mtl_buf(ngram_emb_buf_) offset:0 atIndex:10];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.n_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                barrier();

                // Concurrent wave 2: post_ffn_norm_add + ngram_update_tok_hist + key_proj + value_proj!
                {
                    [enc setComputePipelineState:as_pso(psos_.rms_norm_residual_add_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                    [enc setBuffer:dwbuf offset:rl.post_ffn_norm->data_offset atIndex:2];
                    [enc setBytes:&H length:sizeof(H) atIndex:3];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                    [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    [enc setComputePipelineState:as_pso(psos_.ngram_update_tok_hist)];
                    [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:0];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:1];
                    [enc setBuffer:mtl_buf(kv_.ngram_tok_hist_pool) offset:0 atIndex:2];
                    [enc setBytes:&hp.ngram_idx length:sizeof(hp.ngram_idx) atIndex:3];
                    [enc setBytes:&hp.num_ngram length:sizeof(hp.num_ngram) atIndex:4];
                    [enc setBytes:&B length:sizeof(B) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                if (T == 1 && (rn.key_proj->dtype == DType::Q4_G64 || rn.key_proj->dtype == DType::Q4_G32) &&
                    rn.value_proj->dtype == rn.key_proj->dtype && (H % 8 == 0)) {
                    PairQ4Desc pd{};
                    pd.data_off[0] = rn.key_proj->data_offset;   pd.scales_off[0] = rn.key_proj->scales_offset;   pd.biases_off[0] = rn.key_proj->biases_offset;   pd.n_rows[0] = H;
                    pd.data_off[1] = rn.value_proj->data_offset; pd.scales_off[1] = rn.value_proj->scales_offset; pd.biases_off[1] = rn.value_proj->biases_offset; pd.n_rows[1] = H;
                    pd.K = nc.embed_dim;
                    pd.group_shift = (rn.key_proj->dtype == DType::Q4_G32) ? 2 : 3;
                    [enc setComputePipelineState:as_pso(psos_.gemv_q4_m1_pair)];
                    [enc setBuffer:mtl_buf(ngram_emb_buf_) offset:0 atIndex:0];
                    [enc setBuffer:dwbuf offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(ngram_k_buf_) offset:0 atIndex:2];
                    [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:3];
                    [enc setBytes:&pd length:sizeof(pd) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((2 * H) / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    encode_linear((__bridge void*)enc, rn.key_proj,
                                  ngram_emb_buf_, 0, ngram_k_buf_, 0, T, H, nc.embed_dim, false);
                    encode_linear((__bridge void*)enc, rn.value_proj,
                                  ngram_emb_buf_, 0, ngram_v_buf_, 0, T, H, nc.embed_dim, false);
                }
                barrier();

                {
                    NgramGateParams gp{T, H, nc.norm_eps, nc.pad_token_id, nc.use_domain_gate ? 1 : 0};
                    [enc setComputePipelineState:as_pso(psos_.ngram_gate_scale_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(ngram_k_buf_) offset:0 atIndex:1];
                    [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:2];
                    [enc setBuffer:dwbuf offset:rn.norm_key->data_offset atIndex:3];
                    [enc setBuffer:dwbuf offset:rn.norm_query->data_offset atIndex:4];
                    [enc setBuffer:dwbuf offset:rn.domain_norm->data_offset atIndex:5];
                    [enc setBuffer:dwbuf offset:rn.domain_gate_w->data_offset atIndex:6];
                    [enc setBuffer:dwbuf offset:rn.domain_gate_b->data_offset atIndex:7];
                    [enc setBuffer:mbuf offset:meta.tok_ids_off atIndex:8];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                {
                    NgramConvParams ncp{H, ng_idx, static_cast<int>(cfg.ngram_configs.size()), nc.conv_pad(), B, 0, 0};
                    [enc setComputePipelineState:as_pso(psos_.ngram_dilated_conv_silu_add_bf16)];
                    [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                    [enc setBuffer:mtl_buf(ngram_v_buf_) offset:0 atIndex:1];
                    [enc setBuffer:dwbuf offset:rn.conv_weight->data_offset atIndex:2];
                    [enc setBuffer:mtl_buf(kv_.ngram_conv_state_pool) offset:0 atIndex:3];
                    [enc setBuffer:mbuf offset:meta.spans_off atIndex:4];
                    [enc setBytes:&ncp length:sizeof(ncp) atIndex:5];
                    [enc setBuffer:mtl_buf(spec_ngram_conv_trace_) offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 127) / 128, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();
            } else {
                encode_linear((__bridge void*)enc, rl.w2,
                              mlp_gate_buf_, 0, mlp_out_buf_, 0, T, H, inter, false);
                barrier();

                // FUSED post_ffn_norm + residual add + NEXT layer's pre-operator (or final!) RMSNorm!
                const TensorEntry* next_norm_w = ((l + 1) < cfg.num_hidden_layers)
                    ? resolved_layers_[l + 1].operator_norm
                    : w_final_norm_;
                [enc setComputePipelineState:as_pso(psos_.rms_norm_res_add_norm_bf16)];
                [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
                [enc setBuffer:mtl_buf(mlp_out_buf_) offset:0 atIndex:1];
                [enc setBuffer:dwbuf offset:rl.post_ffn_norm->data_offset atIndex:2];
                [enc setBuffer:dwbuf offset:next_norm_w->data_offset atIndex:3];
                [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:4];
                [enc setBytes:&H length:sizeof(H) atIndex:5];
                [enc setBytes:&eps length:sizeof(eps) atIndex:6];
                [enc setBytes:&use_sandwich length:sizeof(use_sandwich) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                if ((l + 1) < cfg.num_hidden_layers) {
                    norm_ready = true;
                } else {
                    final_norm_ready = true;
                }
            }
        }

        // 3. Final RMSNorm (skipped when fused into layer 23's post_ffn_norm!)
        if (!final_norm_ready) {
            [enc setComputePipelineState:as_pso(psos_.rms_norm_bf16)];
            [enc setBuffer:mtl_buf(x_buf_) offset:0 atIndex:0];
            [enc setBuffer:dwbuf offset:w_final_norm_->data_offset atIndex:1];
            [enc setBuffer:mtl_buf(norm_buf_) offset:0 atIndex:2];
            [enc setBytes:&H length:sizeof(H) atIndex:3];
            [enc setBytes:&eps length:sizeof(eps) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 4. LM Head -> logits_buf_ [B, vocab_size] fp32
        encode_linear((__bridge void*)enc, w_lm_head_,
                      norm_buf_, 0, logits_buf_, 0, B, cfg.vocab_size, H, true);
        barrier();

        // 5. Optional repetition penalty + GPU-side exact sampling in the SAME command buffer!
        const int vocab = cfg.vocab_size;
        if (has_rep && max_rep > 0) {
            [enc setComputePipelineState:as_pso(psos_.apply_rep_penalty_fp32)];
            [enc setBuffer:mtl_buf(logits_buf_) offset:0 atIndex:0];
            [enc setBuffer:mbuf offset:meta.rep_hist_off atIndex:1];
            [enc setBuffer:mbuf offset:meta.rep_spans_off atIndex:2];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((max_rep + 255) / 256, B, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        bool all_fast_greedy = true;
        for (int b = 0; b < B; ++b) {
            if (params[b].temperature > 1e-6f || params[b].return_logprobs) {
                all_fast_greedy = false;
                break;
            }
        }

        if (all_fast_greedy) {
            // Fast 2-stage parallel greedy argmax across 64 TGs/sequence!
            [enc setComputePipelineState:as_pso(psos_.sample_argmax_pass1)];
            [enc setBuffer:mtl_buf(logits_buf_) offset:0 atIndex:0];
            [enc setBuffer:mtl_buf(argmax_tmp_buf_) offset:0 atIndex:1];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64, B, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:as_pso(psos_.sample_argmax_pass2)];
            [enc setBuffer:mtl_buf(argmax_tmp_buf_) offset:0 atIndex:0];
            [enc setBuffer:mbuf offset:meta.sample_out_off atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:as_pso(psos_.sample_logits_kernel)];
            [enc setBuffer:mtl_buf(logits_buf_) offset:0 atIndex:0];
            [enc setBuffer:mbuf offset:meta.sample_params_off atIndex:1];
            [enc setBuffer:mbuf offset:meta.sample_out_off atIndex:2];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] == MTLCommandBufferStatusError) {
            std::cerr << "Metal decode_step_sample error: "
                      << ([[cmd error] localizedDescription] ? [[[cmd error] localizedDescription] UTF8String] : "unknown")
                      << "\n";
            return false;
        }

        double gpu_start = [cmd GPUStartTime];
        double gpu_end = [cmd GPUEndTime];
        if (gpu_end > gpu_start) {
            last_gpu_ms_ = (gpu_end - gpu_start) * 1000.0;
        }

        // Read back ONLY 8 bytes per sequence!
        const auto* res = reinterpret_cast<const GpuSampleOut*>(
            static_cast<const uint8_t*>(meta_buf_.cpu_ptr) + meta.sample_out_off);
        out_samples.resize(B);
        for (int b = 0; b < B; ++b) {
            out_samples[b].token_id = res[b].token_id;
            out_samples[b].logprob  = res[b].logprob;
        }
        return true;
    }
}

bool VoltronEngine::verify_tokens_logits(
    SeqState& seq,
    const std::vector<int32_t>& tokens,
    int start_pos,
    std::vector<float>& out_logits)
{
    const auto& cfg = weights_.config;
    const int k = static_cast<int>(tokens.size());
    if (k <= 0 || k > spec_trace_cap_ || seq.slot_id < 0) return false;

    // Back up ONLY the k SWA ring slots (start_pos + j) % W that this verify pass will overwrite (~1 us!)
    const int num_swa = cfg.num_sliding_attn_layers();
    const int n_kvh = cfg.num_key_value_heads;
    const int W = cfg.sliding_window;
    const int D = cfg.head_dim;
    const auto* swa_k = static_cast<const uint16_t*>(kv_.swa_k_pool.cpu_ptr);
    const auto* swa_v = static_cast<const uint16_t*>(kv_.swa_v_pool.cpu_ptr);
    for (int j = 0; j < k; ++j) {
        const int ring_pos = (start_pos + j) % W;
        for (int ls = 0; ls < num_swa; ++ls) {
            for (int kvh = 0; kvh < n_kvh; ++kvh) {
                const size_t src_off = ((((size_t(seq.slot_id) * size_t(num_swa) + size_t(ls))
                                         * size_t(n_kvh) + size_t(kvh))
                                         * size_t(W) + size_t(ring_pos))
                                         * size_t(D));
                const size_t dst_off = (((size_t(j) * size_t(num_swa) + size_t(ls))
                                         * size_t(n_kvh) + size_t(kvh))
                                         * size_t(D));
                std::memcpy(spec_swa_k_backup_.data() + dst_off, swa_k + src_off, size_t(D) * sizeof(uint16_t));
                std::memcpy(spec_swa_v_backup_.data() + dst_off, swa_v + src_off, size_t(D) * sizeof(uint16_t));
            }
        }
    }
    spec_backup_slot_ = seq.slot_id;
    spec_backup_start_pos_ = start_pos;
    spec_backup_k_ = k;

    BatchInput batch;
    batch.token_ids = tokens;
    batch.positions.resize(k);
    batch.seq_slots.assign(k, seq.slot_id);
    batch.token_seq_idx.assign(k, 0);
    batch.logit_indices.resize(k);
    for (int i = 0; i < k; ++i) {
        batch.positions[i] = start_pos + i;
        batch.logit_indices[i] = i;
    }
    batch.seqs = {&seq};
    batch.seq_lens_after = {start_pos + k};
    batch.is_pure_decode = false;

    return forward_logits(batch, out_logits, nullptr, /*record_spec_trace=*/true);
}

bool VoltronEngine::verify_tokens_sample(
    SeqState& seq,
    const std::vector<int32_t>& tokens,
    int start_pos,
    const SamplingParams& params,
    uint32_t base_step,
    std::vector<SampleResult>& out_samples)
{
    const auto& cfg = weights_.config;
    const int k = static_cast<int>(tokens.size());
    if (k <= 0 || k > spec_trace_cap_ || seq.slot_id < 0) return false;

    // Back up ONLY the k SWA ring slots (start_pos + j) % W that this verify pass will overwrite (~1 us!)
    const int num_swa = cfg.num_sliding_attn_layers();
    const int n_kvh = cfg.num_key_value_heads;
    const int W = cfg.sliding_window;
    const int D = cfg.head_dim;
    const auto* swa_k = static_cast<const uint16_t*>(kv_.swa_k_pool.cpu_ptr);
    const auto* swa_v = static_cast<const uint16_t*>(kv_.swa_v_pool.cpu_ptr);
    for (int j = 0; j < k; ++j) {
        const int ring_pos = (start_pos + j) % W;
        for (int ls = 0; ls < num_swa; ++ls) {
            for (int kvh = 0; kvh < n_kvh; ++kvh) {
                const size_t src_off = ((((size_t(seq.slot_id) * size_t(num_swa) + size_t(ls))
                                         * size_t(n_kvh) + size_t(kvh))
                                         * size_t(W) + size_t(ring_pos))
                                         * size_t(D));
                const size_t dst_off = (((size_t(j) * size_t(num_swa) + size_t(ls))
                                         * size_t(n_kvh) + size_t(kvh))
                                         * size_t(D));
                std::memcpy(spec_swa_k_backup_.data() + dst_off, swa_k + src_off, size_t(D) * sizeof(uint16_t));
                std::memcpy(spec_swa_v_backup_.data() + dst_off, swa_v + src_off, size_t(D) * sizeof(uint16_t));
            }
        }
    }
    spec_backup_slot_ = seq.slot_id;
    spec_backup_start_pos_ = start_pos;
    spec_backup_k_ = k;

    BatchInput batch;
    batch.token_ids = tokens;
    batch.positions.resize(k);
    batch.seq_slots.assign(k, seq.slot_id);
    batch.token_seq_idx.assign(k, 0);
    batch.logit_indices.resize(k);
    std::vector<SamplingParams> row_params(k, params);
    std::vector<uint32_t> row_steps(k);
    for (int i = 0; i < k; ++i) {
        batch.positions[i] = start_pos + i;
        batch.logit_indices[i] = i;
        row_steps[i] = base_step + static_cast<uint32_t>(i);
    }
    batch.seqs = {&seq};
    batch.seq_lens_after = {start_pos + k};
    batch.is_pure_decode = false;

    std::vector<float> unused_logits;
    return forward_logits(batch, unused_logits, nullptr, /*record_spec_trace=*/true,
                          &row_params, &row_steps, &out_samples);
}

bool VoltronEngine::rollback_speculative(SeqState& seq, int start_pos, int consumed, int total_k) {
    const auto& cfg = weights_.config;
    if (consumed < 1 || consumed >= total_k || total_k > spec_trace_cap_ ||
        seq.slot_id < 0 || seq.slot_id != spec_backup_slot_ ||
        start_pos != spec_backup_start_pos_ || total_k != spec_backup_k_) {
        return false;
    }

    const int new_len = start_pos + consumed;
    // 1. Truncate full-attention KV pages & token_history to exact surviving length
    kv_.truncate_to(seq, new_len);

    // 2. Restore all 13 short-conv shift windows from post-(consumed-1) GPU trace (~2 us)
    const size_t c_bytes = size_t(std::max(1, cfg.num_conv_layers())) *
                           size_t(cfg.hidden_size) * size_t(cfg.conv_L_cache) * sizeof(uint16_t);
    std::memcpy(static_cast<uint8_t*>(kv_.conv_state_pool.cpu_ptr) + size_t(seq.slot_id) * c_bytes,
                static_cast<const uint8_t*>(spec_conv_trace_.cpu_ptr) + size_t(consumed - 1) * c_bytes,
                c_bytes);

    // 3. Restore all 6 N-gram dilated-conv shift windows from post-(consumed-1) GPU trace (~0.8 us)
    if (!cfg.ngram_configs.empty()) {
        const size_t n_ng = cfg.ngram_configs.size();
        const int pad = cfg.ngram_configs[0].conv_pad();
        const size_t nc_bytes = n_ng * size_t(cfg.hidden_size) * size_t(pad) * sizeof(uint16_t);
        std::memcpy(static_cast<uint8_t*>(kv_.ngram_conv_state_pool.cpu_ptr) + size_t(seq.slot_id) * nc_bytes,
                    static_cast<const uint8_t*>(spec_ngram_conv_trace_.cpu_ptr) + size_t(consumed - 1) * nc_bytes,
                    nc_bytes);

        // 4. Recompute 3-token N-gram history window directly from surviving token_history (~5 ns)
        const int ctx_len = cfg.ngram_configs[0].context_len();
        int32_t* hist = static_cast<int32_t*>(kv_.ngram_tok_hist_pool.cpu_ptr) +
                        size_t(seq.slot_id) * n_ng * size_t(ctx_len);
        for (size_t i = 0; i < n_ng; ++i) {
            const int32_t eos = cfg.ngram_configs[i].eos_token_id;
            for (int c = 0; c < ctx_len; ++c) {
                const int hpos = new_len - (ctx_len - c);
                hist[i * size_t(ctx_len) + size_t(c)] =
                    (hpos >= 0 && hpos < static_cast<int>(seq.token_history.size()))
                        ? seq.token_history[size_t(hpos)]
                        : eos;
            }
        }
    }

    // 5. Restore ONLY the rejected SWA ring slots j = consumed .. total_k - 1 (~0.5 us)
    const int num_swa = cfg.num_sliding_attn_layers();
    const int n_kvh = cfg.num_key_value_heads;
    const int W = cfg.sliding_window;
    const int D = cfg.head_dim;
    auto* swa_k = static_cast<uint16_t*>(kv_.swa_k_pool.cpu_ptr);
    auto* swa_v = static_cast<uint16_t*>(kv_.swa_v_pool.cpu_ptr);
    for (int j = consumed; j < total_k; ++j) {
        const int ring_pos = (start_pos + j) % W;
        for (int ls = 0; ls < num_swa; ++ls) {
            for (int kvh = 0; kvh < n_kvh; ++kvh) {
                const size_t dst_off = ((((size_t(seq.slot_id) * size_t(num_swa) + size_t(ls))
                                         * size_t(n_kvh) + size_t(kvh))
                                         * size_t(W) + size_t(ring_pos))
                                         * size_t(D));
                const size_t src_off = (((size_t(j) * size_t(num_swa) + size_t(ls))
                                         * size_t(n_kvh) + size_t(kvh))
                                         * size_t(D));
                std::memcpy(swa_k + dst_off, spec_swa_k_backup_.data() + src_off, size_t(D) * sizeof(uint16_t));
                std::memcpy(swa_v + dst_off, spec_swa_v_backup_.data() + src_off, size_t(D) * sizeof(uint16_t));
            }
        }
    }

    spec_backup_slot_ = -1;
    spec_backup_start_pos_ = -1;
    spec_backup_k_ = 0;
    return true;
}

} // namespace voltron
