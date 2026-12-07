#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace voltron {

enum class LayerType : uint8_t {
    CONV = 0,
    SLIDING_ATTENTION = 1,
    FULL_ATTENTION = 2,
};

enum class DType : uint8_t {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
    I64  = 3,
    Q8_G64 = 4,     // symmetric int8_t[N, K] + half scales[N, K/64]
    Q4_G64 = 5,     // affine uint4[N, K/2] (low nibble first) + half scales[N, K/64] + half biases[N, K/64]
    Q4_G32 = 6,     // affine uint4[N, K/2] + half scales[N, K/32] + half biases[N, K/32]
    Q6_G64 = 7,     // affine 6-bit (q4[N, K/2] + q2[N, K/4]) + half scales[N, K/64] + half biases[N, K/64]
    INT8_ROW = 8,   // per-row symmetric int8_t[R, D] + half scales[R] (for sparse N-gram tables)
};

inline const char* dtype_name(DType d) {
    switch (d) {
        case DType::BF16: return "bf16";
        case DType::FP16: return "fp16";
        case DType::FP32: return "fp32";
        case DType::I64: return "i64";
        case DType::Q8_G64: return "q8_g64";
        case DType::Q4_G64: return "q4_g64";
        case DType::Q4_G32: return "q4_g32";
        case DType::Q6_G64: return "q6_g64";
        case DType::INT8_ROW: return "int8_row";
    }
    return "unknown";
}

enum class KVDType : uint8_t {
    FP16 = 0,
    FP8_E4M3 = 1,
};

struct NgramLayerConfig {
    int hidden_size = 2048;
    int vocab_size = 128000;
    int ngram_size = 4;
    int heads_per_ngram = 8;
    int embed_dim = 1536;
    int base_bucket = 131072;
    int inject_layer = 2;
    int conv_kernel = 4;
    int conv_dilation = 2;
    int layer_index = 0;
    int seed = 0;
    int eos_token_id = 124900;
    int pad_token_id = 124893;
    float norm_eps = 1e-5f;
    bool use_domain_gate = true;

    int n_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int head_dim() const { return embed_dim / n_heads(); }
    int conv_pad() const { return (conv_kernel - 1) * conv_dilation; }
    int context_len() const { return ngram_size - 1; }
};

struct ModelConfig {
    int vocab_size = 128000;
    int hidden_size = 2048;
    int intermediate_size = 7680;
    int num_hidden_layers = 24;
    int num_attention_heads = 16;
    int num_key_value_heads = 4;
    int head_dim = 128;
    int conv_L_cache = 7;
    bool conv_bias = false;
    int sliding_window = 256;
    int max_position_embeddings = 262144;
    float norm_eps = 1e-5f;
    bool tie_word_embeddings = false;
    bool use_sandwich_norm = true;
    int bos_token_id = 124894;
    int eos_token_id = 124900;
    int pad_token_id = 124893;

    float full_rope_theta = 1000000.0f;
    float full_partial_rotary_factor = 0.5f;
    float sliding_rope_theta = 10000.0f;
    float sliding_partial_rotary_factor = 1.0f;

    std::vector<LayerType> layer_types;
    std::vector<NgramLayerConfig> ngram_configs;

    // Derived layer indices
    int num_full_attn_layers() const {
        int c = 0;
        for (auto t : layer_types) if (t == LayerType::FULL_ATTENTION) ++c;
        return c;
    }
    int num_sliding_attn_layers() const {
        int c = 0;
        for (auto t : layer_types) if (t == LayerType::SLIDING_ATTENTION) ++c;
        return c;
    }
    int num_conv_layers() const {
        int c = 0;
        for (auto t : layer_types) if (t == LayerType::CONV) ++c;
        return c;
    }
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float repetition_penalty = 1.0f;
    uint64_t seed = 0;
    int max_tokens = 256;
    bool enable_thinking = true;
    int thinking_budget = 0;      // 0 = unbounded
    int thinking_reserve = 0;
    bool loop_guard = false;
    bool return_logprobs = false;
    std::vector<int> stop_token_ids;
};

struct EngineOptions {
    std::string model_path;        // .vbin file OR directory containing model.safetensors
    std::string tokenizer_path;    // tokenizer.json
    std::string metallib_path;     // precompiled voltron.metallib
    KVDType kv_dtype = KVDType::FP16;
    int max_context = 32768;       // configurable up to 262144
    int max_batch_size = 32;
    int kv_page_size = 16;
    int prefill_chunk_size = 512;
    bool enable_ngram = true;
    bool enable_prefix_cache = true;
    bool enable_spec_decode = false;
    int spec_draft_tokens = 3;
    bool use_metal4_gemm = true;
};

} // namespace voltron
