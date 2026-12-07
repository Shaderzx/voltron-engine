#pragma once

#include "config.hpp"
#include "metal_ctx.hpp"
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace voltron {

// One sequence's live recurrent + paged KV state across all 24 layers + 6 N-gram layers
struct SeqState {
    int slot_id = -1;            // index in [0, max_batch_size) for conv/SWA/ngram state buffers
    int seq_len = 0;             // total tokens currently cached (positions 0 .. seq_len-1)
    std::vector<int32_t> pages;  // physical page IDs for the 6 full-attention layers
    std::vector<int32_t> token_history; // full prompt+generated tokens (for prefix cache & suffix spec)
};

// Hashable key for prefix-cache full KV pages (aligned on page_size boundaries)
// NOTE: Because LFM3 is a hybrid model (conv + SWA + N-gram states), a prefix cache entry
// stores BOTH the shared KV pages AND a snapshot of the compact recurrent states (conv + SWA + N-gram, ~3.5 MB)
// at the checkpoint boundary so cache hits are 100% EXACT bit-for-bit!
struct PrefixSnapshot {
    uint64_t hash = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> pages; // refcounted full-attn KV pages
    // Compact host/shared snapshot of recurrent states at tokens.size()
    std::vector<uint8_t> conv_snapshot;
    std::vector<uint8_t> swa_k_snapshot;
    std::vector<uint8_t> swa_v_snapshot;
    std::vector<uint8_t> ngram_tok_hist_snapshot;
    std::vector<uint8_t> ngram_conv_snapshot;
};

class KVCacheManager {
public:
    bool init(MetalContext& ctx, const ModelConfig& cfg, const EngineOptions& opts, std::string& err);
    void shutdown(MetalContext& ctx);

    // Slot & page management
    int alloc_slot();
    void free_slot(int slot_id, SeqState& state);
    bool ensure_pages(SeqState& state, int needed_total_tokens);
    void truncate_to(SeqState& state, int new_len); // rollback rejected speculative tokens

    // Exact hybrid prefix caching (KV pages + recurrent state snapshots)
    // Returns number of prefix tokens restored (0 if miss)
    int try_restore_prefix(MetalContext& ctx, SeqState& state, const std::vector<int32_t>& prompt_tokens);
    void save_prefix_snapshot(MetalContext& ctx, const SeqState& state);

    // GPU buffers (all resident)
    // Full-attention paged KV: [num_full_layers, num_pages, kv_heads, page_size, head_dim]
    // Stored in FP16 (2B) or FP8_E4M3 (1B) + FP8 scales
    MetalBufferHandle full_k_pool;
    MetalBufferHandle full_v_pool;
    MetalBufferHandle full_k_scales; // used if kv_dtype == FP8_E4M3: [num_full, num_pages, kv_heads, page_size]
    MetalBufferHandle full_v_scales;

    // Sliding-window ring KV (5 layers, capped at W=256):
    // [max_batch, num_swa_layers, kv_heads, sliding_window, head_dim] in FP16
    MetalBufferHandle swa_k_pool;
    MetalBufferHandle swa_v_pool;

    // Conv1d states (13 layers, L_cache-1 = 6 or 7 slots):
    // [max_batch, num_conv_layers, hidden_size, conv_L_cache] in BF16 (or FP32/FP16)
    MetalBufferHandle conv_state_pool;

    // N-gram states (6 layers):
    // tok_hist: [max_batch, num_ngram, context_len(3)] in int32
    // conv_state: [max_batch, num_ngram, hidden_size, conv_pad(6)] in BF16
    MetalBufferHandle ngram_tok_hist_pool;
    MetalBufferHandle ngram_conv_state_pool;

    // Page table uploaded per batch: [max_batch, max_pages_per_seq] int32
    MetalBufferHandle page_table_buf;

    int page_size() const { return page_size_; }
    int num_pages_total() const { return num_pages_; }
    int num_pages_free() const { return static_cast<int>(free_pages_.size()); }
    int max_pages_per_seq() const { return max_pages_per_seq_; }
    int max_batch() const { return max_batch_; }
    KVDType kv_dtype() const { return kv_dtype_; }

    // Layer index -> dense index within its type (0..5 for full, 0..4 for swa, 0..12 for conv)
    int full_idx(int layer) const { return full_idx_[layer]; }
    int swa_idx(int layer) const { return swa_idx_[layer]; }
    int conv_idx(int layer) const { return conv_idx_[layer]; }

private:
    ModelConfig cfg_;
    KVDType kv_dtype_ = KVDType::FP16;
    int page_size_ = 16;
    int max_batch_ = 32;
    int max_pages_per_seq_ = 0;
    int num_pages_ = 0;
    bool prefix_cache_enabled_ = true;

    std::vector<int> full_idx_;
    std::vector<int> swa_idx_;
    std::vector<int> conv_idx_;
    std::vector<bool> slot_used_;
    std::vector<int32_t> free_pages_;
    std::vector<int32_t> page_refcounts_;

    // Prefix cache (LRU list of exact hybrid prefix checkpoints)
    std::list<PrefixSnapshot> prefix_lru_;
    size_t max_prefix_entries_ = 64;

    void retain_page(int32_t pid);
    void release_page(int32_t pid);
    static uint64_t hash_tokens(const int32_t* toks, size_t n);
};

} // namespace voltron
