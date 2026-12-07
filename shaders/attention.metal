#define VOLTRON_AS_HEADER 1
#include "common.metal"

// ============================================================================
// QK RMSNorm + Exact Float32 NeoX RoPE + KV Cache Store (Full & SWA)
// Model dims: num_q_heads = 16, num_kv_heads = 4, head_dim = 128
// RoPE: rotate_half -> out[i] = x[i]*cos - x[i+64]*sin, out[i+64] = x[i+64]*cos + x[i]*sin
// ============================================================================

struct AttnNormRopeParams {
    int T;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;       // 128
    float eps;          // 1e-5
    int layer_dense_idx;// full_idx (0..5) or swa_idx (0..4)
    int num_type_layers;// 6 for full, 5 for swa
    int num_pages;      // total physical pages (for full)
    int page_size;      // 16
    int max_pages_per_seq;
    int sliding_window; // 256
    int store_mode;     // 0 = no store (SWA prefill), 1 = full FP16, 2 = full FP8, 3 = SWA FP16
};

// Grid: (num_q_heads + num_kv_heads, T, 1), TG: (64, 1, 1)
// Each threadgroup handles ONE head (Q head 0..15 or KV head 0..3) of ONE token t!
// 64 threads = half_dim (each thread owns pair (d, d + 64) for exact NeoX RoPE!)
kernel void qk_norm_rope_kv_store(
    device bfloat* q_buf             [[buffer(0)]],
    device bfloat* k_buf             [[buffer(1)]],
    device const bfloat* v_buf       [[buffer(2)]],
    device const bfloat* q_norm_w    [[buffer(3)]],
    device const bfloat* k_norm_w    [[buffer(4)]],
    device const float* inv_freq     [[buffer(5)]],
    device const int* positions      [[buffer(6)]],
    device const int* seq_slots      [[buffer(7)]],
    device const int* page_table     [[buffer(8)]],
    device half* k_pool_fp16         [[buffer(9)]],
    device half* v_pool_fp16         [[buffer(10)]],
    device uchar* k_pool_fp8         [[buffer(11)]],
    device uchar* v_pool_fp8         [[buffer(12)]],
    device half* k_scales_fp8        [[buffer(13)]],
    device half* v_scales_fp8        [[buffer(14)]],
    constant AttnNormRopeParams& p   [[buffer(15)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int h_idx = int(tgid.x);
    int tok   = int(tgid.y);
    if (tok >= p.T) return;

    int d = int(tid); // 0..63
    int half_dim = p.head_dim >> 1; // 64
    int pos = positions[tok];

    // Precompute cos/sin for this thread's pair (d, d + 64)
    float angle = float(pos) * inv_freq[d];
    float c = float(bfloat(cos(angle)));
    float s = float(bfloat(sin(angle)));

    threadgroup float sg_reduce[2];

    if (h_idx < p.num_q_heads) {
        // Q head: RMSNorm + NeoX RoPE in-place
        int qh = h_idx;
        ulong base = (ulong(tok) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
        float x0 = float(q_buf[base + d]);
        float x1 = float(q_buf[base + d + half_dim]);

        float ss = simd_sum(x0 * x0 + x1 * x1);
        if (lane == 0) sg_reduce[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((sg_reduce[0] + sg_reduce[1]) / float(p.head_dim) + p.eps);

        float n0 = float(bfloat(float(q_norm_w[d]) * float(bfloat(x0 * inv_rms))));
        float n1 = float(bfloat(float(q_norm_w[d + half_dim]) * float(bfloat(x1 * inv_rms))));

        float r0 = n0 * c - n1 * s;
        float r1 = n1 * c + n0 * s;

        q_buf[base + d]            = bfloat(r0);
        q_buf[base + d + half_dim] = bfloat(r1);
    } else {
        // KV head: K RMSNorm + NeoX RoPE (+ optional KV pool store)
        int kvh = h_idx - p.num_q_heads;
        if (kvh >= p.num_kv_heads) return;
        ulong base = (ulong(tok) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float x0 = float(k_buf[base + d]);
        float x1 = float(k_buf[base + d + half_dim]);

        float ss = simd_sum(x0 * x0 + x1 * x1);
        if (lane == 0) sg_reduce[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((sg_reduce[0] + sg_reduce[1]) / float(p.head_dim) + p.eps);

        float n0 = float(bfloat(float(k_norm_w[d]) * float(bfloat(x0 * inv_rms))));
        float n1 = float(bfloat(float(k_norm_w[d + half_dim]) * float(bfloat(x1 * inv_rms))));

        bfloat rk0 = bfloat(n0 * c - n1 * s);
        bfloat rk1 = bfloat(n1 * c + n0 * s);

        k_buf[base + d]            = rk0;
        k_buf[base + d + half_dim] = rk1;

        if (p.store_mode == 0) return;

        int slot = seq_slots[tok];
        float v0 = float(v_buf[base + d]);
        float v1 = float(v_buf[base + d + half_dim]);

        if (p.store_mode == 1) {
            // Full attention FP16 paged KV: [num_full, num_pages, kv_heads, page_size, head_dim]
            int page_idx = pos / p.page_size;
            int page_off = pos % p.page_size;
            int phys_page = page_table[slot * p.max_pages_per_seq + page_idx];
            ulong kv_base = ((((ulong(p.layer_dense_idx) * ulong(p.num_pages) + ulong(phys_page))
                              * ulong(p.num_kv_heads) + ulong(kvh))
                              * ulong(p.page_size) + ulong(page_off))
                              * ulong(p.head_dim));
            k_pool_fp16[kv_base + d]            = half(float(rk0));
            k_pool_fp16[kv_base + d + half_dim] = half(float(rk1));
            v_pool_fp16[kv_base + d]            = half(v0);
            v_pool_fp16[kv_base + d + half_dim] = half(v1);
        } else if (p.store_mode == 2) {
            // Full attention FP8_E4M3 paged KV + per-(token, head) scale
            threadgroup float sg_kmax[2];
            threadgroup float sg_vmax[2];
            float kf0 = float(rk0), kf1 = float(rk1);
            float kamax = simd_max(max(fabs(kf0), fabs(kf1)));
            float vamax = simd_max(max(fabs(v0), fabs(v1)));
            if (lane == 0) {
                sg_kmax[sg] = kamax;
                sg_vmax[sg] = vamax;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float k_scale = max(max(sg_kmax[0], sg_kmax[1]) / 448.0f, 1e-12f);
            float v_scale = max(max(sg_vmax[0], sg_vmax[1]) / 448.0f, 1e-12f);

            int page_idx = pos / p.page_size;
            int page_off = pos % p.page_size;
            int phys_page = page_table[slot * p.max_pages_per_seq + page_idx];
            ulong scale_idx = (((ulong(p.layer_dense_idx) * ulong(p.num_pages) + ulong(phys_page))
                                * ulong(p.num_kv_heads) + ulong(kvh))
                                * ulong(p.page_size) + ulong(page_off));
            ulong kv_base = scale_idx * ulong(p.head_dim);
            if (tid == 0) {
                k_scales_fp8[scale_idx] = half(k_scale);
                v_scales_fp8[scale_idx] = half(v_scale);
            }
            float k_inv = 1.0f / float(half(k_scale));
            float v_inv = 1.0f / float(half(v_scale));
            k_pool_fp8[kv_base + d]            = fp32_to_fp8_e4m3(kf0 * k_inv);
            k_pool_fp8[kv_base + d + half_dim] = fp32_to_fp8_e4m3(kf1 * k_inv);
            v_pool_fp8[kv_base + d]            = fp32_to_fp8_e4m3(v0 * v_inv);
            v_pool_fp8[kv_base + d + half_dim] = fp32_to_fp8_e4m3(v1 * v_inv);
        } else if (p.store_mode == 3) {
            // Sliding window FP16 ring KV: [max_batch, num_swa, kv_heads, W, head_dim]
            int ring_pos = pos % p.sliding_window;
            ulong kv_base = ((((ulong(slot) * ulong(p.num_type_layers) + ulong(p.layer_dense_idx))
                              * ulong(p.num_kv_heads) + ulong(kvh))
                              * ulong(p.sliding_window) + ulong(ring_pos))
                              * ulong(p.head_dim));
            k_pool_fp16[kv_base + d]            = half(float(rk0));
            k_pool_fp16[kv_base + d + half_dim] = half(float(rk1));
            v_pool_fp16[kv_base + d]            = half(v0);
            v_pool_fp16[kv_base + d + half_dim] = half(v1);
        }
    }
}

// Commit the last min(tok_count, sliding_window) tokens of each sequence from k_buf/v_buf into swa_pool
// (Called AFTER SWA prefill attention so prefill chunks > 256 never overwrite needed ring entries!)
// Grid: (num_kv_heads, B_seqs, 1), TG: (128, 1, 1)
kernel void swa_commit_ring_fp16(
    device const bfloat* k_buf       [[buffer(0)]],
    device const bfloat* v_buf       [[buffer(1)]],
    device const SeqSpan* spans      [[buffer(2)]],
    device half* swa_k_pool          [[buffer(3)]],
    device half* swa_v_pool          [[buffer(4)]],
    constant AttnNormRopeParams& p   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    int kvh = int(tgid.x);
    int b   = int(tgid.y);
    int d   = int(tid); // 0..127
    if (kvh >= p.num_kv_heads || d >= p.head_dim) return;

    SeqSpan sp = spans[b];
    int keep = min(sp.tok_count, p.sliding_window);
    int j_start = sp.tok_count - keep;
    for (int j = j_start; j < sp.tok_count; ++j) {
        int tok = sp.tok_start + j;
        int pos = sp.start_pos + j;
        int ring_pos = pos % p.sliding_window;
        ulong src = (ulong(tok) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(d);
        ulong dst = ((((ulong(sp.slot_id) * ulong(p.num_type_layers) + ulong(p.layer_dense_idx))
                      * ulong(p.num_kv_heads) + ulong(kvh))
                      * ulong(p.sliding_window) + ulong(ring_pos))
                      * ulong(p.head_dim)) + ulong(d);
        swa_k_pool[dst] = half(float(k_buf[src]));
        swa_v_pool[dst] = half(float(v_buf[src]));
    }
}

// ============================================================================
// Attention Params & Vectorized Flash-Style GQA Helpers
// Each threadgroup = 4 simdgroups = 128 threads.
// Within each simdgroup (32 lanes), lane l owns 4 consecutive head_dim elements:
//   d = 4*l .. 4*l + 3 (total = 128!).
// The 4 simdgroups split the KV time range with stride 4, accumulate online
// softmax (m, l, acc[4]) in registers, then merge across the 4 simdgroups in
// threadgroup memory and fuse `sigmoid(gate_buf[tok, q_h])`!
// ============================================================================

struct AttnParams {
    int T;
    int B_seqs;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;        // 128
    float scale;         // 1 / sqrt(128)
    int layer_dense_idx; // full_idx or swa_idx
    int num_type_layers; // 6 or 5
    int num_pages;
    int page_size;       // 16
    int max_pages_per_seq;
    int sliding_window;  // 256
    int num_splits;      // for split-K flash decoding
    int is_fp8;          // 0 = FP16, 1 = FP8_E4M3
};

static inline float4 load_fp8x4(device const uchar* ptr, float sc) {
    uchar4 raw = *reinterpret_cast<device const uchar4*>(ptr);
    return float4(fp8_e4m3_to_fp32(raw.x),
                  fp8_e4m3_to_fp32(raw.y),
                  fp8_e4m3_to_fp32(raw.z),
                  fp8_e4m3_to_fp32(raw.w)) * sc;
}

// Merge 4 simdgroup partials in threadgroup memory and store gated bfloat output
static inline void merge_4sg_and_store_gated(
    float m_sg, float l_sg, float4 acc_sg,
    float gate_logit,
    device bfloat* out_head,
    uint lane, uint sg,
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float4* sm_acc)
{
    if (lane == 0) {
        sm_m[sg] = m_sg;
        sm_l[sg] = l_sg;
    }
    sm_acc[sg * 32 + lane] = acc_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m0 = sm_m[0], m1 = sm_m[1], m2 = sm_m[2], m3 = sm_m[3];
        float m_all = max(max(m0, m1), max(m2, m3));
        float w0 = (sm_l[0] > 0.0f) ? exp(m0 - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? exp(m1 - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? exp(m2 - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? exp(m3 - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float4 acc_all = sm_acc[0 * 32 + lane] * w0
                       + sm_acc[1 * 32 + lane] * w1
                       + sm_acc[2 * 32 + lane] * w2
                       + sm_acc[3 * 32 + lane] * w3;
        float g = sigmoid_f32(gate_logit);
        float4 o = (l_all > 0.0f) ? (acc_all * (g / l_all)) : float4(0.0f);
        *reinterpret_cast<device bfloat4*>(out_head + lane * 4) = bfloat4(o);
    }
}

// ============================================================================
// 1. Full Attention (Single-Pass: Prefill, Spec-Verify & Short Decode)
// Grid: (T_total, num_q_heads, 1), TG: (128, 1, 1)
// ============================================================================
kernel void attn_full_single(
    device const bfloat* q_buf       [[buffer(0)]],
    device const float* gate_buf     [[buffer(1)]],
    device const int* positions      [[buffer(2)]],
    device const int* seq_slots      [[buffer(3)]],
    device const int* page_table     [[buffer(4)]],
    device const half* k_pool_fp16   [[buffer(5)]],
    device const half* v_pool_fp16   [[buffer(6)]],
    device const uchar* k_pool_fp8   [[buffer(7)]],
    device const uchar* v_pool_fp8   [[buffer(8)]],
    device const half* k_scales_fp8  [[buffer(9)]],
    device const half* v_scales_fp8  [[buffer(10)]],
    device bfloat* attn_out          [[buffer(11)]],
    constant AttnParams& p           [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int tok = int(tgid.x);
    int qh  = int(tgid.y);
    if (tok >= p.T || qh >= p.num_q_heads) return;

    int group_size = p.num_q_heads / p.num_kv_heads;
    int kvh = qh / group_size;
    int pos = positions[tok];
    int slot = seq_slots[tok];
    int kv_len = pos + 1;

    ulong q_base = (ulong(tok) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    float4 q_vec = float4(*reinterpret_cast<device const bfloat4*>(q_buf + q_base + lane * 4));

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    device const int* pt_row = page_table + ulong(slot) * ulong(p.max_pages_per_seq);
    ulong layer_page_base = ulong(p.layer_dense_idx) * ulong(p.num_pages);

    for (int t = int(sg); t < kv_len; t += 4) {
        int page_idx = t / p.page_size;
        int page_off = t % p.page_size;
        int phys_page = pt_row[page_idx];
        ulong slot_idx = (((layer_page_base + ulong(phys_page)) * ulong(p.num_kv_heads) + ulong(kvh))
                          * ulong(p.page_size) + ulong(page_off));
        ulong kv_base = slot_idx * ulong(p.head_dim) + ulong(lane * 4);

        float4 k_vec, v_vec;
        if (p.is_fp8) {
            float ks = float(k_scales_fp8[slot_idx]);
            float vs = float(v_scales_fp8[slot_idx]);
            k_vec = load_fp8x4(k_pool_fp8 + kv_base, ks);
            v_vec = load_fp8x4(v_pool_fp8 + kv_base, vs);
        } else {
            k_vec = float4(*reinterpret_cast<device const half4*>(k_pool_fp16 + kv_base));
            v_vec = float4(*reinterpret_cast<device const half4*>(v_pool_fp16 + kv_base));
        }

        float score = simd_sum(dot(q_vec, k_vec)) * p.scale;
        float m_new = max(m, score);
        float p_val = exp(score - m_new);
        float rescale = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        acc = acc * rescale + v_vec * p_val;
        l = l * rescale + p_val;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_acc[128];
    float gate_logit = gate_buf[ulong(tok) * ulong(p.num_q_heads) + ulong(qh)];
    merge_4sg_and_store_gated(m, l, acc, gate_logit, attn_out + q_base, lane, sg, sm_m, sm_l, sm_acc);
}

// ============================================================================
// 5. Tiled GQA FlashAttention Full-Attention Prefill (BQ=16 x GQA=4 = 64 queries/TG!)
// Shares every 16-token KV page load across 64 queries -> 64x less KV DRAM traffic!
// Grid: (ceil(T / 16), num_kv_heads, 1), TG: (256, 1, 1) (8 simdgroups, 2 tokens/sg x 4 Q-heads)
// Preconditions: B_seqs == 1, num_q_heads / num_kv_heads == 4, head_dim == 128, page_size == 16.
// ============================================================================
static inline void flash_update_head(
    float4 q_vec, float4 k_vec, float4 v_vec, float scale,
    thread float& m, thread float& l, thread float4& acc)
{
    float score = simd_sum(dot(q_vec, k_vec)) * scale;
    float m_new = max(m, score);
    float p_val = exp(score - m_new);
    float rescale = (l > 0.0f) ? exp(m - m_new) : 0.0f;
    acc = acc * rescale + v_vec * p_val;
    l = l * rescale + p_val;
    m = m_new;
}

kernel void attn_full_prefill_gqa(
    device const bfloat* q_buf       [[buffer(0)]],
    device const float* gate_buf     [[buffer(1)]],
    device const int* positions      [[buffer(2)]],
    device const int* seq_slots      [[buffer(3)]],
    device const int* page_table     [[buffer(4)]],
    device const half* k_pool_fp16   [[buffer(5)]],
    device const half* v_pool_fp16   [[buffer(6)]],
    device const uchar* k_pool_fp8   [[buffer(7)]],
    device const uchar* v_pool_fp8   [[buffer(8)]],
    device const half* k_scales_fp8  [[buffer(9)]],
    device const half* v_scales_fp8  [[buffer(10)]],
    device bfloat* attn_out          [[buffer(11)]],
    constant AttnParams& p           [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int tok_base = int(tgid.x) * 16;
    int kvh      = int(tgid.y);
    if (tok_base >= p.T || kvh >= p.num_kv_heads) return;

    int tok_end = min(p.T, tok_base + 16);
    int slot = seq_slots[tok_base];
    int max_kv_len = positions[tok_end - 1] + 1;
    int num_kv_pages = (max_kv_len + 15) >> 4;
    int qh0 = kvh * 4;

    int tokA = tok_base + int(sg) * 2;
    int tokB = tokA + 1;
    bool hasA = (tokA < p.T);
    bool hasB = (tokB < p.T);
    int posA = hasA ? positions[tokA] : -1;
    int posB = hasB ? positions[tokB] : -1;

    bfloat4 qA0 = bfloat4(bfloat(0.0f)), qA1 = qA0, qA2 = qA0, qA3 = qA0;
    bfloat4 qB0 = qA0, qB1 = qA0, qB2 = qA0, qB3 = qA0;
    if (hasA) {
        ulong bA = (ulong(tokA) * ulong(p.num_q_heads) + ulong(qh0)) * 128ul + ulong(lane * 4);
        qA0 = *reinterpret_cast<device const bfloat4*>(q_buf + bA + 0ul);
        qA1 = *reinterpret_cast<device const bfloat4*>(q_buf + bA + 128ul);
        qA2 = *reinterpret_cast<device const bfloat4*>(q_buf + bA + 256ul);
        qA3 = *reinterpret_cast<device const bfloat4*>(q_buf + bA + 384ul);
    }
    if (hasB) {
        ulong bB = (ulong(tokB) * ulong(p.num_q_heads) + ulong(qh0)) * 128ul + ulong(lane * 4);
        qB0 = *reinterpret_cast<device const bfloat4*>(q_buf + bB + 0ul);
        qB1 = *reinterpret_cast<device const bfloat4*>(q_buf + bB + 128ul);
        qB2 = *reinterpret_cast<device const bfloat4*>(q_buf + bB + 256ul);
        qB3 = *reinterpret_cast<device const bfloat4*>(q_buf + bB + 384ul);
    }

    float mA0 = -INFINITY, mA1 = -INFINITY, mA2 = -INFINITY, mA3 = -INFINITY;
    float lA0 = 0.0f, lA1 = 0.0f, lA2 = 0.0f, lA3 = 0.0f;
    float4 accA0 = float4(0.0f), accA1 = float4(0.0f), accA2 = float4(0.0f), accA3 = float4(0.0f);

    float mB0 = -INFINITY, mB1 = -INFINITY, mB2 = -INFINITY, mB3 = -INFINITY;
    float lB0 = 0.0f, lB1 = 0.0f, lB2 = 0.0f, lB3 = 0.0f;
    float4 accB0 = float4(0.0f), accB1 = float4(0.0f), accB2 = float4(0.0f), accB3 = float4(0.0f);

    threadgroup half4 sm_k[512]; // 16 tokens x 32 half4s = 4 KB
    threadgroup half4 sm_v[512]; // 16 tokens x 32 half4s = 4 KB

    device const int* pt_row = page_table + ulong(slot) * ulong(p.max_pages_per_seq);
    ulong layer_page_base = ulong(p.layer_dense_idx) * ulong(p.num_pages);

    for (int pidx = 0; pidx < num_kv_pages; ++pidx) {
        int phys_page = pt_row[pidx];
        int kv_pos0 = pidx << 4;
        int valid_tk = min(16, max_kv_len - kv_pos0);
        ulong page_slot0 = ((layer_page_base + ulong(phys_page)) * ulong(p.num_kv_heads) + ulong(kvh)) * 16ul;

        // Cooperative coalesced page load: 256 threads x 2 = 512 half4s (one full 16-token page!)
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            uint elem = tid + step * 256u;
            int tk = int(elem >> 5);
            if (tk < valid_tk) {
                ulong sidx = page_slot0 + ulong(tk);
                ulong kv_off = sidx * 128ul + ulong((elem & 31u) * 4u);
                if (p.is_fp8) {
                    float ks = float(k_scales_fp8[sidx]);
                    float vs = float(v_scales_fp8[sidx]);
                    sm_k[elem] = half4(load_fp8x4(k_pool_fp8 + kv_off, ks));
                    sm_v[elem] = half4(load_fp8x4(v_pool_fp8 + kv_off, vs));
                } else {
                    sm_k[elem] = *reinterpret_cast<device const half4*>(k_pool_fp16 + kv_off);
                    sm_v[elem] = *reinterpret_cast<device const half4*>(v_pool_fp16 + kv_off);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int limA = hasA ? clamp(posA - kv_pos0 + 1, 0, valid_tk) : 0;
        int limB = hasB ? clamp(posB - kv_pos0 + 1, 0, valid_tk) : 0;
        int lim_max = max(limA, limB);

        for (int tk = 0; tk < lim_max; ++tk) {
            uint sm_idx = uint(tk) * 32u + lane;
            float4 kv = float4(sm_k[sm_idx]);
            float4 vv = float4(sm_v[sm_idx]);
            if (tk < limA) {
                flash_update_head(float4(qA0), kv, vv, p.scale, mA0, lA0, accA0);
                flash_update_head(float4(qA1), kv, vv, p.scale, mA1, lA1, accA1);
                flash_update_head(float4(qA2), kv, vv, p.scale, mA2, lA2, accA2);
                flash_update_head(float4(qA3), kv, vv, p.scale, mA3, lA3, accA3);
            }
            if (tk < limB) {
                flash_update_head(float4(qB0), kv, vv, p.scale, mB0, lB0, accB0);
                flash_update_head(float4(qB1), kv, vv, p.scale, mB1, lB1, accB1);
                flash_update_head(float4(qB2), kv, vv, p.scale, mB2, lB2, accB2);
                flash_update_head(float4(qB3), kv, vv, p.scale, mB3, lB3, accB3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (hasA) {
        ulong gA = ulong(tokA) * ulong(p.num_q_heads) + ulong(qh0);
        ulong oA = gA * 128ul + ulong(lane * 4);
        float g0 = sigmoid_f32(gate_buf[gA + 0ul]);
        float g1 = sigmoid_f32(gate_buf[gA + 1ul]);
        float g2 = sigmoid_f32(gate_buf[gA + 2ul]);
        float g3 = sigmoid_f32(gate_buf[gA + 3ul]);
        *reinterpret_cast<device bfloat4*>(attn_out + oA + 0ul)   = bfloat4(lA0 > 0.0f ? accA0 * (g0 / lA0) : float4(0.0f));
        *reinterpret_cast<device bfloat4*>(attn_out + oA + 128ul) = bfloat4(lA1 > 0.0f ? accA1 * (g1 / lA1) : float4(0.0f));
        *reinterpret_cast<device bfloat4*>(attn_out + oA + 256ul) = bfloat4(lA2 > 0.0f ? accA2 * (g2 / lA2) : float4(0.0f));
        *reinterpret_cast<device bfloat4*>(attn_out + oA + 384ul) = bfloat4(lA3 > 0.0f ? accA3 * (g3 / lA3) : float4(0.0f));
    }
    if (hasB) {
        ulong gB = ulong(tokB) * ulong(p.num_q_heads) + ulong(qh0);
        ulong oB = gB * 128ul + ulong(lane * 4);
        float g0 = sigmoid_f32(gate_buf[gB + 0ul]);
        float g1 = sigmoid_f32(gate_buf[gB + 1ul]);
        float g2 = sigmoid_f32(gate_buf[gB + 2ul]);
        float g3 = sigmoid_f32(gate_buf[gB + 3ul]);
        *reinterpret_cast<device bfloat4*>(attn_out + oB + 0ul)   = bfloat4(lB0 > 0.0f ? accB0 * (g0 / lB0) : float4(0.0f));
        *reinterpret_cast<device bfloat4*>(attn_out + oB + 128ul) = bfloat4(lB1 > 0.0f ? accB1 * (g1 / lB1) : float4(0.0f));
        *reinterpret_cast<device bfloat4*>(attn_out + oB + 256ul) = bfloat4(lB2 > 0.0f ? accB2 * (g2 / lB2) : float4(0.0f));
        *reinterpret_cast<device bfloat4*>(attn_out + oB + 384ul) = bfloat4(lB3 > 0.0f ? accB3 * (g3 / lB3) : float4(0.0f));
    }
}

// ============================================================================
// 2. Full Attention Split-K Flash Decoding (Long Context >= 256!)
// Pass 1: Grid: (num_splits, num_q_heads, B_seqs), TG: (128, 1, 1)
// Partial buffer layout per (b, qh, split): [m (1f), l (1f), acc (128f)] = 130 floats (padded to 132 floats)
// ============================================================================
constant constexpr int SPLIT_STRIDE_F = 132;

kernel void attn_full_splitk_pass1(
    device const bfloat* q_buf       [[buffer(0)]],
    device const int* positions      [[buffer(1)]],
    device const int* seq_slots      [[buffer(2)]],
    device const int* page_table     [[buffer(3)]],
    device const half* k_pool_fp16   [[buffer(4)]],
    device const half* v_pool_fp16   [[buffer(5)]],
    device const uchar* k_pool_fp8   [[buffer(6)]],
    device const uchar* v_pool_fp8   [[buffer(7)]],
    device const half* k_scales_fp8  [[buffer(8)]],
    device const half* v_scales_fp8  [[buffer(9)]],
    device float* split_buf          [[buffer(10)]],
    constant AttnParams& p           [[buffer(11)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int split_id = int(tgid.x);
    int qh       = int(tgid.y);
    int b        = int(tgid.z);
    if (split_id >= p.num_splits || qh >= p.num_q_heads || b >= p.B_seqs) return;

    int group_size = p.num_q_heads / p.num_kv_heads;
    int kvh = qh / group_size;
    int pos = positions[b];
    int slot = seq_slots[b];
    int kv_len = pos + 1;
    int eff_splits = (kv_len < 256) ? 1 : min(p.num_splits, max(4, (kv_len + 63) / 64));

    ulong out_off = ((ulong(b) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits) + ulong(split_id)) * ulong(SPLIT_STRIDE_F);

    if (split_id >= eff_splits) {
        if (sg == 0 && lane == 0) {
            split_buf[out_off]     = -INFINITY;
            split_buf[out_off + 1] = 0.0f;
        }
        return;
    }

    int chunk = (kv_len + eff_splits - 1) / eff_splits;
    int t_start = split_id * chunk;
    int t_end = min(kv_len, t_start + chunk);

    if (t_start >= t_end) {
        if (sg == 0 && lane == 0) {
            split_buf[out_off]     = -INFINITY;
            split_buf[out_off + 1] = 0.0f;
        }
        return;
    }

    ulong q_base = (ulong(b) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    float4 q_vec = float4(*reinterpret_cast<device const bfloat4*>(q_buf + q_base + lane * 4));

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    device const int* pt_row = page_table + ulong(slot) * ulong(p.max_pages_per_seq);
    ulong layer_page_base = ulong(p.layer_dense_idx) * ulong(p.num_pages);

    for (int t = t_start + int(sg); t < t_end; t += 4) {
        int page_idx = t / p.page_size;
        int page_off = t % p.page_size;
        int phys_page = pt_row[page_idx];
        ulong slot_idx = (((layer_page_base + ulong(phys_page)) * ulong(p.num_kv_heads) + ulong(kvh))
                          * ulong(p.page_size) + ulong(page_off));
        ulong kv_base = slot_idx * ulong(p.head_dim) + ulong(lane * 4);

        float4 k_vec, v_vec;
        if (p.is_fp8) {
            float ks = float(k_scales_fp8[slot_idx]);
            float vs = float(v_scales_fp8[slot_idx]);
            k_vec = load_fp8x4(k_pool_fp8 + kv_base, ks);
            v_vec = load_fp8x4(v_pool_fp8 + kv_base, vs);
        } else {
            k_vec = float4(*reinterpret_cast<device const half4*>(k_pool_fp16 + kv_base));
            v_vec = float4(*reinterpret_cast<device const half4*>(v_pool_fp16 + kv_base));
        }

        float score = simd_sum(dot(q_vec, k_vec)) * p.scale;
        float m_new = max(m, score);
        float p_val = exp(score - m_new);
        float rescale = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        acc = acc * rescale + v_vec * p_val;
        l = l * rescale + p_val;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_acc[128];
    if (lane == 0) {
        sm_m[sg] = m;
        sm_l[sg] = l;
    }
    sm_acc[sg * 32 + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m0 = sm_m[0], m1 = sm_m[1], m2 = sm_m[2], m3 = sm_m[3];
        float m_all = max(max(m0, m1), max(m2, m3));
        float w0 = (sm_l[0] > 0.0f) ? exp(m0 - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? exp(m1 - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? exp(m2 - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? exp(m3 - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float4 acc_all = sm_acc[0 * 32 + lane] * w0
                       + sm_acc[1 * 32 + lane] * w1
                       + sm_acc[2 * 32 + lane] * w2
                       + sm_acc[3 * 32 + lane] * w3;
        if (lane == 0) {
            split_buf[out_off]     = m_all;
            split_buf[out_off + 1] = l_all;
        }
        *reinterpret_cast<device float4*>(split_buf + out_off + 4 + lane * 4) = acc_all;
    }
}

// Pass 2: Reduce splits + fuse per-head sigmoid gate!
// Grid: (num_q_heads, B_seqs, 1), TG: (32, 1, 1) (1 simdgroup = 32 lanes x 4 dims = 128!)
kernel void attn_full_splitk_reduce(
    device const float* split_buf    [[buffer(0)]],
    device const float* gate_buf     [[buffer(1)]],
    device bfloat* attn_out          [[buffer(2)]],
    constant AttnParams& p           [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    int qh = int(tgid.x);
    int b  = int(tgid.y);
    if (qh >= p.num_q_heads || b >= p.B_seqs) return;

    ulong base_idx = (ulong(b) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits);
    float m_all = -INFINITY;
    for (int s = 0; s < p.num_splits; ++s) {
        ulong off = (base_idx + ulong(s)) * ulong(SPLIT_STRIDE_F);
        float l_s = split_buf[off + 1];
        if (l_s > 0.0f) m_all = max(m_all, split_buf[off]);
    }

    float l_all = 0.0f;
    float4 acc_all = float4(0.0f);
    for (int s = 0; s < p.num_splits; ++s) {
        ulong off = (base_idx + ulong(s)) * ulong(SPLIT_STRIDE_F);
        float l_s = split_buf[off + 1];
        if (l_s > 0.0f) {
            float w = exp(split_buf[off] - m_all);
            l_all += l_s * w;
            acc_all += (*reinterpret_cast<device const float4*>(split_buf + off + 4 + lane * 4)) * w;
        }
    }

    float g = sigmoid_f32(gate_buf[ulong(b) * ulong(p.num_q_heads) + ulong(qh)]);
    float4 o = (l_all > 0.0f) ? (acc_all * (g / l_all)) : float4(0.0f);
    ulong out_base = (ulong(b) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    *reinterpret_cast<device bfloat4*>(attn_out + out_base + lane * 4) = bfloat4(o);
}

// ============================================================================
// 3. Sliding-Window Attention — Decode (reads directly from swa_pool ring)
// Grid: (B_seqs, num_q_heads, 1), TG: (128, 1, 1)
// ============================================================================
kernel void attn_swa_decode(
    device const bfloat* q_buf       [[buffer(0)]],
    device const float* gate_buf     [[buffer(1)]],
    device const int* positions      [[buffer(2)]],
    device const int* seq_slots      [[buffer(3)]],
    device const half* swa_k_pool    [[buffer(4)]],
    device const half* swa_v_pool    [[buffer(5)]],
    device bfloat* attn_out          [[buffer(6)]],
    constant AttnParams& p           [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int b  = int(tgid.x);
    int qh = int(tgid.y);
    if (b >= p.B_seqs || qh >= p.num_q_heads) return;

    int group_size = p.num_q_heads / p.num_kv_heads;
    int kvh = qh / group_size;
    int pos = positions[b];
    int slot = seq_slots[b];
    int t_start = max(0, pos - p.sliding_window + 1);
    int t_end = pos + 1;

    ulong q_base = (ulong(b) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    float4 q_vec = float4(*reinterpret_cast<device const bfloat4*>(q_buf + q_base + lane * 4));

    ulong ring_head_base = (((ulong(slot) * ulong(p.num_type_layers) + ulong(p.layer_dense_idx))
                             * ulong(p.num_kv_heads) + ulong(kvh))
                             * ulong(p.sliding_window));

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (int t = t_start + int(sg); t < t_end; t += 4) {
        int ring_pos = t % p.sliding_window;
        ulong kv_base = (ring_head_base + ulong(ring_pos)) * ulong(p.head_dim) + ulong(lane * 4);
        float4 k_vec = float4(*reinterpret_cast<device const half4*>(swa_k_pool + kv_base));
        float4 v_vec = float4(*reinterpret_cast<device const half4*>(swa_v_pool + kv_base));

        float score = simd_sum(dot(q_vec, k_vec)) * p.scale;
        float m_new = max(m, score);
        float p_val = exp(score - m_new);
        float rescale = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        acc = acc * rescale + v_vec * p_val;
        l = l * rescale + p_val;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_acc[128];
    float gate_logit = gate_buf[ulong(b) * ulong(p.num_q_heads) + ulong(qh)];
    merge_4sg_and_store_gated(m, l, acc, gate_logit, attn_out + q_base, lane, sg, sm_m, sm_l, sm_acc);
}

// ============================================================================
// 4. Sliding-Window Attention — Multi-Token Prefill / Verify (any chunk size!)
// Reads t < span.start_pos from swa_pool ring and t >= span.start_pos from
// k_buf / v_buf directly, so chunk_size > sliding_window is 100% exact!
// Grid: (T_total, num_q_heads, 1), TG: (128, 1, 1)
// ============================================================================
kernel void attn_swa_prefill(
    device const bfloat* q_buf       [[buffer(0)]],
    device const bfloat* k_buf       [[buffer(1)]],
    device const bfloat* v_buf       [[buffer(2)]],
    device const float* gate_buf     [[buffer(3)]],
    device const int* positions      [[buffer(4)]],
    device const int* token_seq_idx  [[buffer(5)]],
    device const SeqSpan* spans      [[buffer(6)]],
    device const half* swa_k_pool    [[buffer(7)]],
    device const half* swa_v_pool    [[buffer(8)]],
    device bfloat* attn_out          [[buffer(9)]],
    constant AttnParams& p           [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int tok = int(tgid.x);
    int qh  = int(tgid.y);
    if (tok >= p.T || qh >= p.num_q_heads) return;

    int group_size = p.num_q_heads / p.num_kv_heads;
    int kvh = qh / group_size;
    int pos = positions[tok];
    SeqSpan sp = spans[token_seq_idx[tok]];

    int t_start = max(0, pos - p.sliding_window + 1);
    int t_end = pos + 1;

    ulong q_base = (ulong(tok) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    float4 q_vec = float4(*reinterpret_cast<device const bfloat4*>(q_buf + q_base + lane * 4));

    ulong ring_head_base = (((ulong(sp.slot_id) * ulong(p.num_type_layers) + ulong(p.layer_dense_idx))
                             * ulong(p.num_kv_heads) + ulong(kvh))
                             * ulong(p.sliding_window));

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (int t = t_start + int(sg); t < t_end; t += 4) {
        float4 k_vec, v_vec;
        if (t < sp.start_pos) {
            int ring_pos = t % p.sliding_window;
            ulong kv_base = (ring_head_base + ulong(ring_pos)) * ulong(p.head_dim) + ulong(lane * 4);
            k_vec = float4(*reinterpret_cast<device const half4*>(swa_k_pool + kv_base));
            v_vec = float4(*reinterpret_cast<device const half4*>(swa_v_pool + kv_base));
        } else {
            int kv_tok = sp.tok_start + (t - sp.start_pos);
            ulong kv_base = (ulong(kv_tok) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(lane * 4);
            // Match FP16 ring storage precision bit-for-bit with attn_swa_decode!
            k_vec = float4(half4(float4(*reinterpret_cast<device const bfloat4*>(k_buf + kv_base))));
            v_vec = float4(half4(float4(*reinterpret_cast<device const bfloat4*>(v_buf + kv_base))));
        }

        float score = simd_sum(dot(q_vec, k_vec)) * p.scale;
        float m_new = max(m, score);
        float p_val = exp(score - m_new);
        float rescale = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        acc = acc * rescale + v_vec * p_val;
        l = l * rescale + p_val;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_acc[128];
    float gate_logit = gate_buf[ulong(tok) * ulong(p.num_q_heads) + ulong(qh)];
    merge_4sg_and_store_gated(m, l, acc, gate_logit, attn_out + q_base, lane, sg, sm_m, sm_l, sm_acc);
}
