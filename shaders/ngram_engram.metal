#define VOLTRON_AS_HEADER 1
#include "common.metal"

// ============================================================================
// Domain-Gated Multi-Order Conditional N-gram Memory (VoltronNgramPLE)
// 100% GPU-resident, zero-copy reads directly from weight_buf_!
// Exact match to voltron_ngram.py lines 143-208 and 302-393!
// ============================================================================

struct NgramHashParams {
    int T;
    int B_seqs;
    int ngram_idx;
    int num_ngram;
    int n_heads;          // 24
    int heads_per_ngram;  // 8
    int head_dim;         // 64 or 128
    int embed_dim;        // 1536 or 3072
    int eos_token_id;     // 124900
    int pad_token_id;     // 124893
    int is_int8_row;      // 0 = BF16 table, 1 = INT8_ROW table + half scales
};

// Compute exact boundary-reset shifted tokens (t0, t1, t2, t3) for token j of span sp
static inline void compute_shifted_4(
    int j,
    SeqSpan sp,
    device const int* token_ids,
    device const int* hist, // length 3: [h0, h1, h2]
    int eos_id,
    int pad_id,
    thread int& t0,
    thread int& t1,
    thread int& t2,
    thread int& t3)
{
    auto get_full = [&](int idx) -> int {
        return (idx < 3) ? hist[idx] : token_ids[sp.tok_start + (idx - 3)];
    };
    int cur = 3 + j;
    t0 = get_full(cur);

    int p1 = get_full(cur - 1);
    bool b1 = (p1 == eos_id || p1 == pad_id);
    t1 = b1 ? eos_id : p1;

    int p2 = get_full(cur - 2);
    bool b2 = b1 || (p2 == eos_id || p2 == pad_id);
    t2 = b2 ? eos_id : p2;

    int p3 = get_full(cur - 3);
    bool b3 = b2 || (p3 == eos_id || p3 == pad_id);
    t3 = b3 ? eos_id : p3;
}

// 1. Multi-order hash + sparse embedding table gather (BF16 or INT8_ROW)
// Grid: (n_heads, T_total, 1), TG: (64, 1, 1)
kernel void ngram_hash_lookup(
    device const int* token_ids      [[buffer(0)]],
    device const int* token_seq_idx  [[buffer(1)]],
    device const SeqSpan* spans      [[buffer(2)]],
    device const int* tok_hist_pool  [[buffer(3)]], // [max_batch, num_ngram, 3]
    device const long* multipliers   [[buffer(4)]], // [4]
    device const long* vocab_sizes   [[buffer(5)]], // [24]
    device const long* head_offsets  [[buffer(6)]], // [24]
    device const bfloat* table_bf16  [[buffer(7)]],
    device const char* table_i8      [[buffer(8)]],
    device const half* table_scales  [[buffer(9)]],
    device bfloat* emb_out           [[buffer(10)]], // [T, embed_dim]
    constant NgramHashParams& p      [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    int h   = int(tgid.x);
    int tok = int(tgid.y);
    if (h >= p.n_heads || tok >= p.T) return;

    SeqSpan sp = spans[token_seq_idx[tok]];
    int j = tok - sp.tok_start;
    ulong hist_off = (ulong(sp.slot_id) * ulong(p.num_ngram) + ulong(p.ngram_idx)) * 3ul;
    device const int* hist = tok_hist_pool + hist_off;

    int t0, t1, t2, t3;
    compute_shifted_4(j, sp, token_ids, hist, p.eos_token_id, p.pad_token_id, t0, t1, t2, t3);

    // Signed 64-bit mixing matching reference int64 wraparound & bitwise_xor
    ulong u0 = ulong(long(t0)) * ulong(multipliers[0]);
    ulong u1 = u0 ^ (ulong(long(t1)) * ulong(multipliers[1])); // order 2
    ulong u2 = u1 ^ (ulong(long(t2)) * ulong(multipliers[2])); // order 3
    ulong u3 = u2 ^ (ulong(long(t3)) * ulong(multipliers[3])); // order 4

    int order_idx = h / p.heads_per_ngram; // 0, 1, 2
    long mixed = long(order_idx == 0 ? u1 : (order_idx == 1 ? u2 : u3));
    long vs = vocab_sizes[h];
    long r = mixed % vs;
    if (r < 0) r += vs;
    ulong row_idx = ulong(r + head_offsets[h]);

    ulong dst_base = ulong(tok) * ulong(p.embed_dim) + ulong(h * p.head_dim);
    ulong src_base = row_idx * ulong(p.head_dim);

    if (p.is_int8_row) {
        float sc = float(table_scales[row_idx]);
        for (int d = int(tid); d < p.head_dim; d += 64) {
            emb_out[dst_base + ulong(d)] = bfloat(float(table_i8[src_base + ulong(d)]) * sc);
        }
    } else {
        for (int d = int(tid); d < p.head_dim; d += 64) {
            emb_out[dst_base + ulong(d)] = table_bf16[src_base + ulong(d)];
        }
    }
}

// 2. Update tok_hist_pool to last 3 tokens per sequence (called AFTER ngram_hash_lookup)
// Grid: (B_seqs, 1, 1), TG: (1, 1, 1)
kernel void ngram_update_tok_hist(
    device const int* token_ids      [[buffer(0)]],
    device const SeqSpan* spans      [[buffer(1)]],
    device int* tok_hist_pool        [[buffer(2)]],
    constant int& ngram_idx          [[buffer(3)]],
    constant int& num_ngram          [[buffer(4)]],
    constant int& B_seqs             [[buffer(5)]],
    uint gid                         [[thread_position_in_grid]])
{
    int b = int(gid);
    if (b >= B_seqs) return;
    SeqSpan sp = spans[b];
    ulong hist_off = (ulong(sp.slot_id) * ulong(num_ngram) + ulong(ngram_idx)) * 3ul;
    device int* hist = tok_hist_pool + hist_off;

    int old0 = hist[0], old1 = hist[1], old2 = hist[2];
    auto get_full = [&](int idx) -> int {
        if (idx == 0) return old0;
        if (idx == 1) return old1;
        if (idx == 2) return old2;
        return token_ids[sp.tok_start + (idx - 3)];
    };
    int L = sp.tok_count;
    hist[0] = get_full(L);
    hist[1] = get_full(L + 1);
    hist[2] = get_full(L + 2);
}

// 3. Context-aware RMSNorm key/query gate + Domain gate + Pad mask + Scale v in-place
// Grid: (T_total, 1, 1), TG: (256, 1, 1)
struct NgramGateParams {
    int T;
    int hidden;          // 2048
    float eps;           // 1e-5
    int pad_token_id;    // 124893
    int use_domain_gate; // 1
};

kernel void ngram_gate_scale_bf16(
    device const bfloat* x           [[buffer(0)]], // [T, hidden]
    device const bfloat* k           [[buffer(1)]], // [T, hidden]
    device bfloat* v                 [[buffer(2)]], // [T, hidden] (scaled in-place)
    device const bfloat* norm_key    [[buffer(3)]], // [hidden]
    device const bfloat* norm_query  [[buffer(4)]], // [hidden]
    device const bfloat* domain_norm [[buffer(5)]], // [hidden]
    device const bfloat* dom_gate_w  [[buffer(6)]], // [hidden]
    device const bfloat* dom_gate_b  [[buffer(7)]], // [1]
    device const int* token_ids      [[buffer(8)]], // [T]
    constant NgramGateParams& p      [[buffer(9)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int tok = int(tgid);
    if (tok >= p.T) return;

    ulong row = ulong(tok) * ulong(p.hidden);
    device const bfloat* xr = x + row;
    device const bfloat* kr = k + row;
    device bfloat* vr = v + row;

    threadgroup float sm_k[8];
    threadgroup float sm_q[8];
    threadgroup float sm_k2[8];
    threadgroup float sm_q2[8];
    threadgroup float tg_out[3];

    // Pass 1: variance of k and x
    float k_ss = 0.0f;
    float q_ss = 0.0f;
    for (int i = int(tid) * 4; i < p.hidden; i += 256 * 4) {
        float4 kf = float4(*reinterpret_cast<device const bfloat4*>(kr + i));
        float4 qf = float4(*reinterpret_cast<device const bfloat4*>(xr + i));
        k_ss += dot(kf, kf);
        q_ss += dot(qf, qf);
    }
    k_ss = simd_sum(k_ss);
    q_ss = simd_sum(q_ss);
    if (lane == 0) {
        sm_k[sg] = k_ss;
        sm_q[sg] = q_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float tk = simd_sum((lane < 8) ? sm_k[lane] : 0.0f);
        float tq = simd_sum((lane < 8) ? sm_q[lane] : 0.0f);
        if (lane == 0) {
            tg_out[0] = rsqrt(tk / float(p.hidden) + p.eps);
            tg_out[1] = rsqrt(tq / float(p.hidden) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv_rms = tg_out[0];
    float q_inv_rms = tg_out[1];

    // Pass 2: dot(norm_k, norm_q) and optional domain_gate(domain_norm(x))
    float kq_dot = 0.0f;
    float dom_dot = 0.0f;
    for (int i = int(tid) * 4; i < p.hidden; i += 256 * 4) {
        float4 kf = float4(*reinterpret_cast<device const bfloat4*>(kr + i));
        float4 qf = float4(*reinterpret_cast<device const bfloat4*>(xr + i));
        float4 wk = float4(*reinterpret_cast<device const bfloat4*>(norm_key + i));
        float4 wq = float4(*reinterpret_cast<device const bfloat4*>(norm_query + i));

        float4 kn = float4(bfloat4(kf * k_inv_rms * wk));
        float4 qn = float4(bfloat4(qf * q_inv_rms * wq));
        kq_dot += dot(kn, qn);

        if (p.use_domain_gate) {
            float4 wd  = float4(*reinterpret_cast<device const bfloat4*>(domain_norm + i));
            float4 wdg = float4(*reinterpret_cast<device const bfloat4*>(dom_gate_w + i));
            float4 dn  = float4(bfloat4(qf * q_inv_rms * wd));
            dom_dot += dot(dn, wdg);
        }
    }
    kq_dot  = simd_sum(kq_dot);
    dom_dot = simd_sum(dom_dot);
    if (lane == 0) {
        sm_k2[sg] = kq_dot;
        sm_q2[sg] = dom_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float tkq  = simd_sum((lane < 8) ? sm_k2[lane] : 0.0f);
        float tdom = simd_sum((lane < 8) ? sm_q2[lane] : 0.0f);
        if (lane == 0) {
            float raw = tkq * rsqrt(float(p.hidden));
            float sgn = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
            float raw_scaled = sqrt(max(fabs(raw), 1e-6f)) * sgn;
            float alpha_ctx = sigmoid_f32(raw_scaled);
            float alpha = alpha_ctx;
            if (p.use_domain_gate) {
                float alpha_dom = sigmoid_f32(tdom + float(dom_gate_b[0]));
                alpha = alpha_dom * alpha_ctx;
            }
            if (token_ids[tok] == p.pad_token_id) {
                alpha = 0.0f;
            }
            tg_out[2] = float(bfloat(alpha));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float alpha_bf = tg_out[2];

    // Pass 3: scale v in-place
    for (int i = int(tid) * 4; i < p.hidden; i += 256 * 4) {
        float4 vf = float4(*reinterpret_cast<device const bfloat4*>(vr + i));
        *reinterpret_cast<device bfloat4*>(vr + i) = bfloat4(alpha_bf * vf);
    }
}

// 4. Causal Dilated Depthwise Conv1d (kernel=4, dilation=2, pad=6) + SiLU + Residual Add!
// Taps: [t-6, t-4, t-2, t] -> s0*w0 + s2*w1 + s4*w2 + g*w3
// Grid: (ceil(hidden / 128), B_seqs, 1), TG: (128, 1, 1)
struct NgramConvParams {
    int hidden;
    int ngram_idx;
    int num_ngram;
    int conv_pad; // 6
    int B_seqs;
    int record_trace; // 0 = normal (zero overhead), 1 = snapshot post-token state for b==0
    int trace_cap;    // max j recorded into trace_buf
};

kernel void ngram_dilated_conv_silu_add_bf16(
    device bfloat* x                 [[buffer(0)]], // [T, hidden] (updated in-place: x += silu(conv))
    device const bfloat* gated_v     [[buffer(1)]], // [T, hidden]
    device const bfloat* conv_weight [[buffer(2)]], // [hidden, 4]
    device bfloat* conv_state_pool   [[buffer(3)]], // [max_batch, num_ngram, hidden, 6]
    device const SeqSpan* spans      [[buffer(4)]], // [B_seqs]
    constant NgramConvParams& p      [[buffer(5)]],
    device bfloat* trace_buf         [[buffer(6)]], // [trace_cap, num_ngram, hidden, 6]
    uint2 gid                        [[thread_position_in_grid]])
{
    int d = int(gid.x);
    int b = int(gid.y);
    if (d >= p.hidden || b >= p.B_seqs) return;

    SeqSpan sp = spans[b];
    device const bfloat* wp = conv_weight + ulong(d) * 4ul;
    float w0 = float(wp[0]);
    float w1 = float(wp[1]);
    float w2 = float(wp[2]);
    float w3 = float(wp[3]);

    ulong state_off = (((ulong(sp.slot_id) * ulong(p.num_ngram) + ulong(p.ngram_idx))
                        * ulong(p.hidden) + ulong(d)) * ulong(p.conv_pad));
    device bfloat* st = conv_state_pool + state_off;

    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);
    float s3 = float(st[3]);
    float s4 = float(st[4]);
    float s5 = float(st[5]);

    ulong h_u = ulong(p.hidden);
    for (int j = 0; j < sp.tok_count; ++j) {
        ulong tok = ulong(sp.tok_start + j);
        ulong idx = tok * h_u + ulong(d);
        float g = float(gated_v[idx]);

        float acc = s0 * w0 + s2 * w1 + s4 * w2 + g * w3;
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = g;

        if (p.record_trace != 0 && b == 0 && j < p.trace_cap) {
            ulong tr_off = (((ulong(j) * ulong(p.num_ngram) + ulong(p.ngram_idx))
                             * ulong(p.hidden) + ulong(d)) * ulong(p.conv_pad));
            device bfloat* tr = trace_buf + tr_off;
            tr[0] = bfloat(s0);
            tr[1] = bfloat(s1);
            tr[2] = bfloat(s2);
            tr[3] = bfloat(s3);
            tr[4] = bfloat(s4);
            tr[5] = bfloat(s5);
        }

        float co_bf = float(bfloat(acc));
        float delta = float(bfloat(silu_f32(co_bf)));
        x[idx] = bfloat(float(x[idx]) + delta);
    }

    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
    st[3] = bfloat(s3);
    st[4] = bfloat(s4);
    st[5] = bfloat(s5);
}
