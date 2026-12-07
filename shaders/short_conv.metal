#define VOLTRON_AS_HEADER 1
#include "common.metal"

// ============================================================================
// LFM3 Gated Short Convolution (Width K = 7, Causal Depthwise, No Bias)
// Fuses: bx = B * x_c  ->  causal_conv1d(bx, W[d, 0..6])  ->  y = C * conv_out
// AND updates conv_state_pool[slot, conv_idx, d, 0..5] in ONE kernel launch!
// Handles BOTH prefill (arbitrary chunk L >= 1, multiple packed sequences)
// AND decode (L == 1) with 100% bit-exact parity against lfm3_conv.py!
// Grid: (ceil(hidden / 128), B_seqs, 1), TG: (128, 1, 1)
// ============================================================================

struct ShortConvParams {
    int hidden;
    int conv_idx;
    int num_conv_layers;
    int conv_L_cache; // 7 (state stores K-1 = 6 previous bx values at indices 0..5)
    int B_seqs;
    int record_trace; // 0 = normal (zero overhead), 1 = snapshot post-token state for b==0
    int trace_cap;    // max j recorded into trace_buf
};

kernel void short_conv_fused_bf16(
    device const bfloat* bcx_buf     [[buffer(0)]], // [T, 3 * hidden]
    device const bfloat* conv_weight [[buffer(1)]], // [hidden, 7]
    device bfloat* conv_state_pool   [[buffer(2)]], // [max_batch, num_conv, hidden, conv_L_cache]
    device bfloat* conv_out          [[buffer(3)]], // [T, hidden]
    device const SeqSpan* spans      [[buffer(4)]], // [B_seqs]
    constant ShortConvParams& p      [[buffer(5)]],
    device bfloat* trace_buf         [[buffer(6)]], // [trace_cap, num_conv, hidden, conv_L_cache]
    uint2 gid                        [[thread_position_in_grid]])
{
    int d = int(gid.x);
    int b = int(gid.y);
    if (d >= p.hidden || b >= p.B_seqs) return;

    SeqSpan sp = spans[b];

    // Load 7 conv taps into registers once
    device const bfloat* wp = conv_weight + ulong(d) * 7ul;
    float w0 = float(wp[0]);
    float w1 = float(wp[1]);
    float w2 = float(wp[2]);
    float w3 = float(wp[3]);
    float w4 = float(wp[4]);
    float w5 = float(wp[5]);
    float w6 = float(wp[6]);

    // Load 6 previous bx states [t-6, t-5, t-4, t-3, t-2, t-1]
    ulong state_off = (((ulong(sp.slot_id) * ulong(p.num_conv_layers) + ulong(p.conv_idx))
                        * ulong(p.hidden) + ulong(d)) * ulong(p.conv_L_cache));
    device bfloat* st = conv_state_pool + state_off;

    float s0 = float(st[0]);
    float s1 = float(st[1]);
    float s2 = float(st[2]);
    float s3 = float(st[3]);
    float s4 = float(st[4]);
    float s5 = float(st[5]);

    ulong bcx_stride = ulong(p.hidden) * 3ul;
    ulong h_u = ulong(p.hidden);

    for (int j = 0; j < sp.tok_count; ++j) {
        ulong tok = ulong(sp.tok_start + j);
        ulong row = tok * bcx_stride;
        float B_val = float(bcx_buf[row + ulong(d)]);
        float C_val = float(bcx_buf[row + h_u + ulong(d)]);
        float X_val = float(bcx_buf[row + 2ul * h_u + ulong(d)]);

        // Exact BF16 elementwise B * x
        float bx = float(bfloat(B_val * X_val));

        // Causal dot in float32 (matching lfm3_conv.py)
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + s4 * w4 + s5 * w5 + bx * w6;

        // Shift window by 1
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = bx;

        // Optional O(1) speculative rollback trace (uniformly bypassed on normal decode/prefill)
        if (p.record_trace != 0 && b == 0 && j < p.trace_cap) {
            ulong tr_off = (((ulong(j) * ulong(p.num_conv_layers) + ulong(p.conv_idx))
                             * ulong(p.hidden) + ulong(d)) * ulong(p.conv_L_cache));
            device bfloat* tr = trace_buf + tr_off;
            tr[0] = bfloat(s0);
            tr[1] = bfloat(s1);
            tr[2] = bfloat(s2);
            tr[3] = bfloat(s3);
            tr[4] = bfloat(s4);
            tr[5] = bfloat(s5);
        }

        // Exact BF16 y = C * conv_out
        float co_bf = float(bfloat(acc));
        conv_out[tok * h_u + ulong(d)] = bfloat(C_val * co_bf);
    }

    // Store updated 6-element shift window
    st[0] = bfloat(s0);
    st[1] = bfloat(s1);
    st[2] = bfloat(s2);
    st[3] = bfloat(s3);
    st[4] = bfloat(s4);
    st[5] = bfloat(s5);
}
