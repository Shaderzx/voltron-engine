#define VOLTRON_AS_HEADER 1
#include "common.metal"

// ============================================================================
// High-Bandwidth Quantized GEMV (Q8_G64, Q4_G64, Q4_G32, Q6_G64) + Fused SwiGLU
// - M == 1 fast path: 2 rows per simdgroup (8 rows/TG), loading X ONCE and
//   issuing 2 independent weight streams for maximum M5 Pro DRAM latency hiding!
// - Small-M (2..8) path: 1 row per simdgroup (4 rows/TG), reading W ONCE into
//   registers and reusing across all M tokens with ZERO barriers!
// Algebraic identity: sum((q*s + b)*x) = s*sum(q*x) + b*sum(x)
// ============================================================================

inline float dot_u4x8(uint packed, float4 x0, float4 x1) {
    float4 q0 = float4(float(packed & 0xFu),
                       float((packed >> 4) & 0xFu),
                       float((packed >> 8) & 0xFu),
                       float((packed >> 12) & 0xFu));
    float4 q1 = float4(float((packed >> 16) & 0xFu),
                       float((packed >> 20) & 0xFu),
                       float((packed >> 24) & 0xFu),
                       float((packed >> 28) & 0xFu));
    return dot(q0, x0) + dot(q1, x1);
}

// Ultra-fast vector nibble unpack using uchar4 (2 SIMD bit-ops per 8 weights!)
// xe = (x[0], x[2], x[4], x[6]), xo = (x[1], x[3], x[5], x[7])
inline float dot_u4x8_eo(uint packed, float4 xe, float4 xo) {
    uchar4 b = as_type<uchar4>(packed);
    float4 qe = float4(b & uchar4(0x0Fu));
    float4 qo = float4(b >> uchar4(4u));
    return dot(qe, xe) + dot(qo, xo);
}

inline float dot_q6x8_eo(uint low4, ushort hi2, float4 xe, float4 xo) {
    uchar4 b = as_type<uchar4>(low4);
    uint h = uint(hi2);
    uchar4 he = uchar4(uchar(h & 0x3u), uchar((h >> 4) & 0x3u), uchar((h >> 8) & 0x3u), uchar((h >> 12) & 0x3u)) << uchar4(4u);
    uchar4 ho = uchar4(uchar((h >> 2) & 0x3u), uchar((h >> 6) & 0x3u), uchar((h >> 10) & 0x3u), uchar((h >> 14) & 0x3u)) << uchar4(4u);
    float4 qe = float4((b & uchar4(0x0Fu)) | he);
    float4 qo = float4((b >> uchar4(4u)) | ho);
    return dot(qe, xe) + dot(qo, xo);
}

inline float dot_q6x8(uint low4, ushort hi2, float4 x0, float4 x1) {
    uint h = uint(hi2);
    float4 q0 = float4(float((low4 & 0xFu) | ((h & 0x3u) << 4)),
                       float(((low4 >> 4) & 0xFu) | (((h >> 2) & 0x3u) << 4)),
                       float(((low4 >> 8) & 0xFu) | (((h >> 4) & 0x3u) << 4)),
                       float(((low4 >> 12) & 0xFu) | (((h >> 6) & 0x3u) << 4)));
    float4 q1 = float4(float(((low4 >> 16) & 0xFu) | (((h >> 8) & 0x3u) << 4)),
                       float(((low4 >> 20) & 0xFu) | (((h >> 10) & 0x3u) << 4)),
                       float(((low4 >> 24) & 0xFu) | (((h >> 12) & 0x3u) << 4)),
                       float(((low4 >> 28) & 0xFu) | (((h >> 14) & 0x3u) << 4)));
    return dot(q0, x0) + dot(q1, x1);
}

inline float dot_i8x8(char4 q0, char4 q1, float4 x0, float4 x1) {
    return dot(float4(q0), x0) + dot(float4(q1), x1);
}

inline float sum8(float4 x0, float4 x1) {
    float4 s = x0 + x1;
    return (s.x + s.y) + (s.z + s.w);
}

// ----------------------------------------------------------------------------
// Q8_G64: M = 1 (4 rows/sg, 2 sg/TG = 64 threads, 8 rows/TG)
// 16 bytes (16 weights) per lane per step -> 512B coalesced per simdgroup,
// 1 scale load per 16 weights, 4 parallel DRAM weight streams per simdgroup!
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gemv_q8_g64_m1_impl(
    device const bfloat* X,
    device const char* W_data,
    device const half* W_scales,
    device OutT* Y,
    int N, int K,
    uint tgid, uint lane, uint sg)
{
    int row0 = int(tgid) * 8 + int(sg) * 4;
    if (row0 >= N) return;
    int row1 = min(row0 + 1, N - 1);
    int row2 = min(row0 + 2, N - 1);
    int row3 = min(row0 + 3, N - 1);

    int num_groups = K >> 6;
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const uint4* w0_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row0) * ulong(K));
    device const uint4* w1_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row1) * ulong(K));
    device const uint4* w2_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row2) * ulong(K));
    device const uint4* w3_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row3) * ulong(K));
    device const half*  s0_ptr  = W_scales + ulong(row0) * ulong(num_groups);
    device const half*  s1_ptr  = W_scales + ulong(row1) * ulong(num_groups);
    device const half*  s2_ptr  = W_scales + ulong(row2) * ulong(num_groups);
    device const half*  s3_ptr  = W_scales + ulong(row3) * ulong(num_groups);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int k16 = K >> 4;
    for (int j = int(lane); j < k16; j += 32) {
        uint4 w0 = w0_ptr[j];
        uint4 w1 = w1_ptr[j];
        uint4 w2 = w2_ptr[j];
        uint4 w3 = w3_ptr[j];
        int g = j >> 2;
        float sc0 = float(s0_ptr[g]);
        float sc1 = float(s1_ptr[g]);
        float sc2 = float(s2_ptr[g]);
        float sc3 = float(s3_ptr[g]);

        float4 x0 = float4(x_ptr[j * 4 + 0]);
        float4 x1 = float4(x_ptr[j * 4 + 1]);
        float4 x2 = float4(x_ptr[j * 4 + 2]);
        float4 x3 = float4(x_ptr[j * 4 + 3]);

        float d0 = dot(float4(as_type<char4>(w0.x)), x0) + dot(float4(as_type<char4>(w0.y)), x1)
                 + dot(float4(as_type<char4>(w0.z)), x2) + dot(float4(as_type<char4>(w0.w)), x3);
        float d1 = dot(float4(as_type<char4>(w1.x)), x0) + dot(float4(as_type<char4>(w1.y)), x1)
                 + dot(float4(as_type<char4>(w1.z)), x2) + dot(float4(as_type<char4>(w1.w)), x3);
        float d2 = dot(float4(as_type<char4>(w2.x)), x0) + dot(float4(as_type<char4>(w2.y)), x1)
                 + dot(float4(as_type<char4>(w2.z)), x2) + dot(float4(as_type<char4>(w2.w)), x3);
        float d3 = dot(float4(as_type<char4>(w3.x)), x0) + dot(float4(as_type<char4>(w3.y)), x1)
                 + dot(float4(as_type<char4>(w3.z)), x2) + dot(float4(as_type<char4>(w3.w)), x3);

        acc0 = fma(sc0, d0, acc0);
        acc1 = fma(sc1, d1, acc1);
        acc2 = fma(sc2, d2, acc2);
        acc3 = fma(sc3, d3, acc3);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0) {
        Y[row0] = OutT(acc0);
        if (row0 + 1 < N) Y[row0 + 1] = OutT(acc1);
        if (row0 + 2 < N) Y[row0 + 2] = OutT(acc2);
        if (row0 + 3 < N) Y[row0 + 3] = OutT(acc3);
    }
}

kernel void gemv_q8_g64_m1_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const char* W_data        [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device bfloat* Y                 [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q8_g64_m1_impl<bfloat>(X, W_data, W_scales, Y, N, K, tgid, lane, sg);
}

kernel void gemv_q8_g64_m1_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const char* W_data        [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device float* Y                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q8_g64_m1_impl<float>(X, W_data, W_scales, Y, N, K, tgid, lane, sg);
}

// Q8_G64: Small-M (2..8) — dequantizes 16 weights ONCE into float4 regs across all M tokens!
template <typename OutT>
inline void gemv_q8_g64_smallm_impl(
    device const bfloat* X,
    device const char* W_data,
    device const half* W_scales,
    device OutT* Y,
    int M, int N, int K,
    uint tgid, uint lane, uint sg)
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> 6;
    device const uint4* w_ptr = reinterpret_cast<device const uint4*>(W_data + ulong(row) * ulong(K));
    device const half* s_ptr  = W_scales + ulong(row) * ulong(num_groups);

    float acc[8] = {0,0,0,0,0,0,0,0};
    int k16 = K >> 4;
    for (int j = int(lane); j < k16; j += 32) {
        uint4 w = w_ptr[j];
        float sc = float(s_ptr[j >> 2]);
        float4 w0 = float4(as_type<char4>(w.x)) * sc;
        float4 w1 = float4(as_type<char4>(w.y)) * sc;
        float4 w2 = float4(as_type<char4>(w.z)) * sc;
        float4 w3 = float4(as_type<char4>(w.w)) * sc;
        int xbase = j * 4;
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K)) + xbase;
            acc[m] += dot(w0, float4(xm[0])) + dot(w1, float4(xm[1]))
                    + dot(w2, float4(xm[2])) + dot(w3, float4(xm[3]));
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = OutT(s);
    }
}

kernel void gemv_q8_g64_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const char* W_data        [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device bfloat* Y                 [[buffer(3)]],
    constant int& M                  [[buffer(4)]],
    constant int& N                  [[buffer(5)]],
    constant int& K                  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q8_g64_smallm_impl<bfloat>(X, W_data, W_scales, Y, M, N, K, tgid, lane, sg);
}

kernel void gemv_q8_g64_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const char* W_data        [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device float* Y                  [[buffer(3)]],
    constant int& M                  [[buffer(4)]],
    constant int& N                  [[buffer(5)]],
    constant int& K                  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q8_g64_smallm_impl<float>(X, W_data, W_scales, Y, M, N, K, tgid, lane, sg);
}

// ----------------------------------------------------------------------------
// Q4_G64 / Q4_G32: M = 1 (4 rows/sg, 2 sg/TG = 64 threads, 8 rows/TG)
// 16 bytes (uint4 = 32 nibbles) per lane per step -> 512B coalesced per sg!
// All 32 weights in a uint4 share ONE scale & ONE bias (group_size = 32 or 64)!
// group_shift is 2 (Q4_G32) or 3 (Q4_G64), so g = j >> (group_shift - 2).
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gemv_q4_m1_impl(
    device const bfloat* X,
    device const uchar* W_data,
    device const half* W_scales,
    device const half* W_biases,
    device OutT* Y,
    int N, int K, int group_shift,
    uint tgid, uint lane, uint sg)
{
    int row0 = int(tgid) * 8 + int(sg) * 4;
    if (row0 >= N) return;
    int row1 = min(row0 + 1, N - 1);
    int row2 = min(row0 + 2, N - 1);
    int row3 = min(row0 + 3, N - 1);

    int gshift32 = group_shift - 2; // 0 for Q4_G32, 1 for Q4_G64
    int num_groups = K >> (group_shift + 3);
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const uint4* w0_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row0) * ulong(K >> 1));
    device const uint4* w1_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row1) * ulong(K >> 1));
    device const uint4* w2_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row2) * ulong(K >> 1));
    device const uint4* w3_ptr  = reinterpret_cast<device const uint4*>(W_data + ulong(row3) * ulong(K >> 1));
    device const half* s0_ptr   = W_scales + ulong(row0) * ulong(num_groups);
    device const half* b0_ptr   = W_biases + ulong(row0) * ulong(num_groups);
    device const half* s1_ptr   = W_scales + ulong(row1) * ulong(num_groups);
    device const half* b1_ptr   = W_biases + ulong(row1) * ulong(num_groups);
    device const half* s2_ptr   = W_scales + ulong(row2) * ulong(num_groups);
    device const half* b2_ptr   = W_biases + ulong(row2) * ulong(num_groups);
    device const half* s3_ptr   = W_scales + ulong(row3) * ulong(num_groups);
    device const half* b3_ptr   = W_biases + ulong(row3) * ulong(num_groups);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int k32 = K >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        // Issue all 4 x 16-byte weight loads up front for maximum DRAM MLP!
        uint4 w0 = w0_ptr[j];
        uint4 w1 = w1_ptr[j];
        uint4 w2 = w2_ptr[j];
        uint4 w3 = w3_ptr[j];
        int g = j >> gshift32;
        float sc0 = float(s0_ptr[g]), bi0 = float(b0_ptr[g]);
        float sc1 = float(s1_ptr[g]), bi1 = float(b1_ptr[g]);
        float sc2 = float(s2_ptr[g]), bi2 = float(b2_ptr[g]);
        float sc3 = float(s3_ptr[g]), bi3 = float(b3_ptr[g]);

        float qx0 = 0.0f, qx1 = 0.0f, qx2 = 0.0f, qx3 = 0.0f;
        float sx = 0.0f;
        device const bfloat4* xp = x_ptr + (j << 3);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float4 xa = float4(xp[u * 2]);
            float4 xb = float4(xp[u * 2 + 1]);
            float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
            float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
            float4 xs = xe + xo;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            qx0 += dot_u4x8_eo(w0[u], xe, xo);
            qx1 += dot_u4x8_eo(w1[u], xe, xo);
            qx2 += dot_u4x8_eo(w2[u], xe, xo);
            qx3 += dot_u4x8_eo(w3[u], xe, xo);
        }

        acc0 = fma(sc0, qx0, fma(bi0, sx, acc0));
        acc1 = fma(sc1, qx1, fma(bi1, sx, acc1));
        acc2 = fma(sc2, qx2, fma(bi2, sx, acc2));
        acc3 = fma(sc3, qx3, fma(bi3, sx, acc3));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0) {
        Y[row0] = OutT(acc0);
        if (row0 + 1 < N) Y[row0 + 1] = OutT(acc1);
        if (row0 + 2 < N) Y[row0 + 2] = OutT(acc2);
        if (row0 + 3 < N) Y[row0 + 3] = OutT(acc3);
    }
}

kernel void gemv_q4_m1_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_data       [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device const half* W_biases      [[buffer(3)]],
    device bfloat* Y                 [[buffer(4)]],
    constant int& N                  [[buffer(5)]],
    constant int& K                  [[buffer(6)]],
    constant int& group_shift        [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q4_m1_impl<bfloat>(X, W_data, W_scales, W_biases, Y, N, K, group_shift, tgid, lane, sg);
}

kernel void gemv_q4_m1_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_data       [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device const half* W_biases      [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant int& N                  [[buffer(5)]],
    constant int& K                  [[buffer(6)]],
    constant int& group_shift        [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q4_m1_impl<float>(X, W_data, W_scales, W_biases, Y, N, K, group_shift, tgid, lane, sg);
}

// Horizontally fused M = 1 Q4 Q+K+V+Gate projection (1 dispatch instead of 4!)
// All 4 weights live in the same compact dense weight buffer at 256B-aligned offsets.
// Eliminates 33 serial GPU drains + gate_proj's 2-TG stall across 11 attention layers!
struct QkvgQ4Desc {
    ulong data_off[4];
    ulong scales_off[4];
    ulong biases_off[4];
    int   n_rows[4]; // Q (2048), K (512), V (512), Gate (16) - each multiple of 8!
    int   K;
    int   group_shift;
};

kernel void gemv_q4_m1_qkvg(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_base       [[buffer(1)]],
    device bfloat* Q_out             [[buffer(2)]],
    device bfloat* K_out             [[buffer(3)]],
    device bfloat* V_out             [[buffer(4)]],
    device float*  G_out             [[buffer(5)]],
    constant QkvgQ4Desc& d           [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int g_row = int(tgid) * 8;
    int m_idx = 0;
    int local_tg = int(tgid);
    int n0 = d.n_rows[0];
    int n1 = n0 + d.n_rows[1];
    int n2 = n1 + d.n_rows[2];
    if (g_row < n0) {
        m_idx = 0;
        local_tg = g_row >> 3;
    } else if (g_row < n1) {
        m_idx = 1;
        local_tg = (g_row - n0) >> 3;
    } else if (g_row < n2) {
        m_idx = 2;
        local_tg = (g_row - n1) >> 3;
    } else {
        m_idx = 3;
        local_tg = (g_row - n2) >> 3;
    }

    device const uchar* wd = W_base + d.data_off[m_idx];
    device const half*  ws = reinterpret_cast<device const half*>(W_base + d.scales_off[m_idx]);
    device const half*  wb = reinterpret_cast<device const half*>(W_base + d.biases_off[m_idx]);
    int N = d.n_rows[m_idx];

    if (m_idx == 0) {
        gemv_q4_m1_impl<bfloat>(X, wd, ws, wb, Q_out, N, d.K, d.group_shift, uint(local_tg), lane, sg);
    } else if (m_idx == 1) {
        gemv_q4_m1_impl<bfloat>(X, wd, ws, wb, K_out, N, d.K, d.group_shift, uint(local_tg), lane, sg);
    } else if (m_idx == 2) {
        gemv_q4_m1_impl<bfloat>(X, wd, ws, wb, V_out, N, d.K, d.group_shift, uint(local_tg), lane, sg);
    } else {
        gemv_q4_m1_impl<float>(X, wd, ws, wb, G_out, N, d.K, d.group_shift, uint(local_tg), lane, sg);
    }
}

// Horizontally fused M = 1 Q4 Pair projection (N-gram key_proj + value_proj in 1 dispatch!)
struct PairQ4Desc {
    ulong data_off[2];
    ulong scales_off[2];
    ulong biases_off[2];
    int   n_rows[2]; // each multiple of 8
    int   K;
    int   group_shift;
};

kernel void gemv_q4_m1_pair(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_base       [[buffer(1)]],
    device bfloat* Y0                [[buffer(2)]],
    device bfloat* Y1                [[buffer(3)]],
    constant PairQ4Desc& d           [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int g_row = int(tgid) * 8;
    int m_idx = (g_row < d.n_rows[0]) ? 0 : 1;
    int local_tg = (m_idx == 0) ? (g_row >> 3) : ((g_row - d.n_rows[0]) >> 3);

    device const uchar* wd = W_base + d.data_off[m_idx];
    device const half*  ws = reinterpret_cast<device const half*>(W_base + d.scales_off[m_idx]);
    device const half*  wb = reinterpret_cast<device const half*>(W_base + d.biases_off[m_idx]);
    int N = d.n_rows[m_idx];

    if (m_idx == 0) {
        gemv_q4_m1_impl<bfloat>(X, wd, ws, wb, Y0, N, d.K, d.group_shift, uint(local_tg), lane, sg);
    } else {
        gemv_q4_m1_impl<bfloat>(X, wd, ws, wb, Y1, N, d.K, d.group_shift, uint(local_tg), lane, sg);
    }
}

// Q4_G64 / Q4_G32: Small-M (2..8) — unpacks & dequantizes W ONCE outside the m loop!
template <typename OutT>
inline void gemv_q4_smallm_impl(
    device const bfloat* X,
    device const uchar* W_data,
    device const half* W_scales,
    device const half* W_biases,
    device OutT* Y,
    int M, int N, int K, int group_shift,
    uint tgid, uint lane, uint sg)
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int gshift32 = group_shift - 2;
    int num_groups = K >> (group_shift + 3);
    device const uint4* w_ptr = reinterpret_cast<device const uint4*>(W_data + ulong(row) * ulong(K >> 1));
    device const half* s_ptr  = W_scales + ulong(row) * ulong(num_groups);
    device const half* b_ptr  = W_biases + ulong(row) * ulong(num_groups);

    float acc[4] = {0,0,0,0};
    int k32 = K >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 packed = w_ptr[j];
        int g = j >> gshift32;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 b = as_type<uchar4>(packed[u]);
            float4 we = float4(b & uchar4(0x0Fu)) * sc + bi;
            float4 wo = float4(b >> uchar4(4u)) * sc + bi;
            float4 w0 = float4(we.x, wo.x, we.y, wo.y);
            float4 w1 = float4(we.z, wo.z, we.w, wo.w);
            int xoff = (j << 3) + u * 2;
            for (int m = 0; m < M; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K)) + xoff;
                acc[m] += dot(w0, float4(xm[0])) + dot(w1, float4(xm[1]));
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = OutT(s);
    }
}

kernel void gemv_q4_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_data       [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device const half* W_biases      [[buffer(3)]],
    device bfloat* Y                 [[buffer(4)]],
    constant int& M                  [[buffer(5)]],
    constant int& N                  [[buffer(6)]],
    constant int& K                  [[buffer(7)]],
    constant int& group_shift        [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q4_smallm_impl<bfloat>(X, W_data, W_scales, W_biases, Y, M, N, K, group_shift, tgid, lane, sg);
}

kernel void gemv_q4_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_data       [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device const half* W_biases      [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant int& M                  [[buffer(5)]],
    constant int& N                  [[buffer(6)]],
    constant int& K                  [[buffer(7)]],
    constant int& group_shift        [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q4_smallm_impl<float>(X, W_data, W_scales, W_biases, Y, M, N, K, group_shift, tgid, lane, sg);
}

// ----------------------------------------------------------------------------
// Q6_G64: M = 1 (2 rows/sg, 4 sg/TG = 128 threads, 8 rows/TG)
// 16B (uint4) + 8B (ushort4) = 32 weights per lane per step (half a group)!
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gemv_q6_g64_m1_impl(
    device const bfloat* X,
    device const uchar* W_q4,
    device const uchar* W_q2,
    device const half* W_scales,
    device const half* W_biases,
    device OutT* Y,
    int N, int K,
    uint tgid, uint lane, uint sg)
{
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= N) return;
    int row1 = min(row0 + 1, N - 1);

    int num_groups = K >> 6;
    device const bfloat4*  x_ptr  = reinterpret_cast<device const bfloat4*>(X);
    device const uint4*    q4_0   = reinterpret_cast<device const uint4*>(W_q4 + ulong(row0) * ulong(K >> 1));
    device const ushort4*  q2_0   = reinterpret_cast<device const ushort4*>(W_q2 + ulong(row0) * ulong(K >> 2));
    device const half*     s0_ptr = W_scales + ulong(row0) * ulong(num_groups);
    device const half*     b0_ptr = W_biases + ulong(row0) * ulong(num_groups);
    device const uint4*    q4_1   = reinterpret_cast<device const uint4*>(W_q4 + ulong(row1) * ulong(K >> 1));
    device const ushort4*  q2_1   = reinterpret_cast<device const ushort4*>(W_q2 + ulong(row1) * ulong(K >> 2));
    device const half*     s1_ptr = W_scales + ulong(row1) * ulong(num_groups);
    device const half*     b1_ptr = W_biases + ulong(row1) * ulong(num_groups);

    float acc0 = 0.0f, acc1 = 0.0f;
    int k32 = K >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4   l0 = q4_0[j], l1 = q4_1[j];
        ushort4 h0 = q2_0[j], h1 = q2_1[j];
        int g = j >> 1;
        float sc0 = float(s0_ptr[g]), bi0 = float(b0_ptr[g]);
        float sc1 = float(s1_ptr[g]), bi1 = float(b1_ptr[g]);

        float qx0 = 0.0f, qx1 = 0.0f, sx = 0.0f;
        device const bfloat4* xp = x_ptr + (j << 3);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float4 xa = float4(xp[u * 2]);
            float4 xb = float4(xp[u * 2 + 1]);
            float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
            float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
            float4 xs = xe + xo;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            qx0 += dot_q6x8_eo(l0[u], h0[u], xe, xo);
            qx1 += dot_q6x8_eo(l1[u], h1[u], xe, xo);
        }
        acc0 = fma(sc0, qx0, fma(bi0, sx, acc0));
        acc1 = fma(sc1, qx1, fma(bi1, sx, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y[row0] = OutT(acc0);
        if (row0 + 1 < N) Y[row0 + 1] = OutT(acc1);
    }
}

kernel void gemv_q6_g64_m1_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_q4         [[buffer(1)]],
    device const uchar* W_q2         [[buffer(2)]],
    device const half* W_scales      [[buffer(3)]],
    device const half* W_biases      [[buffer(4)]],
    device bfloat* Y                 [[buffer(5)]],
    constant int& N                  [[buffer(6)]],
    constant int& K                  [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q6_g64_m1_impl<bfloat>(X, W_q4, W_q2, W_scales, W_biases, Y, N, K, tgid, lane, sg);
}

kernel void gemv_q6_g64_m1_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_q4         [[buffer(1)]],
    device const uchar* W_q2         [[buffer(2)]],
    device const half* W_scales      [[buffer(3)]],
    device const half* W_biases      [[buffer(4)]],
    device float* Y                  [[buffer(5)]],
    constant int& N                  [[buffer(6)]],
    constant int& K                  [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q6_g64_m1_impl<float>(X, W_q4, W_q2, W_scales, W_biases, Y, N, K, tgid, lane, sg);
}

// Q6_G64: Small-M (2..8) — unpacks & dequantizes W ONCE outside the m loop!
template <typename OutT>
inline void gemv_q6_g64_smallm_impl(
    device const bfloat* X,
    device const uchar* W_q4,
    device const uchar* W_q2,
    device const half* W_scales,
    device const half* W_biases,
    device OutT* Y,
    int M, int N, int K,
    uint tgid, uint lane, uint sg)
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> 6;
    device const uint4*   q4_ptr = reinterpret_cast<device const uint4*>(W_q4 + ulong(row) * ulong(K >> 1));
    device const ushort4* q2_ptr = reinterpret_cast<device const ushort4*>(W_q2 + ulong(row) * ulong(K >> 2));
    device const half*    s_ptr  = W_scales + ulong(row) * ulong(num_groups);
    device const half*    b_ptr  = W_biases + ulong(row) * ulong(num_groups);

    float acc[8] = {0,0,0,0,0,0,0,0};
    int k32 = K >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 low = q4_ptr[j];
        ushort4 hi = q2_ptr[j];
        int g = j >> 1;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 b = as_type<uchar4>(low[u]);
            uint h = uint(hi[u]);
            uchar4 he = uchar4(uchar(h & 0x3u), uchar((h >> 4) & 0x3u), uchar((h >> 8) & 0x3u), uchar((h >> 12) & 0x3u)) << uchar4(4u);
            uchar4 ho = uchar4(uchar((h >> 2) & 0x3u), uchar((h >> 6) & 0x3u), uchar((h >> 10) & 0x3u), uchar((h >> 14) & 0x3u)) << uchar4(4u);
            float4 we = float4((b & uchar4(0x0Fu)) | he) * sc + bi;
            float4 wo = float4((b >> uchar4(4u)) | ho) * sc + bi;
            float4 w0 = float4(we.x, wo.x, we.y, wo.y);
            float4 w1 = float4(we.z, wo.z, we.w, wo.w);
            int xoff = (j << 3) + u * 2;
            for (int m = 0; m < M; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K)) + xoff;
                acc[m] += dot(w0, float4(xm[0])) + dot(w1, float4(xm[1]));
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = OutT(s);
    }
}

kernel void gemv_q6_g64_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_q4         [[buffer(1)]],
    device const uchar* W_q2         [[buffer(2)]],
    device const half* W_scales      [[buffer(3)]],
    device const half* W_biases      [[buffer(4)]],
    device bfloat* Y                 [[buffer(5)]],
    constant int& M                  [[buffer(6)]],
    constant int& N                  [[buffer(7)]],
    constant int& K                  [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q6_g64_smallm_impl<bfloat>(X, W_q4, W_q2, W_scales, W_biases, Y, M, N, K, tgid, lane, sg);
}

kernel void gemv_q6_g64_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W_q4         [[buffer(1)]],
    device const uchar* W_q2         [[buffer(2)]],
    device const half* W_scales      [[buffer(3)]],
    device const half* W_biases      [[buffer(4)]],
    device float* Y                  [[buffer(5)]],
    constant int& M                  [[buffer(6)]],
    constant int& N                  [[buffer(7)]],
    constant int& K                  [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_q6_g64_smallm_impl<float>(X, W_q4, W_q2, W_scales, W_biases, Y, M, N, K, tgid, lane, sg);
}

// ============================================================================
// Dedicated M = 1 Fused Quantized SwiGLU Up+Gate GEMV (Q8_G64, Q4, Q6_G64)
// Zero dynamic loop overhead, 16-byte coalesced weight loads, 4 streams/sg!
// ============================================================================

// Q8_G64 M=1 SwiGLU: 2 rows/sg x 2 sg/TG = 64 threads, 4 rows/TG (4 streams/sg: W1[r0,r1], W3[r0,r1])
kernel void gemv_swiglu_q8_g64_m1(
    device const bfloat* X           [[buffer(0)]],
    device const char* W1_data       [[buffer(1)]],
    device const half* W1_scales     [[buffer(2)]],
    device const char* W3_data       [[buffer(3)]],
    device const half* W3_scales     [[buffer(4)]],
    device bfloat* Y                 [[buffer(5)]],
    constant int& inter              [[buffer(6)]],
    constant int& hidden             [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row0 = int(tgid) * 4 + int(sg) * 2;
    if (row0 >= inter) return;
    int row1 = min(row0 + 1, inter - 1);

    int num_groups = hidden >> 6;
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const uint4* w1_0 = reinterpret_cast<device const uint4*>(W1_data + ulong(row0) * ulong(hidden));
    device const uint4* w1_1 = reinterpret_cast<device const uint4*>(W1_data + ulong(row1) * ulong(hidden));
    device const uint4* w3_0 = reinterpret_cast<device const uint4*>(W3_data + ulong(row0) * ulong(hidden));
    device const uint4* w3_1 = reinterpret_cast<device const uint4*>(W3_data + ulong(row1) * ulong(hidden));
    device const half* s1_0  = W1_scales + ulong(row0) * ulong(num_groups);
    device const half* s1_1  = W1_scales + ulong(row1) * ulong(num_groups);
    device const half* s3_0  = W3_scales + ulong(row0) * ulong(num_groups);
    device const half* s3_1  = W3_scales + ulong(row1) * ulong(num_groups);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    int k16 = hidden >> 4;
    for (int j = int(lane); j < k16; j += 32) {
        uint4 a0 = w1_0[j], a1 = w1_1[j];
        uint4 b0 = w3_0[j], b1 = w3_1[j];
        int g = j >> 2;
        float sc_g0 = float(s1_0[g]), sc_g1 = float(s1_1[g]);
        float sc_u0 = float(s3_0[g]), sc_u1 = float(s3_1[g]);

        float4 x0 = float4(x_ptr[j * 4 + 0]);
        float4 x1 = float4(x_ptr[j * 4 + 1]);
        float4 x2 = float4(x_ptr[j * 4 + 2]);
        float4 x3 = float4(x_ptr[j * 4 + 3]);

        float dg0 = dot(float4(as_type<char4>(a0.x)), x0) + dot(float4(as_type<char4>(a0.y)), x1)
                  + dot(float4(as_type<char4>(a0.z)), x2) + dot(float4(as_type<char4>(a0.w)), x3);
        float dg1 = dot(float4(as_type<char4>(a1.x)), x0) + dot(float4(as_type<char4>(a1.y)), x1)
                  + dot(float4(as_type<char4>(a1.z)), x2) + dot(float4(as_type<char4>(a1.w)), x3);
        float du0 = dot(float4(as_type<char4>(b0.x)), x0) + dot(float4(as_type<char4>(b0.y)), x1)
                  + dot(float4(as_type<char4>(b0.z)), x2) + dot(float4(as_type<char4>(b0.w)), x3);
        float du1 = dot(float4(as_type<char4>(b1.x)), x0) + dot(float4(as_type<char4>(b1.y)), x1)
                  + dot(float4(as_type<char4>(b1.z)), x2) + dot(float4(as_type<char4>(b1.w)), x3);

        g0 = fma(sc_g0, dg0, g0);
        g1 = fma(sc_g1, dg1, g1);
        u0 = fma(sc_u0, du0, u0);
        u1 = fma(sc_u1, du1, u1);
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        Y[row0] = bfloat(silu_f32(g0) * u0);
        if (row0 + 1 < inter) Y[row0 + 1] = bfloat(silu_f32(g1) * u1);
    }
}

// Q4_G64 / Q4_G32 M=1 SwiGLU: 2 rows/sg x 2 sg/TG = 64 threads, 4 rows/TG (4 uint4 streams/sg!)
kernel void gemv_swiglu_q4_m1(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W1_data      [[buffer(1)]],
    device const half* W1_scales     [[buffer(2)]],
    device const half* W1_biases     [[buffer(3)]],
    device const uchar* W3_data      [[buffer(4)]],
    device const half* W3_scales     [[buffer(5)]],
    device const half* W3_biases     [[buffer(6)]],
    device bfloat* Y                 [[buffer(7)]],
    constant int& inter              [[buffer(8)]],
    constant int& hidden             [[buffer(9)]],
    constant int& group_shift        [[buffer(10)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row0 = int(tgid) * 4 + int(sg) * 2;
    if (row0 >= inter) return;
    int row1 = min(row0 + 1, inter - 1);

    int gshift32 = group_shift - 2;
    int num_groups = hidden >> (group_shift + 3);
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const uint4* w1_0 = reinterpret_cast<device const uint4*>(W1_data + ulong(row0) * ulong(hidden >> 1));
    device const uint4* w1_1 = reinterpret_cast<device const uint4*>(W1_data + ulong(row1) * ulong(hidden >> 1));
    device const uint4* w3_0 = reinterpret_cast<device const uint4*>(W3_data + ulong(row0) * ulong(hidden >> 1));
    device const uint4* w3_1 = reinterpret_cast<device const uint4*>(W3_data + ulong(row1) * ulong(hidden >> 1));
    device const half* s1_0  = W1_scales + ulong(row0) * ulong(num_groups);
    device const half* b1_0  = W1_biases + ulong(row0) * ulong(num_groups);
    device const half* s1_1  = W1_scales + ulong(row1) * ulong(num_groups);
    device const half* b1_1  = W1_biases + ulong(row1) * ulong(num_groups);
    device const half* s3_0  = W3_scales + ulong(row0) * ulong(num_groups);
    device const half* b3_0  = W3_biases + ulong(row0) * ulong(num_groups);
    device const half* s3_1  = W3_scales + ulong(row1) * ulong(num_groups);
    device const half* b3_1  = W3_biases + ulong(row1) * ulong(num_groups);

    float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_u0 = 0.0f, acc_u1 = 0.0f;
    int k32 = hidden >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 a0 = w1_0[j], a1 = w1_1[j];
        uint4 c0 = w3_0[j], c1 = w3_1[j];
        int g = j >> gshift32;
        float sg0 = float(s1_0[g]), bg0 = float(b1_0[g]);
        float sg1 = float(s1_1[g]), bg1 = float(b1_1[g]);
        float su0 = float(s3_0[g]), bu0 = float(b3_0[g]);
        float su1 = float(s3_1[g]), bu1 = float(b3_1[g]);

        float qg0 = 0.0f, qg1 = 0.0f, qu0 = 0.0f, qu1 = 0.0f, sx = 0.0f;
        device const bfloat4* xp = x_ptr + (j << 3);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float4 xa = float4(xp[u * 2]);
            float4 xb = float4(xp[u * 2 + 1]);
            float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
            float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
            float4 xs = xe + xo;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            qg0 += dot_u4x8_eo(a0[u], xe, xo);
            qg1 += dot_u4x8_eo(a1[u], xe, xo);
            qu0 += dot_u4x8_eo(c0[u], xe, xo);
            qu1 += dot_u4x8_eo(c1[u], xe, xo);
        }
        acc_g0 = fma(sg0, qg0, fma(bg0, sx, acc_g0));
        acc_g1 = fma(sg1, qg1, fma(bg1, sx, acc_g1));
        acc_u0 = fma(su0, qu0, fma(bu0, sx, acc_u0));
        acc_u1 = fma(su1, qu1, fma(bu1, sx, acc_u1));
    }
    acc_g0 = simd_sum(acc_g0); acc_u0 = simd_sum(acc_u0);
    acc_g1 = simd_sum(acc_g1); acc_u1 = simd_sum(acc_u1);
    if (lane == 0) {
        Y[row0] = bfloat(silu_f32(acc_g0) * acc_u0);
        if (row0 + 1 < inter) Y[row0 + 1] = bfloat(silu_f32(acc_g1) * acc_u1);
    }
}

// Q6_G64 M=1 SwiGLU: 1 row/sg x 4 sg/TG = 128 threads, 4 rows/TG (4 streams/sg: W1_q4/q2, W3_q4/q2!)
kernel void gemv_swiglu_q6_g64_m1(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W1_q4        [[buffer(1)]],
    device const uchar* W1_q2        [[buffer(2)]],
    device const half* W1_scales     [[buffer(3)]],
    device const half* W1_biases     [[buffer(4)]],
    device const uchar* W3_q4        [[buffer(5)]],
    device const uchar* W3_q2        [[buffer(6)]],
    device const half* W3_scales     [[buffer(7)]],
    device const half* W3_biases     [[buffer(8)]],
    device bfloat* Y                 [[buffer(9)]],
    constant int& inter              [[buffer(10)]],
    constant int& hidden             [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= inter) return;

    int num_groups = hidden >> 6;
    device const bfloat4*  x_ptr  = reinterpret_cast<device const bfloat4*>(X);
    device const uint4*    w1_q4  = reinterpret_cast<device const uint4*>(W1_q4 + ulong(row) * ulong(hidden >> 1));
    device const ushort4*  w1_q2  = reinterpret_cast<device const ushort4*>(W1_q2 + ulong(row) * ulong(hidden >> 2));
    device const half*     s1_ptr = W1_scales + ulong(row) * ulong(num_groups);
    device const half*     b1_ptr = W1_biases + ulong(row) * ulong(num_groups);
    device const uint4*    w3_q4  = reinterpret_cast<device const uint4*>(W3_q4 + ulong(row) * ulong(hidden >> 1));
    device const ushort4*  w3_q2  = reinterpret_cast<device const ushort4*>(W3_q2 + ulong(row) * ulong(hidden >> 2));
    device const half*     s3_ptr = W3_scales + ulong(row) * ulong(num_groups);
    device const half*     b3_ptr = W3_biases + ulong(row) * ulong(num_groups);

    float acc1 = 0.0f, acc3 = 0.0f;
    int k32 = hidden >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4   l1 = w1_q4[j], l3 = w3_q4[j];
        ushort4 h1 = w1_q2[j], h3 = w3_q2[j];
        int g = j >> 1;
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);

        float q1 = 0.0f, q3 = 0.0f, sx = 0.0f;
        device const bfloat4* xp = x_ptr + (j << 3);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float4 xa = float4(xp[u * 2]);
            float4 xb = float4(xp[u * 2 + 1]);
            float4 xe = float4(xa.x, xa.z, xb.x, xb.z);
            float4 xo = float4(xa.y, xa.w, xb.y, xb.w);
            float4 xs = xe + xo;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            q1 += dot_q6x8_eo(l1[u], h1[u], xe, xo);
            q3 += dot_q6x8_eo(l3[u], h3[u], xe, xo);
        }
        acc1 = fma(s1, q1, fma(b1, sx, acc1));
        acc3 = fma(s3, q3, fma(b3, sx, acc3));
    }
    acc1 = simd_sum(acc1);
    acc3 = simd_sum(acc3);
    if (lane == 0) {
        Y[row] = bfloat(silu_f32(acc1) * acc3);
    }
}

// ============================================================================
// Fused Quantized SwiGLU Up+Gate GEMV (Q8_G64, Q4_G64/Q4_G32, Q6_G64)
// Supports M = 1..8 reusing W1 and W3 ONCE in registers across all M tokens!
// Grid: (ceil(inter/4), 1, 1), TG: (128, 1, 1)
// ============================================================================

kernel void gemv_swiglu_q8_g64(
    device const bfloat* X           [[buffer(0)]],
    device const char* W1_data       [[buffer(1)]],
    device const half* W1_scales     [[buffer(2)]],
    device const char* W3_data       [[buffer(3)]],
    device const half* W3_scales     [[buffer(4)]],
    device bfloat* Y                 [[buffer(5)]],
    constant int& M                  [[buffer(6)]],
    constant int& inter              [[buffer(7)]],
    constant int& hidden             [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= inter) return;

    int num_groups = hidden >> 6;
    device const uint4* w1_ptr  = reinterpret_cast<device const uint4*>(W1_data + ulong(row) * ulong(hidden));
    device const half*  s1_ptr  = W1_scales + ulong(row) * ulong(num_groups);
    device const uint4* w3_ptr  = reinterpret_cast<device const uint4*>(W3_data + ulong(row) * ulong(hidden));
    device const half*  s3_ptr  = W3_scales + ulong(row) * ulong(num_groups);

    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc3[8] = {0,0,0,0,0,0,0,0};
    int k16 = hidden >> 4;
    for (int j = int(lane); j < k16; j += 32) {
        uint4 a = w1_ptr[j], c = w3_ptr[j];
        int g = j >> 2;
        float s1 = float(s1_ptr[g]), s3 = float(s3_ptr[g]);
        float4 a0 = float4(as_type<char4>(a.x)) * s1, a1 = float4(as_type<char4>(a.y)) * s1;
        float4 a2 = float4(as_type<char4>(a.z)) * s1, a3 = float4(as_type<char4>(a.w)) * s1;
        float4 c0 = float4(as_type<char4>(c.x)) * s3, c1 = float4(as_type<char4>(c.y)) * s3;
        float4 c2 = float4(as_type<char4>(c.z)) * s3, c3 = float4(as_type<char4>(c.w)) * s3;
        int xbase = j * 4;
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden)) + xbase;
            float4 x0 = float4(xm[0]), x1 = float4(xm[1]), x2 = float4(xm[2]), x3 = float4(xm[3]);
            acc1[m] += dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
            acc3[m] += dot(c0, x0) + dot(c1, x1) + dot(c2, x2) + dot(c3, x3);
        }
    }
    for (int m = 0; m < M; ++m) {
        float g_val = simd_sum(acc1[m]);
        float u_val = simd_sum(acc3[m]);
        if (lane == 0) Y[ulong(m) * ulong(inter) + ulong(row)] = bfloat(silu_f32(g_val) * u_val);
    }
}

kernel void gemv_swiglu_q4(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W1_data      [[buffer(1)]],
    device const half* W1_scales     [[buffer(2)]],
    device const half* W1_biases     [[buffer(3)]],
    device const uchar* W3_data      [[buffer(4)]],
    device const half* W3_scales     [[buffer(5)]],
    device const half* W3_biases     [[buffer(6)]],
    device bfloat* Y                 [[buffer(7)]],
    constant int& M                  [[buffer(8)]],
    constant int& inter              [[buffer(9)]],
    constant int& hidden             [[buffer(10)]],
    constant int& group_shift        [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= inter) return;

    int gshift32 = group_shift - 2;
    int num_groups = hidden >> (group_shift + 3);
    device const uint4* w1_ptr  = reinterpret_cast<device const uint4*>(W1_data + ulong(row) * ulong(hidden >> 1));
    device const half*  s1_ptr  = W1_scales + ulong(row) * ulong(num_groups);
    device const half*  b1_ptr  = W1_biases + ulong(row) * ulong(num_groups);
    device const uint4* w3_ptr  = reinterpret_cast<device const uint4*>(W3_data + ulong(row) * ulong(hidden >> 1));
    device const half*  s3_ptr  = W3_scales + ulong(row) * ulong(num_groups);
    device const half*  b3_ptr  = W3_biases + ulong(row) * ulong(num_groups);

    float acc1[4] = {0,0,0,0};
    float acc3[4] = {0,0,0,0};
    int k32 = hidden >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 p1 = w1_ptr[j], p3 = w3_ptr[j];
        int g = j >> gshift32;
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 u1 = as_type<uchar4>(p1[u]);
            uchar4 u3 = as_type<uchar4>(p3[u]);
            float4 w1e = float4(u1 & uchar4(0x0Fu)) * s1 + b1, w1o = float4(u1 >> uchar4(4u)) * s1 + b1;
            float4 w3e = float4(u3 & uchar4(0x0Fu)) * s3 + b3, w3o = float4(u3 >> uchar4(4u)) * s3 + b3;
            float4 a0 = float4(w1e.x, w1o.x, w1e.y, w1o.y), a1 = float4(w1e.z, w1o.z, w1e.w, w1o.w);
            float4 c0 = float4(w3e.x, w3o.x, w3e.y, w3o.y), c1 = float4(w3e.z, w3o.z, w3e.w, w3o.w);
            int xoff = (j << 3) + u * 2;
            for (int m = 0; m < M; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden)) + xoff;
                float4 x0 = float4(xm[0]), x1 = float4(xm[1]);
                acc1[m] += dot(a0, x0) + dot(a1, x1);
                acc3[m] += dot(c0, x0) + dot(c1, x1);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float g_val = simd_sum(acc1[m]);
        float u_val = simd_sum(acc3[m]);
        if (lane == 0) Y[ulong(m) * ulong(inter) + ulong(row)] = bfloat(silu_f32(g_val) * u_val);
    }
}

kernel void gemv_swiglu_q6_g64(
    device const bfloat* X           [[buffer(0)]],
    device const uchar* W1_q4        [[buffer(1)]],
    device const uchar* W1_q2        [[buffer(2)]],
    device const half* W1_scales     [[buffer(3)]],
    device const half* W1_biases     [[buffer(4)]],
    device const uchar* W3_q4        [[buffer(5)]],
    device const uchar* W3_q2        [[buffer(6)]],
    device const half* W3_scales     [[buffer(7)]],
    device const half* W3_biases     [[buffer(8)]],
    device bfloat* Y                 [[buffer(9)]],
    constant int& M                  [[buffer(10)]],
    constant int& inter              [[buffer(11)]],
    constant int& hidden             [[buffer(12)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= inter) return;

    int num_groups = hidden >> 6;
    device const uint4*   w1_q4  = reinterpret_cast<device const uint4*>(W1_q4 + ulong(row) * ulong(hidden >> 1));
    device const ushort4* w1_q2  = reinterpret_cast<device const ushort4*>(W1_q2 + ulong(row) * ulong(hidden >> 2));
    device const half*    s1_ptr = W1_scales + ulong(row) * ulong(num_groups);
    device const half*    b1_ptr = W1_biases + ulong(row) * ulong(num_groups);
    device const uint4*   w3_q4  = reinterpret_cast<device const uint4*>(W3_q4 + ulong(row) * ulong(hidden >> 1));
    device const ushort4* w3_q2  = reinterpret_cast<device const ushort4*>(W3_q2 + ulong(row) * ulong(hidden >> 2));
    device const half*    s3_ptr = W3_scales + ulong(row) * ulong(num_groups);
    device const half*    b3_ptr = W3_biases + ulong(row) * ulong(num_groups);

    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc3[8] = {0,0,0,0,0,0,0,0};
    int k32 = hidden >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 l1 = w1_q4[j], l3 = w3_q4[j];
        ushort4 h1 = w1_q2[j], h3 = w3_q2[j];
        int g = j >> 1;
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 u1 = as_type<uchar4>(l1[u]); uint hh1 = uint(h1[u]);
            uchar4 h1e = uchar4(uchar(hh1 & 0x3u), uchar((hh1 >> 4) & 0x3u), uchar((hh1 >> 8) & 0x3u), uchar((hh1 >> 12) & 0x3u)) << uchar4(4u);
            uchar4 h1o = uchar4(uchar((hh1 >> 2) & 0x3u), uchar((hh1 >> 6) & 0x3u), uchar((hh1 >> 10) & 0x3u), uchar((hh1 >> 14) & 0x3u)) << uchar4(4u);
            float4 w1e = float4((u1 & uchar4(0x0Fu)) | h1e) * s1 + b1;
            float4 w1o = float4((u1 >> uchar4(4u)) | h1o) * s1 + b1;

            uchar4 u3 = as_type<uchar4>(l3[u]); uint hh3 = uint(h3[u]);
            uchar4 h3e = uchar4(uchar(hh3 & 0x3u), uchar((hh3 >> 4) & 0x3u), uchar((hh3 >> 8) & 0x3u), uchar((hh3 >> 12) & 0x3u)) << uchar4(4u);
            uchar4 h3o = uchar4(uchar((hh3 >> 2) & 0x3u), uchar((hh3 >> 6) & 0x3u), uchar((hh3 >> 10) & 0x3u), uchar((hh3 >> 14) & 0x3u)) << uchar4(4u);
            float4 w3e = float4((u3 & uchar4(0x0Fu)) | h3e) * s3 + b3;
            float4 w3o = float4((u3 >> uchar4(4u)) | h3o) * s3 + b3;

            float4 a0 = float4(w1e.x, w1o.x, w1e.y, w1o.y), a1 = float4(w1e.z, w1o.z, w1e.w, w1o.w);
            float4 c0 = float4(w3e.x, w3o.x, w3e.y, w3o.y), c1 = float4(w3e.z, w3o.z, w3e.w, w3o.w);
            int xoff = (j << 3) + u * 2;
            for (int m = 0; m < M; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden)) + xoff;
                float4 x0 = float4(xm[0]), x1 = float4(xm[1]);
                acc1[m] += dot(a0, x0) + dot(a1, x1);
                acc3[m] += dot(c0, x0) + dot(c1, x1);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float g_val = simd_sum(acc1[m]);
        float u_val = simd_sum(acc3[m]);
        if (lane == 0) Y[ulong(m) * ulong(inter) + ulong(row)] = bfloat(silu_f32(g_val) * u_val);
    }
}
