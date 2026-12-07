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

// Q8_G64: Small-M (1..4) — 2 rows/sg, 4 sg/TG = 8 rows/TG, pure scalar regs (zero spills!),
// bit-identical FMA order to gemv_q8_g64_m1_impl!
template <typename OutT>
inline void gemv_q8_g64_smallm_impl(
    device const bfloat* X,
    device const char* W_data,
    device const half* W_scales,
    device OutT* Y,
    int M, int N, int K,
    uint tgid, uint lane, uint sg)
{
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;
    int row1 = has_r1 ? (row0 + 1) : row0;

    int num_groups = K >> 6;
    device const uint4* w0_ptr = reinterpret_cast<device const uint4*>(W_data + ulong(row0) * ulong(K));
    device const uint4* w1_ptr = reinterpret_cast<device const uint4*>(W_data + ulong(row1) * ulong(K));
    device const half* s0_ptr  = W_scales + ulong(row0) * ulong(num_groups);
    device const half* s1_ptr  = W_scales + ulong(row1) * ulong(num_groups);

    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(K));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(K));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(K));

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    int k16 = K >> 4;
    for (int j = int(lane); j < k16; j += 32) {
        uint4 w0 = w0_ptr[j];
        uint4 w1 = w1_ptr[j];
        int g = j >> 2;
        float sc0 = float(s0_ptr[g]);
        float sc1 = float(s1_ptr[g]);
        float4 q00 = float4(as_type<char4>(w0.x)), q01 = float4(as_type<char4>(w0.y));
        float4 q02 = float4(as_type<char4>(w0.z)), q03 = float4(as_type<char4>(w0.w));
        float4 q10 = float4(as_type<char4>(w1.x)), q11 = float4(as_type<char4>(w1.y));
        float4 q12 = float4(as_type<char4>(w1.z)), q13 = float4(as_type<char4>(w1.w));
        int xb = j * 4;
        {
            float4 x0 = float4(xm0[xb]), x1 = float4(xm0[xb + 1]), x2 = float4(xm0[xb + 2]), x3 = float4(xm0[xb + 3]);
            a00 = fma(sc0, dot(q00, x0) + dot(q01, x1) + dot(q02, x2) + dot(q03, x3), a00);
            a10 = fma(sc1, dot(q10, x0) + dot(q11, x1) + dot(q12, x2) + dot(q13, x3), a10);
        }
        if (M > 1) {
            float4 x0 = float4(xm1[xb]), x1 = float4(xm1[xb + 1]), x2 = float4(xm1[xb + 2]), x3 = float4(xm1[xb + 3]);
            a01 = fma(sc0, dot(q00, x0) + dot(q01, x1) + dot(q02, x2) + dot(q03, x3), a01);
            a11 = fma(sc1, dot(q10, x0) + dot(q11, x1) + dot(q12, x2) + dot(q13, x3), a11);
        }
        if (M > 2) {
            float4 x0 = float4(xm2[xb]), x1 = float4(xm2[xb + 1]), x2 = float4(xm2[xb + 2]), x3 = float4(xm2[xb + 3]);
            a02 = fma(sc0, dot(q00, x0) + dot(q01, x1) + dot(q02, x2) + dot(q03, x3), a02);
            a12 = fma(sc1, dot(q10, x0) + dot(q11, x1) + dot(q12, x2) + dot(q13, x3), a12);
        }
        if (M > 3) {
            float4 x0 = float4(xm3[xb]), x1 = float4(xm3[xb + 1]), x2 = float4(xm3[xb + 2]), x3 = float4(xm3[xb + 3]);
            a03 = fma(sc0, dot(q00, x0) + dot(q01, x1) + dot(q02, x2) + dot(q03, x3), a03);
            a13 = fma(sc1, dot(q10, x0) + dot(q11, x1) + dot(q12, x2) + dot(q13, x3), a13);
        }
    }
    a00 = simd_sum(a00); a10 = simd_sum(a10);
    if (lane == 0) { Y[row0] = OutT(a00); if (has_r1) Y[row1] = OutT(a10); }
    if (M > 1) {
        a01 = simd_sum(a01); a11 = simd_sum(a11);
        if (lane == 0) { Y[ulong(N) + ulong(row0)] = OutT(a01); if (has_r1) Y[ulong(N) + ulong(row1)] = OutT(a11); }
    }
    if (M > 2) {
        a02 = simd_sum(a02); a12 = simd_sum(a12);
        if (lane == 0) { Y[2ul * ulong(N) + ulong(row0)] = OutT(a02); if (has_r1) Y[2ul * ulong(N) + ulong(row1)] = OutT(a12); }
    }
    if (M > 3) {
        a03 = simd_sum(a03); a13 = simd_sum(a13);
        if (lane == 0) { Y[3ul * ulong(N) + ulong(row0)] = OutT(a03); if (has_r1) Y[3ul * ulong(N) + ulong(row1)] = OutT(a13); }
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
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;
    int row1 = has_r1 ? (row0 + 1) : row0;

    int gshift32 = group_shift - 2;
    int num_groups = K >> (group_shift + 3);
    device const uint4* w0_ptr = reinterpret_cast<device const uint4*>(W_data + ulong(row0) * ulong(K >> 1));
    device const uint4* w1_ptr = reinterpret_cast<device const uint4*>(W_data + ulong(row1) * ulong(K >> 1));
    device const half* s0_ptr  = W_scales + ulong(row0) * ulong(num_groups);
    device const half* b0_ptr  = W_biases + ulong(row0) * ulong(num_groups);
    device const half* s1_ptr  = W_scales + ulong(row1) * ulong(num_groups);
    device const half* b1_ptr  = W_biases + ulong(row1) * ulong(num_groups);

    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(K));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(K));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(K));

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    int k32 = K >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 p0 = w0_ptr[j];
        uint4 p1 = w1_ptr[j];
        int g = j >> gshift32;
        float sc0 = float(s0_ptr[g]), bi0 = float(b0_ptr[g]);
        float sc1 = float(s1_ptr[g]), bi1 = float(b1_ptr[g]);

        float q00 = 0.0f, q01 = 0.0f, q02 = 0.0f, q03 = 0.0f;
        float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 u0 = as_type<uchar4>(p0[u]);
            uchar4 u1 = as_type<uchar4>(p1[u]);
            float4 q0e = float4(u0 & uchar4(0x0Fu)), q0o = float4(u0 >> uchar4(4u));
            float4 q1e = float4(u1 & uchar4(0x0Fu)), q1o = float4(u1 >> uchar4(4u));
            int xo_idx = (j << 3) + u * 2;
            {
                float4 xa = float4(xm0[xo_idx]), xb = float4(xm0[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx0 += (xs.x + xs.y) + (xs.z + xs.w);
                q00 += dot(q0e, xe) + dot(q0o, xo);
                q10 += dot(q1e, xe) + dot(q1o, xo);
            }
            if (M > 1) {
                float4 xa = float4(xm1[xo_idx]), xb = float4(xm1[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx1 += (xs.x + xs.y) + (xs.z + xs.w);
                q01 += dot(q0e, xe) + dot(q0o, xo);
                q11 += dot(q1e, xe) + dot(q1o, xo);
            }
            if (M > 2) {
                float4 xa = float4(xm2[xo_idx]), xb = float4(xm2[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx2 += (xs.x + xs.y) + (xs.z + xs.w);
                q02 += dot(q0e, xe) + dot(q0o, xo);
                q12 += dot(q1e, xe) + dot(q1o, xo);
            }
            if (M > 3) {
                float4 xa = float4(xm3[xo_idx]), xb = float4(xm3[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx3 += (xs.x + xs.y) + (xs.z + xs.w);
                q03 += dot(q0e, xe) + dot(q0o, xo);
                q13 += dot(q1e, xe) + dot(q1o, xo);
            }
        }
        a00 = fma(sc0, q00, fma(bi0, sx0, a00));
        a10 = fma(sc1, q10, fma(bi1, sx0, a10));
        if (M > 1) { a01 = fma(sc0, q01, fma(bi0, sx1, a01)); a11 = fma(sc1, q11, fma(bi1, sx1, a11)); }
        if (M > 2) { a02 = fma(sc0, q02, fma(bi0, sx2, a02)); a12 = fma(sc1, q12, fma(bi1, sx2, a12)); }
        if (M > 3) { a03 = fma(sc0, q03, fma(bi0, sx3, a03)); a13 = fma(sc1, q13, fma(bi1, sx3, a13)); }
    }
    a00 = simd_sum(a00); a10 = simd_sum(a10);
    if (lane == 0) { Y[row0] = OutT(a00); if (has_r1) Y[row1] = OutT(a10); }
    if (M > 1) {
        a01 = simd_sum(a01); a11 = simd_sum(a11);
        if (lane == 0) { Y[ulong(N) + ulong(row0)] = OutT(a01); if (has_r1) Y[ulong(N) + ulong(row1)] = OutT(a11); }
    }
    if (M > 2) {
        a02 = simd_sum(a02); a12 = simd_sum(a12);
        if (lane == 0) { Y[2ul * ulong(N) + ulong(row0)] = OutT(a02); if (has_r1) Y[2ul * ulong(N) + ulong(row1)] = OutT(a12); }
    }
    if (M > 3) {
        a03 = simd_sum(a03); a13 = simd_sum(a13);
        if (lane == 0) { Y[3ul * ulong(N) + ulong(row0)] = OutT(a03); if (has_r1) Y[3ul * ulong(N) + ulong(row1)] = OutT(a13); }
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

// Q6_G64: Small-M (1..4) — pure scalar regs (zero spills!), bit-identical to gemv_q6_g64_m1_impl!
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

    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(K));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(K));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k32 = K >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 low = q4_ptr[j];
        ushort4 hi = q2_ptr[j];
        int g = j >> 1;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        float qx0 = 0.0f, qx1 = 0.0f, qx2 = 0.0f, qx3 = 0.0f;
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 b = as_type<uchar4>(low[u]);
            uint h = uint(hi[u]);
            uchar4 he = uchar4(uchar(h & 0x3u), uchar((h >> 4) & 0x3u), uchar((h >> 8) & 0x3u), uchar((h >> 12) & 0x3u)) << uchar4(4u);
            uchar4 ho = uchar4(uchar((h >> 2) & 0x3u), uchar((h >> 6) & 0x3u), uchar((h >> 10) & 0x3u), uchar((h >> 14) & 0x3u)) << uchar4(4u);
            float4 qe = float4((b & uchar4(0x0Fu)) | he);
            float4 qo = float4((b >> uchar4(4u)) | ho);
            int xo_idx = (j << 3) + u * 2;
            {
                float4 xa = float4(xm0[xo_idx]), xb = float4(xm0[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx0 += (xs.x + xs.y) + (xs.z + xs.w);
                qx0 += dot(qe, xe) + dot(qo, xo);
            }
            if (M > 1) {
                float4 xa = float4(xm1[xo_idx]), xb = float4(xm1[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx1 += (xs.x + xs.y) + (xs.z + xs.w);
                qx1 += dot(qe, xe) + dot(qo, xo);
            }
            if (M > 2) {
                float4 xa = float4(xm2[xo_idx]), xb = float4(xm2[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx2 += (xs.x + xs.y) + (xs.z + xs.w);
                qx2 += dot(qe, xe) + dot(qo, xo);
            }
            if (M > 3) {
                float4 xa = float4(xm3[xo_idx]), xb = float4(xm3[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx3 += (xs.x + xs.y) + (xs.z + xs.w);
                qx3 += dot(qe, xe) + dot(qo, xo);
            }
        }
        a0 = fma(sc, qx0, fma(bi, sx0, a0));
        if (M > 1) a1 = fma(sc, qx1, fma(bi, sx1, a1));
        if (M > 2) a2 = fma(sc, qx2, fma(bi, sx2, a2));
        if (M > 3) a3 = fma(sc, qx3, fma(bi, sx3, a3));
    }
    a0 = simd_sum(a0); if (lane == 0) Y[row] = OutT(a0);
    if (M > 1) { a1 = simd_sum(a1); if (lane == 0) Y[ulong(N) + ulong(row)] = OutT(a1); }
    if (M > 2) { a2 = simd_sum(a2); if (lane == 0) Y[2ul * ulong(N) + ulong(row)] = OutT(a2); }
    if (M > 3) { a3 = simd_sum(a3); if (lane == 0) Y[3ul * ulong(N) + ulong(row)] = OutT(a3); }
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

    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(hidden));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(hidden));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(hidden));

    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    int k16 = hidden >> 4;
    for (int j = int(lane); j < k16; j += 32) {
        uint4 a = w1_ptr[j], c = w3_ptr[j];
        int g = j >> 2;
        float s1 = float(s1_ptr[g]), s3 = float(s3_ptr[g]);
        float4 qa0 = float4(as_type<char4>(a.x)), qa1 = float4(as_type<char4>(a.y));
        float4 qa2 = float4(as_type<char4>(a.z)), qa3 = float4(as_type<char4>(a.w));
        float4 qc0 = float4(as_type<char4>(c.x)), qc1 = float4(as_type<char4>(c.y));
        float4 qc2 = float4(as_type<char4>(c.z)), qc3 = float4(as_type<char4>(c.w));
        int xb = j * 4;
        {
            float4 x0 = float4(xm0[xb]), x1 = float4(xm0[xb + 1]), x2 = float4(xm0[xb + 2]), x3 = float4(xm0[xb + 3]);
            a10 = fma(s1, dot(qa0, x0) + dot(qa1, x1) + dot(qa2, x2) + dot(qa3, x3), a10);
            a30 = fma(s3, dot(qc0, x0) + dot(qc1, x1) + dot(qc2, x2) + dot(qc3, x3), a30);
        }
        if (M > 1) {
            float4 x0 = float4(xm1[xb]), x1 = float4(xm1[xb + 1]), x2 = float4(xm1[xb + 2]), x3 = float4(xm1[xb + 3]);
            a11 = fma(s1, dot(qa0, x0) + dot(qa1, x1) + dot(qa2, x2) + dot(qa3, x3), a11);
            a31 = fma(s3, dot(qc0, x0) + dot(qc1, x1) + dot(qc2, x2) + dot(qc3, x3), a31);
        }
        if (M > 2) {
            float4 x0 = float4(xm2[xb]), x1 = float4(xm2[xb + 1]), x2 = float4(xm2[xb + 2]), x3 = float4(xm2[xb + 3]);
            a12 = fma(s1, dot(qa0, x0) + dot(qa1, x1) + dot(qa2, x2) + dot(qa3, x3), a12);
            a32 = fma(s3, dot(qc0, x0) + dot(qc1, x1) + dot(qc2, x2) + dot(qc3, x3), a32);
        }
        if (M > 3) {
            float4 x0 = float4(xm3[xb]), x1 = float4(xm3[xb + 1]), x2 = float4(xm3[xb + 2]), x3 = float4(xm3[xb + 3]);
            a13 = fma(s1, dot(qa0, x0) + dot(qa1, x1) + dot(qa2, x2) + dot(qa3, x3), a13);
            a33 = fma(s3, dot(qc0, x0) + dot(qc1, x1) + dot(qc2, x2) + dot(qc3, x3), a33);
        }
    }
    { float g = simd_sum(a10), u = simd_sum(a30); if (lane == 0) Y[row] = bfloat(silu_f32(g) * u); }
    if (M > 1) { float g = simd_sum(a11), u = simd_sum(a31); if (lane == 0) Y[ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
    if (M > 2) { float g = simd_sum(a12), u = simd_sum(a32); if (lane == 0) Y[2ul * ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
    if (M > 3) { float g = simd_sum(a13), u = simd_sum(a33); if (lane == 0) Y[3ul * ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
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

    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(hidden));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(hidden));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(hidden));

    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    int k32 = hidden >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 p1 = w1_ptr[j], p3 = w3_ptr[j];
        int g = j >> gshift32;
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);
        float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
        float q30 = 0.0f, q31 = 0.0f, q32 = 0.0f, q33 = 0.0f;
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 u1 = as_type<uchar4>(p1[u]);
            uchar4 u3 = as_type<uchar4>(p3[u]);
            float4 q1e = float4(u1 & uchar4(0x0Fu)), q1o = float4(u1 >> uchar4(4u));
            float4 q3e = float4(u3 & uchar4(0x0Fu)), q3o = float4(u3 >> uchar4(4u));
            int xo_idx = (j << 3) + u * 2;
            {
                float4 xa = float4(xm0[xo_idx]), xb = float4(xm0[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx0 += (xs.x + xs.y) + (xs.z + xs.w);
                q10 += dot(q1e, xe) + dot(q1o, xo);
                q30 += dot(q3e, xe) + dot(q3o, xo);
            }
            if (M > 1) {
                float4 xa = float4(xm1[xo_idx]), xb = float4(xm1[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx1 += (xs.x + xs.y) + (xs.z + xs.w);
                q11 += dot(q1e, xe) + dot(q1o, xo);
                q31 += dot(q3e, xe) + dot(q3o, xo);
            }
            if (M > 2) {
                float4 xa = float4(xm2[xo_idx]), xb = float4(xm2[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx2 += (xs.x + xs.y) + (xs.z + xs.w);
                q12 += dot(q1e, xe) + dot(q1o, xo);
                q32 += dot(q3e, xe) + dot(q3o, xo);
            }
            if (M > 3) {
                float4 xa = float4(xm3[xo_idx]), xb = float4(xm3[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx3 += (xs.x + xs.y) + (xs.z + xs.w);
                q13 += dot(q1e, xe) + dot(q1o, xo);
                q33 += dot(q3e, xe) + dot(q3o, xo);
            }
        }
        a10 = fma(s1, q10, fma(b1, sx0, a10)); a30 = fma(s3, q30, fma(b3, sx0, a30));
        if (M > 1) { a11 = fma(s1, q11, fma(b1, sx1, a11)); a31 = fma(s3, q31, fma(b3, sx1, a31)); }
        if (M > 2) { a12 = fma(s1, q12, fma(b1, sx2, a12)); a32 = fma(s3, q32, fma(b3, sx2, a32)); }
        if (M > 3) { a13 = fma(s1, q13, fma(b1, sx3, a13)); a33 = fma(s3, q33, fma(b3, sx3, a33)); }
    }
    { float g = simd_sum(a10), u = simd_sum(a30); if (lane == 0) Y[row] = bfloat(silu_f32(g) * u); }
    if (M > 1) { float g = simd_sum(a11), u = simd_sum(a31); if (lane == 0) Y[ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
    if (M > 2) { float g = simd_sum(a12), u = simd_sum(a32); if (lane == 0) Y[2ul * ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
    if (M > 3) { float g = simd_sum(a13), u = simd_sum(a33); if (lane == 0) Y[3ul * ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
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

    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(hidden));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(hidden));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(hidden));

    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    int k32 = hidden >> 5;
    for (int j = int(lane); j < k32; j += 32) {
        uint4 l1 = w1_q4[j], l3 = w3_q4[j];
        ushort4 h1 = w1_q2[j], h3 = w3_q2[j];
        int g = j >> 1;
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);
        float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
        float q30 = 0.0f, q31 = 0.0f, q32 = 0.0f, q33 = 0.0f;
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uchar4 u1 = as_type<uchar4>(l1[u]); uint hh1 = uint(h1[u]);
            uchar4 h1e = uchar4(uchar(hh1 & 0x3u), uchar((hh1 >> 4) & 0x3u), uchar((hh1 >> 8) & 0x3u), uchar((hh1 >> 12) & 0x3u)) << uchar4(4u);
            uchar4 h1o = uchar4(uchar((hh1 >> 2) & 0x3u), uchar((hh1 >> 6) & 0x3u), uchar((hh1 >> 10) & 0x3u), uchar((hh1 >> 14) & 0x3u)) << uchar4(4u);
            float4 q1e = float4((u1 & uchar4(0x0Fu)) | h1e), q1o = float4((u1 >> uchar4(4u)) | h1o);

            uchar4 u3 = as_type<uchar4>(l3[u]); uint hh3 = uint(h3[u]);
            uchar4 h3e = uchar4(uchar(hh3 & 0x3u), uchar((hh3 >> 4) & 0x3u), uchar((hh3 >> 8) & 0x3u), uchar((hh3 >> 12) & 0x3u)) << uchar4(4u);
            uchar4 h3o = uchar4(uchar((hh3 >> 2) & 0x3u), uchar((hh3 >> 6) & 0x3u), uchar((hh3 >> 10) & 0x3u), uchar((hh3 >> 14) & 0x3u)) << uchar4(4u);
            float4 q3e = float4((u3 & uchar4(0x0Fu)) | h3e), q3o = float4((u3 >> uchar4(4u)) | h3o);

            int xo_idx = (j << 3) + u * 2;
            {
                float4 xa = float4(xm0[xo_idx]), xb = float4(xm0[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx0 += (xs.x + xs.y) + (xs.z + xs.w);
                q10 += dot(q1e, xe) + dot(q1o, xo);
                q30 += dot(q3e, xe) + dot(q3o, xo);
            }
            if (M > 1) {
                float4 xa = float4(xm1[xo_idx]), xb = float4(xm1[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx1 += (xs.x + xs.y) + (xs.z + xs.w);
                q11 += dot(q1e, xe) + dot(q1o, xo);
                q31 += dot(q3e, xe) + dot(q3o, xo);
            }
            if (M > 2) {
                float4 xa = float4(xm2[xo_idx]), xb = float4(xm2[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx2 += (xs.x + xs.y) + (xs.z + xs.w);
                q12 += dot(q1e, xe) + dot(q1o, xo);
                q32 += dot(q3e, xe) + dot(q3o, xo);
            }
            if (M > 3) {
                float4 xa = float4(xm3[xo_idx]), xb = float4(xm3[xo_idx + 1]);
                float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                float4 xs = xe + xo; sx3 += (xs.x + xs.y) + (xs.z + xs.w);
                q13 += dot(q1e, xe) + dot(q1o, xo);
                q33 += dot(q3e, xe) + dot(q3o, xo);
            }
        }
        a10 = fma(s1, q10, fma(b1, sx0, a10)); a30 = fma(s3, q30, fma(b3, sx0, a30));
        if (M > 1) { a11 = fma(s1, q11, fma(b1, sx1, a11)); a31 = fma(s3, q31, fma(b3, sx1, a31)); }
        if (M > 2) { a12 = fma(s1, q12, fma(b1, sx2, a12)); a32 = fma(s3, q32, fma(b3, sx2, a32)); }
        if (M > 3) { a13 = fma(s1, q13, fma(b1, sx3, a13)); a33 = fma(s3, q33, fma(b3, sx3, a33)); }
    }
    { float g = simd_sum(a10), u = simd_sum(a30); if (lane == 0) Y[row] = bfloat(silu_f32(g) * u); }
    if (M > 1) { float g = simd_sum(a11), u = simd_sum(a31); if (lane == 0) Y[ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
    if (M > 2) { float g = simd_sum(a12), u = simd_sum(a32); if (lane == 0) Y[2ul * ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
    if (M > 3) { float g = simd_sum(a13), u = simd_sum(a33); if (lane == 0) Y[3ul * ulong(inter) + ulong(row)] = bfloat(silu_f32(g) * u); }
}
