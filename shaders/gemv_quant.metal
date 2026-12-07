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
// Q8_G64: M = 1 (2 rows/sg, 8 rows/TG)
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
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;
    int row1 = has_r1 ? (row0 + 1) : row0;

    int num_groups = K >> 6;
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const char4* w0_ptr  = reinterpret_cast<device const char4*>(W_data + ulong(row0) * ulong(K));
    device const char4* w1_ptr  = reinterpret_cast<device const char4*>(W_data + ulong(row1) * ulong(K));
    device const half*  s0_ptr  = W_scales + ulong(row0) * ulong(num_groups);
    device const half*  s1_ptr  = W_scales + ulong(row1) * ulong(num_groups);

    float acc0 = 0.0f, acc1 = 0.0f;
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        float4 x0 = float4(x_ptr[j * 2]);
        float4 x1 = float4(x_ptr[j * 2 + 1]);
        int g = j >> 3;
        acc0 += float(s0_ptr[g]) * dot_i8x8(w0_ptr[j * 2], w0_ptr[j * 2 + 1], x0, x1);
        if (has_r1) {
            acc1 += float(s1_ptr[g]) * dot_i8x8(w1_ptr[j * 2], w1_ptr[j * 2 + 1], x0, x1);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y[row0] = OutT(acc0);
        if (has_r1) Y[row0 + 1] = OutT(acc1);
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

// Q8_G64: Small-M (1..8)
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> 6;
    device const char4* w_ptr = reinterpret_cast<device const char4*>(W_data + ulong(row) * ulong(K));
    device const half* s_ptr  = W_scales + ulong(row) * ulong(num_groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        char4 q0 = w_ptr[j * 2];
        char4 q1 = w_ptr[j * 2 + 1];
        float sc = float(s_ptr[j >> 3]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            acc[m] += sc * dot_i8x8(q0, q1, float4(xm[j * 2]), float4(xm[j * 2 + 1]));
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = bfloat(s);
    }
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> 6;
    device const char4* w_ptr = reinterpret_cast<device const char4*>(W_data + ulong(row) * ulong(K));
    device const half* s_ptr  = W_scales + ulong(row) * ulong(num_groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        char4 q0 = w_ptr[j * 2];
        char4 q1 = w_ptr[j * 2 + 1];
        float sc = float(s_ptr[j >> 3]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            acc[m] += sc * dot_i8x8(q0, q1, float4(xm[j * 2]), float4(xm[j * 2 + 1]));
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = s;
    }
}

// ----------------------------------------------------------------------------
// Q4_G64 / Q4_G32: M = 1 (2 rows/sg, 8 rows/TG)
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
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;
    int row1 = has_r1 ? (row0 + 1) : row0;

    int num_groups = K >> (group_shift + 3);
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const uint* w0_ptr   = reinterpret_cast<device const uint*>(W_data + ulong(row0) * ulong(K >> 1));
    device const uint* w1_ptr   = reinterpret_cast<device const uint*>(W_data + ulong(row1) * ulong(K >> 1));
    device const half* s0_ptr   = W_scales + ulong(row0) * ulong(num_groups);
    device const half* b0_ptr   = W_biases + ulong(row0) * ulong(num_groups);
    device const half* s1_ptr   = W_scales + ulong(row1) * ulong(num_groups);
    device const half* b1_ptr   = W_biases + ulong(row1) * ulong(num_groups);

    float acc0 = 0.0f, acc1 = 0.0f;
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        float4 x0 = float4(x_ptr[j * 2]);
        float4 x1 = float4(x_ptr[j * 2 + 1]);
        float sx = sum8(x0, x1);
        int g = j >> group_shift;
        acc0 += float(s0_ptr[g]) * dot_u4x8(w0_ptr[j], x0, x1) + float(b0_ptr[g]) * sx;
        if (has_r1) {
            acc1 += float(s1_ptr[g]) * dot_u4x8(w1_ptr[j], x0, x1) + float(b1_ptr[g]) * sx;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y[row0] = OutT(acc0);
        if (has_r1) Y[row0 + 1] = OutT(acc1);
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

// Q4_G64 / Q4_G32: Small-M (1..8)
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> (group_shift + 3);
    device const uint* w_ptr = reinterpret_cast<device const uint*>(W_data + ulong(row) * ulong(K >> 1));
    device const half* s_ptr = W_scales + ulong(row) * ulong(num_groups);
    device const half* b_ptr = W_biases + ulong(row) * ulong(num_groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        uint packed = w_ptr[j];
        int g = j >> group_shift;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            acc[m] += sc * dot_u4x8(packed, x0, x1) + bi * sum8(x0, x1);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = bfloat(s);
    }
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> (group_shift + 3);
    device const uint* w_ptr = reinterpret_cast<device const uint*>(W_data + ulong(row) * ulong(K >> 1));
    device const half* s_ptr = W_scales + ulong(row) * ulong(num_groups);
    device const half* b_ptr = W_biases + ulong(row) * ulong(num_groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        uint packed = w_ptr[j];
        int g = j >> group_shift;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            acc[m] += sc * dot_u4x8(packed, x0, x1) + bi * sum8(x0, x1);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = s;
    }
}

// ----------------------------------------------------------------------------
// Q6_G64: M = 1 (2 rows/sg, 8 rows/TG)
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
    bool has_r1 = (row0 + 1) < N;
    int row1 = has_r1 ? (row0 + 1) : row0;

    int num_groups = K >> 6;
    device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
    device const uint*   q4_0   = reinterpret_cast<device const uint*>(W_q4 + ulong(row0) * ulong(K >> 1));
    device const ushort* q2_0   = reinterpret_cast<device const ushort*>(W_q2 + ulong(row0) * ulong(K >> 2));
    device const half*   s0_ptr = W_scales + ulong(row0) * ulong(num_groups);
    device const half*   b0_ptr = W_biases + ulong(row0) * ulong(num_groups);
    device const uint*   q4_1   = reinterpret_cast<device const uint*>(W_q4 + ulong(row1) * ulong(K >> 1));
    device const ushort* q2_1   = reinterpret_cast<device const ushort*>(W_q2 + ulong(row1) * ulong(K >> 2));
    device const half*   s1_ptr = W_scales + ulong(row1) * ulong(num_groups);
    device const half*   b1_ptr = W_biases + ulong(row1) * ulong(num_groups);

    float acc0 = 0.0f, acc1 = 0.0f;
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        float4 x0 = float4(x_ptr[j * 2]);
        float4 x1 = float4(x_ptr[j * 2 + 1]);
        float sx = sum8(x0, x1);
        int g = j >> 3;
        acc0 += float(s0_ptr[g]) * dot_q6x8(q4_0[j], q2_0[j], x0, x1) + float(b0_ptr[g]) * sx;
        if (has_r1) {
            acc1 += float(s1_ptr[g]) * dot_q6x8(q4_1[j], q2_1[j], x0, x1) + float(b1_ptr[g]) * sx;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y[row0] = OutT(acc0);
        if (has_r1) Y[row0 + 1] = OutT(acc1);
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

// Q6_G64: Small-M (1..8)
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> 6;
    device const uint* q4_ptr   = reinterpret_cast<device const uint*>(W_q4 + ulong(row) * ulong(K >> 1));
    device const ushort* q2_ptr = reinterpret_cast<device const ushort*>(W_q2 + ulong(row) * ulong(K >> 2));
    device const half* s_ptr    = W_scales + ulong(row) * ulong(num_groups);
    device const half* b_ptr    = W_biases + ulong(row) * ulong(num_groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        uint low4  = q4_ptr[j];
        ushort hi2 = q2_ptr[j];
        int g = j >> 3;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            acc[m] += sc * dot_q6x8(low4, hi2, x0, x1) + bi * sum8(x0, x1);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = bfloat(s);
    }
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    int num_groups = K >> 6;
    device const uint* q4_ptr   = reinterpret_cast<device const uint*>(W_q4 + ulong(row) * ulong(K >> 1));
    device const ushort* q2_ptr = reinterpret_cast<device const ushort*>(W_q2 + ulong(row) * ulong(K >> 2));
    device const half* s_ptr    = W_scales + ulong(row) * ulong(num_groups);
    device const half* b_ptr    = W_biases + ulong(row) * ulong(num_groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k8 = K >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        uint low4  = q4_ptr[j];
        ushort hi2 = q2_ptr[j];
        int g = j >> 3;
        float sc = float(s_ptr[g]);
        float bi = float(b_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            acc[m] += sc * dot_q6x8(low4, hi2, x0, x1) + bi * sum8(x0, x1);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = s;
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
    device const char4* w1_ptr  = reinterpret_cast<device const char4*>(W1_data + ulong(row) * ulong(hidden));
    device const half*  s1_ptr  = W1_scales + ulong(row) * ulong(num_groups);
    device const char4* w3_ptr  = reinterpret_cast<device const char4*>(W3_data + ulong(row) * ulong(hidden));
    device const half*  s3_ptr  = W3_scales + ulong(row) * ulong(num_groups);

    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc3[8] = {0,0,0,0,0,0,0,0};
    int k8 = hidden >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        int g = j >> 3;
        char4 w1a = w1_ptr[j * 2], w1b = w1_ptr[j * 2 + 1];
        char4 w3a = w3_ptr[j * 2], w3b = w3_ptr[j * 2 + 1];
        float s1 = float(s1_ptr[g]);
        float s3 = float(s3_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            acc1[m] += s1 * dot_i8x8(w1a, w1b, x0, x1);
            acc3[m] += s3 * dot_i8x8(w3a, w3b, x0, x1);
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

    int num_groups = hidden >> (group_shift + 3);
    device const uint* w1_ptr   = reinterpret_cast<device const uint*>(W1_data + ulong(row) * ulong(hidden >> 1));
    device const half* s1_ptr   = W1_scales + ulong(row) * ulong(num_groups);
    device const half* b1_ptr   = W1_biases + ulong(row) * ulong(num_groups);
    device const uint* w3_ptr   = reinterpret_cast<device const uint*>(W3_data + ulong(row) * ulong(hidden >> 1));
    device const half* s3_ptr   = W3_scales + ulong(row) * ulong(num_groups);
    device const half* b3_ptr   = W3_biases + ulong(row) * ulong(num_groups);

    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc3[8] = {0,0,0,0,0,0,0,0};
    int k8 = hidden >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        int g = j >> group_shift;
        uint p1 = w1_ptr[j], p3 = w3_ptr[j];
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            float sx = sum8(x0, x1);
            acc1[m] += s1 * dot_u4x8(p1, x0, x1) + b1 * sx;
            acc3[m] += s3 * dot_u4x8(p3, x0, x1) + b3 * sx;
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
    device const uint*   w1_q4  = reinterpret_cast<device const uint*>(W1_q4 + ulong(row) * ulong(hidden >> 1));
    device const ushort* w1_q2  = reinterpret_cast<device const ushort*>(W1_q2 + ulong(row) * ulong(hidden >> 2));
    device const half*   s1_ptr = W1_scales + ulong(row) * ulong(num_groups);
    device const half*   b1_ptr = W1_biases + ulong(row) * ulong(num_groups);
    device const uint*   w3_q4  = reinterpret_cast<device const uint*>(W3_q4 + ulong(row) * ulong(hidden >> 1));
    device const ushort* w3_q2  = reinterpret_cast<device const ushort*>(W3_q2 + ulong(row) * ulong(hidden >> 2));
    device const half*   s3_ptr = W3_scales + ulong(row) * ulong(num_groups);
    device const half*   b3_ptr = W3_biases + ulong(row) * ulong(num_groups);

    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc3[8] = {0,0,0,0,0,0,0,0};
    int k8 = hidden >> 3;
    for (int j = int(lane); j < k8; j += 32) {
        int g = j >> 3;
        uint p1 = w1_q4[j], p3 = w3_q4[j];
        ushort h1 = w1_q2[j], h3 = w3_q2[j];
        float s1 = float(s1_ptr[g]), b1 = float(b1_ptr[g]);
        float s3 = float(s3_ptr[g]), b3 = float(b3_ptr[g]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden));
            float4 x0 = float4(xm[j * 2]);
            float4 x1 = float4(xm[j * 2 + 1]);
            float sx = sum8(x0, x1);
            acc1[m] += s1 * dot_q6x8(p1, h1, x0, x1) + b1 * sx;
            acc3[m] += s3 * dot_q6x8(p3, h3, x0, x1) + b3 * sx;
        }
    }
    for (int m = 0; m < M; ++m) {
        float g_val = simd_sum(acc1[m]);
        float u_val = simd_sum(acc3[m]);
        if (lane == 0) Y[ulong(m) * ulong(inter) + ulong(row)] = bfloat(silu_f32(g_val) * u_val);
    }
}
