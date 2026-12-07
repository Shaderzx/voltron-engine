#define VOLTRON_AS_HEADER 1
#include "common.metal"

// ============================================================================
// High-Bandwidth BF16 GEMV & Small-M Batched GEMV (M = 1..4)
// Targets >90% of Apple M5 Pro's 278.8 GB/s DRAM bandwidth!
// Layout: X[M, K] bf16, W[N, K] bf16, Y[M, N] bf16 or fp32
// Each simdgroup (32 lanes) computes 2 output rows using vectorized 16-byte
// (bfloat4 x 2 = 8 bfloats/lane -> 256 elements = 512B coalesced per step).
// Threadgroup: 4 simdgroups = 128 threads -> 8 output rows per threadgroup.
// ============================================================================

constant constexpr int BF16_ROWS_PER_SG = 2;
constant constexpr int BF16_SGS_PER_TG  = 4;
constant constexpr int BF16_ROWS_PER_TG = BF16_ROWS_PER_SG * BF16_SGS_PER_TG; // 8

// M = 1 BF16 -> BF16
kernel void gemv_bf16_m1_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const bfloat* W           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant int& N                  [[buffer(3)]],
    constant int& K                  [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row0 = int(tgid) * BF16_ROWS_PER_TG + int(sg) * BF16_ROWS_PER_SG;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;

    device const bfloat4* w0_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(row0) * ulong(K));
    device const bfloat4* w1_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(has_r1 ? row0 + 1 : row0) * ulong(K));
    device const bfloat4* x_ptr  = reinterpret_cast<device const bfloat4*>(X);

    int k4 = K >> 2; // K is multiple of 64 (or 4)
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    int i = int(lane) * 2;
    for (; i + 1 < k4; i += 64) {
        float4 xa = float4(x_ptr[i]);
        float4 xb = float4(x_ptr[i + 1]);

        float4 w0a = float4(w0_ptr[i]);
        float4 w0b = float4(w0_ptr[i + 1]);
        acc0 += dot(xa, w0a) + dot(xb, w0b);

        if (has_r1) {
            float4 w1a = float4(w1_ptr[i]);
            float4 w1b = float4(w1_ptr[i + 1]);
            acc1 += dot(xa, w1a) + dot(xb, w1b);
        }
    }
    if (i < k4) {
        float4 xa = float4(x_ptr[i]);
        acc0 += dot(xa, float4(w0_ptr[i]));
        if (has_r1) acc1 += dot(xa, float4(w1_ptr[i]));
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y[row0] = bfloat(acc0);
        if (has_r1) Y[row0 + 1] = bfloat(acc1);
    }
}

// M = 1 BF16 -> FP32 (for LM head and attention gate_proj)
kernel void gemv_bf16_m1_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const bfloat* W           [[buffer(1)]],
    device float* Y                  [[buffer(2)]],
    constant int& N                  [[buffer(3)]],
    constant int& K                  [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row0 = int(tgid) * BF16_ROWS_PER_TG + int(sg) * BF16_ROWS_PER_SG;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;

    device const bfloat4* w0_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(row0) * ulong(K));
    device const bfloat4* w1_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(has_r1 ? row0 + 1 : row0) * ulong(K));
    device const bfloat4* x_ptr  = reinterpret_cast<device const bfloat4*>(X);

    int k4 = K >> 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    int i = int(lane) * 2;
    for (; i + 1 < k4; i += 64) {
        float4 xa = float4(x_ptr[i]);
        float4 xb = float4(x_ptr[i + 1]);

        acc0 += dot(xa, float4(w0_ptr[i])) + dot(xb, float4(w0_ptr[i + 1]));
        if (has_r1) {
            acc1 += dot(xa, float4(w1_ptr[i])) + dot(xb, float4(w1_ptr[i + 1]));
        }
    }
    if (i < k4) {
        float4 xa = float4(x_ptr[i]);
        acc0 += dot(xa, float4(w0_ptr[i]));
        if (has_r1) acc1 += dot(xa, float4(w1_ptr[i]));
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y[row0] = acc0;
        if (has_r1) Y[row0 + 1] = acc1;
    }
}

// Small-M (1..4) batched BF16 -> OutT: 2 rows/sg, 4 sg/TG = 8 rows/TG, pure scalar regs (zero spills!),
// bit-identical accumulation order to gemv_bf16_m1_*!
template <typename OutT>
inline void gemv_bf16_smallm_impl(
    device const bfloat* X,
    device const bfloat* W,
    device OutT* Y,
    int M, int N, int K,
    uint tgid, uint lane, uint sg)
{
    int row0 = int(tgid) * 8 + int(sg) * 2;
    if (row0 >= N) return;
    bool has_r1 = (row0 + 1) < N;
    int row1 = has_r1 ? (row0 + 1) : row0;

    device const bfloat4* w0_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(row0) * ulong(K));
    device const bfloat4* w1_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(row1) * ulong(K));
    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(K));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(K));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(K));

    int k4 = K >> 2;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    int i = int(lane) * 2;
    for (; i + 1 < k4; i += 64) {
        float4 w0a = float4(w0_ptr[i]), w0b = float4(w0_ptr[i + 1]);
        float4 w1a = float4(w1_ptr[i]), w1b = float4(w1_ptr[i + 1]);
        {
            float4 xa = float4(xm0[i]), xb = float4(xm0[i + 1]);
            a00 += dot(xa, w0a) + dot(xb, w0b);
            a10 += dot(xa, w1a) + dot(xb, w1b);
        }
        if (M > 1) {
            float4 xa = float4(xm1[i]), xb = float4(xm1[i + 1]);
            a01 += dot(xa, w0a) + dot(xb, w0b);
            a11 += dot(xa, w1a) + dot(xb, w1b);
        }
        if (M > 2) {
            float4 xa = float4(xm2[i]), xb = float4(xm2[i + 1]);
            a02 += dot(xa, w0a) + dot(xb, w0b);
            a12 += dot(xa, w1a) + dot(xb, w1b);
        }
        if (M > 3) {
            float4 xa = float4(xm3[i]), xb = float4(xm3[i + 1]);
            a03 += dot(xa, w0a) + dot(xb, w0b);
            a13 += dot(xa, w1a) + dot(xb, w1b);
        }
    }
    if (i < k4) {
        float4 w0a = float4(w0_ptr[i]), w1a = float4(w1_ptr[i]);
        { float4 xa = float4(xm0[i]); a00 += dot(xa, w0a); a10 += dot(xa, w1a); }
        if (M > 1) { float4 xa = float4(xm1[i]); a01 += dot(xa, w0a); a11 += dot(xa, w1a); }
        if (M > 2) { float4 xa = float4(xm2[i]); a02 += dot(xa, w0a); a12 += dot(xa, w1a); }
        if (M > 3) { float4 xa = float4(xm3[i]); a03 += dot(xa, w0a); a13 += dot(xa, w1a); }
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

kernel void gemv_bf16_smallm_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const bfloat* W           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant int& M                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_bf16_smallm_impl<bfloat>(X, W, Y, M, N, K, tgid, lane, sg);
}

kernel void gemv_bf16_smallm_fp32(
    device const bfloat* X           [[buffer(0)]],
    device const bfloat* W           [[buffer(1)]],
    device float* Y                  [[buffer(2)]],
    constant int& M                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    gemv_bf16_smallm_impl<float>(X, W, Y, M, N, K, tgid, lane, sg);
}

// ============================================================================
// Fused SwiGLU Up+Gate BF16 GEMV (M = 1..4): reads W1 & W3 ONCE, pure scalar regs!
// Grid: (ceil(inter/4), 1, 1), TG: (128, 1, 1) (4 simdgroups, 1 row/sg)
// ============================================================================
kernel void gemv_swiglu_bf16(
    device const bfloat* X           [[buffer(0)]],
    device const bfloat* W1          [[buffer(1)]],
    device const bfloat* W3          [[buffer(2)]],
    device bfloat* Y                 [[buffer(3)]],
    constant int& M                  [[buffer(4)]],
    constant int& inter              [[buffer(5)]],
    constant int& hidden             [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid) * 4 + int(sg);
    if (row >= inter) return;

    device const bfloat4* w1_ptr = reinterpret_cast<device const bfloat4*>(W1 + ulong(row) * ulong(hidden));
    device const bfloat4* w3_ptr = reinterpret_cast<device const bfloat4*>(W3 + ulong(row) * ulong(hidden));
    device const bfloat4* xm0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* xm1 = reinterpret_cast<device const bfloat4*>(X + ulong(hidden));
    device const bfloat4* xm2 = reinterpret_cast<device const bfloat4*>(X + ulong(2) * ulong(hidden));
    device const bfloat4* xm3 = reinterpret_cast<device const bfloat4*>(X + ulong(3) * ulong(hidden));

    int k4 = hidden >> 2;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    for (int i = int(lane) * 2; i + 1 < k4; i += 64) {
        float4 w1a = float4(w1_ptr[i]), w1b = float4(w1_ptr[i + 1]);
        float4 w3a = float4(w3_ptr[i]), w3b = float4(w3_ptr[i + 1]);
        {
            float4 xa = float4(xm0[i]), xb = float4(xm0[i + 1]);
            a10 += dot(xa, w1a) + dot(xb, w1b);
            a30 += dot(xa, w3a) + dot(xb, w3b);
        }
        if (M > 1) {
            float4 xa = float4(xm1[i]), xb = float4(xm1[i + 1]);
            a11 += dot(xa, w1a) + dot(xb, w1b);
            a31 += dot(xa, w3a) + dot(xb, w3b);
        }
        if (M > 2) {
            float4 xa = float4(xm2[i]), xb = float4(xm2[i + 1]);
            a12 += dot(xa, w1a) + dot(xb, w1b);
            a32 += dot(xa, w3a) + dot(xb, w3b);
        }
        if (M > 3) {
            float4 xa = float4(xm3[i]), xb = float4(xm3[i + 1]);
            a13 += dot(xa, w1a) + dot(xb, w1b);
            a33 += dot(xa, w3a) + dot(xb, w3b);
        }
    }
    {
        float g = float(bfloat(simd_sum(a10))), u = float(bfloat(simd_sum(a30)));
        if (lane == 0) Y[row] = bfloat(float(bfloat(silu_f32(g))) * u);
    }
    if (M > 1) {
        float g = float(bfloat(simd_sum(a11))), u = float(bfloat(simd_sum(a31)));
        if (lane == 0) Y[ulong(inter) + ulong(row)] = bfloat(float(bfloat(silu_f32(g))) * u);
    }
    if (M > 2) {
        float g = float(bfloat(simd_sum(a12))), u = float(bfloat(simd_sum(a32)));
        if (lane == 0) Y[2ul * ulong(inter) + ulong(row)] = bfloat(float(bfloat(silu_f32(g))) * u);
    }
    if (M > 3) {
        float g = float(bfloat(simd_sum(a13))), u = float(bfloat(simd_sum(a33)));
        if (lane == 0) Y[3ul * ulong(inter) + ulong(row)] = bfloat(float(bfloat(silu_f32(g))) * u);
    }
}
