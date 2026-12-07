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

// Small-M (1..8) batched BF16 -> BF16: reads W ONCE across all M tokens!
// Grid: (ceil(N/4), 1, 1), TG: (128, 1, 1) (1 row per simdgroup, 4 rows per TG)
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    device const bfloat4* w_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(row) * ulong(K));
    int k4 = K >> 2;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = int(lane) * 2; i + 1 < k4; i += 64) {
        float4 wa = float4(w_ptr[i]);
        float4 wb = float4(w_ptr[i + 1]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            acc[m] += dot(float4(xm[i]), wa) + dot(float4(xm[i + 1]), wb);
        }
    }
    int rem_i = int(lane) * 2 + ((k4 / 64) * 64);
    if (rem_i < k4 && (rem_i + 1) == k4) {
        float4 wa = float4(w_ptr[rem_i]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            acc[m] += dot(float4(xm[rem_i]), wa);
        }
    }

    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = bfloat(s);
    }
}

// Small-M (1..8) batched BF16 -> FP32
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
    int row = int(tgid) * 4 + int(sg);
    if (row >= N) return;

    device const bfloat4* w_ptr = reinterpret_cast<device const bfloat4*>(W + ulong(row) * ulong(K));
    int k4 = K >> 2;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = int(lane) * 2; i + 1 < k4; i += 64) {
        float4 wa = float4(w_ptr[i]);
        float4 wb = float4(w_ptr[i + 1]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            acc[m] += dot(float4(xm[i]), wa) + dot(float4(xm[i + 1]), wb);
        }
    }
    int rem_i = int(lane) * 2 + ((k4 / 64) * 64);
    if (rem_i < k4 && (rem_i + 1) == k4) {
        float4 wa = float4(w_ptr[rem_i]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(K));
            acc[m] += dot(float4(xm[rem_i]), wa);
        }
    }

    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(m) * ulong(N) + ulong(row)] = s;
    }
}

// ============================================================================
// Fused SwiGLU Up+Gate BF16 GEMV (M = 1..8): reads W1 & W3 ONCE across all M!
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

    int k4 = hidden >> 2;
    if (M == 1) {
        device const bfloat4* x_ptr = reinterpret_cast<device const bfloat4*>(X);
        float acc1 = 0.0f, acc3 = 0.0f;
        for (int i = int(lane) * 2; i + 1 < k4; i += 64) {
            float4 xa = float4(x_ptr[i]);
            float4 xb = float4(x_ptr[i + 1]);
            acc1 += dot(xa, float4(w1_ptr[i])) + dot(xb, float4(w1_ptr[i + 1]));
            acc3 += dot(xa, float4(w3_ptr[i])) + dot(xb, float4(w3_ptr[i + 1]));
        }
        acc1 = simd_sum(acc1);
        acc3 = simd_sum(acc3);
        if (lane == 0) {
            float g = float(bfloat(acc1));
            float u = float(bfloat(acc3));
            float sg_val = float(bfloat(silu_f32(g)));
            Y[row] = bfloat(sg_val * u);
        }
        return;
    }

    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc3[8] = {0,0,0,0,0,0,0,0};
    for (int i = int(lane) * 2; i + 1 < k4; i += 64) {
        float4 w1a = float4(w1_ptr[i]), w1b = float4(w1_ptr[i + 1]);
        float4 w3a = float4(w3_ptr[i]), w3b = float4(w3_ptr[i + 1]);
        for (int m = 0; m < M; ++m) {
            device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(X + ulong(m) * ulong(hidden));
            float4 xa = float4(xm[i]);
            float4 xb = float4(xm[i + 1]);
            acc1[m] += dot(xa, w1a) + dot(xb, w1b);
            acc3[m] += dot(xa, w3a) + dot(xb, w3b);
        }
    }
    for (int m = 0; m < M; ++m) {
        float g = float(bfloat(simd_sum(acc1[m])));
        float u = float(bfloat(simd_sum(acc3[m])));
        if (lane == 0) {
            float sg_val = float(bfloat(silu_f32(g)));
            Y[ulong(m) * ulong(inter) + ulong(row)] = bfloat(sg_val * u);
        }
    }
}
