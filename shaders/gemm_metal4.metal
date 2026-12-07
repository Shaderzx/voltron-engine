#define VOLTRON_AS_HEADER 1
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// Metal 4 Native MatMul2d (Apple10 / M5 Pro Neural Accelerator Matrix Engine)
// Computes C[M, N] = A[M, K] @ B^T[K, N]  (A is [M,K], B is [N,K] row-major)
// Tensor extents in Metal: dim 0 = columns (contiguous), dim 1 = rows!
//   tA(A, dextents<int32_t, 2>(K, M))
//   tB(B, dextents<int32_t, 2>(K, N))   (transpose_right = true)
//   tC(C, dextents<int32_t, 2>(N, M))
// Note: NO `const` inside tensor<device T, ...> template parameter!
// ============================================================================

// Large-M BF16 -> BF16 (BM=64, BN=64, 4 simdgroups = 128 threads)
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
kernel void gemm_m4_bf16_64x64_bf16(
    device bfloat* A                 [[buffer(0)]],
    device bfloat* B                 [[buffer(1)]],
    device bfloat* C                 [[buffer(2)]],
    constant int& M                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    int row0 = int(tgid.y) * 64;
    int col0 = int(tgid.x) * 64;

    if (row0 + 63 < M && col0 + 63 < N) {
        auto mA = tA.slice<dynamic_extent, 64>(0, row0);
        auto mB = tB.slice<dynamic_extent, 64>(0, col0);
        auto mC = tC.slice<64, 64>(col0, row0);
        op.run(mA, mB, mC);
    } else {
        auto mA = tA.slice(0, row0);
        auto mB = tB.slice(0, col0);
        auto mC = tC.slice(col0, row0);
        op.run(mA, mB, mC);
    }
}

// Medium-M BF16 -> BF16 (BM=32, BN=64, 4 simdgroups = 128 threads; ideal for c8/c16/c32!)
// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1)
kernel void gemm_m4_bf16_32x64_bf16(
    device bfloat* A                 [[buffer(0)]],
    device bfloat* B                 [[buffer(1)]],
    device bfloat* C                 [[buffer(2)]],
    constant int& M                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    int row0 = int(tgid.y) * 32;
    int col0 = int(tgid.x) * 64;

    if (row0 + 31 < M && col0 + 63 < N) {
        auto mA = tA.slice<dynamic_extent, 32>(0, row0);
        auto mB = tB.slice<dynamic_extent, 64>(0, col0);
        auto mC = tC.slice<64, 32>(col0, row0);
        op.run(mA, mB, mC);
    } else {
        auto mA = tA.slice(0, row0);
        auto mB = tB.slice(0, col0);
        auto mC = tC.slice(col0, row0);
        op.run(mA, mB, mC);
    }
}

// Large-M BF16 -> FP32 (BM=64, BN=64, 4 simdgroups = 128 threads; LM head / gate_proj)
kernel void gemm_m4_bf16_64x64_fp32(
    device bfloat* A                 [[buffer(0)]],
    device bfloat* B                 [[buffer(1)]],
    device float* C                  [[buffer(2)]],
    constant int& M                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device float,  dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    int row0 = int(tgid.y) * 64;
    int col0 = int(tgid.x) * 64;

    if (row0 + 63 < M && col0 + 63 < N) {
        auto mA = tA.slice<dynamic_extent, 64>(0, row0);
        auto mB = tB.slice<dynamic_extent, 64>(0, col0);
        auto mC = tC.slice<64, 64>(col0, row0);
        op.run(mA, mB, mC);
    } else {
        auto mA = tA.slice(0, row0);
        auto mB = tB.slice(0, col0);
        auto mC = tC.slice(col0, row0);
        op.run(mA, mB, mC);
    }
}

// Medium-M BF16 -> FP32 (BM=32, BN=64, 4 simdgroups = 128 threads)
kernel void gemm_m4_bf16_32x64_fp32(
    device bfloat* A                 [[buffer(0)]],
    device bfloat* B                 [[buffer(1)]],
    device float* C                  [[buffer(2)]],
    constant int& M                  [[buffer(3)]],
    constant int& N                  [[buffer(4)]],
    constant int& K                  [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device float,  dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    int row0 = int(tgid.y) * 32;
    int col0 = int(tgid.x) * 64;

    if (row0 + 31 < M && col0 + 63 < N) {
        auto mA = tA.slice<dynamic_extent, 32>(0, row0);
        auto mB = tB.slice<dynamic_extent, 64>(0, col0);
        auto mC = tC.slice<64, 32>(col0, row0);
        op.run(mA, mB, mC);
    } else {
        auto mA = tA.slice(0, row0);
        auto mB = tB.slice(0, col0);
        auto mC = tC.slice(col0, row0);
        op.run(mA, mB, mC);
    }
}

// ============================================================================
// Quantized Tiled GEMM (M >= 4): Dequant-in-Threadgroup -> Metal 4 matmul2d!
// Zero DRAM materialization of dequantized weights!
// Tile: BM = 32, BN = 64, BK = 32 (B_tile = 64*32*2B = 4 KB in threadgroup!)
// Uses Metal 4 cooperative_tensor<float> accumulator across BK=32 K-steps!
// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1) (4 simdgroups)
// ============================================================================

constant constexpr int QBM = 32;
constant constexpr int QBN = 64;
constant constexpr int QBK = 32;

// Q8_G64 Tiled GEMM (out_fp32 controlled by template / separate entry points)
template <typename OutT>
static inline void gemm_q8_g64_impl(
    device bfloat* A,
    device const char* W_data,
    device const half* W_scales,
    device OutT* C,
    threadgroup bfloat* B_tile,
    int M, int N, int K,
    uint2 tgid, uint tid)
{
    constexpr auto desc = matmul2d_descriptor(
        QBM, QBN, QBK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    int row0 = int(tgid.y) * QBM;
    int col0 = int(tgid.x) * QBN;
    int num_groups = K >> 6;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, extents<int32_t, QBK, QBN>, tensor_inline> tB(B_tile, extents<int32_t, QBK, QBN>());
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    auto mA0 = tA.slice(0, row0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    // 128 threads load 64 * 32 = 2048 elements -> 16 elements per thread (lk0 = 0 or 16)
    int ln = int(tid >> 1);
    int lk0 = int(tid & 1u) * 16;
    int gn = col0 + ln;
    bool valid_n = gn < N;

    for (int k0 = 0; k0 < K; k0 += QBK) {
        if (valid_n) {
            int g = (k0 + lk0) >> 6;
            float sc = float(W_scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            device const char4* src = reinterpret_cast<device const char4*>(W_data + ulong(gn) * ulong(K) + ulong(k0 + lk0));
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                dst[u] = bfloat4(float4(src[u]) * sc);
            }
        } else {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) dst[u] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = tA.slice(k0, row0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (is_same_v<OutT, float>) {
        auto mC = tC.slice(col0, row0);
        acc.store(mC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                int gm = row0 + int(idx[1]);
                if (gm < M && gn < N) {
                    C[ulong(gm) * ulong(N) + ulong(gn)] = OutT(acc[i]);
                }
            }
        }
    }
}

kernel void gemm_m4_q8_g64_bf16(
    device bfloat* A                 [[buffer(0)]],
    device const char* W_data        [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device bfloat* C                 [[buffer(3)]],
    constant int& M                  [[buffer(4)]],
    constant int& N                  [[buffer(5)]],
    constant int& K                  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat B_tile[QBN * QBK];
    gemm_q8_g64_impl<bfloat>(A, W_data, W_scales, C, B_tile, M, N, K, tgid, tid);
}

kernel void gemm_m4_q8_g64_fp32(
    device bfloat* A                 [[buffer(0)]],
    device const char* W_data        [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device float* C                  [[buffer(3)]],
    constant int& M                  [[buffer(4)]],
    constant int& N                  [[buffer(5)]],
    constant int& K                  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat B_tile[QBN * QBK];
    gemm_q8_g64_impl<float>(A, W_data, W_scales, C, B_tile, M, N, K, tgid, tid);
}

// Q4_G64 & Q4_G32 Tiled GEMM (group_size = 64 or 32)
template <typename OutT>
static inline void gemm_q4_impl(
    device bfloat* A,
    device const uchar* W_data,
    device const half* W_scales,
    device const half* W_biases,
    device OutT* C,
    threadgroup bfloat* B_tile,
    int M, int N, int K, int group_size,
    uint2 tgid, uint tid)
{
    constexpr auto desc = matmul2d_descriptor(
        QBM, QBN, QBK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    int row0 = int(tgid.y) * QBM;
    int col0 = int(tgid.x) * QBN;
    int gshift = (group_size == 32) ? 5 : 6;
    int num_groups = K >> gshift;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, extents<int32_t, QBK, QBN>, tensor_inline> tB(B_tile, extents<int32_t, QBK, QBN>());
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    auto mA0 = tA.slice(0, row0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    int ln = int(tid >> 1);
    int lk0 = int(tid & 1u) * 16;
    int gn = col0 + ln;
    bool valid_n = gn < N;

    for (int k0 = 0; k0 < K; k0 += QBK) {
        if (valid_n) {
            int g = (k0 + lk0) >> gshift;
            float sc = float(W_scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            float bi = float(W_biases[ulong(gn) * ulong(num_groups) + ulong(g)]);
            device const uint* src = reinterpret_cast<device const uint*>(W_data + ulong(gn) * ulong(K >> 1) + ulong((k0 + lk0) >> 1));
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint p = src[u];
                float4 q0 = float4(float(p & 0xFu), float((p >> 4) & 0xFu), float((p >> 8) & 0xFu), float((p >> 12) & 0xFu));
                float4 q1 = float4(float((p >> 16) & 0xFu), float((p >> 20) & 0xFu), float((p >> 24) & 0xFu), float((p >> 28) & 0xFu));
                dst[u * 2]     = bfloat4(q0 * sc + bi);
                dst[u * 2 + 1] = bfloat4(q1 * sc + bi);
            }
        } else {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) dst[u] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = tA.slice(k0, row0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (is_same_v<OutT, float>) {
        auto mC = tC.slice(col0, row0);
        acc.store(mC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                int gm = row0 + int(idx[1]);
                if (gm < M && gn < N) {
                    C[ulong(gm) * ulong(N) + ulong(gn)] = OutT(acc[i]);
                }
            }
        }
    }
}

kernel void gemm_m4_q4_bf16(
    device bfloat* A                 [[buffer(0)]],
    device const uchar* W_data       [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device const half* W_biases      [[buffer(3)]],
    device bfloat* C                 [[buffer(4)]],
    constant int& M                  [[buffer(5)]],
    constant int& N                  [[buffer(6)]],
    constant int& K                  [[buffer(7)]],
    constant int& group_size         [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat B_tile[QBN * QBK];
    gemm_q4_impl<bfloat>(A, W_data, W_scales, W_biases, C, B_tile, M, N, K, group_size, tgid, tid);
}

kernel void gemm_m4_q4_fp32(
    device bfloat* A                 [[buffer(0)]],
    device const uchar* W_data       [[buffer(1)]],
    device const half* W_scales      [[buffer(2)]],
    device const half* W_biases      [[buffer(3)]],
    device float* C                  [[buffer(4)]],
    constant int& M                  [[buffer(5)]],
    constant int& N                  [[buffer(6)]],
    constant int& K                  [[buffer(7)]],
    constant int& group_size         [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat B_tile[QBN * QBK];
    gemm_q4_impl<float>(A, W_data, W_scales, W_biases, C, B_tile, M, N, K, group_size, tgid, tid);
}

// Q6_G64 Tiled GEMM
template <typename OutT>
static inline void gemm_q6_g64_impl(
    device bfloat* A,
    device const uchar* W_q4,
    device const uchar* W_q2,
    device const half* W_scales,
    device const half* W_biases,
    device OutT* C,
    threadgroup bfloat* B_tile,
    int M, int N, int K,
    uint2 tgid, uint tid)
{
    constexpr auto desc = matmul2d_descriptor(
        QBM, QBN, QBK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    int row0 = int(tgid.y) * QBM;
    int col0 = int(tgid.x) * QBN;
    int num_groups = K >> 6;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, extents<int32_t, QBK, QBN>, tensor_inline> tB(B_tile, extents<int32_t, QBK, QBN>());
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    auto mA0 = tA.slice(0, row0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    int ln = int(tid >> 1);
    int lk0 = int(tid & 1u) * 16;
    int gn = col0 + ln;
    bool valid_n = gn < N;

    for (int k0 = 0; k0 < K; k0 += QBK) {
        if (valid_n) {
            int g = (k0 + lk0) >> 6;
            float sc = float(W_scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            float bi = float(W_biases[ulong(gn) * ulong(num_groups) + ulong(g)]);
            device const uint*   src4 = reinterpret_cast<device const uint*>(W_q4 + ulong(gn) * ulong(K >> 1) + ulong((k0 + lk0) >> 1));
            device const ushort* src2 = reinterpret_cast<device const ushort*>(W_q2 + ulong(gn) * ulong(K >> 2) + ulong((k0 + lk0) >> 2));
            threadgroup bfloat4* dst  = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint p = src4[u];
                uint h = uint(src2[u]);
                float4 q0 = float4(
                    float((p & 0xFu) | ((h & 0x3u) << 4)),
                    float(((p >> 4) & 0xFu) | (((h >> 2) & 0x3u) << 4)),
                    float(((p >> 8) & 0xFu) | (((h >> 4) & 0x3u) << 4)),
                    float(((p >> 12) & 0xFu) | (((h >> 6) & 0x3u) << 4)));
                float4 q1 = float4(
                    float(((p >> 16) & 0xFu) | (((h >> 8) & 0x3u) << 4)),
                    float(((p >> 20) & 0xFu) | (((h >> 10) & 0x3u) << 4)),
                    float(((p >> 24) & 0xFu) | (((h >> 12) & 0x3u) << 4)),
                    float(((p >> 28) & 0xFu) | (((h >> 14) & 0x3u) << 4)));
                dst[u * 2]     = bfloat4(q0 * sc + bi);
                dst[u * 2 + 1] = bfloat4(q1 * sc + bi);
            }
        } else {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) dst[u] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = tA.slice(k0, row0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (is_same_v<OutT, float>) {
        auto mC = tC.slice(col0, row0);
        acc.store(mC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                int gm = row0 + int(idx[1]);
                if (gm < M && gn < N) {
                    C[ulong(gm) * ulong(N) + ulong(gn)] = OutT(acc[i]);
                }
            }
        }
    }
}

kernel void gemm_m4_q6_g64_bf16(
    device bfloat* A                 [[buffer(0)]],
    device const uchar* W_q4         [[buffer(1)]],
    device const uchar* W_q2         [[buffer(2)]],
    device const half* W_scales      [[buffer(3)]],
    device const half* W_biases      [[buffer(4)]],
    device bfloat* C                 [[buffer(5)]],
    constant int& M                  [[buffer(6)]],
    constant int& N                  [[buffer(7)]],
    constant int& K                  [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat B_tile[QBN * QBK];
    gemm_q6_g64_impl<bfloat>(A, W_q4, W_q2, W_scales, W_biases, C, B_tile, M, N, K, tgid, tid);
}

kernel void gemm_m4_q6_g64_fp32(
    device bfloat* A                 [[buffer(0)]],
    device const uchar* W_q4         [[buffer(1)]],
    device const uchar* W_q2         [[buffer(2)]],
    device const half* W_scales      [[buffer(3)]],
    device const half* W_biases      [[buffer(4)]],
    device float* C                  [[buffer(5)]],
    constant int& M                  [[buffer(6)]],
    constant int& N                  [[buffer(7)]],
    constant int& K                  [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat B_tile[QBN * QBK];
    gemm_q6_g64_impl<float>(A, W_q4, W_q2, W_scales, W_biases, C, B_tile, M, N, K, tgid, tid);
}
