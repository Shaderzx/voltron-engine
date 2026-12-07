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

template <int BM, int BN, int NSG, typename OutT>
static inline void gemm_m4_bf16_impl(
    device bfloat* A, device bfloat* B, device OutT* C,
    int M, int N, int K, uint2 tgid)
{
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device OutT,   dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * BN;

    if (row0 + BM - 1 < M && col0 + BN - 1 < N) {
        auto mA = tA.template slice<dynamic_extent, BM>(0, row0);
        auto mB = tB.template slice<dynamic_extent, BN>(0, col0);
        auto mC = tC.template slice<BN, BM>(col0, row0);
        op.run(mA, mB, mC);
    } else {
        auto mA = tA.slice(0, row0);
        auto mB = tB.slice(0, col0);
        auto mC = tC.slice(col0, row0);
        op.run(mA, mB, mC);
    }
}

// Prefill peak BF16 (64x128, 8 simdgroups = 256 threads; measured 31.60 TFLOPS on M5 Pro!)
kernel void gemm_m4_bf16_64x128_bf16(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_m4_bf16_impl<64, 128, 8, bfloat>(A, B, C, M, N, K, tgid); }

kernel void gemm_m4_bf16_64x128_fp32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_m4_bf16_impl<64, 128, 8, float>(A, B, C, M, N, K, tgid); }

kernel void gemm_m4_bf16_64x64_bf16(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_m4_bf16_impl<64, 64, 4, bfloat>(A, B, C, M, N, K, tgid); }

kernel void gemm_m4_bf16_64x64_fp32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_m4_bf16_impl<64, 64, 4, float>(A, B, C, M, N, K, tgid); }

kernel void gemm_m4_bf16_32x64_bf16(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_m4_bf16_impl<32, 64, 4, bfloat>(A, B, C, M, N, K, tgid); }

kernel void gemm_m4_bf16_32x64_fp32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_m4_bf16_impl<32, 64, 4, float>(A, B, C, M, N, K, tgid); }

// ============================================================================
// Quantized Tiled Metal 4 GEMM (BK = 64 matching group_size=64!)
// - BM=32, BN=64, BK=64 (4 sg = 128 threads): optimal for c16/c32 (M = 9..32)
// - BM=64, BN=64, BK=64 (4 sg = 128 threads): optimal for prefill (M >= 33, 23.3 TFLOPS!)
// B_tile = 64 * 64 * 2B = 8 KB in threadgroup memory!
// 128 threads -> 2 threads per N-row (ln = 0..63), each thread dequantizes 32 weights
// (1 uint4 + 1 scale/bias load!) using uchar4 vector ops & static_slice<64, BM>!
// ============================================================================

constant constexpr int QBN = 64;
constant constexpr int QBK = 64;

template <int BM, typename OutT>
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
        BM, QBN, QBK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * QBN;
    int num_groups = K >> 6;
    bool interior = (row0 + BM - 1 < M) && (col0 + QBN - 1 < N);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, extents<int32_t, QBK, QBN>, tensor_inline> tB(B_tile, extents<int32_t, QBK, QBN>());
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    auto mA0 = tA.slice(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    int ln = int(tid >> 1);
    int lk0 = int(tid & 1u) * 32;
    int gn = col0 + ln;
    bool valid_n = gn < N;

    for (int k0 = 0; k0 < K; k0 += QBK) {
        if (valid_n) {
            int g = k0 >> 6;
            float sc = float(W_scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            device const uint4* src = reinterpret_cast<device const uint4*>(W_data + ulong(gn) * ulong(K) + ulong(k0 + lk0));
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            uint4 p0 = src[0];
            uint4 p1 = src[1];
            dst[0] = bfloat4(float4(as_type<char4>(p0.x)) * sc);
            dst[1] = bfloat4(float4(as_type<char4>(p0.y)) * sc);
            dst[2] = bfloat4(float4(as_type<char4>(p0.z)) * sc);
            dst[3] = bfloat4(float4(as_type<char4>(p0.w)) * sc);
            dst[4] = bfloat4(float4(as_type<char4>(p1.x)) * sc);
            dst[5] = bfloat4(float4(as_type<char4>(p1.y)) * sc);
            dst[6] = bfloat4(float4(as_type<char4>(p1.z)) * sc);
            dst[7] = bfloat4(float4(as_type<char4>(p1.w)) * sc);
        } else {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 8; ++u) dst[u] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (interior) {
            auto mA = tA.template slice<QBK, BM>(k0, row0);
            op.run(mA, tB, acc);
        } else {
            auto mA = tA.slice(k0, row0);
            op.run(mA, tB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (is_same_v<OutT, float>) {
        if (interior) {
            auto mC = tC.template slice<QBN, BM>(col0, row0);
            acc.store(mC);
        } else {
            auto mC = tC.slice(col0, row0);
            acc.store(mC);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                int gm = row0 + int(idx[1]);
                if (gm < M && gn < N) C[ulong(gm) * ulong(N) + ulong(gn)] = OutT(acc[i]);
            }
        }
    }
}

kernel void gemm_m4_q8_g64_bf16(
    device bfloat* A [[buffer(0)]], device const char* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]],
    device bfloat* C [[buffer(3)]], constant int& M [[buffer(4)]], constant int& N [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q8_g64_impl<32, bfloat>(A, W_data, W_scales, C, B_tile, M, N, K, tgid, tid); }

kernel void gemm_m4_q8_g64_fp32(
    device bfloat* A [[buffer(0)]], device const char* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]],
    device float* C [[buffer(3)]], constant int& M [[buffer(4)]], constant int& N [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q8_g64_impl<32, float>(A, W_data, W_scales, C, B_tile, M, N, K, tgid, tid); }

kernel void gemm_m4_q8_g64_64x64_bf16(
    device bfloat* A [[buffer(0)]], device const char* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]],
    device bfloat* C [[buffer(3)]], constant int& M [[buffer(4)]], constant int& N [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q8_g64_impl<64, bfloat>(A, W_data, W_scales, C, B_tile, M, N, K, tgid, tid); }

kernel void gemm_m4_q8_g64_64x64_fp32(
    device bfloat* A [[buffer(0)]], device const char* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]],
    device float* C [[buffer(3)]], constant int& M [[buffer(4)]], constant int& N [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q8_g64_impl<64, float>(A, W_data, W_scales, C, B_tile, M, N, K, tgid, tid); }

// Q4_G64 & Q4_G32 Tiled GEMM (BK=64: 1 scale+bias per thread even for Q4_G32!)
template <int BM, typename OutT>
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
        BM, QBN, QBK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * QBN;
    int gshift = (group_size == 32) ? 5 : 6;
    int num_groups = K >> gshift;
    bool interior = (row0 + BM - 1 < M) && (col0 + QBN - 1 < N);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, extents<int32_t, QBK, QBN>, tensor_inline> tB(B_tile, extents<int32_t, QBK, QBN>());
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    auto mA0 = tA.slice(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    int ln = int(tid >> 1);
    int lk0 = int(tid & 1u) * 32;
    int gn = col0 + ln;
    bool valid_n = gn < N;

    for (int k0 = 0; k0 < K; k0 += QBK) {
        if (valid_n) {
            int g = (k0 + lk0) >> gshift;
            float sc = float(W_scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            float bi = float(W_biases[ulong(gn) * ulong(num_groups) + ulong(g)]);
            uint4 packed = *reinterpret_cast<device const uint4*>(W_data + ulong(gn) * ulong(K >> 1) + ulong((k0 + lk0) >> 1));
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uchar4 b = as_type<uchar4>(packed[u]);
                float4 qe = float4(b & uchar4(0x0Fu)) * sc + bi;
                float4 qo = float4(b >> uchar4(4u)) * sc + bi;
                dst[u * 2]     = bfloat4(float4(qe.x, qo.x, qe.y, qo.y));
                dst[u * 2 + 1] = bfloat4(float4(qe.z, qo.z, qe.w, qo.w));
            }
        } else {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 8; ++u) dst[u] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (interior) {
            auto mA = tA.template slice<QBK, BM>(k0, row0);
            op.run(mA, tB, acc);
        } else {
            auto mA = tA.slice(k0, row0);
            op.run(mA, tB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (is_same_v<OutT, float>) {
        if (interior) {
            auto mC = tC.template slice<QBN, BM>(col0, row0);
            acc.store(mC);
        } else {
            auto mC = tC.slice(col0, row0);
            acc.store(mC);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                int gm = row0 + int(idx[1]);
                if (gm < M && gn < N) C[ulong(gm) * ulong(N) + ulong(gn)] = OutT(acc[i]);
            }
        }
    }
}

kernel void gemm_m4_q4_bf16(
    device bfloat* A [[buffer(0)]], device const uchar* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]], device const half* W_biases [[buffer(3)]],
    device bfloat* C [[buffer(4)]], constant int& M [[buffer(5)]], constant int& N [[buffer(6)]], constant int& K [[buffer(7)]], constant int& group_size [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q4_impl<32, bfloat>(A, W_data, W_scales, W_biases, C, B_tile, M, N, K, group_size, tgid, tid); }

kernel void gemm_m4_q4_fp32(
    device bfloat* A [[buffer(0)]], device const uchar* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]], device const half* W_biases [[buffer(3)]],
    device float* C [[buffer(4)]], constant int& M [[buffer(5)]], constant int& N [[buffer(6)]], constant int& K [[buffer(7)]], constant int& group_size [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q4_impl<32, float>(A, W_data, W_scales, W_biases, C, B_tile, M, N, K, group_size, tgid, tid); }

kernel void gemm_m4_q4_64x64_bf16(
    device bfloat* A [[buffer(0)]], device const uchar* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]], device const half* W_biases [[buffer(3)]],
    device bfloat* C [[buffer(4)]], constant int& M [[buffer(5)]], constant int& N [[buffer(6)]], constant int& K [[buffer(7)]], constant int& group_size [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q4_impl<64, bfloat>(A, W_data, W_scales, W_biases, C, B_tile, M, N, K, group_size, tgid, tid); }

kernel void gemm_m4_q4_64x64_fp32(
    device bfloat* A [[buffer(0)]], device const uchar* W_data [[buffer(1)]], device const half* W_scales [[buffer(2)]], device const half* W_biases [[buffer(3)]],
    device float* C [[buffer(4)]], constant int& M [[buffer(5)]], constant int& N [[buffer(6)]], constant int& K [[buffer(7)]], constant int& group_size [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q4_impl<64, float>(A, W_data, W_scales, W_biases, C, B_tile, M, N, K, group_size, tgid, tid); }

// Q6_G64 Tiled GEMM (BK=64, uchar4 vector dequant!)
template <int BM, typename OutT>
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
        BM, QBN, QBK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * QBN;
    int num_groups = K >> 6;
    bool interior = (row0 + BM - 1 < M) && (col0 + QBN - 1 < N);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, extents<int32_t, QBK, QBN>, tensor_inline> tB(B_tile, extents<int32_t, QBK, QBN>());
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));

    auto mA0 = tA.slice(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    int ln = int(tid >> 1);
    int lk0 = int(tid & 1u) * 32;
    int gn = col0 + ln;
    bool valid_n = gn < N;

    for (int k0 = 0; k0 < K; k0 += QBK) {
        if (valid_n) {
            int g = k0 >> 6;
            float sc = float(W_scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            float bi = float(W_biases[ulong(gn) * ulong(num_groups) + ulong(g)]);
            uint4   low = *reinterpret_cast<device const uint4*>(W_q4 + ulong(gn) * ulong(K >> 1) + ulong((k0 + lk0) >> 1));
            ushort4 hi  = *reinterpret_cast<device const ushort4*>(W_q2 + ulong(gn) * ulong(K >> 2) + ulong((k0 + lk0) >> 2));
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uchar4 b = as_type<uchar4>(low[u]);
                uint h = uint(hi[u]);
                uchar4 he = uchar4(uchar(h & 0x3u), uchar((h >> 4) & 0x3u), uchar((h >> 8) & 0x3u), uchar((h >> 12) & 0x3u)) << uchar4(4u);
                uchar4 ho = uchar4(uchar((h >> 2) & 0x3u), uchar((h >> 6) & 0x3u), uchar((h >> 10) & 0x3u), uchar((h >> 14) & 0x3u)) << uchar4(4u);
                float4 qe = float4((b & uchar4(0x0Fu)) | he) * sc + bi;
                float4 qo = float4((b >> uchar4(4u)) | ho) * sc + bi;
                dst[u * 2]     = bfloat4(float4(qe.x, qo.x, qe.y, qo.y));
                dst[u * 2 + 1] = bfloat4(float4(qe.z, qo.z, qe.w, qo.w));
            }
        } else {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(B_tile + ln * QBK + lk0);
            #pragma unroll
            for (int u = 0; u < 8; ++u) dst[u] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (interior) {
            auto mA = tA.template slice<QBK, BM>(k0, row0);
            op.run(mA, tB, acc);
        } else {
            auto mA = tA.slice(k0, row0);
            op.run(mA, tB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (is_same_v<OutT, float>) {
        if (interior) {
            auto mC = tC.template slice<QBN, BM>(col0, row0);
            acc.store(mC);
        } else {
            auto mC = tC.slice(col0, row0);
            acc.store(mC);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                int gm = row0 + int(idx[1]);
                if (gm < M && gn < N) C[ulong(gm) * ulong(N) + ulong(gn)] = OutT(acc[i]);
            }
        }
    }
}

kernel void gemm_m4_q6_g64_bf16(
    device bfloat* A [[buffer(0)]], device const uchar* W_q4 [[buffer(1)]], device const uchar* W_q2 [[buffer(2)]], device const half* W_scales [[buffer(3)]], device const half* W_biases [[buffer(4)]],
    device bfloat* C [[buffer(5)]], constant int& M [[buffer(6)]], constant int& N [[buffer(7)]], constant int& K [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q6_g64_impl<32, bfloat>(A, W_q4, W_q2, W_scales, W_biases, C, B_tile, M, N, K, tgid, tid); }

kernel void gemm_m4_q6_g64_fp32(
    device bfloat* A [[buffer(0)]], device const uchar* W_q4 [[buffer(1)]], device const uchar* W_q2 [[buffer(2)]], device const half* W_scales [[buffer(3)]], device const half* W_biases [[buffer(4)]],
    device float* C [[buffer(5)]], constant int& M [[buffer(6)]], constant int& N [[buffer(7)]], constant int& K [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q6_g64_impl<32, float>(A, W_q4, W_q2, W_scales, W_biases, C, B_tile, M, N, K, tgid, tid); }

kernel void gemm_m4_q6_g64_64x64_bf16(
    device bfloat* A [[buffer(0)]], device const uchar* W_q4 [[buffer(1)]], device const uchar* W_q2 [[buffer(2)]], device const half* W_scales [[buffer(3)]], device const half* W_biases [[buffer(4)]],
    device bfloat* C [[buffer(5)]], constant int& M [[buffer(6)]], constant int& N [[buffer(7)]], constant int& K [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q6_g64_impl<64, bfloat>(A, W_q4, W_q2, W_scales, W_biases, C, B_tile, M, N, K, tgid, tid); }

kernel void gemm_m4_q6_g64_64x64_fp32(
    device bfloat* A [[buffer(0)]], device const uchar* W_q4 [[buffer(1)]], device const uchar* W_q2 [[buffer(2)]], device const half* W_scales [[buffer(3)]], device const half* W_biases [[buffer(4)]],
    device float* C [[buffer(5)]], constant int& M [[buffer(6)]], constant int& N [[buffer(7)]], constant int& K [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{ threadgroup bfloat B_tile[QBN * QBK]; gemm_q6_g64_impl<64, float>(A, W_q4, W_q2, W_scales, W_biases, C, B_tile, M, N, K, tgid, tid); }
