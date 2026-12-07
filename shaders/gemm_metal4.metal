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

// ============================================================================
// Metal 4 Neural-Accelerator FlashAttention-2 Prefill (Paged FP16 & FP8 GQA!)
// Uses mpp::tensor_ops::matmul2d directly on Apple10 / M5 Pro matrix engine!
// BM = 32 (8 query tokens x 4 GQA Q-heads), BN = 32 (2 KV pages = 32 KV tokens), D = 128
// Threadgroup memory: Q(8KB) + KV(8KB) + S(4KB) + P(2KB) + meta(0.6KB) = 22.6 KB!
// Grid: (ceil(T / 8), num_kv_heads, 1), TG: (128, 1, 1) (4 simdgroups)
// ============================================================================
struct M4AttnParams {
    int T;
    int B_seqs;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    float scale;
    int layer_dense_idx;
    int num_type_layers;
    int num_pages;
    int page_size;
    int max_pages_per_seq;
    int sliding_window;
    int num_splits;
    int is_fp8;
};

static inline float4 m4_load_fp8x4(device const uchar* ptr, float sc) {
    uchar4 raw = *reinterpret_cast<device const uchar4*>(ptr);
    return float4(fp8_e4m3_to_fp32(raw.x),
                  fp8_e4m3_to_fp32(raw.y),
                  fp8_e4m3_to_fp32(raw.z),
                  fp8_e4m3_to_fp32(raw.w)) * sc;
}

kernel void attn_full_prefill_m4(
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
    constant M4AttnParams& p         [[buffer(12)]],
    device const SeqSpan* spans      [[buffer(13)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.z);
    if (b >= p.B_seqs) return;
    SeqSpan sp = spans[b];
    int span_end = sp.tok_start + sp.tok_count;
    int tok_base = sp.tok_start + int(tgid.x) * 8;
    int kvh      = int(tgid.y);
    if (tok_base >= span_end || kvh >= p.num_kv_heads) return;

    int tok_end = min(span_end, tok_base + 8);
    int slot = sp.slot_id;
    int max_kv_len = positions[tok_end - 1] + 1;
    int qh0 = kvh * 4;

    threadgroup half  Q_tile[32 * 128];  // 8 KB
    threadgroup half  KV_tile[32 * 128]; // 8 KB (reused for K then V!)
    threadgroup float S_tile[32 * 32];   // 4 KB
    threadgroup half  P_tile[32 * 32];   // 2 KB
    threadgroup int   row_pos[32];
    threadgroup float row_gate[32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    threadgroup float row_rescale[32];

    // Load Q[32, 128] once into threadgroup memory (coalesced 4-elem loads)
    threadgroup half4* q_dst = reinterpret_cast<threadgroup half4*>(Q_tile);
    for (int idx = int(tid); idx < 1024; idx += 128) {
        int r = idx >> 5;
        int dv = idx & 31;
        int tok = tok_base + (r >> 2);
        int qh = qh0 + (r & 3);
        if (tok < span_end) {
            ulong off = (ulong(tok) * ulong(p.num_q_heads) + ulong(qh)) * 128ul + ulong(dv * 4);
            q_dst[idx] = half4(float4(*reinterpret_cast<device const bfloat4*>(q_buf + off)));
        } else {
            q_dst[idx] = half4(half(0.0f));
        }
    }
    if (tid < 32u) {
        int r = int(tid);
        int tok = tok_base + (r >> 2);
        int qh = qh0 + (r & 3);
        row_pos[r]     = (tok < span_end) ? positions[tok] : -1;
        row_gate[r]    = (tok < span_end) ? sigmoid_f32(gate_buf[ulong(tok) * ulong(p.num_q_heads) + ulong(qh)]) : 0.0f;
        row_m[r]       = -INFINITY;
        row_l[r]       = 0.0f;
        row_rescale[r] = 0.0f;
    }

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = matmul2d_descriptor(
        32, 128, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    tensor<threadgroup half,  extents<int32_t, 128, 32>, tensor_inline> tQ(Q_tile,  extents<int32_t, 128, 32>());
    tensor<threadgroup half,  extents<int32_t, 128, 32>, tensor_inline> tK(KV_tile, extents<int32_t, 128, 32>());
    tensor<threadgroup float, extents<int32_t, 32,  32>, tensor_inline> tS(S_tile,  extents<int32_t, 32,  32>());
    tensor<threadgroup half,  extents<int32_t, 32,  32>, tensor_inline> tP(P_tile,  extents<int32_t, 32,  32>());
    tensor<threadgroup half,  extents<int32_t, 128, 32>, tensor_inline> tV(KV_tile, extents<int32_t, 128, 32>());

    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) accO[i] = 0.0f;
    }

    device const int* pt_row = page_table + ulong(slot) * ulong(p.max_pages_per_seq);
    ulong layer_page_base = ulong(p.layer_dense_idx) * ulong(p.num_pages);
    threadgroup half4* kv_dst = reinterpret_cast<threadgroup half4*>(KV_tile);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kv_base = 0; kv_base < max_kv_len; kv_base += 32) {
        int page0 = kv_base >> 4;
        int phys0 = pt_row[page0];
        int phys1 = ((kv_base + 16) < max_kv_len) ? pt_row[page0 + 1] : phys0;

        // 1. Load K tile [32, 128] (2 KV pages)
        for (int idx = int(tid); idx < 1024; idx += 128) {
            int tk = idx >> 5;
            int dv = idx & 31;
            int kp = kv_base + tk;
            if (kp < max_kv_len) {
                int phys = (tk < 16) ? phys0 : phys1;
                ulong sidx = ((layer_page_base + ulong(phys)) * ulong(p.num_kv_heads) + ulong(kvh)) * 16ul + ulong(tk & 15);
                ulong koff = sidx * 128ul + ulong(dv * 4);
                if (p.is_fp8) {
                    kv_dst[idx] = half4(m4_load_fp8x4(k_pool_fp8 + koff, float(k_scales_fp8[sidx])));
                } else {
                    kv_dst[idx] = *reinterpret_cast<device const half4*>(k_pool_fp16 + koff);
                }
            } else {
                kv_dst[idx] = half4(half(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[32, 32] = Q[32, 128] @ K[32, 128]^T on M5 Neural Accelerator!
        op_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online Softmax across all 32 rows (4 sgs x 8 rows/sg, 32 lanes = 32 keys!)
        int r0 = int(sg) * 8;
        for (int r = r0; r < r0 + 8; ++r) {
            int tp = row_pos[r];
            int kp = kv_base + int(lane);
            bool valid = (kp <= tp && kp < max_kv_len);
            float sc = valid ? (S_tile[r * 32 + int(lane)] * p.scale) : -INFINITY;
            float rmax = simd_max(sc);
            float m_old = row_m[r];
            float l_old = row_l[r];
            float m_new = max(m_old, rmax);
            float pv = (valid && m_new > -INFINITY) ? exp(sc - m_new) : 0.0f;
            float rl = simd_sum(pv);
            float rescale = (l_old > 0.0f && m_new > -INFINITY) ? exp(m_old - m_new) : 0.0f;
            if (lane == 0) {
                row_m[r]       = m_new;
                row_l[r]       = l_old * rescale + rl;
                row_rescale[r] = rescale;
            }
            P_tile[r * 32 + int(lane)] = half(pv);
        }

        // 4. Load V tile [32, 128] (reusing KV_tile; op_qk already finished before barrier!)
        for (int idx = int(tid); idx < 1024; idx += 128) {
            int tk = idx >> 5;
            int dv = idx & 31;
            int kp = kv_base + tk;
            if (kp < max_kv_len) {
                int phys = (tk < 16) ? phys0 : phys1;
                ulong sidx = ((layer_page_base + ulong(phys)) * ulong(p.num_kv_heads) + ulong(kvh)) * 16ul + ulong(tk & 15);
                ulong voff = sidx * 128ul + ulong(dv * 4);
                if (p.is_fp8) {
                    kv_dst[idx] = half4(m4_load_fp8x4(v_pool_fp8 + voff, float(v_scales_fp8[sidx])));
                } else {
                    kv_dst[idx] = *reinterpret_cast<device const half4*>(v_pool_fp16 + voff);
                }
            } else {
                kv_dst[idx] = half4(half(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale running accumulator + O[32, 128] += P[32, 32] @ V[32, 128] on Neural Accelerator!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) {
                auto idx = accO.get_multidimensional_index(i);
                accO[i] *= row_rescale[idx[1]];
            }
        }
        op_pv.run(tP, tV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Fuse sigmoid gate + normalize + write output
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            int d = int(idx[0]);
            int r = int(idx[1]);
            int tok = tok_base + (r >> 2);
            if (tok < span_end) {
                int qh = qh0 + (r & 3);
                float l_val = row_l[r];
                float out_v = (l_val > 0.0f) ? (accO[i] * (row_gate[r] / l_val)) : 0.0f;
                attn_out[((ulong(tok) * ulong(p.num_q_heads) + ulong(qh)) * 128ul) + ulong(d)] = bfloat(out_v);
            }
        }
    }
}
