#ifndef VOLTRON_COMMON_METAL
#define VOLTRON_COMMON_METAL

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Per-sequence span descriptor within a packed variable-length batch
struct SeqSpan {
    int tok_start;   // start token index in [0, T_total)
    int tok_count;   // number of tokens for this sequence in the batch
    int start_pos;   // position_id of the first token in this chunk
    int slot_id;     // slot index in KVCacheManager [0, max_batch)
};

// Shared math helpers
inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Fast OCP FP8 E4M3FN encode/decode (bias=7, max=448.0, no Inf, NaN=0x7F/0xFF)
inline uchar fp32_to_fp8_e4m3(float v) {
    uint bits = as_type<uint>(v);
    uint sign = (bits >> 24) & 0x80u;
    float av = fabs(v);
    if (!(av == av)) {
        return uchar(sign | 0x7Fu);
    }
    if (av >= 448.0f) {
        return uchar(sign | 0x7Eu);
    }
    if (av == 0.0f) {
        return uchar(sign);
    }
    // Extract fp32 exponent and mantissa
    uint abits = bits & 0x7FFFFFFFu;
    int exp32 = int(abits >> 23) - 127;
    uint mant32 = abits & 0x007FFFFFu;

    if (exp32 < -6) {
        // Subnormal E4M3: value = (m / 8) * 2^-6 = m * 2^-9 -> m = round(av * 512)
        uint m = uint(rint(av * 512.0f));
        if (m >= 8u) {
            return uchar(sign | 0x08u); // smallest normal 2^-6
        }
        return uchar(sign | m);
    }

    int exp8 = exp32 + 7; // in [1, 15]
    // Round mantissa to 3 bits (round-to-nearest-even)
    uint mant_hi = mant32 >> 20;
    uint rem = mant32 & 0x000FFFFFu;
    uint half_ulp = 0x00080000u;
    if (rem > half_ulp || (rem == half_ulp && (mant_hi & 1u))) {
        mant_hi += 1u;
        if (mant_hi == 8u) {
            mant_hi = 0u;
            exp8 += 1;
        }
    }
    if (exp8 > 15 || (exp8 == 15 && mant_hi >= 7u)) {
        return uchar(sign | 0x7Eu);
    }
    return uchar(sign | (uint(exp8) << 3) | mant_hi);
}

inline float fp8_e4m3_to_fp32(uchar bits) {
    uint sign = (uint(bits) & 0x80u) << 24;
    uint exp8 = (uint(bits) >> 3) & 0x0Fu;
    uint mant8 = uint(bits) & 0x07u;
    if (exp8 == 0u) {
        if (mant8 == 0u) return as_type<float>(sign);
        float val = float(mant8) * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    if (exp8 == 15u && mant8 == 7u) {
        return NAN;
    }
    uint exp32 = (exp8 + 120u) << 23; // (exp8 - 7 + 127)
    uint mant32 = mant8 << 20;
    return as_type<float>(sign | exp32 | mant32);
}

// Deterministic 10-round Philox-4x32 matching src/spec_decode.cpp bit-for-bit
inline uint philox_u32(ulong seed, uint step, uint stream_id) {
    uint a = step;
    uint b = stream_id;
    uint c = 0u;
    uint d = 0u;
    uint k0 = uint(seed & 0xFFFFFFFFul);
    uint k1 = uint(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        ulong ac = ulong(a) * 0xD2511F53ul;
        ulong cc = ulong(c) * 0xCD9E8D57ul;
        a = uint(cc >> 32) ^ b ^ k0;
        b = uint(cc & 0xFFFFFFFFul);
        c = uint(ac >> 32) ^ d ^ k1;
        d = uint(ac & 0xFFFFFFFFul);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return a;
}

inline float philox_uniform(ulong seed, uint step, uint stream_id) {
    return float(philox_u32(seed, step, stream_id) >> 8) * (1.0f / 16777216.0f);
}

#ifndef VOLTRON_AS_HEADER

// ============================================================================
// Core Utility Kernels (compiled once into common.air)
// ============================================================================

// Embedding table gather: out[t, d] = embed[token_ids[t], d]
// Grid: (ceil(hidden/4), T, 1), TG: (256, 1, 1)
kernel void embed_lookup_bf16(
    device const bfloat* embed_table [[buffer(0)]],
    device const int* token_ids      [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant int& hidden             [[buffer(3)]],
    constant int& T                  [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    int d4 = int(gid.x) * 4;
    int t = int(gid.y);
    if (t >= T || d4 >= hidden) return;
    int tok = token_ids[t];
    device const ushort4* src = reinterpret_cast<device const ushort4*>(embed_table + ulong(tok) * ulong(hidden) + d4);
    device ushort4* dst = reinterpret_cast<device ushort4*>(out + ulong(t) * ulong(hidden) + d4);
    *dst = *src;
}

// Exact Lfm3RMSNorm: out = weight * bfloat(x_f32 * rsqrt(mean(x_f32^2) + eps))
// Grid: (T, 1, 1), TG: (256, 1, 1) (8 simdgroups)
kernel void rms_norm_bf16(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* weight      [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant int& hidden             [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_sums[8];
    ulong row_off = ulong(tgid) * ulong(hidden);
    device const bfloat* xr = x + row_off;
    device bfloat* orow = out + row_off;

    float sum_sq = 0.0f;
    for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(xr + i);
        float4 vf = float4(v);
        sum_sq += dot(vf, vf);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg == 0) {
        total = (lane < 8) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(hidden) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(xr + i);
        bfloat4 w = *reinterpret_cast<device const bfloat4*>(weight + i);
        bfloat4 normed = bfloat4(float4(v) * inv_rms);
        bfloat4 scaled = bfloat4(float4(w) * float4(normed));
        *reinterpret_cast<device bfloat4*>(orow + i) = scaled;
    }
}

// Fused sandwich norm + residual add:
// x[t, d] = x[t, d] + RMSNorm(op_out[t, d], weight[d], eps)
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void rms_norm_residual_add_bf16(
    device bfloat* x                 [[buffer(0)]],
    device const bfloat* op_out      [[buffer(1)]],
    device const bfloat* weight      [[buffer(2)]],
    constant int& hidden             [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    constant int& use_norm           [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    ulong row_off = ulong(tgid) * ulong(hidden);
    device bfloat* xr = x + row_off;
    device const bfloat* opr = op_out + row_off;

    if (!use_norm) {
        for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
            bfloat4 xv = *reinterpret_cast<device const bfloat4*>(xr + i);
            bfloat4 ov = *reinterpret_cast<device const bfloat4*>(opr + i);
            *reinterpret_cast<device bfloat4*>(xr + i) = bfloat4(float4(xv) + float4(ov));
        }
        return;
    }

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(opr + i);
        float4 vf = float4(v);
        sum_sq += dot(vf, vf);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = (lane < 8) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(hidden) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
        bfloat4 ov = *reinterpret_cast<device const bfloat4*>(opr + i);
        bfloat4 w  = *reinterpret_cast<device const bfloat4*>(weight + i);
        bfloat4 xv = *reinterpret_cast<device const bfloat4*>(xr + i);
        bfloat4 normed = bfloat4(float4(ov) * inv_rms);
        bfloat4 scaled = bfloat4(float4(w) * float4(normed));
        *reinterpret_cast<device bfloat4*>(xr + i) = bfloat4(float4(xv) + float4(scaled));
    }
}

// Fused sandwich post-norm + residual add + NEXT pre-RMSNorm in ONE kernel!
// Eliminates 42 dispatches, 42 barriers, and 42 round-trips to x_buf_ per token!
// Exact BF16 rounding matches (rms_norm_residual_add_bf16 + rms_norm_bf16) bit-for-bit!
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void rms_norm_res_add_norm_bf16(
    device bfloat* x                 [[buffer(0)]], // in/out residual stream [T, H]
    device const bfloat* op_out      [[buffer(1)]], // operator / FFN output [T, H]
    device const bfloat* post_w      [[buffer(2)]], // post_operator_norm / post_ffn_norm [H]
    device const bfloat* next_w      [[buffer(3)]], // next ffn_norm / operator_norm / final_norm [H]
    device bfloat* norm_out          [[buffer(4)]], // normalized output for next block [T, H]
    constant int& hidden             [[buffer(5)]],
    constant float& eps              [[buffer(6)]],
    constant int& use_post_norm      [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_sums[8];
    threadgroup float sg_sums2[8];
    threadgroup float tg_out[2];
    ulong row_off = ulong(tgid) * ulong(hidden);
    device bfloat* xr = x + row_off;
    device const bfloat* opr = op_out + row_off;
    device bfloat* nr = norm_out + row_off;

    float inv_rms_post = 1.0f;
    if (use_post_norm) {
        float sum_sq = 0.0f;
        for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
            float4 vf = float4(*reinterpret_cast<device const bfloat4*>(opr + i));
            sum_sq += dot(vf, vf);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
            if (lane == 0) tg_out[0] = rsqrt(tot / float(hidden) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms_post = tg_out[0];
    }

    // Pass 2: update residual x in-place AND accumulate sum_sq for next RMSNorm!
    // For hidden == 2048, each thread owns exactly 2 bfloat4s (8 elements) -> keep in registers!
    bfloat4 x_cache0 = bfloat4(bfloat(0.0f));
    bfloat4 x_cache1 = bfloat4(bfloat(0.0f));
    float next_sum_sq = 0.0f;
    int iter = 0;
    for (int i = int(tid) * 4; i < hidden; i += 256 * 4, ++iter) {
        bfloat4 ov = *reinterpret_cast<device const bfloat4*>(opr + i);
        bfloat4 xv = *reinterpret_cast<device const bfloat4*>(xr + i);
        bfloat4 added;
        if (use_post_norm) {
            bfloat4 w = *reinterpret_cast<device const bfloat4*>(post_w + i);
            bfloat4 normed = bfloat4(float4(ov) * inv_rms_post);
            bfloat4 scaled = bfloat4(float4(w) * float4(normed));
            added = bfloat4(float4(xv) + float4(scaled));
        } else {
            added = bfloat4(float4(xv) + float4(ov));
        }
        *reinterpret_cast<device bfloat4*>(xr + i) = added;
        float4 af = float4(added);
        next_sum_sq += dot(af, af);
        if (iter == 0) x_cache0 = added;
        else if (iter == 1) x_cache1 = added;
    }

    next_sum_sq = simd_sum(next_sum_sq);
    if (lane == 0) sg_sums2[sg] = next_sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum((lane < 8) ? sg_sums2[lane] : 0.0f);
        if (lane == 0) tg_out[1] = rsqrt(tot / float(hidden) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms_next = tg_out[1];

    // Pass 3: write norm_out directly from registers (no reload of x for hidden <= 2048!)
    iter = 0;
    for (int i = int(tid) * 4; i < hidden; i += 256 * 4, ++iter) {
        bfloat4 v = (iter == 0) ? x_cache0 : ((iter == 1) ? x_cache1 : *reinterpret_cast<device const bfloat4*>(xr + i));
        bfloat4 w = *reinterpret_cast<device const bfloat4*>(next_w + i);
        bfloat4 normed = bfloat4(float4(v) * inv_rms_next);
        *reinterpret_cast<device bfloat4*>(nr + i) = bfloat4(float4(w) * float4(normed));
    }
}

// Fused gather + final RMSNorm for logit rows only:
// out[i, :] = RMSNorm(x[logit_indices[i], :], weight, eps)
// Grid: (num_logits, 1, 1), TG: (256, 1, 1)
kernel void gather_rms_norm_bf16(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* weight      [[buffer(1)]],
    device const int* logit_indices  [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant int& hidden             [[buffer(4)]],
    constant float& eps              [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_sums[8];
    int src_row = logit_indices[tgid];
    device const bfloat* xr = x + ulong(src_row) * ulong(hidden);
    device bfloat* orow = out + ulong(tgid) * ulong(hidden);

    float sum_sq = 0.0f;
    for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(xr + i);
        float4 vf = float4(v);
        sum_sq += dot(vf, vf);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = (lane < 8) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(hidden) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (int i = int(tid) * 4; i < hidden; i += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(xr + i);
        bfloat4 w = *reinterpret_cast<device const bfloat4*>(weight + i);
        bfloat4 normed = bfloat4(float4(v) * inv_rms);
        bfloat4 scaled = bfloat4(float4(w) * float4(normed));
        *reinterpret_cast<device bfloat4*>(orow + i) = scaled;
    }
}

// Elementwise SwiGLU in-place: gate[i] = silu(gate[i]) * up[i]
// Grid: (ceil(total_elems/4), 1, 1), TG: (256, 1, 1)
kernel void swiglu_elem_bf16(
    device bfloat* gate              [[buffer(0)]],
    device const bfloat* up          [[buffer(1)]],
    constant int& total_elems        [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    int idx = int(gid) * 4;
    if (idx >= total_elems) return;
    bfloat4 g = *reinterpret_cast<device const bfloat4*>(gate + idx);
    bfloat4 u = *reinterpret_cast<device const bfloat4*>(up + idx);
    float4 gf = float4(g);
    float4 uf = float4(u);
    float4 sg = gf / (1.0f + exp(-gf));
    bfloat4 res = bfloat4(float4(bfloat4(sg)) * uf);
    *reinterpret_cast<device bfloat4*>(gate + idx) = res;
}

#endif // VOLTRON_AS_HEADER
#endif // VOLTRON_COMMON_METAL
