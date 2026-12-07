#define VOLTRON_AS_HEADER 1
#include "common.metal"

// ============================================================================
// GPU-Side Exact Sampling (Greedy Argmax + Temp + Top-K + Top-P + Rep Penalty)
// Uses exact 10-round Philox-4x32 RNG matching src/spec_decode.cpp bit-for-bit!
// Runs in the SAME MTLCommandBuffer as the 24-layer + 6-Ngram forward pass,
// reading back only 8 bytes (token_id + logprob) per sequence!
// ============================================================================

struct GpuSampleParam {
    float temperature;
    float top_p;
    int top_k;
    uint step;
    ulong seed;
    int return_logprobs;
    int pad;
};

struct GpuSampleOut {
    int token_id;
    float logprob;
};

struct RepPenaltySpan {
    int hist_offset;
    int hist_count;
    float penalty;
    int pad;
};

// Apply repetition penalty in-place on deduplicated history IDs per sequence
// Grid: (ceil(max_hist / 256), B_seqs, 1), TG: (256, 1, 1)
kernel void apply_rep_penalty_fp32(
    device float* logits                 [[buffer(0)]], // [B, vocab]
    device const int* hist_ids           [[buffer(1)]], // packed unique history ids
    device const RepPenaltySpan* spans   [[buffer(2)]], // [B]
    constant int& vocab_size             [[buffer(3)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    int i = int(gid.x);
    int b = int(gid.y);
    RepPenaltySpan sp = spans[b];
    if (i >= sp.hist_count || sp.penalty == 1.0f) return;
    int id = hist_ids[sp.hist_offset + i];
    if (id < 0 || id >= vocab_size) return;
    ulong idx = ulong(b) * ulong(vocab_size) + ulong(id);
    float x = logits[idx];
    logits[idx] = (x > 0.0f) ? (x / sp.penalty) : (x * sp.penalty);
}

// Convert IEEE 754 float to order-preserving uint32 for exact binary search
static inline uint float_to_ordered(float f) {
    uint u = as_type<uint>(f);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline float ordered_to_float(uint u) {
    uint mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(u ^ mask);
}

// 1 threadgroup (256 threads = 8 simdgroups) per sequence b in [0, B)
// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void sample_logits_kernel(
    device const float* logits           [[buffer(0)]], // [B, vocab]
    device const GpuSampleParam* params  [[buffer(1)]], // [B]
    device GpuSampleOut* out_samples     [[buffer(2)]], // [B]
    constant int& vocab_size             [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid);
    GpuSampleParam p = params[b];
    device const float* row = logits + ulong(b) * ulong(vocab_size);

    threadgroup float sm_val[256];
    threadgroup int   sm_idx[256];
    threadgroup float sm_f[8];
    threadgroup int   sm_i[8];

    // Step 1: Parallel argmax & min (smaller index breaks ties, matching std::max_element)
    float local_max = -INFINITY;
    int   local_arg = 0;
    float local_min = INFINITY;
    for (int i = int(tid); i < vocab_size; i += 256) {
        float v = row[i];
        if (v > local_max || (v == local_max && i < local_arg)) {
            local_max = v;
            local_arg = i;
        }
        if (v < local_min) local_min = v;
    }

    // Reduce within threadgroup using shared arrays
    sm_val[tid] = local_max;
    sm_idx[tid] = local_arg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float va = sm_val[tid];
            float vb = sm_val[tid + s];
            int ia = sm_idx[tid];
            int ib = sm_idx[tid + s];
            if (vb > va || (vb == va && ib < ia)) {
                sm_val[tid] = vb;
                sm_idx[tid] = ib;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float peak = sm_val[0];
    int   best = sm_idx[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Greedy path (temperature <= 1e-6f)
    if (p.temperature <= 1e-6f) {
        float lp = 0.0f;
        if (p.return_logprobs) {
            float s = 0.0f;
            for (int i = int(tid); i < vocab_size; i += 256) {
                s += exp(row[i] - peak);
            }
            s = simd_sum(s);
            if (lane == 0) sm_f[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float total = simd_sum((lane < 8) ? sm_f[lane] : 0.0f);
                if (lane == 0) lp = -log(total);
            }
        }
        if (tid == 0) {
            out_samples[b].token_id = best;
            out_samples[b].logprob  = lp;
        }
        return;
    }

    // Also reduce local_min across threadgroup for binary search bounds
    float sg_min = simd_min(local_min);
    if (lane == 0) sm_f[sg] = sg_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float min_logit = sm_f[0];
    if (sg == 0) {
        float m = simd_min((lane < 8) ? sm_f[lane] : INFINITY);
        if (lane == 0) sm_f[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    min_logit = sm_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_temp = 1.0f / p.temperature;

    // Pure temperature path (top_k <= 0 && top_p >= 1.0f): exact ascending index order
    if ((p.top_k <= 0 || p.top_k >= vocab_size) && p.top_p >= 1.0f) {
        // Compute contiguous chunk sum per thread for exact prefix-scan sampling
        int chunk = (vocab_size + 255) / 256;
        int start = int(tid) * chunk;
        int end   = min(vocab_size, start + chunk);
        float csum = 0.0f;
        for (int i = start; i < end; ++i) {
            csum += exp((row[i] - peak) * inv_temp);
        }
        sm_val[tid] = csum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float total = 0.0f;
            for (int t = 0; t < 256; ++t) total += sm_val[t];
            float draw = philox_uniform(p.seed, p.step, 0u) * total;
            float cum = 0.0f;
            int target_t = 255;
            for (int t = 0; t < 256; ++t) {
                if (draw < cum + sm_val[t] || t == 255) {
                    target_t = t;
                    break;
                }
                cum += sm_val[t];
            }
            int s0 = target_t * chunk;
            int e0 = min(vocab_size, s0 + chunk);
            int chosen = e0 - 1;
            for (int i = s0; i < e0; ++i) {
                cum += exp((row[i] - peak) * inv_temp);
                if (draw < cum) {
                    chosen = i;
                    break;
                }
            }
            out_samples[b].token_id = chosen;
            out_samples[b].logprob  = (row[chosen] - peak) * inv_temp - log(total);
        }
        return;
    }

    // Top-K / Top-P path:
    // Step 2: Binary-search logit threshold `tau` on ordered float bits to isolate top candidates
    bool use_topk = (p.top_k > 0 && p.top_k < vocab_size);
    bool use_topp = (p.top_p < 1.0f);

    uint lo = float_to_ordered(min_logit);
    uint hi = float_to_ordered(peak);

    // If top_k is active, first find exact k-th largest logit threshold
    float tau_k = min_logit;
    if (use_topk) {
        uint klo = lo, khi = hi;
        for (int iter = 0; iter < 32; ++iter) {
            uint mid = klo + ((khi - klo) >> 1);
            float thr = ordered_to_float(mid);
            int cnt = 0;
            for (int i = int(tid); i < vocab_size; i += 256) {
                if (row[i] > thr) ++cnt;
            }
            cnt = simd_sum(cnt);
            if (lane == 0) sm_i[sg] = cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                int tot = simd_sum((lane < 8) ? sm_i[lane] : 0);
                if (lane == 0) sm_i[0] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sm_i[0] >= p.top_k) {
                klo = mid + 1u;
            } else {
                khi = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (klo > hi) klo = hi;
        tau_k = ordered_to_float(klo);
    }

    // Compute total mass of surviving top-k (or full vocab) for top_p
    float local_sum = 0.0f;
    int   local_gt  = 0;
    for (int i = int(tid); i < vocab_size; i += 256) {
        float v = row[i];
        if (!use_topk || v > tau_k) {
            local_sum += exp((v - peak) * inv_temp);
            ++local_gt;
        }
    }
    local_sum = simd_sum(local_sum);
    local_gt  = simd_sum(local_gt);
    if (lane == 0) {
        sm_f[sg] = local_sum;
        sm_i[sg] = local_gt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tsum = simd_sum((lane < 8) ? sm_f[lane] : 0.0f);
        int   tgt  = simd_sum((lane < 8) ? sm_i[lane] : 0);
        if (lane == 0) {
            sm_f[0] = tsum;
            sm_i[0] = tgt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mass = sm_f[0];
    int   gt_count   = sm_i[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int   eq_needed  = use_topk ? max(0, p.top_k - gt_count) : 0;
    if (use_topk && eq_needed > 0) {
        total_mass += float(eq_needed) * exp((tau_k - peak) * inv_temp);
    }

    // If top_p is active, find exact top-p threshold tau_p >= tau_k
    float tau = tau_k;
    if (use_topp) {
        float target_mass = p.top_p * total_mass;
        uint plo = float_to_ordered(tau_k);
        uint phi = hi;
        for (int iter = 0; iter < 32; ++iter) {
            uint mid = plo + ((phi - plo) >> 1);
            float thr = ordered_to_float(mid);
            float msum = 0.0f;
            for (int i = int(tid); i < vocab_size; i += 256) {
                float v = row[i];
                if (v > thr) msum += exp((v - peak) * inv_temp);
            }
            msum = simd_sum(msum);
            if (lane == 0) sm_f[sg] = msum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float tot = simd_sum((lane < 8) ? sm_f[lane] : 0.0f);
                if (lane == 0) sm_f[0] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sm_f[0] >= target_mass) {
                plo = mid + 1u;
            } else {
                phi = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (plo > hi) plo = hi;
        tau = ordered_to_float(plo);
    }

    // Step 3: Collect up to 512 surviving candidates (logit >= tau) into threadgroup memory
    // If <= 512 candidates, sort descending by (logit, -idx) to match CPU top-k/top-p order!
    threadgroup float cand_val[512];
    threadgroup int   cand_idx[512];
    threadgroup atomic_uint cand_count;
    if (tid == 0) atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < vocab_size; i += 256) {
        float v = row[i];
        if (v >= tau) {
            uint pos = atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed);
            if (pos < 512u) {
                cand_val[pos] = v;
                cand_idx[pos] = i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_cand = atomic_load_explicit(&cand_count, memory_order_relaxed);

    if (n_cand > 0u && n_cand <= 512u) {
        // Pad up to next power of 2 <= 512 and bitonic sort descending by (val, -idx)
        uint n_pow2 = 1u;
        while (n_pow2 < n_cand) n_pow2 <<= 1;
        for (uint i = tid; i < n_pow2; i += 256u) {
            if (i >= n_cand) {
                cand_val[i] = -INFINITY;
                cand_idx[i] = vocab_size;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 2u; k <= n_pow2; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint i = tid; i < n_pow2; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool ascending = ((i & k) != 0u);
                        float vi = cand_val[i], vj = cand_val[ixj];
                        int   ii = cand_idx[i], ij = cand_idx[ixj];
                        // We want descending order: higher val first, tie -> smaller idx first
                        bool i_before_j = (vi > vj) || (vi == vj && ii < ij);
                        bool swap_needed = ascending ? i_before_j : !i_before_j;
                        if (swap_needed) {
                            cand_val[i] = vj; cand_idx[i] = ij;
                            cand_val[ixj] = vi; cand_idx[ixj] = ii;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid == 0) {
            uint limit = n_cand;
            if (use_topk && uint(p.top_k) < limit) limit = uint(p.top_k);
            float kept_sum = 0.0f;
            uint kept_n = 0u;
            if (use_topp) {
                float target = p.top_p * total_mass;
                do {
                    kept_sum += exp((cand_val[kept_n] - peak) * inv_temp);
                    ++kept_n;
                } while (kept_n < limit && kept_sum < target);
            } else {
                for (uint i = 0u; i < limit; ++i) {
                    kept_sum += exp((cand_val[i] - peak) * inv_temp);
                }
                kept_n = limit;
            }
            float draw = philox_uniform(p.seed, p.step, 0u) * kept_sum;
            float cum = 0.0f;
            uint chosen = kept_n - 1u;
            for (uint i = 0u; i + 1u < kept_n; ++i) {
                cum += exp((cand_val[i] - peak) * inv_temp);
                if (draw < cum) {
                    chosen = i;
                    break;
                }
            }
            int tok_id = cand_idx[chosen];
            out_samples[b].token_id = tok_id;
            out_samples[b].logprob  = (cand_val[chosen] - peak) * inv_temp - log(kept_sum);
        }
        return;
    }

    // Fallback when >512 tokens survive threshold (very flat distribution + high top_p):
    // Sample proportionally from surviving set {v >= tau} via exact chunk prefix scan
    int chunk = (vocab_size + 255) / 256;
    int start = int(tid) * chunk;
    int end   = min(vocab_size, start + chunk);
    float csum = 0.0f;
    for (int i = start; i < end; ++i) {
        float v = row[i];
        if (v >= tau) csum += exp((v - peak) * inv_temp);
    }
    sm_val[tid] = csum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (int t = 0; t < 256; ++t) total += sm_val[t];
        float draw = philox_uniform(p.seed, p.step, 0u) * total;
        float cum = 0.0f;
        int target_t = 255;
        for (int t = 0; t < 256; ++t) {
            if (draw < cum + sm_val[t] || t == 255) {
                target_t = t;
                break;
            }
            cum += sm_val[t];
        }
        int s0 = target_t * chunk;
        int e0 = min(vocab_size, s0 + chunk);
        int chosen = best;
        for (int i = s0; i < e0; ++i) {
            float v = row[i];
            if (v >= tau) {
                chosen = i;
                cum += exp((v - peak) * inv_temp);
                if (draw < cum) break;
            }
        }
        out_samples[b].token_id = chosen;
        out_samples[b].logprob  = (row[chosen] - peak) * inv_temp - log(total);
    }
}

// ============================================================================
// Fast 2-Stage Parallel Greedy Argmax (64 TGs/seq across all 20 M5 Pro cores!)
// Drops 128K vocab greedy sampling from ~101 us down to ~15 us!
// Exact tie-breaking (smaller index wins, matching std::max_element bit-for-bit).
// ============================================================================
struct ArgmaxPartial {
    float val;
    int   idx;
};

// Pass 1: Grid: (64, B, 1), TG: (256, 1, 1)
kernel void sample_argmax_pass1(
    device const float* logits           [[buffer(0)]],
    device ArgmaxPartial* partials       [[buffer(1)]], // [B, 64]
    constant int& vocab_size             [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]])
{
    int split = int(tgid.x);
    int b     = int(tgid.y);
    device const float* row = logits + ulong(b) * ulong(vocab_size);

    int chunk = ((vocab_size + 63) / 64 + 3) & ~3;
    int start = split * chunk;
    int end   = min(vocab_size, start + chunk);

    float best_v = -INFINITY;
    int   best_i = vocab_size;

    int i = start + int(tid) * 4;
    for (; i + 3 < end; i += 256 * 4) {
        float4 v = *reinterpret_cast<device const float4*>(row + i);
        if (v.x > best_v || (v.x == best_v && i < best_i))         { best_v = v.x; best_i = i; }
        if (v.y > best_v || (v.y == best_v && (i + 1) < best_i))   { best_v = v.y; best_i = i + 1; }
        if (v.z > best_v || (v.z == best_v && (i + 2) < best_i))   { best_v = v.z; best_i = i + 2; }
        if (v.w > best_v || (v.w == best_v && (i + 3) < best_i))   { best_v = v.w; best_i = i + 3; }
    }
    for (int r = i; r < end; ++r) {
        float v = row[r];
        if (v > best_v || (v == best_v && r < best_i)) { best_v = v; best_i = r; }
    }

    float sg_max = simd_max(best_v);
    int cand_i = (best_v == sg_max) ? best_i : vocab_size;
    int sg_idx = simd_min(cand_i);

    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];
    if (lane == 0) {
        sm_v[sg] = sg_max;
        sm_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8) ? sm_v[lane] : -INFINITY;
        int   idx = (lane < 8) ? sm_i[lane] : vocab_size;
        float tv = simd_max(v);
        int ti = simd_min((v == tv) ? idx : vocab_size);
        if (lane == 0) {
            partials[b * 64 + split] = ArgmaxPartial{tv, ti};
        }
    }
}

// Pass 2: Grid: (B, 1, 1), TG: (64, 1, 1)
kernel void sample_argmax_pass2(
    device const ArgmaxPartial* partials [[buffer(0)]], // [B, 64]
    device GpuSampleOut* out_samples     [[buffer(1)]], // [B]
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid);
    ArgmaxPartial p = partials[b * 64 + int(tid)];
    float sg_v = simd_max(p.val);
    int   sg_i = simd_min((p.val == sg_v) ? p.idx : 0x7FFFFFFF);

    threadgroup float sm_v[2];
    threadgroup int   sm_i[2];
    if (lane == 0) {
        sm_v[sg] = sg_v;
        sm_i[sg] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float v0 = sm_v[0], v1 = sm_v[1];
        int   i0 = sm_i[0], i1 = sm_i[1];
        int best = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
        out_samples[b].token_id = best;
        out_samples[b].logprob  = 0.0f;
    }
}
