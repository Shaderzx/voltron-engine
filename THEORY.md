# Theoretical Ceilings — Voltron-1.2 Mini on Apple M5 Pro

## Hardware Inventory (`Mac17,8`)
- **Accelerator:** Apple M5 Pro 20-core GPU (`MTLGPUFamilyApple10`, `MTLGPUFamilyMetal4`, `has bfloat = true`, `has tensor = true`)
- **CPU:** 18 cores (6 Super + 12 Performance)
- **Memory:** 64 GB LPDDR5X-9600 unified memory (`307.2 GB/s` bus spec; `55.66 GB` Metal `recommendedMaxWorkingSetSize`)
- **Measured Baselines:**
  - `1 GiB` sustained Metal Blit copy (`4x/cb`, idle, `powermode 2`): **270.2 GB/s** median (`263.6–273.4 GB/s`, 88.0% of spec)
  - `1 GiB` Metal compute read-only streaming: **263.1–285.8 GB/s** (`292.8 GB/s` peak, 95.3% of spec)
  - Exact LFM3-1.7B shape 4-bit `g64` GEMV sweep (`973.2 MB`, 97 dispatches): **278.8 GB/s → 286.5 tok/s**
  - FP16 GEMM (`4096^3` / `8192^3`): **29.93 TFLOPS** / **26.17 TFLOPS**
  - Idle Metal 4 `mpp::tensor_ops::matmul2d` BF16 (`64×128`, 8 simdgroups): **31.60 TFLOPS** (vs naive `64×64` at 20.74 TFLOPS)
  - Idle Metal 4 `matmul2d` Q4_G64 threadgroup-dequant `btile 64×64×64`: **23.29 TFLOPS** (2.85× faster than native `uint4b_format` cooperative tensor at 8.18 TFLOPS under per-group-64 scale/bias)
  - Isolated `gemv_q4_m1` Private buffer bandwidth: **275.5 GB/s** (**98.8%** of 278.8 GB/s DRAM streaming ceiling)

## Model Byte Accounting (`Akahsizrr/voltron-1.2-mini`)
- **Architecture:** `Lfm3ForCausalLM` (24 layers: 13 `conv` [`L=7`], 5 `sliding_attention` [`W=256`, 4 KV heads, `head_dim=128`], 6 `full_attention` [4 KV heads, `head_dim=128`, `partial_rotary_factor=0.5`], `hidden=2048`, `intermediate=7680`, `vocab=128000`, `tie_word_embeddings=false`, `use_sandwich_norm=true`).
- **Backbone stored BF16:** `3.9819 GB` (`dense = 2.9333 GB`, `embed_tokens = 0.5243 GB`, `lm_head = 0.5243 GB`).
- **Active decode backbone bytes (BF16):** `3.4576 GB` (`embed_tokens` only fetches 1 row = 4 KB).
- **Domain-Gated Conditional N-gram Memory (`ngram_mmap/`):**
  - 6 layers at `[2, 10, 18]` (`D=1536`, `base_bucket=131072`) and `[6, 14, 22]` (`D=3072`, `base_bucket=262144`).
  - Sparse tables: `3.035B` params = `6.07 GB` BF16 (`~3.03 GB` INT8). Sparse O(1) lookup reads only **27.6 KB/token** (144 rows across 6 layers).
  - Dense N-gram projections (`key_proj`, `value_proj`, norms, `domain_gate`, dilated conv): **113.5 MB** BF16 (`~32.0 MB` at 4-bit `g64`).
- **Fixed per-token state traffic (ctx >= 256, FP16):**
  - 13 conv1d states (`L=7` R+W): `0.75 MB`
  - 5 SWA KV rings (`W=256`): `2.62 MB`
  - 6 N-gram dilated conv states (`pad=6` R+W): `0.30 MB`
  - **Total fixed state:** `3.67 MB` (`0.00367 GB`)
- **Context-scaling KV (ONLY 6 full-attention layers):**
  - FP16 KV: `12,288 B/tok` (`50.3 MB` @ 4K, `402.7 MB` @ 32K, `1.61 GB` @ 128K, `3.22 GB` @ 256K)
  - FP8 KV: `6,144 B/tok` (`25.2 MB` @ 4K, `201.3 MB` @ 32K, `0.81 GB` @ 128K, `1.61 GB` @ 256K)

## Single-Stream (`c1`) Practical Ceilings (270.2 GB/s Copy / 278.8 GB/s GEMV)

| Format (Full Voltron-1.2 + N-gram) | RAM (GB) | Active Decode (GB) | Ceiling @ 0K (Copy / GEMV) | @ 4K (FP16 KV) | @ 32K (FP16 KV) | @ 256K (FP16 KV) | @ 256K (FP8 KV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | 10.16 | 3.571 | **76 / 78 tok/s** | 75 | 68 | 40 | 52 |
| **Q8_G64 (8.25 bpw)** | ~8.44* | 1.856 | **146 / 150 tok/s** | 142 | 120 | 53 | 78 |
| **Q6_g64 (6.50 bpw)** | ~7.76* | 1.454 | **186 / 192 tok/s** | 179 | 145 | 58 | 88 |
| **Q4_g64 (4.50 bpw)** | ~7.30* | 1.005 | **269 / 277 tok/s** | 255 | 191 | 64 | 103 |
| **Q4_g64 + Suffix Spec (`a=1.8`)** | ~7.30* | 1.005/1.8 | **484 / 499 tok/s** | 459 | 344 | 115 | 185 |

*\*Assumes BF16 N-gram tables (6.07 GB); INT8 N-gram tables reduce RAM by ~3.0 GB with zero change in dense bandwidth.*

## Multi-Stream (`cN`) & Prefill Ceilings
- **Hardware ridge point:** `29.93 TFLOPS / 270.2 GB/s ≈ 111 FLOPs/byte` (`~55 FLOPs/byte` at 50% MFU).
- **4-bit decode arithmetic intensity:** `3.55 FLOPs/byte` at `c1` → stays memory-bound up to `N ≈ 15–30` concurrent streams!
- **Aggregate `cN` ceilings (Q4_g64, 4K ctx, FP16 KV, 270.2 GB/s / 15 TFLOPS practical):**
  - `c4`: `~900 tok/s`
  - `c8`: `~1,530 tok/s`
  - `c16`: `~2,380 tok/s`
  - `c32`: `~3,300–4,100 tok/s` (approaching 50% MFU compute ceiling ~4,200 tok/s!)
- **Prefill ceiling (50% MFU of 29.93 / 26.17 TFLOPS):** `3,670–4,200 tok/s` @ 4K, `3,065–3,506 tok/s` @ 32K, `1,321–1,511 tok/s` @ 256K.
- **Max concurrent 256K streams in 55.66 GB Metal working set:** `~14` streams (FP16 KV) / `~28` streams (FP8 KV).
