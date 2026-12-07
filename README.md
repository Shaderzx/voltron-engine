# voltron-engine

A bespoke, zero-dependency **raw Metal 4 (`.metal` -> `.metallib`) + C++20/Obj-C++** inference engine built from scratch for **`Akahsizrr/voltron-1.2-mini`** (24-layer LFM3-1.7B tri-hybrid backbone + 3.035B-parameter Domain-Gated Conditional N-gram Memory, also compatible with `Akahsizrr/voltron-1.1-mini` and `LiquidAI/LFM3-1.7B`).

**Runtime linkage is strictly `Metal.framework`, `Foundation`, `CoreFoundation`, `libc++`, `libobjc`, and `libSystem`** — zero PyTorch, zero MLX, zero MPS (`MetalPerformanceShaders`), zero llama.cpp, zero GGML, and zero Python at runtime.

```
$ otool -L build/voltron
build/voltron:
	/System/Library/Frameworks/Metal.framework/Versions/A/Metal
	/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation
	/usr/lib/libc++.1.dylib
	/usr/lib/libSystem.B.dylib
	/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation
	/usr/lib/libobjc.A.dylib
```

## Highlights

- **100% Full 3.035B Conditional N-gram Memory on GPU:** Exact 64-bit multi-order hash mixing (`order = 2, 3, 4`, 24 heads/layer, boundary-reset EOS/PAD shifting), zero-copy `mmap` sparse embedding gather (BF16 or per-row INT8), RMSNorm key/query + domain gating, and causal dilated depthwise Conv1d (`k=4, d=2`) + SiLU residual across all 6 injection layers (`[2, 6, 10, 14, 18, 22]`).
- **Apple10 / Metal 4 Native Matrix Engine (`mpp::tensor_ops::matmul2d`):**
  - BF16 prefill GEMM (`64×128`, 8 simdgroups): **31.60 TFLOPS** measured on Apple M5 Pro.
  - Quantized `Q4`/`Q6`/`Q8` tiled `BK=64` GEMM (`32×64×64` for batched decode, `64×64×64` for prefill): **23.29 TFLOPS** on Q4 (2.85× faster than native `uint4b_format` cooperative tensor at 8.18 TFLOPS under per-group-64 scale/bias).
  - Hand-written **Metal 4 FlashAttention-2** prefill (`attn_full_prefill_m4`) running `Q @ K^T` and `P @ V` directly on the Neural Accelerator over paged FP16 and branchless FP8 E4M3 KV caches for both single and packed multi-sequence batches.
- **98.8% DRAM Bandwidth GEMV & Aggressive Fusion:**
  - Vectorized `uint4` 16-byte coalesced `M=1` GEMV hitting **275.5 GB/s** on isolated Q4 kernels (98.8% of the M5 Pro's 278.8 GB/s streaming ceiling), packed dense active weights in `MTLResourceStorageModePrivate`, 42 fused sandwich+pre RMSNorm dispatches, horizontally fused `Q+K+V+Gate` & N-gram `K+V`, and 2-stage 64-TG parallel 128K argmax.
  - Persistent `MTLBinaryArchive` PSO cache (`~/.cache/voltron-engine/`) for **~0.82s warm startup** on `Q4_G64-NG8`.
- **O(1) ~3.5 µs Hybrid-State Speculative Rollback (Bit-for-Bit Lossless):**
  - Captures per-step GPU shift-window traces for all 13 short-conv layers and 6 N-gram dilated-conv layers + targeted SWA ring slot backup, enabling O(1) rollback independent of prompt length (works identically at 512 tokens or 256K context).
  - Default `--spec --spec-k 3` uses zero-spill scalar Small-M GEMV with bit-identical FMA ordering to `M=1` and runs speculative verification through the exact same GPU Metal sampling kernels (`apply_rep_penalty_fp32` + `sample_logits_kernel` / `sample_argmax`) as plain decode (`0.0` logprob delta across greedy, temperature, `top_k`, `top_p`, and `repetition_penalty`). Reaches **1.49×–2.17×** (`279–403 tok/s`) on code-edit/refactor workloads while passing `Ashhart/output-parity` **24/24 `PARITY: IDENTICAL`** across 2,155 token positions (7,958 raw UTF-8 bytes per arm). Opt-in `--spec-k 8` reaches **498.1 tok/s (2.69×)** on high-overlap identifier renames.
- **Exact Hybrid Prefix Caching & Full OpenAI API Server:**
  - Snapshots both refcounted paged full-attention KV blocks and compact recurrent states (conv + SWA + N-gram) at 1024-token and page-aligned boundaries (**99.4% hit rate, 37.5× prefill speedup**, 24/24 `PARITY: IDENTICAL`).
  - Full `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, SSE streaming, logprobs with raw UTF-8 token bytes, single/parallel/multi-turn tool calling, and `--thinking-budget` / `--thinking-reserve` / `--loop-guard` / `--no-thinking`.

---

## Measured Benchmarks (Apple M5 Pro `Mac17,8`, 20-core GPU, 64 GB LPDDR5X-9600)

All benchmarks run on AC power (`powermode 2`), serialized on GPU, **full 3.035B N-gram memory active**, zero prefix cache, median of 6 timed reps (`p=512, g=128`). Hardware ceilings measured on the same machine: **278.8 GB/s** streaming read, **31.60 TFLOPS** BF16 `matmul2d`, **23.29 TFLOPS** Q4 `btile 64×64×64` (see [THEORY.md](THEORY.md) and [PLAN.md](PLAN.md)).

### Throughput Across Quant Profiles (`p=512, g=128`, FP16 KV)

| Profile | Disk | Warm Start | Prefill (`p=512`) | `c1` Decode | `c4` Decode | `c8` Decode | `c16` Decode | `c32` Decode | `c32` Agg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q4_g64-ng8`** *(Pareto)* | **4.30 GiB** | **816 ms** | 5,266–5,800 tok/s | **191.6–199.3** | **488.7** | **588.4–602.4** | **1,101.2–1,124.8** | **1,989.1–2,047.7** | **826.2–851.6** |
| **`q4_g64`** | 7.08 GiB | 2,499 ms | 5,343–5,791 tok/s | 191.8–195.7 | **491.2** | 598.5 | 1,121.8 | 2,041.3 | 850.0 |
| **`q6_g64`** | 7.49 GiB | 3,227 ms | 4,703 tok/s | 145.0–151.6 | 407.2 | — | — | — | — |
| **`q8_g64`** | 7.86 GiB | 3,070 ms | 5,381–6,019 tok/s | 123.8–128.9 | 443.4 | 509.0 | 960.8 | 1,762.6 | 814.5 |
| **`bf16`** *(Exact Ref)* | 9.47 GiB | 3,355 ms | 5,524–6,665 tok/s | 70.0–72.4 | 260.6 | 348.9 | 674.6 | 1,276.1 | 726.0 |

*Note: Ranges show steady-state E06 (`2cb8e64`) and cool-start E05 (`78d860b`) 6-rep medians. `BF16` `c1` reaches `72.4 tok/s` = **256 GB/s** (**91.7%** of DRAM ceiling).*

### Lossless Speculative Decoding (`q4_g64-ng8`, O(1) ~3.5 µs GPU Rollback)

Speedup depends on suffix overlap between prompt and output (always 100% bit-exact):

| Workload | Plain (`c1`) | `--spec --spec-k 3` *(Bit-Exact Default)* | `--spec --spec-k 8` *(Opt-In)* | Output Parity (`k=3`) |
|---|---:|---:|---:|---|
| Python identifier-rename refactor (`T=0.0` / `T=0.7`) | 190.9 / 186.0 tok/s | **394.4 / 402.8 tok/s (2.07× / 2.17×)** | **469.7 / 498.1 tok/s (2.48× / 2.69×)** | **100% Exact** |
| Python rename + full type-annotation refactor (`T=0.0`) | 187.9 tok/s | **279.2 tok/s (1.49×)** | — | **100% Exact** |
| JSON transformation (`T=0.0` / `T=0.7`) | 192.1 / 182.1 tok/s | **369.5 / 370.6 tok/s (1.92× / 2.04×)** | **413.8 / 418.9 tok/s (2.18× / 2.25×)** | **100% Exact** |
| Non-repetitive prose (`T=0.0` / `T=0.7`) | 198.6 / 190.7 tok/s | 195.5 / 189.5 tok/s (0.98× / 0.99×) | 192.2 / 183.0 tok/s (0.97× / 0.96×) | **100% Exact** |

### Long-Context Verification (32K, 128K, and Full 256K Context on `q4_g64-ng8`)

Measured using 3 random 8-digit passcodes inserted at 20%, 50%, and 85% depth (`tools/bench_suite.py`, `--max-ctx 262144 --max-batch 4` for the 32K–256K sweep; KV pool allocation is `12.05 GiB` for FP16 KV and `6.12 GiB` for FP8 KV at `262144 × 4` pages):

| KV Mode | Allocated Footprint (`--max-ctx 262144 --max-batch 4`) | Context | Prompt Tokens | Prefill Time (Speed) | Decode Speed | Needles Retrieved |
|---|---:|---:|---:|---:|---:|---|
| **FP16 KV** | **12.1 GiB** *(4.2 GiB physical @ 64K cap)* | 32K | 32,409 | 12.78 s (**2,535 tok/s**) | **127.7 tok/s** | **3/3 exact in order** |
| **FP16 KV** | **12.1 GiB** | 128K (50%) | 130,815 | 141.99 s (**921 tok/s**) | **63.1 tok/s** | 1/3 exact (20% depth, 104K tokens back) |
| **FP16 KV** | **12.1 GiB** | 256K (100%) | 261,891 | 518.83 s (**505 tok/s**) | **37.0 tok/s** | 2/3 exact (210K & 40K tokens back) |
| **FP8 E4M3 KV** | **7.0 GiB** *(2.7 GiB physical @ 64K cap)* | 32K | 32,530 | 12.70 s (**2,561 tok/s**) | **116.5 tok/s** | **3/3 exact in order** |
| **FP8 E4M3 KV** | **7.0 GiB** | 128K (50%) | 130,726 | 148.25 s (**882 tok/s**) | **41.6 tok/s** | **3/3 exact in order** |
| **FP8 E4M3 KV** | **7.0 GiB** | 256K (100%) | 261,862 | 546.59 s (**479 tok/s**) | **24.0 tok/s** | 2/3 exact (131K & 40K tokens back) |

*Note: Raw benchmark logs under `benchmarks/` are gitignored to keep the repository lightweight; reproduce any row locally via `tools/bench_suite.py` or `./build/voltron bench`. At `--max-ctx 65536 --max-batch 4`, independent 32K verification measured `2,554.9 / 131.6 tok/s` (`4.2 GiB` physical, 3/3 needles) on FP16 KV and `2,549.1 / 115.3 tok/s` (`2.7 GiB` physical, 3/3 needles) on FP8 KV. Partial recall at 256K (2/3 passcodes) reflects the 1.7B model's own long-context attention dilution under `--no-thinking`; Metal footprint stayed well within the 51.8 GiB (55.66 GB) Metal working set with zero errors.*

---

## Numerical Parity & Ashhart Audit Verdicts

- **PyTorch BF16 Reference Parity (`tools/gen_golden_ref.py` + `tools/verify_parity.py`, exit 0):**
  - All 24 layers match PyTorch CPU BF16 (`max_head_abs <= 0.0195`, `max_norm_rel <= 0.0103`), and all 11 full 128K-vocab logit comparisons pass (`cosine = 0.99933–0.99997`, `max_abs <= 0.393`, `rmse <= 0.0944`) across step 0, step 1, tie step 30 (`0.999893`), and late teacher-forced step 31 (`math_think` step 31: `0.999967` without N-gram, `0.999958` with N-gram).
  - **5 of 6** golden greedy traces match PyTorch CPU BF16 **100% token-for-token** (`no_ngram`: `math_nothink` 2/2, `math_think` 32/32, `code_raw` 24/24; `with_ngram`: `math_nothink` 8/8, `code_raw` 24/24). On `with_ngram/math_think`, tokens 0–29 match exactly; at step 30, PyTorch BF16 ties token IDs `37` and `550` at `24.625` (`margin = 0.0`) and picks `37`, whereas Metal selects `550` by `0.0075`, with teacher-forced full logits verified at both step 30 (`cosine = 0.999893`) and step 31 (`16/16` top-16 overlap, `cosine = 0.999958`).
  - Core unit test (`./build/test_voltron_core`): passes JSON round-trip, chat/tool rendering, 9 golden tokenizer parity strings (`168` token IDs), 359 VBIN / 287 raw backbone tensor checks, and `288/288` golden N-gram hash indices.
- **`Ashhart/output-parity` (`--logprobs`, 24 cells = 12 greedy + 12 sampled, seeds `0,1`, temps `0,0.8`):**
  - Speculative (`--spec-k 3`) vs plain: **`PARITY: IDENTICAL (24 of 24)`** (`2,155` token positions, `7,958` raw UTF-8 bytes per arm, exit 0), plus verified `0.0` token and logprob diff via unified GPU-side sampling across filtered `top_k`/`top_p`, `repetition_penalty`, and flat `>512`-candidate distributions (`seed=6, temp=1e6, top_p=0.99` and `seed=13, temp=1e6, top_k=1000, top_p=0.99`) with active speculative drafting.
  - Hybrid prefix cache ON vs OFF: **`PARITY: IDENTICAL (24 of 24)`** (`2,155` token positions, `7,958` raw UTF-8 bytes per arm, exit 0).
  - Concurrent (`c4` under overlapping background requests) vs idle: **`PARITY: IDENTICAL (24 of 24)`** (`2,206` token positions, `8,283` raw UTF-8 bytes per arm, exit 0).
- **`Ashhart/local-coder-overclock`:**
  - `lint-template`: **`TEMPLATE: CLEAN`** (exit 0)
  - `probe-tools`: **`TOOLS: PASS`** — single call, parallel calls, and multi-turn `role: "tool"` round-trip (exit 0)
  - `probe-cache`: **`CACHE: HEALTHY`** — 99.4% cached (`1,057.6 ms -> 28.2 ms` = **37.5×** speedup; bust control 0.0%, exit 0)
- **`Ashhart/quant-autopsy` (8 quants on frozen 4K–32K procedural suite, `sha256=97fd406e25e1...`):**
  - **100.0% Retention vs BF16, 100.0% Tool Calling, 100.0% JSON Schema, and 0.0% Sycophancy Flip** across all 8 quants (`bf16`, `q8_g64`, `q6_g64`, `q4_g64_lm8`, `q4_g32`, `q4_g64`, `q4_g64-ng8`, `q4_g64-ng8+kv-fp8`), zero collapse breakpoints.
  - `q4_g64-ng8+kv-fp8` (`4.30 GiB`, `189.9 tok/s`, `61.1%`, `eff_ctx=4096`) and `q8_g64` (`7.86 GiB`, `127.2 tok/s`, `61.1%`, `eff_ctx=4096`) earn **`LOSSLESS_TIER`**. `q4_g64-ng8` (`4.30 GiB`, `191.7 tok/s`, `55.6%`) is the speed/size Pareto frontier winner; `quant_autopsy` tags it `DEGRADED` solely because its `effective_context: 0` matches `bf16`'s own `0` (`50.0%` overall) on the 4K context-cliff case.
- **`Ashhart/think-governor` (4-tier calibration ladder on `q4_g64-ng8`):**
  - `trivial` & `loop_trap`: `--no-thinking` hits **100.0%** accuracy (`0` think tokens, 100% saved, `0` loops, `0` empty).
  - `medium`: `--thinking-budget 1024` hits **100.0%** accuracy (`452` median think tokens, `0` loops, `0` empty).
  - `hard` (9-step stateful register machine): `--thinking-budget 256 --thinking-reserve 256 --loop-guard` eliminates all 4 empty blowouts and 2 overthinking loops seen in unbounded mode (`empty: 4->0`, `loops: 2->0`, `acc: 0%->25%`; model capability limits 1.7B below the 85% hard gate).

---

## Quick Start

### Requirements
- Apple Silicon Mac with macOS 26+ and Xcode / Metal 4 Command Line Tools (`xcrun -sdk macosx metal -std=metal4.0` for Apple10 / M5 Metal 4 `matmul2d`, plus pure-Metal fallback kernels).
- CMake `>= 3.24` (`brew install cmake`, optional `ninja`).
- Python 3 + `safetensors` + `numpy` + `torch` **offline only** for packing Hugging Face checkpoints into `.vbin`.

### 1. Build from Source
```bash
git clone https://github.com/Shaderzx/voltron-engine.git
cd voltron-engine
make          # configures with CMake, compiles all Metal 4 shaders into build/voltron.metallib, and builds build/voltron
make test     # runs C++ unit tests (JSON, BPE tokenizer parity, VBIN loader, N-gram hash verification)
```

### 2. Download Weights & Pack `.vbin`
Model weights are **not** included in this repository. Download `Akahsizrr/voltron-1.2-mini` from Hugging Face (subject to Liquid AI's **LFM Open License v1.0**), then pack into a 16 KiB-aligned zero-copy `.vbin`:

```bash
# Download from Hugging Face (e.g., via huggingface-cli)
hf download Akahsizrr/voltron-1.2-mini --local-dir ./models/voltron-1.2-mini

# Pack the recommended Pareto profile (4.30 GiB: Q4_G64 dense + INT8 N-gram tables)
python3 tools/pack_weights.py \
  --model-dir ./models/voltron-1.2-mini \
  --output ./models/voltron-1.2-mini-q4_g64-ng8.vbin \
  --quant q4_g64 \
  --ngram-int8
```

Supported `--quant` values: `bf16`, `q8_g64`, `q6_g64`, `q4_g64`, `q4_g32`, `q4_g64_lm8` (plus optional `--ngram-int8`).

### 3. Run CLI, Benchmark, or OpenAI-Compatible Server

```bash
# Single prompt
./build/voltron run \
  --model ./models/voltron-1.2-mini-q4_g64-ng8.vbin \
  --tokenizer ./models/voltron-1.2-mini/tokenizer.json \
  --prompt "Explain why unified memory helps Apple Silicon GPUs." \
  --spec --max-tokens 256

# Start OpenAI-compatible HTTP/SSE server (recommended Pareto flags)
./build/voltron serve \
  --model ./models/voltron-1.2-mini-q4_g64-ng8.vbin \
  --tokenizer ./models/voltron-1.2-mini/tokenizer.json \
  --host 127.0.0.1 --port 8080 \
  --spec --spec-k 3 \
  --thinking-budget 512 --thinking-reserve 384 --loop-guard

# Full 256K context in ~7.0 GiB allocated footprint (FP8 E4M3 KV cache)
./build/voltron serve \
  --model ./models/voltron-1.2-mini-q4_g64-ng8.vbin \
  --tokenizer ./models/voltron-1.2-mini/tokenizer.json \
  --kv-cache fp8 --max-ctx 262144 --max-batch 4

# Built-in reproducible throughput benchmark (JSONL)
./build/voltron bench \
  --model ./models/voltron-1.2-mini-q4_g64-ng8.vbin \
  --tokenizer ./models/voltron-1.2-mini/tokenizer.json \
  --prompt-len 512 --gen-len 128 --batch 1,4,8,16,32 --reps 6
```

## Architecture & Repository Layout

- `shaders/` — Hand-written raw Metal 4 kernels compiled offline into `build/voltron.metallib`:
  - `common.metal` — Embedding lookup, exact BF16 RMSNorm, fused sandwich+pre RMSNorm, SwiGLU, branchless FP8 E4M3 codec, Philox-4x32 RNG
  - `gemv_bf16.metal`, `gemv_quant.metal` — 98.8%-bandwidth `uint4` M=1 GEMV, fused `Q+K+V+Gate` & N-gram `K+V`, zero-spill scalar Small-M (`M<=4`) GEMV/SwiGLU
  - `gemm_metal4.metal` — Metal 4 `mpp::tensor_ops::matmul2d` BF16 (`64×128`), `Q4`/`Q6`/`Q8` `BK=64` GEMMs, and **Metal 4 FlashAttention-2** paged GQA prefill (`attn_full_prefill_m4`)
  - `attention.metal` — QK-RMSNorm + NeoX RoPE + FP16/FP8 paged KV store, 64-way Split-K Flash Decoding, Sliding-Window ring attention
  - `short_conv.metal` — Fused LFM3 `K=7` gated short convolution with O(1) speculative trace recording
  - `ngram_engram.metal` — GPU-resident multi-order N-gram hash lookup, domain+context gating, dilated conv1d (`k=4, d=2`) with O(1) speculative trace recording
  - `sampling.metal` — 2-stage 64-TG parallel greedy argmax + exact Philox top-k/top-p/temperature/repetition-penalty sampling
- `src/` — C++20/Obj-C++ runtime (`metal_ctx.mm`, `engine.mm`, `kv_cache.mm`, `vbin_format.cpp`, `tokenizer.cpp`, `spec_decode.cpp`, `scheduler.cpp`, `server.cpp`, `json_min.cpp`, `main.cpp`)
- `tools/` — Offline weight packer (`pack_weights.py`), PyTorch parity verifier (`verify_parity.py`), end-to-end benchmark & needle retrieval harness (`bench_suite.py`), GPU lock (`gpu_lock.sh`)
- `THEORY.md`, `PLAN.md`, `configs/best-config.json` — Hardware roofline calculations, full experiment ledger (E00–E07), and verified serving configs

## License

- **Engine source code:** [MIT License](LICENSE) (Copyright © 2026 Shad).
- **Model weights:** Not included in this repository. `Akahsizrr/voltron-1.2-mini`, `Akahsizrr/voltron-1.1-mini`, and `LiquidAI/LFM3-1.7B` weights are downloaded separately from Hugging Face and remain subject to **Liquid AI's LFM Open License v1.0**.
