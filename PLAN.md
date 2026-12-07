# Voltron-Engine Experiment Log (`PLAN.md`)

Target: `Akahsizrr/voltron-1.2-mini` (full 24-layer LFM3 tri-hybrid + 3.035B Conditional N-gram Memory)
Hardware: Apple M5 Pro (`Mac17,8`, 20-core GPU Metal 4, 64 GB LPDDR5X-9600 unified memory, AC Power, `powermode 2`)
Stack: Pure C++20/Obj-C++ + raw `Metal.framework` (hand-written `.metal` -> precompiled `.metallib`, ZERO PyTorch/MLX/MPS/llama.cpp at runtime)

## Experiment Ledger

| Exp | Timestamp (UTC+4) | Area | Change | Metric (Medians) | Verdict | Reason |
|---|---|---|---|---|---|---|
| E00 | 2026-12-07 14:03 | Hardware | Measure raw Metal 4 `matmul2d` BF16/FP16 & AC copy | Copy 270.2 GB/s (idle) / 237.9 (under dl); M4 BF16 20.74 TFLOPS (naive 64x64) | BASELINE | Confirmed Metal 4 `mpp::tensor_ops::matmul2d` native BF16 works directly on `MTLBuffer` |
| E01 | 2026-12-07 15:05 | Baseline | Initial verified raw Metal 4 build (AC 100%, 6 reps, p=512/g=64) | BF16: c1 64.8 / c4 174 / c8 221 / c16 324; Q8: c1 113.8 / c8 254 / c32 401; Q4_G64: c1 172.0 / c4 207 / c8 272 / c16 349 / c32 402; Q4-NG8: c1 165.2 / c32 400 | BASELINE | Full parity verified (BF16 cos 0.99981-0.99991). Massive gaps: Q4 M=1 forgot `_m1_`, Q4 M=4 re-unpacks W M times, M>=5 Q4 GEMM has QBK=32 + 2 barriers/step, 1-TG 128K sampling, per-token string/map lookups, ~20s uncached PSO startup |
| E02 | 2026-12-07 15:22 | Startup + CPU overhead | Persistent `MTLBinaryArchive` + lazy dtype PSO loading + pre-resolved weight/PSO tables (0 per-token hash lookups) + private `x_buf_`/`norm_buf_` + bench prefill/decode split | Warm startup: 1.44s (Q4-NG8) / 4.67s (Q4_G64, mostly `newBufferWithBytesNoCopy` wiring 7.1 GB; PSO cache hit ~270ms vs ~15s cold); Q4_G64: c1 dec 170.4 / pf 4398 tok/s / c32 agg 400.3; BF16: c1 dec 61.9 / pf 5565 tok/s | KEEP | Eliminates ~15s PSO compilation overhead & all per-token string/map CPU lookups; parity bit-identical to E01. Rejected `MAP_SHARED` (4x slower startup: 5.7s vs 1.44s). Revealed `c32` bottleneck: 80% wall time is 32x sequential prefill + interleaved tiny decode batches |
