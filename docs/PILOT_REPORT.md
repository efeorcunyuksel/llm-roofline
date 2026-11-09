# Pilot report (2026-11-09)

> **Pilot data only.** Every run in this report is recorded with
> `phase = "pilot"`. Per `PREREGISTRATION.md` section 7, these runs never enter
> the calibration or the evaluation. They serve only to tune the protocol: to
> choose the overhead form, to propose the [TBD] thresholds and the compute
> allowance, and to check the go/no-go criteria G1–G4. All numbers are measured
> unless a row or paragraph is marked as an interpretation.

Raw data: `data/raw/pilot_20261109-172635/` (micro-benchmarks in `micro/`,
llama-bench batch `20261109-173135_pilot/`, build check `20261109-180321_pilot/`,
console logs `pilot_run.log` and `pilot_build_check_run.log`, pre-run CPU-load
readings `cpu_load_gate.txt`). Derived files: `data/processed/pilot/`.

## 1. Conditions

| Item | Value |
|---|---|
| Repository commit | `22c5ecb` (scripts and plans unchanged during the pilot) |
| llama.cpp | b12224 (`806b3c2be`), CUDA build for the pilot set, CPU build for the build check |
| GPU driver | 617.14; **CUDA sysmem fallback not yet disabled** (see G1) |
| Power | AC (`BatteryStatus = 2`, 100 %); power scheme "Balanced" (`381b4222…`) with the overlay "Best performance" (`ded574b5-45a0-4f42-8737-46345c09c238`) |
| GPU before start | 454 MiB used (ComfyUI server resident, models unloaded), 42–45 °C, P8 |
| Background | ComfyUI server (idle), three MCP-server groups, Opera, VS Code, Claude sessions. A headless Blender render and a headless Godot test from another session ran until 17:24 and delayed the start |
| Pre-start CPU load | 30 s average 7.3 % (max 28 %) at 17:25:58; 7.9 % before the build check (18:03:10). The gate polls WMI, and WMI itself accounts for part of the measured load |
| Plan | `config/pilot_plan.json` (SHA-256 `e51cdab3…`), shuffle seed 1794241895; build check seed 1794243801 |

**Timeline (measured).** Micro-benchmarks 17:26:35–17:31:35 (5.0 min); 22
llama-bench runs 17:31:35–18:02:11 (30.6 min); build check 18:03:21–18:07:17
(3.9 min). The pilot itself took **35.6 min** (planned estimate 0.86 h); all
measurements took 40.7 min. No new heavy process appeared during the batches
(`tasklist` was checked every ~5 min). CPU load was **not** logged during the
runs (section 11).

## 2. Micro-benchmarks (G3)

| Quantity | n | Median | Mean | CV | Range |
|---|---|---|---|---|---|
| GPU read BW (`bw_gpu.py`, fp32 sum over 1 GiB, L2 flushed) | 10 | **260.13 GB/s** | 260.13 | **0.01 %** | 260.1–260.2 |
| GPU copy BW | 1 (file 00) | 239.8 GB/s | | | |
| CPU read BW, 6 P-cores (`--cpus 0,2,4,6,8,10`) | 10 | **38.97 GB/s** | 38.76 | **4.77 %** | 35.8–41.5 |
| CPU read BW, 3 P-cores (`--cpus 0,2,4`) | 10 | 38.51 GB/s | 38.26 | 3.85 % | 36.2–40.6 |

GPU memory clock under load was 8501 MHz (17 Gbps, clock-derived peak
272.0 GB/s). The read bandwidth is 101.6 % of the published 256 GB/s and 95.6 %
of the clock-derived peak, the same value as in the self-test. The 6-P-core CPU
bandwidth is 76 % of the 51.2 GB/s DDR4-3200 peak and inside the expected
35–50 GB/s. Three P-cores reach the same bandwidth as six (38.5 vs 39.0 GB/s;
the self-test gave 30.8 vs 36.0 GB/s). The ten 6P values show no trend in time
(41.5, 35.9, 35.8, 38.6, 39.2, 39.1, 38.8, 38.0, 40.5, 40.1).

Split overhead (`split_overhead.py`, 1000 round trips per size):

| Hidden size | Round trip median | Mean | IQR | p10–p90 | d = mean/2 (used) | d = median/2 |
|---|---|---|---|---|---|---|
| 3584 (7B) | 33.95 µs | 41.80 µs | 23.5 µs | 22.8–79.7 µs | **20.9 µs** | 17.0 µs |
| 5120 (14B) | 42.35 µs | 48.79 µs | 38.0 µs | 24.1–83.5 µs | **24.4 µs** | 21.2 µs |

**G3 verdict: partly met.** GPU: met (CV 0.01 %). CPU: **not met** (CV 4.8 %
for 6P and 3.9 % for 3P, criterion < 3 %). The value enters the model as the
median of 10. Its relative standard error is about 1.25 × 4.8 % / √10 ≈ 1.9 %.
The CPU bandwidth is the noisiest input of the model.

## 3. Byte model against llama.cpp buffer sizes (G2)

`gguf_bytes.py <model> --validate <log>` was run on all 50 verbose logs of the
pilot (25 `llama-completion` load logs and 25 `llama-bench` logs; 6 models,
ngl 0, 1, 7, 14, 21, 25, 27, 28, 29, 99, both builds). Output:
`data/processed/pilot/validate_logs.txt`.

| Check | Logs | Passed (±2 %) | Largest deviation |
|---|---|---|---|
| Model buffers on GPU | 50 | 50 | 0.006 % (0.5B, ngl 99: 373.71 vs 373.73 MiB) |
| Model buffers on host | 50 | 50 | 0.017 % (1.5B, CPU build: 934.69 vs 934.85 MiB) |
| KV cache on GPU / host | 50 / 50 | 50 / 50 | 0.000 % |
| Per-layer device lines vs b12224 offload order | 50 | 50 | at every split configuration the b12224 rule matches and the legacy rule does not |

**G2 verdict: met.**

## 4. VRAM accounting and compute allowance

Measured from the logs (llama-bench `-p 0 -n 128`, 256 KV cells) and from
nvidia-smi (1 s sampling; "delta" = peak minus the first sample before the
process started):

| Quantity | Value |
|---|---|
| `MiB free` at load (every CUDA run) | 7106 MiB |
| `CUDA0 compute buffer size`, llama-bench, split configurations | 76.00 MiB (7B, all ngl 1–28) |
| same, full offload | 76.19 (0.5B), 77.57 (1.5B), 78.57 (3B), 81.88 (7B Q4_K_M and Q8_0), 85.38 MiB (14B) |
| same, `llama-completion` load logs | 152.0–170.8 MiB (about 2×; reserved for a 256-token ubatch), not used for llama-bench |
| nvidia-smi delta − (GPU model + GPU KV + CUDA0 compute buffers), configs that fit | 96.6–104.6 MiB (13 runs; mean ≈ 101 MiB): per-process CUDA context and workspaces |
| same, 7B Q8_0 ngl 29 | 37.7 MiB, i.e. ≈ 63 MiB of the allocation not resident in VRAM |
| same, 14B ngl 99 | −960.8 MiB, i.e. ≈ 1060 MiB not resident in VRAM |
| Total VRAM peak, the two "exceeds" runs | 7744 and 7766 MiB of 8188 |

Interpretation: the two runs whose allocation did not fit both stopped at
about 7750 MiB in total, which looks like the device-side ceiling under WDDM
with 454 MiB in use by other processes. Beyond it, the driver placed the rest in
host memory (sysmem fallback, section 5). The largest fully resident buffer set
was 7019 MiB (7B Q8_0 ngl 28). The first non-resident one was 7261 MiB (ngl 29;
63 MiB not resident). The usable buffer capacity therefore lies between about
7020 and 7200 MiB at 7106 MiB reported free.

Predicted fit label against outcome (estimate = GPU weights + GPU KV +
allowance A, compared with 7106 MiB; borderline = within 256 MiB):

| Config | GPU weights + KV | A = 96 | A = 192 | A = 300 (current default) | Observed |
|---|---|---|---|---|---|
| 7B Q8_0 ngl 25 | 6232.7 MiB | fits | fits | fits | fully resident |
| 7B Q8_0 ngl 27 | 6706.1 MiB | fits (margin 304) | borderline | borderline | fully resident |
| 7B Q8_0 ngl 28 | 6942.8 MiB | borderline (+67) | borderline (−29) | borderline (−137) | fully resident |
| 7B Q8_0 ngl 29 | 7179.4 MiB | borderline (−169) | exceeds (−265) | exceeds (−373) | ran; 63 MiB not resident (fallback) |
| 14B ngl 99 | 8196.4 MiB | exceeds | exceeds | exceeds | ran; ≈ 1060 MiB not resident (fallback) |

With A = 96 MiB the sign of the margin matches the outcome for all five
configurations. With A = 192 or 300 MiB, ngl 28 has a negative margin but was
fully resident. **Proposed compute allowance: 96 MiB**, the largest llama-bench
`CUDA0 compute buffer` seen (85.4 MiB) rounded up. The per-process overhead of
≈ 101 MiB is not added, because the pilot puts the real capacity about 100 MiB
above "free + compute". This value is provisional: once sysmem fallback is off
(section 5), the 7B Q8_0 ngl 28/29 boundary must be re-checked, since an
allocation may then fail at a different limit. With A = 96 MiB the predicted
14B break point is ngl 41 (6990 MiB; ngl 42 is 7157 MiB, borderline).

## 5. Physical-limit detection (G1)

| Config | Status | t/s (CV) | M1 prediction | Measured / predicted | VRAM peak | `suspect_sysmem_fallback` |
|---|---|---|---|---|---|---|
| 14B Q4_K_M ngl 99 | **ok (did not OOM)** | 5.56 (4.3 %) | 28.30 t/s | **0.196** | 7766 MiB | false |
| 7B Q8_0 ngl 29 | **ok (did not OOM)** | 30.94 (0.1 %) | 32.94 t/s | 0.939 | 7744 MiB | false |

The 14B model at full offload needs 8148 MiB of GPU model buffers on an
8188 MiB card. It ran instead of failing, at 5.56 t/s: 27 % faster than its own
CPU-only run (4.38 t/s) but under 1/3 of the predicted 28.3 t/s. VRAM was
pinned at the ceiling and ≈ 1060 MiB were not resident. This is the signature
of **CUDA sysmem fallback still being enabled** for `llama-bench.exe`. The 7B
Q8_0 full offload also exceeded the device ceiling (≈ 63 MiB not resident) and
ran 6 % below its prediction.

The `suspect_sysmem_fallback` flag did not fire. It requires the peak to be
within 64 MiB of `memory.total` (8188), but under WDDM the peak stops at
≈ 7750 MiB. The flag should compare against the ceiling observed here, or
against `free_at_load` plus the ≈ 100 MiB process overhead (a script change for
the owner to decide; not made).

**G1 verdict: pending owner action.** The detection logic cannot be tested
until "CUDA – Sysmem Fallback Policy = Prefer No Sysmem Fallback" is set for
`llama-bench.exe` and `llama-completion.exe`. After that, 14B ngl 99 and 7B Q8_0
ngl 29 should be re-run once; G1 is met if they return `status = oom` (or fail
to load).

## 6. Calibration fit and choice of overhead form

`predict.py fit --phase pilot` selects every `ok` run with phase "pilot". The
pilot results also contain the CPU-build build-check runs, the 14B and 7B
Q8_0 endpoints and the 7B Q4_K_M sweep, none of which is a calibration
configuration under section 2.1 of the pre-registration. A first call with the
whole pilot found 18 "calibration" points, including the CPU-build runs and the
sysmem-fallback 14B ngl 99 point (LOMO max error 80 %). That fit is discarded.
The fit was rerun on a derived file holding only the calibration-equivalent runs
(CUDA build; 0.5B/1.5B/3B/7B Q4_K_M; ngl 0 and 99):
`data/processed/pilot/pilot_calibration_subset.jsonl`, 9 points (the 7B
Q4_K_M ngl 0 configuration appears twice in the pilot plan). A sensitivity
subset drops the first of these two runs, which has an outlier repetition
(section 9): `pilot_calibration_subset_sens.jsonl`, 8 points. No script was
changed. Measured bandwidths used: GPU 260.1 GB/s, CPU 39.0 GB/s (medians of
10); loss: squared relative error.

**Primary subset (9 points):**

| Form / set | Calib MAPE % | AIC | LOMO MAPE % | LOMO max % | LOMO per model (0.5B / 1.5B / 3B / 7B) |
|---|---|---|---|---|---|
| shared / fixed | 5.01 | −45.08 | 6.84 | 17.90 | 10.07 / 2.99 / 7.38 / 6.88 |
| per_device / fixed | 5.16 | −43.20 | 8.08 | 17.83 | 15.70 / 3.11 / 7.32 / 6.84 |
| **per_layer / fixed** | **4.08** | −44.82 | **5.57** | 17.65 | 7.84 / 2.42 / 5.08 / 6.48 |
| shared / free | 4.58 | −45.83 | 6.95 | 14.12 | 9.30 / 5.69 / 3.78 / 8.33 |
| per_device / free | 4.06 | −46.18 | 7.66 | 13.93 | 13.76 / 5.25 / 3.12 / 8.25 |
| per_layer / free | 3.45 | −47.02 | 5.05 | 10.88 | 6.55 / 4.52 / 2.85 / 5.86 |

**Sensitivity subset (8 points):**

| Form / set | Calib MAPE % | AIC | LOMO MAPE % | LOMO max % |
|---|---|---|---|---|
| shared / fixed | 3.40 | −47.67 | 5.35 | 15.21 |
| per_device / fixed | 3.44 | −45.75 | 6.10 | 14.08 |
| **per_layer / fixed** | **2.23** | **−50.54** | **3.44** | 9.07 |
| shared / free | 2.94 | −47.96 | 6.15 | 12.52 |
| per_device / free | 2.74 | −47.14 | 5.97 | 13.58 |
| per_layer / free | 1.98 | −49.94 | 3.59 | 8.22 |

Fitted parameters (primary subset):

| Form | Fixed BW (primary) | Free BW (diagnostic) | Efficiency (free/measured) GPU / CPU |
|---|---|---|---|
| shared | c = 1.366 ms | BW 244.2 / 36.5 GB/s, c = 1.156 ms | 0.939 / 0.936 |
| per_device | c_cpu = 1.611 ms, c_gpu = 1.353 ms | BW 247.2 / 35.1 GB/s, c_cpu = −0.009 ms, c_gpu = 1.218 ms | 0.950 / 0.900 |
| **per_layer** | **c_cpu_unit = 65.1 µs, c_gpu_unit = 50.8 µs** | BW 258.9 / 35.1 GB/s, c_cpu_unit = −0.6 µs, c_gpu_unit = 50.3 µs | 0.995 / 0.902 |

(Sensitivity subset, per_layer fixed: c_cpu_unit = 59.6 µs, c_gpu_unit =
50.8 µs; free: GPU efficiency 0.995, CPU 0.952.)

For a 29-unit model the per_layer form gives 1.47 ms of GPU overhead at full
offload and 1.89 ms of CPU overhead at ngl 0. In the free fit, the CPU overhead
goes to about zero and the CPU bandwidth drops to 35.1 GB/s instead: on the CPU
side, per-unit overhead and bandwidth are nearly collinear in these data. On
the GPU side, the free fit recovers the measured bandwidth (99.5 %) and the
same per-unit cost (50 µs), which supports a per-layer GPU overhead.

The largest calibration residuals are at CPU-only points: 7B Q4_K_M ngl 0, first
run, −17.5 % (outlier repetition); 3B ngl 0, −8.1 %. All GPU-only points are
within 2.3 %.

**Recommendation: `per_layer`.** It has the lowest LOMO MAPE of the primary
parameterisation in both subsets (5.57 vs 6.84 % for shared, a 1.27-point
lead; 3.44 vs 5.35 % in the sensitivity subset). With a tie window of 1.0 point
(section 12) the AIC tie-break does not apply. In the primary subset,
shared/fixed has a slightly better AIC (−45.08 vs −44.82), so the choice
**does** depend on the tie window: with a window of 1.3 points or more, the
policy would select `shared`. In the sensitivity subset, per_layer wins on both
LOMO and AIC.

## 7. Out-of-sample sweep check (G4)

Fit: per_layer, fixed bandwidths, primary subset. Measured value = median over
runs of the mean time per token. Error = (predicted − measured) / measured
time. A negative error means the model predicts faster than measured. The
residual is measured minus M1 time. LIN = linear-speedup baseline with
M1-predicted endpoints (pre-registered); LIN-meas = with measured endpoints
(secondary). CV over the 5 repetitions. Full tables for all three forms:
`data/processed/pilot/g4_tables.txt`.

**Qwen2.5-7B-Instruct Q8_0 (N = 29):**

| ngl | Measured t/s | CV % | M1 t/s | M1 err % | Residual ms | M2 err % | LIN t/s | LIN err % | LIN-meas t/s | M3 t/s | M3 err % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5.22 | 1.3 | 5.14 | +1.5 | −2.9 | +1.5 | 5.14 | +1.5 | 5.22 | 5.14 | +1.5 |
| 1 | **4.16** | 1.8 | 5.49 | **−24.2** | +58.1 | −24.2 | 6.10 | −31.7 | 6.10 | 5.56 | −25.1 |
| 7 | 6.25 | 0.8 | 6.69 | −6.6 | +10.5 | −6.6 | 11.85 | −47.3 | 11.42 | 7.06 | −11.5 |
| 14 | 7.28 | 3.6 | 8.96 | **−18.7** | +25.7 | −18.7 | 18.56 | −60.8 | 17.63 | 10.31 | −29.3 |
| 21 | 13.31 | 1.9 | 13.57 | −1.9 | +1.4 | −1.9 | 25.27 | −47.3 | 23.84 | 19.08 | −30.2 |
| 25 | 19.28 | 2.0 | 19.22 | +0.3 | −0.2 | +0.3 | 29.11 | −33.8 | 27.39 | 37.11 | −48.0 |
| 27 | 24.24 | 1.5 | 24.28 | −0.2 | +0.1 | −0.1 | 31.02 | −21.9 | 29.16 | 35.11 | −31.0 |
| 28 | 27.97 | 0.4 | 27.95 | +0.1 | −0.0 | +0.1 | 31.98 | −12.6 | 30.05 | 33.99 | −17.7 |
| 29 (full; fallback) | 30.94 | 0.1 | 32.94 | −6.1 | +2.0 | −6.1 | 32.94 | −6.1 | 30.94 | 32.94 | −6.1 |

MAPE over ngl 0–28: M1 6.69 %, LIN 32.11 %, M3 24.29 %. Split configurations
only (ngl 1–28): M1 7.43 %, LIN 36.49 %, M3 27.54 %.

**Qwen2.5-7B-Instruct Q4_K_M (N = 29):**

| ngl | Measured t/s | CV % | M1 t/s | M1 err % | Residual ms | LIN t/s | LIN err % | LIN-meas t/s | M3 t/s | M3 err % |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (2 runs) | 7.88 | 19.0 / 1.9 | 8.77 | −10.1 | +12.8 | 8.77 | −10.1 | 7.88 | 8.77 | −10.1 |
| 14 | 12.42 | **10.0** | 15.59 | **−20.4** | +16.4 | 30.95 | −59.9 | 30.44 | 18.05 | −31.2 |
| 29 | 54.61 | 0.1 | 54.72 | −0.2 | +0.0 | 54.72 | −0.2 | 54.61 | 54.72 | −0.2 |

The ngl 0 and full-offload points of this model are calibration
configurations, so only ngl 14 is out of sample here. M2 differs from M1 by at
most 0.1 point everywhere (d = 20.9 µs).

Forms compared on the 7B Q8_0 split configurations (diagnostic only; the form
is chosen by LOMO): the per_device form has smaller errors at ngl 21 (−0.1 %)
but +3 to +4 % at ngl 25–28. Shared and per_layer differ by less than 0.5 point
at every ngl.

**G4 verdict: not met.**

| Criterion | Result |
|---|---|
| t/s monotone non-decreasing in ngl | **No**: 7B Q8_0 drops from 5.22 (ngl 0) to 4.16 t/s (ngl 1), −20 %; monotone from ngl 1 on |
| CV < 3 % | **No** at 7B Q4_K_M ngl 14 (10.0 %), 7B Q4_K_M ngl 0 first run (19.0 %), 7B Q8_0 ngl 14 (3.6 %); met at the other sweep points |
| M1 error ≤ 15 % | **No** at ngl 1 (−24.2 %), 7B Q8_0 ngl 14 (−18.7 %), 7B Q4_K_M ngl 14 (−20.4 %); within 6.6 % at ngl 0, 7, 21, 25, 27, 28. Not a constant offset: the residual is +58 ms at ngl 1, +26 ms at ngl 14 and ≈ 0 at ngl ≥ 21 |

**H2 preview (ngl 14, 13 blocks on the GPU; the pre-registered half-point is
the configuration with 14 blocks, ngl 15, which the pilot did not run).**
Measured t/s lies **60.8 %** below the M1-endpoint linear baseline for 7B Q8_0
(7.28 vs 18.56 t/s) and **59.9 %** below it for 7B Q4_K_M (12.42 vs 30.95).
Against the measured-endpoint baseline the gaps are 58.7 % and 59.2 %. M1 is
off by −18.7 % and −20.4 % there.

**H3 preview (residual pattern).** Residuals above 10 % occur at ngl 1 (break
point a: only the output unit on the GPU; +58 ms, −24 %) and at ngl 14 in both
models, which is **not** a pre-named break point. Near the VRAM limit (ngl
25–28, within 256 MiB for ngl 27/28) the residuals are within ±0.3 %. The final
step (ngl 29, break point c) shows −6.1 %, which coincides with the 63 MiB that
were not resident. Residuals do not concentrate at the top. The pilot cannot
separate a real ngl-14 effect from noise: both ngl 14 runs had their first
repetition 6–17 % faster than the other four (section 9). Only ngl 0, 1 and 14
have a large CPU share, and the CPU side is the noisiest part of the pilot.

Interpretation (not tested here): the ngl 1 penalty (+58 ms per token against a
predicted saving of 12 ms) is about 2800 times the measured transfer cost d. It
must therefore come from a mechanism other than the hand-off, such as
pre-named mechanism 2 (CPU kernel or thread behaviour once a GPU backend
takes part in the graph).

## 8. Build check (CPU build at ngl 0 vs CUDA build at ngl 0)

| Model | CPU build t/s (CV) | CUDA build t/s (CV) | Ratio CPU/CUDA |
|---|---|---|---|
| 0.5B Q4_K_M | 89.39 (3.1 %) | 88.65 (3.4 %) | 1.008 |
| 1.5B Q4_K_M | 34.87 (1.0 %) | 37.55 (1.0 %) | 0.929 |
| 3B Q4_K_M | 18.17 (0.9 %) | 17.75 (1.0 %) | 1.024 |
| 7B Q4_K_M | 7.99 (2.5 %) | 7.88 (median of 7.52 and 8.66) | 1.014 |

The repacked CPU build does not show a consistent advantage at batch size 1
(ratios 0.93–1.02). The 1.5B difference (−7 %) exceeds the run CVs.

## 9. Repeatability and thermal state

| Quantity | Value |
|---|---|
| Per-run CV over 5 repetitions (25 runs, excl. 14B fallback run) | median 1.53 %, p75 2.45 %, p90 3.53 %, max 19.0 %; 6 runs > 3 %, 2 runs > 5 % |
| Same, repetitions 2–5 only | median 0.86 %, max 3.4 %; 2 runs > 3 % |
| Same configuration twice (7B Q4_K_M ngl 0, 17:40 and 18:00) | 7.52 t/s (CV 19 %, reps 4.97, 8.16, 8.24, 8.16, 8.09) and 8.66 t/s (CV 1.9 %); means of reps 2–5 differ by 6.2 % (8.16 vs 8.67 t/s) |
| Repetition 1 vs mean of 2–5, split runs (8) | median +2.3 %; +22.6 % (7B Q4_K_M ngl 14), +8.1 % (7B Q8_0 ngl 14), +4.0 % (ngl 1), +3.7 % (ngl 21) |
| Same, fully resident runs (18) | median −0.4 %; outliers −39.1 % (7B Q4_K_M ngl 0, first run), −7.8 % (3B ngl 99) |
| GPU temperature at run start | 43–49 °C over the whole batch, no upward drift |
| GPU temperature maximum | 47–52 °C (CPU-heavy runs), 51–63 °C (GPU-heavy runs) |
| GPU power, maximum | 15–23 W (CPU-heavy), 65–97 W (full offload, excluding the 14B fallback run: 39 W) |
| GPU clocks | memory 8501 MHz in every CUDA run; graphics up to 2640–2655 MHz; event reasons only `0x1` (idle) and `0x400` (no power-cap or thermal bit set) |

The 20 s cooldown is sufficient for the GPU: every run started at 43–49 °C.
CPU temperature and clocks were not logged, so the CPU side cannot be judged.
Measured: in split runs with a large CPU share, the first timed repetition
tends to be faster than the next four. Interpretation (not tested here): this
is consistent with a short CPU boost window (PL2 → PL1) or a shared CPU/GPU
power budget, rather than with GPU warm-up, which llama-bench already covers.
The 7B Q4_K_M ngl 0 run with a 4.97 t/s first repetition looks like an
external disturbance: it occurred in a fully CPU-resident run and is in the
opposite direction.

## 10. Go/no-go summary

| Criterion | Verdict | Key numbers |
|---|---|---|
| **G1** physical-limit detection | **Pending owner action** | 14B ngl 99 ran at 5.56 t/s = 0.20 × M1, VRAM pinned at 7766 MiB, ≈ 1060 MiB not resident; 7B Q8_0 ngl 29 ran (63 MiB not resident, 0.94 × M1) |
| **G2** byte model vs buffers | **Met** | 250/250 checks within ±2 %; max 0.017 % |
| **G3** micro-benchmark stability | **Partly met** | GPU 260.1 GB/s, CV 0.01 %; CPU 6P 39.0 GB/s, CV 4.8 % (criterion < 3 %) |
| **G4** out-of-sample sweep | **Not met** | non-monotone at ngl 1 (−20 %); M1 −24 % at ngl 1, −19/−20 % at ngl 14; CV 10 % at 7B Q4 ngl 14; elsewhere M1 within 6.6 % and M1 MAPE 6.7 % vs LIN 32.1 % (7B Q8_0) |

## 11. Anomalies and protocol issues

1. **Duplicate run id (script bug, not fixed).** `config/pilot_plan.json`
   contains `pilot/pilot/qwen2.5-7b-instruct-q4_k_m/cuda/ngl0/t6` twice
   (calibration point and sweep point). `run_bench.py` names the run directory
   `runs.index(run)`, which returns the first match, so both runs used
   `20261109-173135_pilot-006/`. The second run (18:00) overwrote `cmd.txt`,
   `bench.json`, `bench_stderr.log` and `nvidia.csv` of the first (17:40).
   `results.jsonl` keeps both records in full (bench JSON with all samples,
   monitor summary, parsed log); the load log belongs to the first run.
   `config/sweep_plan.json` has no duplicate keys, so the main study is not
   affected. Suggested fix: number runs by position (`for idx, run in
   enumerate(runs)`) and make plan keys unique. Not changed, because no run
   crashed.
2. **`predict.py fit --phase pilot` takes every pilot run.** Section 6. For the
   final study, `--phase calibration` selects correctly; for any pilot refit,
   use the derived subset file.
3. **`suspect_sysmem_fallback` cannot fire under WDDM** (section 5).
4. **CPU load was not logged during runs.** The gate script used WMI and
   measured its own load. A low-cost CPU utilisation and frequency logger in
   `NvidiaMonitor` (e.g. `psutil`) would let the CPU-side outliers be
   attributed.
5. **Pre-run interference.** Headless Blender renders (17:17–17:24) and a
   Godot test (until 17:24) from another session delayed the start. Nothing was
   killed. No interference is known during the batches, but none can be ruled
   out for the CPU-side outliers at 17:40 and 17:49.
6. Pilot wall time 35.6 min, against the planned 0.86 h.

## 12. Proposed values for the [TBD] items (proposal only; `PREREGISTRATION.md` not edited)

| Item | Proposal | Justification from the pilot |
|---|---|---|
| Overhead form | **per_layer** | Lowest LOMO MAPE (primary parameterisation) in both subsets: 5.57 % vs 6.84 / 8.08 %; 3.44 % vs 5.35 / 6.10 % |
| LOMO tie window for the AIC tie-break | **1.0 percentage point** | The LOMO MAPE moved by 1.5–2.1 points when one disturbed run was removed, so differences under 1 point are noise. Note: per_layer leads by 1.27 points in the primary subset; a window ≥ 1.3 would select `shared` by AIC (−45.08 vs −44.82) |
| H1 margin (M1 below LIN, per model) | **5 percentage points** | Pilot gap 25 points (7B Q8_0: 6.7 vs 32.1 %; split configs 7.4 vs 36.5 %). 5 points is about 2× the run-to-run spread of LOMO MAPE (≈ 2 points) and 2× the CV of the CPU bandwidth median (≈ 1.9 %), and far below the observed gap, so the threshold is not tuned to the pilot result |
| H2 minimum shortfall below LIN | **25 %** | Observed 59–61 % (58.7–59.2 % with measured endpoints). 25 % is more than twice the largest reproducibility error seen (6.2 % between identical runs, 10 % CV) and less than half of the observed gap |
| H2 "within X % of M1" | **15 %** (same as G4) | The pilot gives −18.7 / −20.4 % at ngl 14, so **H2's second part would fail on the pilot**. The proposal is not loosened to fit the pilot; the owner should decide knowingly |
| H3 residual threshold | **10 %** | 2× the CV of the CPU bandwidth micro-benchmark (4.8 %), which propagates almost fully into CPU-dominated configurations; regular points in the pilot are within 6.6 % |
| H3 regular-point band | **±10 %** | Same as the threshold. Pilot: ngl 7, 21, 25, 27, 28 within ±6.6 %, but ngl 14 (−19/−20 %) would violate it |
| H3 VRAM-proximity window | **256 MiB** | Equal to the borderline window. The device-side ceiling sits 100–200 MiB above "free + compute" (section 4), and nvidia-smi samples at 1 s |
| CV threshold for unstable runs | **3 %** | ≈ 2× the median per-run CV (1.53 %); p90 of pilot CVs is 3.5 %, so about 1 run in 4–5 would be repeated once. The default `--cv-max 0.05` in `predict.py evaluate` should be set to 0.03 if adopted |
| Compute allowance | **96 MiB** | Largest llama-bench `CUDA0 compute buffer` (85.4 MiB) rounded up; reproduces all five boundary outcomes in section 4. Provisional until rechecked with sysmem fallback disabled |

## 13. Required owner actions

1. **Disable CUDA sysmem fallback** for `llama-bench.exe` and
   `llama-completion.exe` (NVIDIA Control Panel → Manage 3D settings → Program
   settings → "CUDA – Sysmem Fallback Policy" = "Prefer No Sysmem Fallback").
   Then re-run 14B ngl 99 and 7B Q8_0 ngl 28/29 once to settle G1 and the
   compute allowance.
2. Decide on the G4 failures before fixing the pre-registration: the ngl 1 drop
   (a pre-named break point) and the ngl 14 deviation with its high CV
   (unexplained, possibly CPU-side noise). Consider re-running ngl 1, 14 and
   15 of 7B Q8_0 on a quiet machine before 2026-11-12.
3. Decide on the tie window (section 6): it determines the overhead form.
4. Run the main batches with the machine otherwise idle (close Opera and VS
   Code; ensure no other sessions start CPU jobs). The CPU side is the dominant
   noise source.
5. Optional script changes (not made): unique run ids, a WDDM-aware
   `suspect_sysmem_fallback`, CPU load logging.

## 14. Follow-up analysis: GPU power state and shared power budget (existing pilot data, no new runs)

Two candidate mechanisms for the ngl 1 and ngl 14 deviations (section 7) were
checked against the 1 s nvidia-smi logs and the per-repetition samples:

- **(A) GPU power-state ramp:** at low GPU duty cycle the driver keeps the GPU
  in a low P-state, so the GPU part of each token runs at reduced clocks.
- **(B) Shared power budget:** with both devices active, the CPU gets less
  power than in the CPU-only calibration runs (laptop Dynamic Boost / package
  PL1, PL2 turbo window).

Method: only nvidia.csv samples inside the token-generation window are used.
The window is the last Σ`samples_ns` seconds before the process exited
(run timestamp + `wall_s`), minus 0.5 s; this excludes model loading and the
warm-up. Per-repetition windows are cut the same way from the end. The 17:40
run of 7B Q4_K_M ngl 0 is missing because its nvidia.csv was overwritten
(section 11). Derived file: `data/processed/pilot/gpu_states_split.json`.

### 14.1 GPU state during generation (measured)

`clocks.gr` is the graphics/SM clock; values are median [IQR] over the 1 s
samples of the generation window.

| Model | ngl | Samples | SM clock MHz | Memory clock MHz | Power W | util.gpu % | P-states (samples) |
|---|---|---|---|---|---|---|---|
| 7B Q8_0 | 0 | 122 | 210 [210–210] | 405 [405–405] | 1.7 [1.7–1.8] | 0 [0–0] | P8 115, P0 6, P5 1 |
| 7B Q8_0 | 1 | 153 | **210** [210–210] | **405** [405–405] | 3.2 [3.1–3.3] | 21 [0–55] | **P8 146**, P0 6, P5 1 |
| 7B Q8_0 | 7 | 102 | **300** [300–300] | **6001** [6001–6001] | 10.1 [10.0–10.1] | 16 [2–22] | **P4 97**, P3 3, P0 2 |
| 7B Q8_0 | 14 | 87 | **315** [300–330] | **6001** [6001–6001] | 12.5 [12.4–12.6] | 34 [16–39] | **P4 82**, P0 5 |
| 7B Q8_0 | 21 | 48 | 1155 [1110–1279] | 8501 [8501–8501] | 21.3 [20.3–21.8] | 30 [24–39] | P0 41, P4 6, P3 1 |
| 7B Q8_0 | 25 | 33 | 2640 [2640–2640] | 8501 | 50.9 [50.1–51.2] | 51 [50–52] | P0 33 |
| 7B Q8_0 | 27 | 26 | 2625 [2625–2640] | 8501 | 63.4 [62.1–64.0] | 72 [64–74] | P0 26 |
| 7B Q8_0 | 28 | 23 | 2640 [2640–2640] | 8501 | 71.3 [70.6–72.3] | 81 [80–82] | P0 23 |
| 7B Q8_0 | 29 | 20 | 2640 [2640–2640] | 8501 | 78.7 [78.0–79.1] | 99 [99–99] | P0 20 |
| 7B Q4_K_M | 0 (18:00 run) | 73 | 210 [210–210] | 405 | 1.8 [1.8–1.8] | 0 | P8 65, P0 7, P5 1 |
| 7B Q4_K_M | 14 | 51 | **450** [428–480] | **6001** [6001–6001] | 13.6 [13.4–13.7] | 29 [26–34] | **P4 45**, P3 5, P0 1 |
| 7B Q4_K_M | 29 | 12 | 2640 [2640–2640] | 8501 | 95.5 [95.0–96.1] | 98 [98–99] | P0 12 |

### 14.2 Does (A) fit?

Yes; on these data it fits quantitatively.

1. **The state follows the duty cycle.** At ngl 1 the GPU stays in P8 (idle
   state: 210 MHz SM, 405 MHz memory) for 95 % of the generation samples. At
   ngl 7–14 it stays in P4 (300–450 MHz SM, 6001 MHz memory). At ngl 21 it is
   in P0 but at about 1150 MHz. From ngl 25 on it runs at full clocks (P0,
   2640 MHz, 8501 MHz).
2. **The memory clock alone explains most of the ngl 1 residual.** At 405 MHz
   the memory clock is 4.8 % of 8501 MHz. Reading the 0.579 GB output matrix
   then takes 46.7 ms instead of 2.2 ms (+44.5 ms), against a measured residual
   of +58.1 ms. At ngl 7/14 (6001 MHz) the scaling adds +3.3 / +6.1 ms against
   residuals of +10.5 / +25.7 ms. The rest is consistent with the 8–9× lower SM
   clock, which a memory-bandwidth model does not cover.
3. **GPU busy time accounts for the residuals.** `utilization.gpu` × measured
   token time estimates the GPU-busy time per token. The excess over M1's GPU
   term (bytes / 260.1 GB/s + 50.8 µs per unit) matches the residual:

| Config | Token time ms | util % | GPU busy ms | M1 GPU term ms | Excess busy ms | M1 residual ms |
|---|---|---|---|---|---|---|
| 7B Q8_0 ngl 1 | 240.2 | 21 | 50.4 | 2.3 | **+48.2** | **+58.1** |
| 7B Q8_0 ngl 7 | 160.0 | 16 | 26.4 | 8.3 | +18.1 | +10.5 |
| 7B Q8_0 ngl 14 | 137.3 | 34 | 46.7 | 15.3 | **+31.4** | **+25.7** |
| 7B Q8_0 ngl 21 | 75.1 | 30 | 22.9 | 22.3 | +0.6 | +1.4 |
| 7B Q8_0 ngl 25 | 51.9 | 51 | 26.5 | 26.3 | +0.1 | −0.2 |
| 7B Q8_0 ngl 27 | 41.3 | 72 | 29.5 | 28.4 | +1.2 | +0.1 |
| 7B Q8_0 ngl 28 | 35.8 | 81 | 29.0 | 29.4 | −0.4 | −0.0 |
| 7B Q4_K_M ngl 14 | 80.5 | 29 | 23.4 | 9.5 | **+13.9** | **+16.4** |

   Interpretation: the excess time is spent on the GPU side, so the CPU part
   of the split runs at its calibrated speed within a few ms. Caveat: 1 s
   samples of utilisation and clocks are coarse for a 2–50 ms GPU phase inside
   a 35–240 ms token. The agreement is at the 5–10 ms level, not exact.
4. **Implication for the model (interpretation).** M1's fixed `BW_gpu` and
   per-unit GPU cost were measured and calibrated at P0. They do not hold when
   the GPU's share of the token time is small: below about 30 % GPU duty
   (ngl ≤ 14 for 7B Q8_0) the driver selects P8/P4. This is a fifth
   candidate mechanism, not among the four pre-named in
   `PREREGISTRATION.md` section 4: **GPU dynamic voltage and frequency scaling
   (P-state selection) at low GPU duty cycle.** Whether to name it before
   2026-11-12 is the owner's decision.

### 14.3 Is total power plausibly constrained? (B)

- **GPU power at mid-sweep is far from any limit:** 3.2 W (ngl 1), 10–14 W
  (ngl 7–14), 21 W (ngl 21), against 71–96 W at ngl 28 and at full offload and
  a 115 W board limit. No `sw_power_cap` or thermal clock-event bit was set in
  any run (only `0x1` idle and `0x400`). Under (B), the configurations with the
  largest residuals (ngl 1: 3.2 W; ngl 14: 12.5 W) would be those with the
  smallest GPU power draw, which is the opposite of what a shared budget
  predicts. CPU package power was not logged, so (B) cannot be excluded
  directly.
- **First-repetition pattern.** Repetition 1 vs mean of repetitions 2–5, with
  the CPU share of M1 token time and the median SM clock in repetition 1 vs 2–5:

| Run | CPU share | Rep 1 vs 2–5 | SM clock rep 1 / reps 2–5 (MHz) |
|---|---|---|---|
| 7B Q8_0 ngl 1 | 0.99 | +4.0 % | 210 / 210 |
| 7B Q8_0 ngl 7 | 0.94 | −0.1 % | 300 / 300 |
| 7B Q8_0 ngl 14 | 0.86 | **+8.1 %** | **540 / 315** |
| 7B Q8_0 ngl 21 | 0.70 | +3.7 % | **2370 / 1125** |
| 7B Q8_0 ngl 25 | 0.49 | +0.3 % | 2640 / 2640 |
| 7B Q8_0 ngl 27 | 0.31 | +0.9 % | 2640 / 2625 |
| 7B Q8_0 ngl 28 | 0.18 | −0.0 % | 2640 / 2640 |
| 7B Q4_K_M ngl 14 | 0.85 | **+22.6 %** | **2370 / 450** |
| CPU-only runs (11, both builds) | 1.00 | median **−1.0 %** (range −3.6…+1.6; one disturbed run −39 %) | — |
| GPU-only runs (7) | ≈ 0 | median −0.0 % | — |

  Among split runs, rep 1 is faster in 6 of 8 (median +2.3 %), and the
  correlation with CPU share is weak (r = 0.42, n = 8). The three clear cases
  (+22.6, +8.1, +3.7 %) are the three runs in which the GPU clock was higher
  during rep 1 than afterwards; where the clock was constant (ngl 7, 25–28),
  rep 1 is not faster (−0.1 to +0.9 %). The CPU-only runs, which draw the most
  CPU power for the longest time (75–150 s), show no decay (median −1.0 %).
  Interpretation: the first-repetition effect follows the GPU clock ramp-down
  after the warm-up, as (A) predicts; a PL2 → PL1 window (B) would also show in
  the CPU-only runs, and it does not. The +4.0 % at ngl 1 (constant 210 MHz) is
  not explained by either.

**Verdict on existing data:** (A) is supported: state, magnitude and
repetition pattern all match. (B) is not supported, but it is not excluded,
because CPU power and frequency were not logged.

### 14.4 Prepared follow-up runs (not run)

Plan `config/pilot2_plan.json` (phase "pilot", unique keys): session `quiet` =
7B Q8_0 ngl 0, 1, 14, 15 (ngl 15 has 14 blocks on the GPU, the pre-registered
H2 point). Session `diag_gpubusy` = 7B Q8_0 ngl 0 while
`scripts/diag_gpu_load.py` keeps the GPU busy: fp16 4096² matmuls, process
pinned to logical CPU 19 (an E-core outside mask 0x555), host thread blocking
on CUDA events instead of spinning. Estimated about 13 min including load logs
and cooldowns. Commands (Git Bash, from the repository root, CPU load gate
< 10 % first):

```
OUT=data/raw/pilot2_$(date +%Y%m%d-%H%M%S); mkdir -p $OUT
nvidia-smi --query-gpu=memory.used,temperature.gpu,pstate --format=csv,noheader
# 1) quiet sweep, 4 runs, ~9 min
python scripts/run_bench.py --plan config/pilot2_plan.json --phase pilot --session quiet \
    --capture-load-log --cooldown 20 --out-dir $OUT > $OUT/quiet.log 2>&1
# 2) diagnostic for (B): GPU busy during the CPU-only run, ~3.5 min
python scripts/diag_gpu_load.py --seconds 200 --out $OUT/diag_gpu_load.json > $OUT/diag_gpu_load.log 2>&1 &
sleep 10
python scripts/run_bench.py --plan config/pilot2_plan.json --phase pilot --session diag_gpubusy \
    --capture-load-log --cooldown 0 --out-dir $OUT > $OUT/diag.log 2>&1
wait
```

Reading the result: (B) is supported if the `diag_gpubusy` ngl 0 run is slower
than the `quiet` ngl 0 run by more than 3 % (≈ 2× the ngl 0 CV of 1.3 %), with
the GPU at P0 and > 60 W in its nvidia.csv. (A) is reproduced if the quiet
ngl 1/14/15 runs again show P8/P4 states and the same residuals. A direct test
of (A) needs a driver setting, so it is an owner action, not part of these
commands: "Power management mode = Prefer maximum performance" for
`llama-bench.exe` (NVIDIA Control Panel, program settings), then ngl 1 and 14
once more. If (A) holds, ngl 1 should rise from 4.16 towards about 5.4 t/s and
ngl 14 from 7.28 towards about 8.9 t/s (M1 predictions 5.49 and 8.96 t/s).
Whether the main study runs with that setting (it changes the system under
test) is a design decision for the owner.

## 15. Follow-up runs (pilot2, 2026-11-09 19:31–19:45)

> Pilot data (`phase = "pilot"`), excluded from calibration and evaluation like
> the rest of this report.

Raw data: `data/raw/pilot2_20261109-193141/` (batches `…_pilot_quiet` and
`…_pilot_diag_gpubusy`, `diag_gpu_load.json`, `sequence.log`,
`cpu_load_gate.txt`); summary `pilot2_summary.json` in the same folder. Code at
commit `8fb09b8`: unique run ids, 200 ms nvidia-smi logging with `clocks.sm`,
`monitor_cpu.py` started by `run_bench.py` and pinned to CPU 19, nvidia-smi
logger on CPU 18. Plan: `config/pilot2_plan.json`, as prepared in section 14.4.

**Conditions and sequence.**
- At 19:30 ComfyUI held 4093 MiB of VRAM. It was freed with its `/free`
  endpoint, leaving 445 MiB in use.
- CPU load gate: 30 s average 8.5 % at 19:31:29.
- Quiet sweep (4 runs, shuffled): 19:31:41–19:41:31.
- `diag_gpu_load.py --seconds 200 --cpu 17`: started 19:41:31, exited 19:44:55.
- Diagnostic bench: 19:41:41–19:44:03.
- **One deviation from 14.4:** the load script was pinned to CPU 17 instead of
  the default 19, because CPU 19 is now used by the CPU logger. This is a
  command-line option; no script was changed.
- Both `run_bench.py` calls exited with 0. No run crashed, none was flagged
  `suspect_sysmem_fallback`, and free VRAM at load was 7106 MiB as before.

### 15.1 Results

M1 = per_layer, fixed bandwidths, fitted on the pilot calibration subset
(section 6). Clock, power, utilisation and CPU columns are medians over the
200 ms samples inside the generation window (section 14 method). "CPU clock" is
the effective clock of the six llama.cpp P-cores (PDH "% Processor Performance"
× base clock).

| Session | ngl (GPU blocks) | t/s | CV % | Rep 1 vs 2–5 | M1 t/s | M1 err % | Residual ms | SM / mem MHz | Main P-state (samples) | GPU W | util % | CPU clock MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quiet | 0 (0) | 4.94 | 1.16 | +0.7 % | 5.14 | −3.8 | +7.7 | 210 / 405 | P8 597 of 631 | 1.7 | 0 | 4646 |
| quiet | 1 (0) | **3.90** | 1.71 | +2.8 % | 5.49 | **−29.1** | **+74.7** | **210 / 405** | **P8 756 of 796** | 3.0 | 17 | 4654 |
| quiet | 14 (13) | 7.20 | 3.59 | +8.1 % | 8.96 | **−19.6** | +27.2 | **315 / 6001** | **P4 409 of 431** | 12.4 | 33 | 4651 |
| quiet | 15 (14) | 7.31 | **5.44** | +10.6 % | 9.42 | **−22.4** | +30.7 | **330 / 6001** | **P4 400 of 427** | 12.6 | 29 | 4649 |
| diag_gpubusy | 0 (0) | **4.83** | 0.28 | −0.1 % | 5.14 | −5.9 | +12.2 | 2610 / 8501 | P0 642 of 642 | **104.2** | 99 | **3854** |

Comparison with the first pilot run of the same configuration: ngl 0 −5.4 %
(4.94 vs 5.22), ngl 1 −6.4 % (3.90 vs 4.16), ngl 14 −1.1 % (7.20 vs 7.28). The
whole quiet session ran slower than the first pilot at ngl 0 and 1. Total CPU
load during the runs was 39–42 % (the six masked cores at 98–99 %).

The GPU load script ran at a median of 31.2 TFLOP/s (fp16; min 24.2 over 189
one-second intervals).

### 15.2 Is (A) reproduced? Yes

- **Same states as in the first pilot.** At ngl 1 the GPU again stays in P8
  (210 MHz SM, 405 MHz memory) for 95 % of the 200 ms samples. At ngl 14 and 15
  it stays in P4 (315–330 MHz SM, 6001 MHz memory). The large residuals sit
  exactly in these configurations: +74.7 ms at ngl 1, +27.2 ms at ngl 14,
  +30.7 ms at ngl 15.
- **GPU busy time exceeds M1's GPU term.** util × token time, against M1's
  GPU term:

| ngl | GPU busy ms | M1 GPU term ms | Excess ms | Residual ms |
|---|---|---|---|---|
| 1 | 43.6 | 2.3 | +41.4 | +74.7 |
| 14 | 45.8 | 15.3 | +30.5 | +27.2 |
| 15 | 39.7 | 16.3 | +23.4 | +30.7 |

  At ngl 14/15 the excess matches the residual to within 3–7 ms. At ngl 1 the
  excess accounts for 41 of 75 ms. The session-wide CPU-side offset seen at
  ngl 0 (+7.7 ms) explains a further part. About 25 ms remain unexplained;
  P8 → active transition latency, which `utilization.gpu` does not count as
  busy, is a candidate (interpretation).
- **The first-repetition effect is on the GPU side.** Rep 1 is faster where
  the SM clock in rep 1 was higher than afterwards: ngl 15 +10.6 % (705 →
  330 MHz), ngl 14 +8.1 % (450 → 315 MHz). The effective CPU clock is the same
  in rep 1 and reps 2–5 (194 % / 194 % of base) in all quiet runs.
- **The CPU is not throttled in split runs.** The effective P-core clock at
  ngl 1, 14 and 15 (4649–4654 MHz) equals the ngl 0 value (4646 MHz). At these
  GPU power levels (3–13 W) the CPU runs at the same clock as in the CPU-only
  run.

### 15.3 Is (B) supported? The mechanism exists, but its effect on throughput stays below the threshold

- **A busy GPU does lower the CPU clock.** With the GPU at 104 W (P0, 99 %
  utilisation), the effective clock of the six llama.cpp P-cores dropped from
  4646 to 3854 MHz (−17 %; mask mean 4620 → 3915 MHz in the run summary). Rep 1
  ran at 173 % of base and reps 2–5 at 159 %, a decay within the run.
- **Throughput barely moved.** CPU-only throughput fell from 4.94 to
  4.83 t/s, i.e. **−2.2 %**. That is below the pre-set 3 % criterion
  (section 14.4) but outside the two runs' CVs (1.16 % and 0.28 %).
  Interpretation: CPU decode is memory-bound, so a 17 % lower core clock costs
  only about 2 % throughput.
- **(B) does not explain the split-run residuals.** In the split runs the GPU
  draws 3–13 W and the CPU clock is not reduced (15.2). By the criterion in
  14.4, (B) is not supported as a mechanism for the observed deviations. The
  shared power budget is real and measurable, but at the GPU power levels of
  mid-sweep configurations it has no effect on the CPU clock. Near full offload
  the CPU share is small (≤ 0.3 of token time), so a 2 % CPU slowdown is
  < 1 % of the token.

### 15.4 Consequences (interpretation; decisions for the owner)

1. **The dominant mid-sweep error is GPU DVFS, reproduced in two sessions.**
   M1 assumes P0 bandwidth and P0 per-unit cost. For 7B Q8_0 the driver keeps
   the GPU in P8 at ngl 1 and in P4 up to at least ngl 15, and reaches P0 only
   from about ngl 21 on (section 14).
2. **H2's second part would fail as proposed.** At the pre-registered half
   point (ngl 15, 14 GPU blocks), measured t/s is **62.6 %** below the linear
   baseline (7.31 vs 19.52 t/s). M1 is off by −22.4 %, outside the proposed
   15 %.
3. **Options before the pre-registration is fixed (2026-11-12):**
   - (a) Keep the system as is: name GPU DVFS as a pre-named mechanism and as
     a break-point category for H3.
   - (b) Run with "Prefer maximum performance" for `llama-bench.exe`, so M1's
     P0 assumptions hold, and report the default-driver behaviour as a
     separate result.
   - (c) Both: an intervention phase with the setting.

   The direct test of (A) with that setting (section 14.4) is still pending
   and needs the owner.
4. **Session-to-session offset.** ngl 0 was 5.4 % slower than in the first
   pilot. The calibration point of the final study is re-measured in the same
   session as the sweep, which cancels such offsets. The pilot cannot say
   whether the offset comes from background load, the new 200 ms loggers or
   the machine state; the logs do not separate these.
