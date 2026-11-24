# Pre-registration

> **Status: FROZEN on 2026-11-17.** All values below were filled in from the pilot
> (`docs/PILOT_REPORT.md`) and from the G1 re-run of 2026-11-17
> (`data/raw/20261117-002452_pilot`). This commit predates every confirmatory run
> (`calibration`, `test`, `maxperf`, `diagnostic`). The predicted curves
> (`data/processed/predictions_committed.json`) are committed after the
> calibration runs and before the first `test` run (section 7). Any later change
> is listed under "Deviations".
>
> **G1 re-run (pilot data, not confirmatory).** "CUDA - Sysmem Fallback Policy =
> Prefer No Sysmem Fallback" was set for the llama.cpp executables with NVIDIA
> Profile Inspector (`env/llama-bench_default_power.nip`). With it, 14B Q4_K_M
> ngl 99 fails with `cudaMalloc failed: out of memory` (in the pilot it ran at
> 5.56 t/s from system memory). 7B Q8_0 ngl 28 runs and is not flagged. 7B Q8_0
> ngl 29 runs at 31.28 t/s and is flagged `suspect_sysmem_fallback` by the second
> criterion of section 10 (allocated buffers exceed the free VRAM reported at
> load by 155 MiB). The rule of section 9 is kept as written: flagged runs are
> reported separately and are not used for H1-H3.
>
> **Added after the pilot, before any confirmatory run:** break region (d) and
> mechanisms (i) and (ii) in section 4. They were added because the pilot showed
> M1 errors of −24 % (−20 % in tokens/s) at ngl 1 and −19 % at ngl 14 for 7B Q8_0.
> The overhead form and all numeric thresholds were also set from pilot data.
> Pilot data never enter calibration or evaluation.

## 1. Question

On one laptop (Intel i7-13700H, 32 GB DDR4-3200 dual channel, RTX 4060 Laptop
8 GB), does an additive two-bandwidth model predict llama.cpp token-generation
speed under partial GPU offload?

## 2. Models of token time

For a configuration with `-ngl n` on a model with `n_layer` transformer blocks,
llama.cpp b12224 has `N = n_layer + 1` offloadable units: the blocks plus the
output unit (output norm and output matrix). The output unit is offloaded first
(see `docs/DESIGN_NOTES.md`). `B_gpu(n)` and `B_cpu(n)` are the bytes of weights
read per generated token on each device, and `n_g(n)` and `n_c(n) = N - n_g(n)`
are the numbers of units on each device. All of them are computed from the GGUF
tensor table by `scripts/gguf_bytes.py`.

- **M1:** `t(n) = B_gpu/BW_gpu + B_cpu/BW_cpu + overhead(n)`
- **M2:** `t(n) = M1 + d * [0 < n_g < N]`, where `d` is measured independently by
  `scripts/split_overhead.py` and is not fitted.
- **Baseline (naive linear speedup):** tokens/s is interpolated linearly between
  the CPU-only and the GPU-only endpoint in the fraction `n_g / N`. The
  pre-registered version uses the endpoints predicted by M1 (primary
  parameterisation), so it is equally out-of-sample. The version with measured
  endpoints is reported as secondary.

### 2.1 Primary parameterisation

`BW_gpu` and `BW_cpu` are **fixed** to the independently measured
micro-benchmark values: `scripts/bw_gpu.py`, and `scripts/bw_cpu_numba.py` with
6 threads on 6 P-cores (median of 10 runs each). Only the overhead parameters
are fitted, on the calibration runs. A second fit with free bandwidths is
reported as a diagnostic; the ratio of fitted to measured bandwidth is reported
as "effective bandwidth efficiency".

Calibration uses only fully resident configurations of Qwen2.5-Instruct
0.5B/1.5B/3B/7B Q4_K_M at `-ngl 0` and at `-ngl 99`, in two sessions on
different days. All runs, calibration and test alike, use the **CUDA build** of
llama.cpp with 6 threads, `-C 0x555 --cpu-strict 1`, `-fa off` and `-nopo 1`.
With a single binary, the CPU kernels are the same in calibration and in the
split sweep; the CPU-only build repacks Q4_K weights and would use different
kernels. The CPU-only build at `-ngl 0` is run once per model as a side result
(phase `build_check`) and is not used for the hypotheses.

### 2.2 Overhead form: chosen on pilot data, fixed here

Three forms were candidates (`predict.py --overhead`):

| Form | overhead(n) | Parameters |
|---|---|---|
| shared | `c` | 1 |
| per_device | `c_cpu * [n_c > 0] + c_gpu * [n_g > 0]` | 2 |
| per_layer | `n_c * c_cpu_unit + n_g * c_gpu_unit` | 2 |

**Policy.** The form is chosen on the pilot calibration data: lowest
leave-one-model-out (LOMO) MAPE of the primary parameterisation. AIC breaks a
tie, and a tie means LOMO errors that differ by less than **1.0 percentage
point**. The final calibration is re-measured on fresh runs (sessions day1 and
day2); pilot runs never enter it.

**Chosen form: `per_layer`.** On the 9-point pilot calibration subset, its LOMO
MAPE was 5.57 %, against 6.84 % for shared and 8.08 % for per_device. The lead of
1.27 points is outside the tie window, so AIC was not used. The 8-point
sensitivity subset gave 3.44 % against 5.35 % and 6.10 %. The same choice
follows from the 10-point subset selected by `predict.py --calib-only`, which
also counts the 7B Q4_K_M ngl 29 sweep point as full offload: 5.03 % against
6.18 % and 7.33 %.

The reason for considering overhead per layer is the 0.5B smoke test. All-GPU
generation ran at 331 tokens/s (3.0 ms per token for 374 MiB of weights), an
effective 124 GB/s, about half of the measured 260 GB/s. A fixed per-token
constant cannot describe overhead that grows with the number of kernel launches
and synchronisations.

### 2.3 Cross-device overhead (M2)

A fully offloaded model already pays one host-to-device copy (the embedding row,
because `token_embd` stays in host memory) and one device-to-host copy (the
logits) per token. This cost is inside the calibrated overhead. A split adds at
most **one** further hand-off inside the graph: the activations crossing at the
CPU/GPU boundary. Therefore `d = 1 x mean(round trip)/2` (`--extra-crossings 1`,
`--d-stat mean`). The mean is a conservative upper bound on the expected cost of
a multi-modal latency distribution. The pilot measured `d` = 20.9 µs (hidden size
3584) and 24.4 µs (5120), against token times of 35–240 ms, so M2 is expected to
differ from M1 by less than 0.1 %.

**This is the pre-registered answer to "how is cross-device overhead accounted
for".** The independently measured transfer and synchronisation cost is
negligible. Any residual at split configurations much larger than `d` must come
from other mechanisms, named in advance in section 4.

### 2.4 Alternative models: linear speedup; overlap/max

Two alternatives are evaluated next to M1, with the same inputs and no extra
fitted parameters.

- **Linear speedup** (section 2): the intuition that tokens/s grows in proportion
  to the share of the model on the GPU.
- **M3, overlap:** `t(n) = max(B_gpu/BW_gpu, B_cpu/BW_cpu) + overhead(n)`, with the
  same overhead form and parameters as M1. This is the hypothesis that CPU and GPU
  work proceed concurrently, as in offloading systems that pipeline transfers and
  computation (FlexGen, `sheng2023flexgen`; see also PowerInfer,
  `song2024powerinfer`). On fully resident configurations M3 equals M1, so the
  calibration cannot tell them apart; the split configurations do.
  llama.cpp at batch size 1 executes the split graph sequentially. A CUDA
  maintainer reported that running CPU and GPU parts in parallel was slower than
  running them sequentially, because of synchronisation (`gaessler2023issue4667`).
  M3 is therefore expected to **under-predict** token time substantially at
  intermediate `ngl`. If M1 beats M3 by a wide margin at mid-sweep, execution is
  sequential, as M1 assumes.

## 3. Hypotheses

Test models: Qwen2.5-7B-Instruct Q8_0 (7.0 GiB of weights, at the VRAM limit),
Qwen2.5-14B-Instruct Q4_K_M (8.0 GiB, exceeds it) and Qwen2.5-7B-Instruct Q4_K_M
(4.1 GiB, fits; control). All test sweeps run under the driver's default power
management, which is what users experience. Each sweep is run in two sessions on
different days (day1, day2), like the calibration.

- **H1 (model vs baseline).** Across the out-of-sample `-ngl` sweep of each of the
  three test models, M1 with independently measured bandwidths (primary
  parameterisation) has a lower prediction error than the naive linear-speedup
  baseline. The error is MAPE over configurations that fit in GPU memory, and M1
  must be lower by **at least 5 percentage points per model**.
- **H2 (how wrong is linear intuition).** At the configuration closest to half of
  the transformer blocks on the GPU (ngl 15 for the 7B models, ngl 25 for the 14B
  model, since the output unit is offloaded first), measured tokens/s lies **at
  least 25 % below** the linear-speedup baseline. M1's accuracy there is covered
  by H1 and H3, not by H2.
- **H3 (where the model breaks).** Residuals of M1 larger than **10 %** of the
  measured token time are concentrated in four pre-named break regions:
  (a) `ngl = 1`, with only the output unit on the GPU;
  (b) configurations whose VRAM estimate is within **256 MiB** of the free GPU
  memory reported at load;
  (c) the final step to full offload, where block 0 moves to the GPU;
  (d) the **low GPU duty-cycle region (both devices active)**: configurations
  whose GPU share of the memory time,
  `s = (B_gpu/BW_gpu) / (B_gpu/BW_gpu + B_cpu/BW_cpu)` computed with the measured
  bandwidths, satisfies **0 < s ≤ 0.25**. (a) is the named special case of (d)
  with the smallest share (7B Q8_0: s ≈ 0.014 at ngl 1). In the pilot, ngl 7
  (s ≈ 0.05) and ngl 14 (s ≈ 0.12) lie inside (d). ngl 21 (s ≈ 0.28) lies
  outside; it ran in P0 with a residual of about 0.
  Outside these regions the M1 residual is within **±10 %**.

## 4. Pre-named mechanisms for residuals

In order of expected importance:

- **(i) GPU power-state (P-state) selection at low GPU duty cycle.** When the
  GPU's share of the token time is small, the driver keeps it in a low P-state.
  Memory and SM clocks then stay far below peak, so the effective GPU bandwidth
  depends on the state. The pilot showed P8 (memory 405 MHz) at ngl 1, P4
  (memory 6001 MHz, SM 300–450 MHz) at ngl 7–14, and P0 at full clocks from ngl
  25 on (`docs/PILOT_REPORT.md`, section 14).
  **Quantitative check (both clocks):** for every split configuration, the
  predicted extra time per token is

  `Δt_i = B_gpu * (1/BW_gpu(f_mem) - 1/BW_gpu,peak) + n_g * c_gpu * (f_sm,peak/f_sm - 1)`

  - `BW_gpu(f_mem) = BW_gpu,peak * f_mem / f_mem,peak`.
  - `f_mem,peak` is the median memory clock of the full-offload P0 runs being
    evaluated. It was 8501 MHz in the pilot and 8001 MHz in the G1 re-run of
    2026-11-17 (SM clock 2640 and 2535 MHz), so the reference is taken from the
    data of the same sessions instead of being fixed at 8501 MHz. `BW_gpu,peak`
    is measured in the same machine state as the calibration runs.
  - `n_g * c_gpu` is the fitted GPU overhead of the configuration (per_layer form).
  - `f_mem` and `f_sm` are the median memory and SM clocks during token
    generation (from `nvidia.csv`).
  - `f_sm,peak` is the median SM clock of the full-offload P0 runs (≈ 2640 MHz).

  Rationale: weight reads are bandwidth-bound and scale with the memory clock.
  Per-unit kernel-launch and synchronisation latency scales inversely with the SM
  clock. The report gives `Δt_i` and the fraction of the M1 residual it explains
  at each configuration. (i) counts as supported at a configuration where
  `Δt_i` explains at least 50 % of the residual. This mechanism was identified on
  pilot data, before any confirmatory run.

  For reference only (pilot data, not confirmatory): the share explained was
  78 % at 7B Q8_0 ngl 1 (45.1 of 58.1 ms), 58 % at ngl 7, 44 % at ngl 14 and 96 %
  at ngl 21; at 7B Q4_K_M ngl 14 it was 43 %.
- **(ii) Shared CPU/GPU power budget** (Dynamic Boost, package PL1/PL2): CPU-resident
  layers would run slower in split runs than in CPU-only calibration, and the
  first repetition would be faster. This is a secondary candidate: GPU power was
  only 3–14 W at the pilot's largest residuals. Tested by diagnostic D1 (section 6).
- **(iii)** Per-unit launch and synchronisation overhead that differs between the
  devices.
- **(iv)** CPU kernel efficiency at low layer counts (thread spin/poll behaviour).
- **(v)** Transfer and synchronisation cost, bounded by the measured `d`.

## 5. Intervention: "maximum performance" power management

The pilot result for (i) is tested by an intervention. The 3-P-core intervention
of the earlier draft is dropped, because the pilot showed that 3 P-cores already
reach the 6-core bandwidth (38.5 vs 39.0 GB/s), so it cannot discriminate.

- **Condition:** NVIDIA per-program setting "Power management mode = Prefer
  maximum performance" for `llama-bench.exe` (`env/NVIDIA_SETTINGS.md`). The
  condition is recorded per run from the median memory clock during generation.
  A batch counts as "maxperf" if the memory clock is at least 8000 MHz at ngl 1.
- **Runs (phase `maxperf`):** 7B Q8_0 and 7B Q4_K_M at ngl {0, 1, 2, 4, 8, 15,
  21, 25, 29} (18 runs), plus the four GPU-only calibration points (4 runs). The
  calibration points re-fit `c_gpu_unit` under maxperf; everything else is
  unchanged.
- **Predictions:**
  - Under maxperf, the M1 residual at ngl 1 and at ngl 15 shrinks to within
    **±10 %**.
  - The drop from ngl 0 to ngl 1 disappears. ngl 1 becomes faster than ngl 0 by
    about the bandwidth saving on the output matrix,
    `B_out * (1/BW_cpu - 1/BW_gpu)`; for 7B Q8_0 that is about 12.6 ms per token.

## 6. Diagnostic runs (phase `diagnostic`, 7B Q8_0, each with a control in the same batch)

- **D1:** ngl 0 with `scripts/diag_gpu_load.py` keeping the GPU at about 100 %
  utilisation, against ngl 0 without it. This tests (ii). A slowdown of the
  CPU-only run by more than the run-to-run spread (2 × CV) supports (ii).
- **D2:** ngl 1 and ngl 14 with GPU clocks locked, against the same
  configurations unlocked. Owner step: run `nvidia-smi -lgc 2600,3105` in an
  administrator prompt before the locked runs and `nvidia-smi -rgc` after them
  (`env/NVIDIA_SETTINGS.md`). This tests (i) independently of the
  power-management setting.

## 7. Predicted curves

`data/processed/predictions_committed.json` (and the per-model CSVs
`predictions_<model>.csv`) holds the predicted token time and tokens/s for every
`ngl` of every test model under M1, M2, M3 (fixed and free parameterisations)
and the baseline. It also stores the fitted parameters, the micro-benchmark
values used, the overhead-form comparison (AIC, LOMO) and the SHA-256 of every
input file. It is written by `scripts/predict.py fit` from calibration data only
and committed before any test run.

## 8. Analysis plan

1. `scripts/predict.py evaluate` reads the committed predictions and the test
   runs. Predictions are never refitted after test data exist.
2. The measured token time of a run is llama-bench's mean time per token
   (`avg_ns / n_gen`). The pre-registered evaluation uses, per configuration, the
   **mean of the two sessions** (day1, day2), each session being the median of its
   runs (`predict.py evaluate --sessions mean`). The between-session difference,
   (day2 - day1) / day1, is reported per configuration and per model. Error =
   (predicted - measured) / measured.
3. H1: MAPE per model and per method over configurations that ran (not OOM).
4. H2: the half-point configuration; `evaluate` reports the shortfall of measured
   tokens/s against the baseline.
5. H3: M1 residuals grouped by break region (a)–(d) and "regular".
6. Mechanism (i): `Δt_i` (both clocks) and the fraction of the residual it
   explains, per configuration, using the generation-window median memory and SM
   clocks from `nvidia.csv`.
7. Memory check: the fits/borderline/exceeds label (with the compute allowance of
   **96 MiB** and the free VRAM llama.cpp reported at load) against the outcome
   (ok/oom).
8. M3 (overlap) is reported next to M1 and the linear baseline with the same
   metrics.
9. Sensitivity analyses, reported but not used for the hypotheses: the other
   overhead forms, the free-bandwidth fit, KV-cache reads included
   (`--include-kv`), and `d` from the median.

## 9. Exclusion rules

- **Out-of-memory runs** are observations of a physical limit, not prediction
  errors. They are excluded from MAPE and counted in the memory check. CUDA
  sysmem fallback is disabled in the driver for the llama.cpp executables. Runs
  flagged `suspect_sysmem_fallback` (section 10) are reported separately and are
  not used for H1–H3.
- **Pilot data** (`phase = "pilot"`) never enter calibration or evaluation.
- **Unstable runs:** a run whose coefficient of variation over its 5 repetitions
  exceeds **3 %** is repeated once. If it is still above 3 %, it is reported as
  unstable and kept in the analysis with that flag.
- **Background GPU use:** a confirmatory batch aborts if more than 1500 MiB of
  VRAM is in use before a run. It is resumed once the cause is removed; the
  aborted run is not recorded.

## 10. Break point (memory) and fallback detection

The **measured break point** of a sweep is the largest `ngl` that runs without
OOM. The **predicted break point** is the largest `ngl` whose VRAM estimate
(resident GPU weights + GPU KV cache + compute allowance of **96 MiB**) is at most
the free VRAM llama.cpp reports at load; the planning value is 7100 MiB. The
96 MiB is the largest llama-bench `CUDA0 compute buffer` seen in the pilot
(85.4 MiB), rounded up. With it, all five pilot boundary configurations were
labelled correctly. A prediction is correct if the two break points are equal;
a configuration labelled "borderline" (within 256 MiB) counts as correct either
way.

A run is flagged `suspect_sysmem_fallback` when either of these holds:

- (resident GPU weights + GPU KV + CUDA0 compute buffers + 101 MiB per-process
  overhead) − (peak VRAM in use − VRAM in use before the run) > 200 MiB;
- free VRAM at load − allocated CUDA0 buffers < 0.

The 101 MiB is the mean VRAM a llama.cpp process used outside its reported
buffers in 13 fully resident pilot runs.

## 11. Deviations

- **Freeze date.** The draft announced the freeze for 2026-11-12 at the latest.
  It was made on 2026-11-17. No confirmatory run was made in between; the only
  runs between the draft and the freeze are the three G1 runs (phase `pilot`).
  The two sessions of calibration and test move to 17-19 November accordingly.
- **GPU clock state.** The pilot of 2026-11-09 ran with a P0 memory clock of
  8501 MHz and an SM clock of about 2640 MHz. On 2026-11-17 the same laptop runs
  at 8001 MHz and 2535 MHz under load. Tokens/s at 7B Q8_0 ngl 29 is unchanged
  within 1.1 % (30.94 against 31.28). The cause was not identified before the
  freeze. Consequences fixed here, before any confirmatory run: `BW_gpu` is
  measured again at the start of the calibration session, and the reference
  memory clock of mechanism (i) is taken from the full-offload runs (section 4).
  Every run records its clocks; a session whose full-offload memory clock differs
  from the calibration sessions is reported as such.
- **Test session day2 not yet run; CPU state of 2026-11-19 and 2026-11-20
  (written on 2026-11-20 01:35, before the runs it announces).** On both nights
  the laptop is in the same OEM mode as on the calibration nights and the GPU
  matches (memory clock 8001 MHz, read bandwidth 243 GB/s against 244.5), but
  the CPU side does not: 6-thread read bandwidth is 32-37 GB/s against 39.0-43.6
  on 2026-11-17, and CPU-only tokens/s is 16-19 % lower (3B Q4_K_M 15.4 against
  19.0 and 18.7; 7B Q4_K_M 7.1 against 8.7 and 8.4), at the same effective core
  clock (about 3550 MHz). The cause is not identified (user activity, the
  Windows power mode and background processes were ruled out). Decisions:
  (a) the confirmatory test session day2 is not run in this state; it is run
  only after the CPU-only check values return to the calibration range.
  (b) An exploratory replica of the 55 test configurations is run on 2026-11-20
  as phase `pilot`, session `state2_1120` (`config/state2_plan.json`). It is
  never used for calibration or for H1-H3 and is reported separately, as a
  check of how the committed predictions behave when the machine state moves.
  (c) If the calibration state cannot be restored before the deadline, H1-H3
  are evaluated on day1 alone and this is reported as a deviation.
- **Cause of the low CPU check values found (written on 2026-11-20, before test
  session day2).** The low values came from how the checks were launched, not
  from the machine. Every check of 19-20 November was started as a foreground
  command of the assistant session in the editor, which keeps the editor
  interface active while it waits; all calibration and test batches were
  started as detached background jobs. The same two CPU-only runs, minutes
  apart on 2026-11-20: foreground 15.37 and 7.22 tokens/s, background 18.57 and
  8.58 (calibration 19.0/18.7 and 8.7/8.4); 6-thread read bandwidth 33.7-36.3
  GB/s in the foreground, 38.6-39.9 in the background. The exploratory session
  `state2_1120`, a background job, agrees with test day1 within about 2 % on
  almost all configurations. Consequences: the machine state equals the
  calibration state, so test session day2 is run now, as a background job like
  every other confirmatory batch. `state2_1120` stays exploratory as declared
  above and is not used for H1-H3. Decision (c) above is not needed.
- **Repeated runs in the evaluation (2026-11-20).** Two test/day1 runs had a
  CV above 3 % (7B Q8_0 ngl 12: 3.66 %; 7B Q4_K_M ngl 28: 9.17 %) and were
  repeated once as section 9 prescribes; both repeats were stable (1.37 % and
  0.95 %). `predict.py evaluate` first took the median of the two runs of a
  session; it now takes the latest run, so the stable repeat replaces the
  first run. The first runs stay in the raw data. No test/day2 run exceeded 3 %.
- **The maxperf batch of 2026-11-20 is not a maxperf batch.** The driver
  profile import needed elevation and was cancelled, so the 22 runs of
  `20261120-040937_maxperf` ran under the default profile (see the note in the
  batch directory). The automatic condition check passed only because the GPU
  idles in P0 at 8001 MHz under the default profile in this machine state. The
  batch is reported as a further default-profile replicate, outside H1-H3.
- **Diagnostic D2 skipped.** The two clock-locked runs need an administrator
  command and were recorded as `skipped_clocks_not_locked`.
- **Exploratory session `p8idle` (written on 2026-11-24, before the runs).**
  In all confirmatory sessions the GPU idled in P0 (memory clock 8001 MHz,
  about 18 W), so the slowdown from ngl 0 to ngl 1 seen in the pilot, where the
  GPU idled in P8 (405 MHz), could not occur and mechanism (i) of section 4
  was not exercised. On 2026-11-24 the GPU idles in P8 again (405 MHz, 1.8 W);
  the visible difference is that no external monitor is connected. One session
  of 18 runs (`config/p8idle_plan.json`: the three test models at ngl 0, 1, 2,
  4, 8 and 15 or 16) is run in this state, as phase `pilot`, session `p8idle`,
  started as a background job like every other batch. A run counts as a P8-idle
  run only if its recorded idle state before loading is P8. The session is
  exploratory: it is not used for calibration or for H1-H3, and it is compared
  with the committed predictions and with the P0-idle test runs of the same
  configurations in a separate section. Whatever it shows is reported.
  Addition of 2026-11-24 12:45, still before the runs: the session runs in the
  OEM mode "Turbo" (memory clock 8501 MHz under load, the mode of the pilot).
  In the mode "Office" of the confirmatory sessions the GPU stays in P0 at idle
  (8001 MHz, 16 W, checked today), which explains why the confirmatory data
  could not show the effect; in "Turbo" the unused GPU leaves P0 after about
  11 s and draws about 1.2 W. The comparison is therefore made inside the
  session (ngl 1, 2, 4, 8 against ngl 0 of the same session), and against the
  committed predictions with the memory-clock scaling of section 4.
- **Session `p8idle`, note written after the runs (2026-11-24).** The criterion
  announced above ("recorded idle state before loading is P8") does not work
  as written: the idle state is recorded by one `nvidia-smi` query, and with no
  process using it the GPU is powered down, so the query itself wakes it and
  reads P0 (17 of 18 runs; the GPU leaves P0 again about 11 s later). The
  criterion is therefore not used. What is reported instead is the P-state and
  memory clock during the generation window of each run (`monitor_gen`), which
  is the quantity mechanism (i) is about. All 18 runs are reported; 6 of them
  have a CV above 3 % and are marked.
- **Erratum on two times stated above (2026-11-24, found by an audit of the
  git history).** The note of 2026-11-20 says "written on 2026-11-20 01:35";
  its commit `0ec079b` is from 01:10:57. The addition of 2026-11-24 says
  "12:45"; its commit `c54a870` is from 12:42:40. Both stated times were
  estimates and are wrong. In both cases the commit precedes the first run of
  the batch it announces (by 11 s and by 23 s), so the order "written, then
  run" holds; the stated clock times should be ignored in favour of the commit
  times.
