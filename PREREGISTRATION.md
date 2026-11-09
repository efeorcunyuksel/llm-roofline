# Pre-registration (TEMPLATE)

> **Status: draft.** Every value marked **[TBD]** is fixed after the pilot and
> committed on **2026-11-12, before the main runs**. That commit, together with
> `data/processed/predictions_committed.json`, must be dated before the first run
> of the `test` phase. Any later change is listed under "Deviations" with its
> reason.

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
6 threads on 6 P-cores. Only the overhead parameters are fitted, on the
calibration runs. A second fit with free bandwidths is reported as a diagnostic;
the ratio of fitted to measured bandwidth is reported as "effective bandwidth
efficiency".

Calibration uses only fully resident configurations of Qwen2.5-Instruct
0.5B/1.5B/3B/7B Q4_K_M at `-ngl 0` and at `-ngl 99`. All runs, calibration and
test alike, use the **CUDA build** of llama.cpp with 6 threads,
`-C 0x555 --cpu-strict 1`, `-fa off` and `-nopo 1`. With a single binary, the CPU
kernels are the same in calibration and in the split sweep; the CPU-only build
repacks Q4_K weights and would use different kernels. That gives 4 models x 2
devices = 8 points per session. The CPU-only build at `-ngl 0` is run once per
model as a side result (phase `build_check`) and is not used for the hypotheses.

### 2.2 Overhead form: chosen on pilot data, then fixed

Three forms are candidates (`predict.py --overhead`):

| Form | overhead(n) | Parameters |
|---|---|---|
| shared | `c` | 1 |
| per_device | `c_cpu * [n_c > 0] + c_gpu * [n_g > 0]` | 2 |
| per_layer | `n_c * c_cpu_unit + n_g * c_gpu_unit` | 2 |

**Policy.** The form is chosen on the **pilot** calibration data: lowest
leave-one-model-out mean absolute percentage error of the primary
parameterisation, with AIC as the tie-breaker when the LOMO errors differ by less
than [TBD] percentage points. The chosen form is written here on 2026-11-12. The
final calibration is then **re-measured on fresh runs** (sessions day1 and day2);
pilot runs never enter the final calibration or the evaluation.

Chosen form: **[TBD after pilot]**.

The reason for this policy is the 0.5B smoke test. All-GPU generation ran at
331 tokens/s (3.0 ms per token for 374 MiB of weights), an effective 124 GB/s,
about half of the measured 260 GB/s. A fixed per-token constant alone cannot
describe overhead that grows with the number of kernel launches and
synchronisations, that is, with the number of layers.

### 2.3 Cross-device overhead (M2)

A fully offloaded model already pays one host-to-device copy (the embedding row,
because `token_embd` stays in host memory) and one device-to-host copy (the
logits) per token. This cost is inside the calibrated overhead. A split adds at
most **one** further hand-off inside the graph: the activations crossing at the
CPU/GPU boundary. Therefore `d = 1 x mean(round trip)/2` (`--extra-crossings 1`,
`--d-stat mean`). The mean is used rather than the median because the latency
distribution on Windows is multi-modal, and the mean is a conservative upper bound
on the expected cost. With the self-test value `d ~ 25 us` against token times of
roughly 10-200 ms, M2 is expected to differ from M1 by less than 0.3 %.

**This is the pre-registered answer to "how is cross-device overhead accounted
for".** The independently measured transfer and synchronisation cost is
negligible. Any residual at split configurations much larger than `d` must come
from other mechanisms, listed in advance in section 4.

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
  intermediate `ngl`. It serves as a discriminating baseline: if M1 beats M3 by a
  wide margin at mid-sweep, execution is sequential, as M1 assumes.

## 3. Hypotheses

- **H1 (model vs baseline).** Across the out-of-sample `-ngl` sweeps of the three
  test models, M1 with independently measured bandwidths (primary
  parameterisation) has a lower prediction error than the naive linear-speedup
  baseline. The error is MAPE over configurations that fit in GPU memory, and M1
  must be lower by at least **[TBD]** percentage points per model.
- **H2 (how wrong is linear intuition).** At the configuration closest to half of
  the transformer blocks on the GPU, measured tokens/s lies below the
  linear-speedup baseline by at least **[TBD] %** and within **[TBD] %** of M1's
  prediction.
- **H3 (where the model breaks).** Residuals of M1 larger than **[TBD] %** are
  concentrated at pre-named break points:
  (a) `ngl = 1`, with only the output unit on the GPU;
  (b) configurations within **[TBD] MiB** of the measured free GPU memory;
  (c) the final step to full offload, where block 0 moves to the GPU.
  Outside these points the residual is within **±[TBD] %**.

The test models are Qwen2.5-7B-Instruct Q8_0 (about 7.5 GiB of weights, more than
the usable VRAM), Qwen2.5-14B-Instruct Q4_K_M (more than the usable VRAM) and
Qwen2.5-7B-Instruct Q4_K_M (fits; control).

## 4. Pre-named candidate mechanisms for residuals

In order of expected importance:

1. Per-unit launch and synchronisation overhead that differs between the devices.
2. CPU kernel efficiency at low layer counts (repacked Q4_K kernels, thread
   spin/poll behaviour).
3. GPU memory allocation near the limit (fragmentation, compute buffer).
4. Transfer and synchronisation cost, bounded by the measured `d`.

## 5. Predicted curves

`data/processed/predictions_committed.json` (and the per-model CSVs
`predictions_<model>.csv`) holds the predicted token time and tokens/s for every
`ngl` of every test model under M1, M2 (fixed and free parameterisations) and the
baseline. It also stores the fitted parameters, the micro-benchmark values used,
the overhead-form comparison (AIC, LOMO) and the SHA-256 of every input file. It
is written by `scripts/predict.py fit` from calibration data only and committed
before any test run.

## 6. Analysis plan

1. `scripts/predict.py evaluate` reads the committed predictions and the test
   runs. Predictions are never refitted after test data exist.
2. The measured value of a configuration is the median over runs of llama-bench's
   mean time per token (`avg_ns / n_gen`). Error = (predicted - measured) / measured.
3. H1: MAPE per model and per method over configurations that ran (not OOM).
4. H2: the configuration whose number of GPU blocks is closest to `n_layer / 2`;
   `evaluate` reports the shortfall against the baseline and M1's error there.
5. H3: M1 residuals grouped by break-point category (`output_unit_only`,
   `near_vram_limit`, `final_step`, `regular`).
6. Memory check: the fits/borderline/exceeds label (computed with the free VRAM
   llama.cpp reported at load, `vram_free_at_load_mib`) against the outcome
   (ok/oom).
7. M3 (overlap) is reported next to M1 and the linear baseline with the same
   metrics. Its MAPE at split configurations is expected to exceed M1's.
8. Sensitivity analyses, reported but not used for the hypotheses: the other
   overhead forms, the free-bandwidth fit, KV-cache reads included
   (`--include-kv`), and `d` from the median.

## 7. Exclusion rules

- **Out-of-memory runs** are observations of a physical limit, not prediction
  errors. They are excluded from MAPE and counted in the memory check. CUDA
  sysmem fallback is disabled in the driver for the llama.cpp executables, so a
  configuration that does not fit fails instead of running slowly from host
  memory. Runs flagged `suspect_sysmem_fallback` are reported separately.
- **Pilot data** (`phase = "pilot"`) never enter calibration or evaluation.
- **Unstable runs:** a run whose coefficient of variation over its 5 repetitions
  exceeds **[TBD] %** is repeated once. If it is still above the limit, it is
  reported as unstable.
- **Background GPU use:** a calibration or test batch aborts if more than
  1500 MiB of VRAM is in use before a run. It is resumed after the cause is
  removed; the aborted run is not recorded.

## 8. Break point (memory)

The **measured break point** of a sweep is the largest `ngl` that runs without
OOM. The **predicted break point** is the largest `ngl` whose VRAM estimate
(resident GPU weights + GPU KV cache + compute allowance) is at most the free VRAM
llama.cpp reports at load. The planning value is 7100 MiB. The compute allowance
is **[TBD after pilot]** MiB, calibrated from the `CUDA0 compute buffer size`
lines of the pilot logs. A prediction is correct if the two break points are
equal; a configuration labelled "borderline" (within 256 MiB) counts as correct
either way.

## 9. Deviations

None yet.
