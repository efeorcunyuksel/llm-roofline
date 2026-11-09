# Pre-registration (TEMPLATE)

> **Status: draft.** Numeric thresholds are marked **TBD after pilot, to be fixed
> and committed on 2026-11-12 before main runs**. The commit that fills them in,
> together with `data/processed/predictions_committed.json`, must be dated before
> the first run of the `test` phase. Any later change is listed under
> "Deviations" with its reason.

## 1. Question

On one laptop (Intel i7-13700H, 32 GB DDR4-3200 dual channel, RTX 4060 Laptop
8 GB), does an additive two-bandwidth model predict llama.cpp token-generation
speed under partial GPU offload?

## 2. Models of token time

For a configuration with `-ngl n`, `B_gpu(n)` and `B_cpu(n)` are the bytes of
weights read per generated token on each device (`scripts/gguf_bytes.py`).

- **M1:** `t(n) = B_gpu(n) / BW_gpu + B_cpu(n) / BW_cpu + c`
- **M2:** `t(n) = M1 + d * [0 < n < n_layer + 1]`. `d` is measured by
  `scripts/split_overhead.py` and is not fitted.
- **Baseline (linear):** tokens/s is interpolated linearly between the CPU-only
  and the GPU-only endpoint in the fraction `f = min(n, N) / N` of offloaded
  units (`N = n_layer + 1`). The pre-registered version uses endpoints predicted
  by M1, so it is equally out-of-sample. The version with measured endpoints is
  reported as secondary.

Calibration uses only fully resident configurations: Qwen2.5-Instruct
0.5B/1.5B/3B/7B Q4_K_M, CPU build with `-ngl 0`, 6 threads on 6 P-cores, and
CUDA build with `-ngl 99`. Primary parameter set: **TBD (free or fixed bandwidths)**.

## 3. Hypotheses (directional)

- **H1:** On the out-of-sample `-ngl` sweeps of Qwen2.5-7B Q8_0, Qwen2.5-14B
  Q4_K_M and Qwen2.5-7B Q4_K_M, M1 predicts token time with a lower mean absolute
  percentage error than the linear baseline.
  Threshold for "M1 predicts well": MAPE <= **TBD after pilot, to be fixed and
  committed on 2026-11-12 before main runs** on split configurations.
- **H2:** Cross-device overhead is not negligible. M2, using the independently
  measured `d`, has a lower MAPE than M1 on split configurations
  (`0 < ngl < N`). Minimum improvement counted as support: **TBD after pilot, to be
  fixed and committed on 2026-11-12 before main runs** percentage points.
- **H3:** The pre-run byte count tells apart configurations that exceed GPU
  memory from those that fit. Every configuration labelled "exceeds" fails with
  out-of-memory, every configuration labelled "fits" runs, and the size of each
  speed step in the transition region (the last steps to full offload, and the
  output-layer step at `ngl = 1`) is predicted within **TBD after pilot, to be fixed
  and committed on 2026-11-12 before main runs** %.

## 4. Predicted curves

`data/processed/predictions_committed.json` (with per-model CSVs
`predictions_<model>.csv`) holds the predicted token time and tokens/s for every
`ngl` of every test model under M1, M2 and the baseline. It also stores the
fitted parameters, the micro-benchmark values used and the SHA-256 of every input
file. It is written by `scripts/predict.py fit` from calibration data only and is
committed before any test run.

## 5. Analysis plan

1. `scripts/predict.py evaluate` reads the committed predictions and the test
   runs. Predictions are never refitted after test data exist.
2. Per configuration, the measured value is the median over runs of llama-bench's
   mean time per token (`avg_ns / n_gen`). Error = (predicted - measured) / measured.
3. Metrics per model and overall: MAPE and maximum absolute % error, on split
   configurations (primary) and on all configurations (secondary).
4. H3: a table of label (fits / borderline / exceeds) against outcome (ok / oom).
5. Sensitivity analyses, reported but not used for the hypotheses: per-device
   overhead (`--c-mode per_device`), KV-cache reads included (`--include-kv`), and
   `d` from the median instead of the mean.

## 6. Exclusion rules

- **Out-of-memory runs** are a physical limit, not a prediction error. They are
  excluded from MAPE and counted in the H3 table. CUDA sysmem fallback is disabled
  in the driver for the llama.cpp executables, so a configuration that does not
  fit fails instead of running slowly from host memory.
- **Pilot data** (`phase = "pilot"` in `results.jsonl`) are excluded from all
  analyses. They are used only to fix the TBD thresholds and the compute-buffer
  allowance.
- A run is repeated, and the first attempt excluded, only for a documented
  external cause (for example, the laptop left AC power, or another program used
  the GPU, as seen in `nvidia.csv` or `gpu_before`). Every exclusion is listed in
  the paper.
- Runs flagged `suspect_sysmem_fallback` are reported separately and are not used
  for H1/H2.

## 7. Break point

The **break point** of a sweep is the largest `ngl` that runs without
out-of-memory. The predicted break point is the largest `ngl` whose VRAM estimate
(resident GPU weights + GPU KV cache + compute allowance) is at most the usable
VRAM budget (**7100 MiB**, the free memory llama.cpp reports at start). The
compute allowance is **TBD after pilot, to be fixed and committed on 2026-11-12
before main runs**. The prediction is correct if the measured and predicted break
points are equal; a configuration labelled "borderline" (within 256 MiB of the
budget) counts as correct either way.

## 8. Deviations

None yet.
