# Figures and tables plan

The paper body has at most 4 figures and 2 tables. Everything else goes to the
appendix or the repository. All errors are computed on time per token,
e = (t_pred − t_meas) / t_meas, and shown in % of measured time. A negative
error means the model predicts faster than measured. "Measured" is the median
over runs of llama-bench's mean time per token (`avg_ns / n_gen`).

Source files, all produced by existing scripts unless marked **(new)**.

**Plotting code for F2, F3 and F4 (and the IQR/three-panel extension of F1)
is to be written by the scripting team after the first confirmatory data, not
now.**


- `data/processed/predictions_committed.json` and `predictions_<model>.csv` (`predict.py fit`)
- `data/processed/evaluation_<stamp>.json` and `residuals_<stamp>.csv` (`predict.py evaluate`)
- `data/raw/<batch>/results.jsonl` (per run: llama-bench JSON with `samples_ns`, monitor summary)
- `data/raw/<batch>/<run_id>/nvidia.csv` (200 ms samples: clocks, P-state, power, utilisation)
- `data/raw/bw_*.json`, `data/raw/split_overhead_*.json` (micro-benchmarks)

## Figures (body)

### F1. Measured and predicted speed against `-ngl`

- **Layout:** three panels side by side or stacked, one per test model
  (7B Q8_0, 14B Q4_K_M, 7B Q4_K_M), shared style.
- **x:** `-ngl` (units offloaded; the output unit moves first). Ticks at the
  sweep values. Label: "-ngl (offloaded units, output unit first)".
- **y:** tokens/s, linear axis, starting at 0.
- **Series:** M1, M2, M3, linear baseline (M1 endpoints) as lines with distinct
  dash patterns as well as colours; measured median as dots with an error bar
  for the interquartile range (IQR) of per-token time over the 5 repetitions,
  converted to tokens/s. OOM runs as an x on the x-axis. Configurations
  labelled "exceeds" before the run shaded light grey.
- **Data:** `predictions_committed.json`, `residuals_<stamp>.csv`; IQR from
  `samples_ns` in `results.jsonl`.
- **Script:** `scripts/plots.py` draws one model per file without IQR. **(new,
  scripting team, after first confirmatory data)** IQR error bars and a
  three-panel layout.
- **Message:** the curve is convex; M1 follows it except in the named regions;
  the linear baseline overshoots at mid-sweep; M3 overshoots more.

### F2. M1 residual against `-ngl`, with break regions

- **x:** `-ngl`, one panel per test model (or overlaid with markers per model if legible).
- **y:** M1 error, % of measured time. Horizontal dashed lines at ±10 % (H3 band).
- **Shading:** pre-named regions from the `break_point` column of
  `residuals_<stamp>.csv`: (a) ngl 1, (b) within 256 MiB of free VRAM,
  (c) final step to full offload, (d) GPU time share 0 < s ≤ 0.25. One light
  tint per region, labelled directly.
- **Optional secondary marks:** M3 and linear-baseline errors as hollow markers.
- **Data:** `residuals_<stamp>.csv` (`err_pct_M1…`, `break_point`, `gpu_time_share`).
- **Script:** **(new, scripting team, after first confirmatory data)**; `plots.py` has a residual subplot without shading.
- **Message:** H3 verdict at a glance: are all points outside ±10 % inside a shaded region?

### F3. Mechanism (i): GPU clocks and P-state against `-ngl`

- **Panels:** (a) 7B Q8_0, test sweep under default power management.
  Left y: median memory clock and SM clock (MHz) during the generation window,
  with IQR bars. A thin strip above the plot coloured by the most frequent
  P-state (P8, P4, P3, P0). (b) Same x: M1 residual (ms per token) as bars and
  Δt_i from Eq. (5) (ms per token) as dots, so the explained fraction is visible.
  Optionally 7B Q4_K_M as a second column.
- **x:** `-ngl`.
- **Units:** MHz; ms per token.
- **Data:** per-run `nvidia.csv` cut to the generation window (method of
  `docs/PILOT_REPORT.md` section 14); `mem_clock_mhz`, `sm_clock_mhz`,
  `pstate_dt_s`, `pstate_explained_frac` in `residuals_<stamp>.csv`.
- **Script:** **(new, scripting team, after first confirmatory data)**.
- **Message:** the large residuals sit where the GPU is in P8/P4, and Δt_i accounts
  for at least half of them (or does not).

### F4. Intervention: "Prefer maximum performance" against the default

- **Layout:** one panel per 7B model; dot plot (not stacked bars).
- **x:** `-ngl` at the maxperf points 0, 1, 2, 4, 8, 15, 21, 25, 29 (highlight 0, 1, 2 and 15).
- **y:** tokens/s. Two measured series (default, maxperf) with IQR bars, and the
  M1 prediction as a line. Annotate the median memory clock (MHz) of each
  maxperf point, which verifies the condition (≥ 8000 MHz at ngl 1).
- **Data:** `results.jsonl` of the test and maxperf batches; maxperf re-fit of
  c_gpu from the four GPU-only calibration points.
- **Script:** **(new, scripting team, after first confirmatory data)**.
- **Message:** does the ngl 0 → 1 drop disappear, and does ngl 1 become faster
  than ngl 0 by about 12.6 ms per token (7B Q8_0), as preregistered?

## Tables (body)

### T1. Platform, software and independent inputs

| Group | Rows |
|---|---|
| Hardware | CPU i7-13700H (6 P-cores with 2 threads each, logical CPUs 0–11; 8 E-cores, 12–19; 24 MB L3); RAM 2 × 16 GB DDR4-3200 dual channel, 51.2 GB/s peak; GPU RTX 4060 Laptop, 8 GB GDDR6, 128-bit, 256 GB/s published, 8501 MHz memory clock under load (272 GB/s clock-derived), PCIe 4.0 x8; VRAM free at load ≈ 7100 of 8187 MiB |
| Software | Windows 11 build 26300 (WDDM); NVIDIA driver 617.14, sysmem fallback off for the llama.cpp executables; power scheme Balanced + "Best performance" overlay, AC; llama.cpp b12224 (`806b3c2be`) CUDA 12.4 build; Python 3.10.11, PyTorch 2.5.1 |
| Run flags | `-t 6 -C 0x555 --cpu-strict 1 -p 0 -n 128 -r 5 -fa off -nopo 1`, warm-up kept, 20 s cooldown, shuffled order |
| Models | Qwen2.5-Instruct 0.5B/1.5B/3B/7B Q4_K_M (calibration), 7B Q8_0, 14B Q4_K_M, 7B Q4_K_M (test); n_layer; bytes read per token (GiB); sweep ngl values |
| Measured inputs | BW_gpu (median, CV, n = 10); BW_cpu 6 P-cores (median, CV, n = 10); d for hidden sizes 3584 and 5120 (mean/2, median/2); fitted c_cpu, c_gpu (µs per unit); free-fit bandwidth efficiency (GPU, CPU); calibration MAPE |

Data: `env/`, `models.json`, `data/raw/bw_*.json`, `split_overhead_*.json`,
`predictions_committed.json` (fitted parameters, input SHA-256).

### T2. Prediction error and hypothesis verdicts

Rows: the three test models. Columns:

| Column | Content |
|---|---|
| n | configurations that ran (not OOM, not fallback-flagged) |
| MAPE M1 / M2 / M3 / LIN / LIN-meas | % over all out-of-sample fitting configurations |
| MAPE M1 split-only | % over 0 < n_g < N |
| max \|e\| M1 | % and the ngl where it occurs |
| H1 | margin LIN − M1 in percentage points; verdict (≥ 5 points) |
| H2 | half-point ngl; measured vs baseline t/s; shortfall %; verdict (≥ 25 %) |
| H3 | residuals > 10 %: count inside regions (a)–(d) / outside; verdict |
| Memory break point | predicted (largest ngl labelled fits/borderline at load) vs measured (largest ngl without OOM) |

Data: `evaluation_<stamp>.json` (`metrics.<model>.all`, `split_only`, `h2_half_point`,
`h3`, `vram_label_vs_outcome`).

## Appendix (not in the body word count)

- A1. Full residual table, every test configuration: ngl, units on GPU, GPU time
  share s, VRAM label at load, outcome, measured t/s and CV, errors of all
  methods, residual (ms), clocks, P-state, Δt_i and explained fraction.
- A2. VRAM label (fits/borderline/exceeds) against outcome (ok/OOM/fallback flag).
- A3. Calibration fit: per-point residuals; overhead-form comparison (AIC, LOMO).
- A4. Sensitivity: other overhead forms, free bandwidths, KV reads included, d from the median.
- A5. Diagnostics D1 and D2 with their controls.
- A6. Pilot summary (pointer to `docs/PILOT_REPORT.md`) and the deviation list.
- A7. CPU-only build check at ngl 0 (side result).

## Citation key → number (paper.md, IEEE order of first appearance)

| # | Key | First cited in |
|---|---|---|
| 1 | pope2023scaling | 1 Introduction |
| 2 | yuan2024unveiled | 1 Introduction |
| 3 | williams2009roofline | 1 Introduction |
| 4 | wulf1995memorywall | 1 Introduction |
| 5 | hennessy2019ca (cited as [5, ch. 2]); **TODO Efe: confirm section/page in the 6th edition** | 1 Introduction |
| 6 | llamacpp_b12224 | 1 Introduction |
| 7 | amdahl1967 | 1 Introduction |
| 8 | llamacpp_issue25700 | 2 Background |
| 9 | gaessler2023issue4667 | 2 Background |
| 10 | llamabench_readme | 2 Background |
| 11 | yildiz2026offloading | 2 Background |
| 12 | song2024powerinfer | 2 Background |
| 13 | sheng2023flexgen | 2 Background |
| 14 | liu2026atsinfer | 2 Background |
| 15 | mccalpin1995 | 3.2 |
| 16 | mccalpinSTREAM | 3.2 |
| 17 | gguf_spec | 3.2 |
| 18 | qwen2024qwen25 | 3.2 |
| 19 | nvidia546relnotes (replaces nvidia_kb5490; backed by our own pilot OOM/VRAM evidence) | 3.5 |
| 20 | nosek2018prereg | 3.6 |
| 21 | ernst2023rr | 3.6 |
| 22 | hoefler2015benchmarking | 3.7 |
| 23 | qwen25_apache | Data and code availability |
| 24 | qwen25_research_license | Data and code availability |
| 25 | hf_mixtral_disc9 | Appendix A |

Not cited: `acm_badging`, `intel_mlc`, `nvidia_kb5490` (dropped).
