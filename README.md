# llm-roofline

Can a simple two-bandwidth model predict how fast `llama.cpp` generates tokens
when a model is split between a laptop CPU and a laptop GPU?

This repository contains the measurement scripts, raw logs, predictions and
analysis for a student research project (Vistula University, Student Research
Challenge 2026). Everything was run on a single laptop. The scripts are written
so that every number can be traced back to a raw log file.

## The model

When a language model generates one token, every weight of every layer is read
from memory once. With `-ngl n`, llama.cpp puts some of the layers in GPU
memory (VRAM) and leaves the rest in system RAM. Let `B_gpu(n)` and `B_cpu(n)` be
the bytes of weights read per token from each memory:

```
M1:  t(n) = B_gpu(n) / BW_gpu + B_cpu(n) / BW_cpu + overhead(n)
M2:  t(n) = M1 + d * [model is split between the devices]
M3:  t(n) = max(B_gpu(n) / BW_gpu, B_cpu(n) / BW_cpu) + overhead(n)    (overlap alternative)
```

`BW_gpu` and `BW_cpu` are read bandwidths, measured independently with
micro-benchmarks and **fixed** in the primary version of the model.
`overhead(n)` is the per-token cost that is not memory traffic (kernel launches,
thread synchronisation). Three forms are implemented: one constant, one
constant per device, or a cost per layer on each device. The form is chosen on
pilot data and then fixed (`predict.py --overhead`). `d` is the extra cost of
handing activations between CPU and GPU when the model is split. It is measured
by a separate micro-benchmark and never fitted.

M3 assumes that CPU and GPU work overlap, as in offloading systems that pipeline
work across devices. It is a discriminating alternative: llama.cpp at batch size 1
is expected to run the two parts one after the other, as M1 assumes.

The model is calibrated **only** on configurations that are fully on one device.
It is then tested on `-ngl` sweeps that it has not seen. The comparison is a
naive baseline in which tokens/s grows linearly with the fraction of layers on
the GPU. Hypotheses, thresholds and the analysis plan are fixed in advance in
[PREREGISTRATION.md](PREREGISTRATION.md). Facts about llama.cpp that the method
depends on (layer placement, flags, buffer sizes) are documented with log
evidence in [docs/DESIGN_NOTES.md](docs/DESIGN_NOTES.md).

### Byte model (`scripts/gguf_bytes.py`)

- All tensors of each transformer block (`blk.<i>.*`) are read once per token.
- The output projection is read in full once per token, on the device of the
  output layer. Qwen2.5 0.5B/1.5B/3B have **tied embeddings** (no
  `output.weight`). For them the output matrix is `token_embd.weight`, and when the
  output layer is offloaded llama.cpp keeps a **second copy** of it in VRAM.
- `token_embd.weight` always stays in system RAM. Per token, only one row of it
  is read. That row is counted as one quantised row; `--embd-row zero` leaves it
  out.
- **Layer placement (llama.cpp b12224).** llama.cpp numbers the output layer as
  unit `n_layer`. Unit `i` (0..n_layer) is on the GPU if `i >= n_layer + 1 - n`. So
  `-ngl 1` moves *only* the output layer (the largest single tensor) to the GPU.
  `-ngl k` moves the output layer and the last `k-1` blocks, and `-ngl n_layer+1`
  is full offload. This was checked against the per-layer
  `layer i assigned to device` lines of a verbose log at `-ngl 5`.
- KV cache: `n_ctx` cells, padded to a multiple of 256 (llama-bench with
  `-p 0 -n 128` allocates 256 cells), f16 K and V, on the device of its layer.
- A configuration's VRAM estimate is GPU weights + GPU KV cache + a
  compute-buffer allowance of 96 MiB. That is the largest llama-bench
  `CUDA0 compute buffer` seen in the pilot (85.4 MiB), rounded up.
  It is labelled `fits`, `borderline` (within 256 MiB) or `exceeds` against a
  usable budget of 7100 MiB. That budget is the free memory llama.cpp reports at
  start out of 8187 MiB; Windows and the driver keep the rest.

`gguf_bytes.py --validate <log>` compares these numbers with the buffer sizes in
a verbose llama.cpp log. For Qwen2.5-0.5B Q4_K_M at `-ngl 0`, `5` and `25` (full),
all model-buffer and KV-buffer sizes agree to within 0.01 %.

## Hardware and software

| Item | Value |
|---|---|
| CPU | Intel Core i7-13700H, 6 P-cores (logical CPUs 0-11, SMT pairs) + 8 E-cores (12-19), 24 MB L3 |
| RAM | 2 x 16 GB DDR4-3200 (Crucial CT16G4SFRA32A), dual channel, peak 51.2 GB/s |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB GDDR6, 128-bit, published 256 GB/s; PCIe 4.0 x8 |
| GPU driver | 617.14; per-program settings for the llama.cpp executables: sysmem fallback off, power management mode per condition (`env/NVIDIA_SETTINGS.md`) |
| OS | Windows 11 (build 26300), power mode "Best performance", on AC power |
| llama.cpp | release **b12224** (commit `806b3c2be`), official Windows binaries `llama-b12224-bin-win-cpu-x64.zip` and `llama-b12224-bin-win-cuda-12.4-x64.zip` (+ `cudart-llama-bin-win-cuda-12.4-x64.zip`); SHA-256 in `env/llamacpp_zip_sha256.txt` |
| Models | Qwen2.5-Instruct 0.5B / 1.5B / 3B / 7B Q4_K_M, 7B Q8_0, 14B Q4_K_M (GGUF, bartowski); sizes and SHA-256 in `models.json` |
| Python | 3.10.11, see `requirements.txt` |

The `env/` folder holds the raw environment records: CPU topology, memory
modules, `nvidia-smi -q`, power plan, the llama-bench help text and smoke-test
logs. Every measurement file also embeds a machine fingerprint
(`scripts/common.py: machine_fingerprint`): CPU, RAM, GPU clocks, driver, AC
power, llama.cpp build and repository commit.

## Reproducing the study

Paths to llama.cpp and the models default to the author's machine. On another
machine, set:

```
export LLM_ROOFLINE_LLAMA_DIR=/path/to/llama.cpp   # contains cpu/ and cuda/ builds
export LLM_ROOFLINE_MODELS_DIR=/path/to/gguf
```

1. **Install.** Python 3.10, then
   `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121`
   and `pip install -r requirements.txt`. Unpack the two llama.cpp b12224 zips
   into `$LLM_ROOFLINE_LLAMA_DIR/cpu` and `.../cuda`. Download the six GGUF files
   listed in `config/models.template.json` and check them against `models.json`.
2. **Driver settings** for `llama-bench.exe` and `llama-completion.exe`, as
   described in `env/NVIDIA_SETTINGS.md` (GUI or NVIDIA Profile Inspector):
   - "CUDA - Sysmem Fallback Policy" = "Prefer No Sysmem Fallback". Without this,
     a configuration that does not fit in VRAM runs slowly from system RAM
     instead of failing, and "does not fit" cannot be told apart from "predicted
     badly".
   - "Power management mode" at the driver default for every phase except
     `maxperf`, which uses "Prefer maximum performance".
3. **Unit tests:** `python -m pytest tests`
4. **Byte tables** (no GPU needed):
   `python scripts/gguf_bytes.py $LLM_ROOFLINE_MODELS_DIR/*.gguf`
   This writes `data/processed/bytes_<model>.json/.csv`.
5. **Run plans:** `python scripts/make_plan.py` writes `config/sweep_plan.json`
   and `config/pilot_plan.json`, with estimated run times. It reads `n_layer` and
   the predicted VRAM limit from the byte tables, so run it after step 4.
6. **Pilot** (about 1 hour; plug in AC power and close other GPU programs):
   `python scripts/run_pilot.py`
   This runs the micro-benchmark repeats and a short llama-bench set, all stored
   under `data/raw/pilot_<timestamp>/`. The pilot data are used only to choose the
   overhead form (`predict.py fit --phase pilot`, which prints AIC and
   leave-one-model-out errors for every form) and to fix the TBD thresholds in
   PREREGISTRATION.md. They are never used for calibration or evaluation.
7. **Micro-benchmarks for the study:**
   ```
   python scripts/bw_gpu.py
   python scripts/bw_cpu_numba.py --cpus 0,2,4,6,8,10      # one thread per P-core
   python scripts/bw_cpu_numba.py --cpus 0,2,4             # 3 P-cores (side result)
   python scripts/split_overhead.py
   ```
8. **Calibration** (two sessions on different days):
   `python scripts/run_bench.py --phase calibration --session day1`, then `--session day2`.
   Optionally `--phase build_check` (CPU-only build, side result).
9. **Commit the predictions before testing:**
   `python scripts/predict.py fit --overhead <form chosen on the pilot>`, then commit
   `data/processed/predictions_committed.json` and the completed PREREGISTRATION.md.
10. **Test sweeps** (two sessions on different days, default power management):
    `python scripts/run_bench.py --phase test --session day1 --capture-load-log`, then
    `--session day2`. The pre-registered evaluation uses the per-configuration mean
    of the two sessions (`predict.py evaluate --sessions mean`, the default); the
    between-session difference is reported.
    **Diagnostics:** `python scripts/run_bench.py --phase diagnostic` (six runs, see
    below).
    **Intervention:** set "Prefer maximum performance" (`env/NVIDIA_SETTINGS.md`),
    run `python scripts/run_bench.py --phase maxperf`, then set the driver default
    again.
11. **Evaluate and plot:** `python scripts/predict.py evaluate`, then
    `python scripts/plots.py --residuals data/processed/residuals_<stamp>.csv`

Each successful run also stores llama-bench's `model_size` (the sum of tensor
bytes, not the file size) and `model_n_params`, and the difference between
`model_size` and the tensor total from `gguf_bytes.py` (`model_size_vs_gguf_pct`).

`run_bench.py --dry-run` prints the shuffled command list without running
anything. `--resume data/raw/<batch>` continues an interrupted batch in the same
order.

### What one benchmark run is

```
llama-bench -m <model> -ngl <n> -t 6 -C 0x555 --cpu-strict 1 -p 0 -n 128 -r 5 -o json -fa off -nopo 1 -v
```

Every run uses the **CUDA build**, also at `-ngl 0`. The CPU-only build repacks
Q4_K weights into a different memory layout (`CPU_REPACK` buffer) with different
kernels, while the CUDA build at `-ngl 0` does not. Using one binary keeps the
CPU-side kernels identical in calibration and in the split sweep. The CPU-only
build is run once per Q4_K_M model at `-ngl 0` as a side result
(`--phase build_check`).

The run uses 6 threads pinned to one logical CPU per P-core (`0x555` = CPUs
0,2,4,6,8,10). It generates 128 tokens with no prompt and repeats 5 times;
llama-bench's own warm-up run comes first. The JSON output is kept verbatim. The
verbose log (stderr) is kept as well and parsed for buffer sizes, the number of
offloaded layers, free VRAM at start and the number of graph splits. While the
run executes, two loggers sample every 200 ms:

- `nvidia.csv` (nvidia-smi): VRAM use, SM, graphics and memory clocks, P-state,
  utilisation, power and temperature;
- `cpu.csv` (`scripts/monitor_cpu.py`): load and effective clock of every logical
  CPU (Windows PDH counters, no administrator rights needed) and the ACPI
  thermal zones.

Both loggers run on E-cores, outside the P-cores llama.cpp uses. Each run's
summary in `results.jsonl` holds the median SM clock, median and maximum GPU
power, the most frequent P-state, the mean CPU load (in total and on the
benchmark's CPUs) and the mean effective clock of the benchmark's CPUs. Runs are
shuffled with a logged seed, and the script waits 20 s between runs.

### Diagnostic and intervention runs

The pilot traced the largest residuals (ngl 1 and ngl 7–14) to the GPU staying
in a low power state when its share of each token is small (P8/P4; see
`docs/PILOT_REPORT.md`, section 14). Two follow-ups are planned:

- `diagnostic` (7B Q8_0, each condition with a control in the same batch):
  - D1: ngl 0 while `scripts/diag_gpu_load.py` keeps the GPU busy. This tests a
    shared CPU/GPU power budget.
  - D2: ngl 1 and 14 with GPU clocks locked, which needs
    `nvidia-smi -lgc 2600,3105` in an administrator prompt before the batch and
    `nvidia-smi -rgc` after. `run_bench.py` checks the idle SM clock and skips
    the locked runs if the clocks are not locked.
- `maxperf`: the driver's "Prefer maximum performance" mode, with a reduced
  sweep of both 7B models plus the four GPU-only calibration points. The
  condition is verified from the measured memory clock.

Flags that are pinned and the reasons:

- `-fa off`: flash attention is off for every run, so both devices use the same
  class of attention kernel. At 256 KV cells, attention traffic is negligible
  next to the weights.
- `-nopo 1` (no op offload): no operation runs on a device other than the one
  that holds its weights. llama.cpp would only do this for large batches, so it
  makes no difference at batch size 1, but pinning it removes the ambiguity.
- `--cpu-strict 1`: without it, llama-bench treats `-C` only as a hint.
- `-ngl` is always passed explicitly. The llama-bench default is -1, and the
  automatic fitting option `-fitt` stays off, so llama.cpp never changes the
  layer count by itself.
- The load mode (`-lm auto`, i.e. memory-mapped where possible), lazy mode and
  CPU weight repacking (`--repack 1`) stay at their defaults. llama-bench records
  them in its JSON output. Repacking changes the layout of the weights in RAM, not
  their size.
- The llama-bench warm-up run is kept.

Before every run of a calibration or test batch, the VRAM already in use is
checked. Above 1500 MiB (`--max-used-vram-mib`), the batch stops so that other
programs are closed first; `--resume` continues it. For a pilot batch this is
only a warning. The free VRAM that llama.cpp reports at load is stored for every
run (`vram_free_at_load_mib`), and the fits/exceeds label is recomputed with it
(`vram_label_at_load`).

### How out-of-memory is classified

A run is `oom` if llama-bench exits with an error and its log contains an
allocation failure (`cudaMalloc failed`, `out of memory`, `failed to allocate`,
and similar). A run that finishes with results is `ok` even if llama.cpp logged
a recoverable allocation warning; such warnings are kept in `oom_warnings`. OOM
runs are a **physical limit**, not a prediction error: they are excluded from the
error metrics and compared with the pre-run `fits`/`exceeds` label instead.

Under Windows (WDDM), VRAM use never reaches the 8188 MiB total: in the pilot it
stopped at about 7750 MiB while the driver moved the rest to system memory. A
run is therefore flagged `suspect_sysmem_fallback` when either of these holds:

- the predicted resident VRAM (weights + KV + compute buffers + 101 MiB
  per-process overhead) exceeds the observed increase in VRAM use by more than
  200 MiB;
- the free VRAM reported at load is smaller than the CUDA buffers llama.cpp
  allocated.

Both criteria and their inputs are stored in `fallback_check`.

## Building the paper PDF

`paper/paper.pdf` is generated from `paper/paper.md` (no LaTeX or pandoc needed):

```
pip install markdown-it-py
cd scripts/pdf_deps && npm install && cd ../..   # KaTeX for the equations
python scripts/build_pdf.py                      # needs Microsoft Edge (or set EDGE_PATH)
```

## Data layout

```
config/models.template.json     model list (models.json at the root overrides paths/hashes)
config/sweep_plan.json          every planned run of the study (generated by make_plan.py)
config/pilot_plan.json          the pilot (micro-benchmark repeats + llama-bench runs)
docs/DESIGN_NOTES.md            llama.cpp facts the method depends on, with log evidence
env/                            environment records (hardware, driver, llama.cpp build)
data/raw/<batch_id>/            one folder per run_bench.py call
    batch.json                  seed, run order, plan hash, machine fingerprint
    results.jsonl               one line per run: plan, status, llama-bench JSON, monitor summary
    <run_id>/                   cmd.txt, bench.json, bench_stderr.log, nvidia.csv, cpu.csv, load_log.txt
data/raw/bw_*.json, split_overhead_*.json   micro-benchmark results (all raw samples)
data/raw/selftest/              first script self-tests (not study data)
data/raw/pilot_<timestamp>/     pilot: micro/ (micro-benchmark repeats) and the pilot batch
data/processed/bytes_<model>.*  per-ngl byte tables
data/processed/predictions_*    committed predictions
data/processed/evaluation_*, residuals_*   test-phase evaluation
figures/                        plots
```

## License and citation

The code is released under the MIT License (see [LICENSE](LICENSE)), copyright
2026 Efe Orçun Yüksel. The measured data in `data/` and `env/` may be reused with
attribution.

llama.cpp: Georgi Gerganov and contributors, <https://github.com/ggml-org/llama.cpp>,
release b12224 (commit 806b3c2be), MIT License. Qwen2.5 models: Qwen Team,
Apache-2.0; GGUF conversions by bartowski on Hugging Face.
