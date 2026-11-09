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
M1:  t(n) = B_gpu(n) / BW_gpu + B_cpu(n) / BW_cpu + c
M2:  t(n) = M1 + d * [0 < n < n_layer + 1]
```

`BW_gpu` and `BW_cpu` are read bandwidths, `c` is a fixed per-token overhead and
`d` is the extra cost of passing activations between CPU and GPU when the model is
split. The model is calibrated **only** on configurations that are fully on one
device. It is then tested on `-ngl` sweeps that it has not seen. The comparison is
a naive baseline in which tokens/s grows linearly with the fraction of layers on
the GPU. Hypotheses and thresholds are fixed in advance in
[PREREGISTRATION.md](PREREGISTRATION.md).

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
  compute-buffer allowance (300 MiB by default, to be calibrated from pilot logs).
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
| GPU driver | 617.14; CUDA sysmem fallback to be disabled for the llama.cpp executables (step 2 below) |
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
2. **Disable CUDA sysmem fallback** for `llama-bench.exe` and `llama-completion.exe`
   (NVIDIA Control Panel, Manage 3D settings, Program settings, "CUDA - Sysmem
   Fallback Policy" = "Prefer No Sysmem Fallback"). Without this, a configuration
   that does not fit in VRAM runs slowly from system RAM instead of failing, and
   "does not fit" cannot be told apart from "predicted badly".
3. **Unit tests:** `python -m pytest tests`
4. **Byte tables** (no GPU needed):
   `python scripts/gguf_bytes.py $LLM_ROOFLINE_MODELS_DIR/*.gguf`
   This writes `data/processed/bytes_<model>.json/.csv`.
5. **Run plan:** `python scripts/make_plan.py` writes `config/sweep_plan.json`.
   It reads `n_layer` and the predicted VRAM limit from the byte tables, so run it
   after step 4.
6. **Micro-benchmarks** (each takes seconds to a minute; plug in AC power and close
   other GPU programs):
   ```
   python scripts/bw_gpu.py
   python scripts/bw_cpu_numba.py --cpus 0,2,4,6,8,10      # one thread per P-core
   python scripts/bw_cpu_numba.py --cpus 0,2,4             # 3 P-cores (intervention)
   python scripts/split_overhead.py
   ```
7. **Pilot:** `python scripts/run_bench.py --phase calibration --pilot --capture-load-log`
   The pilot is used only to fix the TBD thresholds in PREREGISTRATION.md.
8. **Calibration** (two sessions on different days):
   `python scripts/run_bench.py --phase calibration --session day1`, then `--session day2`.
   Optionally `--phase intervention` (CPU-only runs with 3 P-cores).
9. **Commit the predictions before testing:**
   `python scripts/predict.py fit`, then commit `data/processed/predictions_committed.json`
   and the completed PREREGISTRATION.md.
10. **Test sweeps:** `python scripts/run_bench.py --phase test --capture-load-log`
11. **Evaluate and plot:** `python scripts/predict.py evaluate`, then
    `python scripts/plots.py --residuals data/processed/residuals_<stamp>.csv`

`run_bench.py --dry-run` prints the shuffled command list without running
anything. `--resume data/raw/<batch>` continues an interrupted batch in the same
order.

### What one benchmark run is

```
llama-bench -m <model> -ngl <n> -t 6 -C 0x555 --cpu-strict 1 -p 0 -n 128 -r 5 -o json -v
```

The run uses 6 threads pinned to one logical CPU per P-core (`0x555` = CPUs
0,2,4,6,8,10). It generates 128 tokens with no prompt and repeats 5 times;
llama-bench's own warm-up run comes first. The JSON output is kept verbatim. The
verbose log (stderr) is kept as well and parsed for buffer sizes, the number of
offloaded layers, free VRAM at start and the number of graph splits. While the
run executes, `nvidia-smi` logs VRAM use, clocks, power and temperature once per
second. Runs are shuffled with a logged seed, and the script waits 20 s between
runs.

### How out-of-memory is classified

A run is `oom` if llama-bench exits with an error and its log contains an
allocation failure (`cudaMalloc failed`, `out of memory`, `failed to allocate`,
and similar). A run that finishes with results is `ok` even if llama.cpp logged
a recoverable allocation warning; such warnings are kept in `oom_warnings`. OOM
runs are a **physical limit**, not a prediction error: they are excluded from the
error metrics and compared with the pre-run `fits`/`exceeds` label instead. A run
that succeeds although it was labelled `exceeds` and filled the VRAM is flagged
`suspect_sysmem_fallback`.

## Data layout

```
config/models.template.json     model list (models.json at the root overrides paths/hashes)
config/sweep_plan.json          every planned run (generated by make_plan.py)
env/                            environment records (hardware, driver, llama.cpp build)
data/raw/<batch_id>/            one folder per run_bench.py call
    batch.json                  seed, run order, plan hash, machine fingerprint
    results.jsonl               one line per run: plan, status, llama-bench JSON, monitor summary
    <run_id>/                   cmd.txt, bench.json, bench_stderr.log, nvidia.csv, load_log.txt
data/raw/bw_*.json, split_overhead_*.json   micro-benchmark results (all raw samples)
data/raw/selftest/              first script self-tests (not study data)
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
