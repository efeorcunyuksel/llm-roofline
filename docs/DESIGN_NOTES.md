# Design notes: llama.cpp facts the method depends on

All statements refer to llama.cpp release **b12224** (commit `806b3c2be`,
`llamacpp_b12224`), official Windows binaries, CPU and CUDA 12.4 builds, on the
machine described in the README. Each fact is backed by log output from this
machine, by the llama.cpp source code at that release, or by both. Bracketed keys
refer to `paper/refs.bib`. Log excerpts are copied verbatim, except that leading
timestamps are shortened.

## 1. Layer placement for `-ngl n`: the output layer is offloaded first

llama.cpp treats a model with `n_layer` transformer blocks as `n_layer + 1`
offloadable units. Units `0 .. n_layer-1` are the blocks, and unit `n_layer` is the
output layer (output norm and output projection). The source code
(`src/llama-model.cpp`, b12224) computes

```
i_gpu_start = max(n_layer_all + 1 - ngl, 0)
```

and places unit `il` on the GPU when `il >= i_gpu_start`. Consequently:

| `-ngl` | Units on the GPU |
|---|---|
| 0 | none |
| 1 | output layer only |
| k (1 <= k <= n_layer) | output layer + the last k-1 blocks |
| n_layer + 1 (or larger, e.g. 99) | all blocks + output layer (full offload) |

**Log evidence** (Qwen2.5-0.5B-Instruct Q4_K_M, `n_layer = 24`, CUDA build,
`llama-completion -ngl 5 -n 1 -c 256 --fit off -v`; full log in
`docs/evidence/llama-completion_0.5B_ngl5.log`):

```
load_tensors: layer  19 assigned to device CPU, is_swa = 0
load_tensors: layer  20 assigned to device CUDA0, is_swa = 0
load_tensors: layer  21 assigned to device CUDA0, is_swa = 0
load_tensors: layer  22 assigned to device CUDA0, is_swa = 0
load_tensors: layer  23 assigned to device CUDA0, is_swa = 0
load_tensors: layer  24 assigned to device CUDA0, is_swa = 0
load_tensors: offloading output layer to GPU
load_tensors: offloading 4 repeating layers to GPU
load_tensors: offloaded 5/25 layers to GPU
```

Layers 0-19 are reported on `CPU`. Unit 24 is the output layer. With `-ngl 5`,
the output layer and four blocks (20-23) are on the GPU, as the formula predicts.
The older rule in many tutorials (the last `n` blocks on the GPU, the output layer
only when `n > n_layer`) does not hold for this build.
`gguf_bytes.py --validate` checks the per-layer device lines of a log against both
rules; for this log only the b12224 rule matches.

**Consequences for the design.**

- At `-ngl 1` the single largest tensor moves: the output projection, about 37 %
  of the weight bytes of the 0.5B model. This step is a named break point (H3a),
  and the sweep includes `ngl = 0, 1, 2`.
- The last step of the sweep, from `n_layer` to `n_layer + 1`, moves block 0.
  Full offload requires `ngl >= n_layer + 1` (H3c).
- `token_embd.weight` (the input layer) is never offloaded: it stays in host
  memory and only one row is gathered per token. A related llama.cpp issue
  discusses the cost of keeping the input layer on the CPU
  (`llamacpp_issue25700`).

## 2. Tied embeddings are duplicated in VRAM

Qwen2.5 0.5B, 1.5B and 3B have no `output.weight` tensor; the output projection
reuses `token_embd.weight` (tied embeddings). The model definition
(`src/models/qwen2.cpp`, b12224) then creates the output tensor as a duplicate of
`token_embd`. When the output layer is offloaded, a full copy is loaded into
VRAM, while the original stays in host memory for the row lookup.

**Log evidence** (0.5B, `llama-bench -ngl 99 -v`, `env/smoke_0.5B_ngl99.log`; file size 379.38 MiB, of which
373.71 MiB are tensor data):

```
load_tensors: offloading output layer to GPU
load_tensors: offloaded 25/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   137.94 MiB
load_tensors:        CUDA0 model buffer size =   373.73 MiB
```

The two buffers add up to 511.67 MiB, which is more than the file. The CPU buffer
(137.94 MiB) is exactly `token_embd.weight` (Q8_0, 151936 x 896). The CUDA buffer
holds all blocks, the output norm and a second copy of `token_embd`.
`gguf_bytes.py` reproduces both numbers:

| Log | Quantity | Computed | Reported | Difference |
|---|---|---|---|---|
| `-ngl 99` | GPU model buffer | 373.71 MiB | 373.73 MiB | -0.006 % |
| `-ngl 99` | host model buffer | 137.94 MiB | 137.94 MiB | +0.002 % |
| `-ngl 5` | GPU model buffer | 176.13 MiB | 176.13 MiB | -0.002 % |
| `-ngl 5` | host model buffer | 335.52 MiB | 335.52 MiB | +0.001 % |
| `-ngl 0` (CPU build) | host model buffers | 373.71 MiB | 373.71 MiB | -0.001 % |

For tied models, then, the per-token output read happens on the output layer's
device, from the duplicate. VRAM use at `ngl >= 1` includes the duplicate.

## 3. KV cache: 256 cells, on each layer's device

llama-bench sizes the context as `n_prompt + n_gen + n_depth`, which is 128 for
`-p 0 -n 128`, and llama.cpp pads it to a multiple of 256:

```
llama_context: n_ctx                 = 256
llama_kv_cache: size =    3.00 MiB (   256 cells,  24 layers,  1/1 seqs), K (f16):    1.50 MiB, V (f16):    1.50 MiB
```

Check for the 0.5B: 24 layers x 256 cells x 2 KV heads x 64 dims x (K + V) x
2 bytes = 3.00 MiB. The KV cache of each layer is allocated on that layer's device
(`src/llama-kv-cache.cpp`, b12224). At `-ngl 5` the log shows the split:

```
llama_kv_cache:        CPU KV buffer size =     2.50 MiB
llama_kv_cache:      CUDA0 KV buffer size =     0.50 MiB
```

That is 20 layers on the CPU and 4 on the GPU (the output layer has no KV cache).
`gguf_bytes.py` uses `n_ctx = 128` with padding 256 by default. At 256 cells the
KV cache is under 1 % of the weight bytes read per token for every model in the
study, so it is excluded from `B_gpu`/`B_cpu` by default and included only in a
sensitivity analysis (`predict.py --include-kv`).

## 4. Graph splits and cross-device hand-offs

The scheduler reports the number of graph splits (backend changes) for the
prompt-processing and the token-generation graph:

```
-ngl 99:  sched_reserve: graph: nodes = 825, splits = 2
-ngl 0:   sched_reserve: graph: nodes = 825, splits = 1
-ngl 5:   sched_reserve: graph (pp bs=256, tg bs=1): nodes = 825 / 825, splits = 282 / 2
```

The token-generation graph has **two** splits both at full offload and at
`-ngl 5`. At full offload the embedding row is gathered on the CPU (`token_embd`
stays in host memory) and the rest runs on the GPU. With a split model the CPU
part is larger but the number of backend changes is the same. Together with the
D2H copy of the logits that every configuration pays, this is why M2 adds only
**one** extra hand-off for split configurations (`--extra-crossings 1`). The
prompt-processing graph has many more splits (282) because llama.cpp offloads
large-batch matrix multiplications of CPU-resident weights to the GPU; this does
not apply to batch-1 generation.

Sequential execution: at batch size 1, the CPU and GPU parts of a split graph run
one after the other. A CUDA maintainer reported that a parallel CPU/GPU execution
was slower because of synchronisation (`gaessler2023issue4667`). M1 assumes
sequential execution; the overlap alternative M3 assumes the opposite, as in
offloading systems that pipeline work across devices (`sheng2023flexgen`; see
also `song2024powerinfer`).

## 5. llama-bench flags in b12224 and how they are used

| Flag | b12224 semantics | Used |
|---|---|---|
| `-ngl, --n-gpu-layers` | default **-1**; see section 1 | always explicit (`0`, a sweep value, or `99`) |
| `-t, --threads` | default 14 | `6` (3 in the intervention runs) |
| `-C, --cpu-mask <hex>` | affinity mask, bit i = logical CPU i; **only a hint unless `--cpu-strict 1`** | `0x555` (CPUs 0,2,4,6,8,10, one per P-core), intervention `0x15` |
| `--cpu-strict <0\|1>` | default 0 | `1` |
| `-fa, --flash-attn <on\|off\|auto>` | default auto (`flash_attn: -1` in JSON) | `off`, the same attention kernel class on both devices |
| `-fitt, --fit-target` | automatic fitting to device memory; default off | never used, so llama.cpp never changes `-ngl` |
| `-lm, --load-mode` | default auto (memory-mapped where possible) | default, recorded |
| `-lzm, --lazy-mode` | default auto | default, recorded |
| `--repack <0\|1>` | default 1: CPU weights repacked for the host's SIMD kernels; the size in memory does not change (CPU_Mapped + CPU_REPACK = 373.71 MiB for the 0.5B). Only the CPU-only build repacks; see below | default |
| `-nopo, --no-op-offload <0\|1>` | default 0: large-batch operations on host-resident weights may run on the GPU | `1`, so every operation runs where its weights are (no effect at batch 1, removes ambiguity) |
| `--no-warmup` | skips the warm-up run | **not** used; warm-up kept |
| `-p 0 -n 128 -r 5` | token generation only, 128 tokens, 5 repetitions | as given |
| `-o json` | JSON on stdout: build_commit, build_number, cpu_info, gpu_info, model_filename, model_type, model_size, model_n_params, n_threads, cpu_mask, cpu_strict, n_gpu_layers, n_gen, test_time, avg_ns, stddev_ns, avg_ts, stddev_ts, samples_ns, samples_ts and the other parameters | kept verbatim |
| `-v` | verbose log on stderr; nothing is printed per generated token | used for every run |

**Build choice.** At `-ngl 0` the CPU-only build repacks Q4_K weights, while
the CUDA build keeps all host weights memory-mapped. Logs of the 0.5B at `-ngl 0`:

```
CPU build  (env/smoke_0.5B_ngl0.log):          CPU_Mapped ... (12 chunks) + CPU_REPACK model buffer size =    28.05 MiB
CUDA build (env/smoke_0.5B_ngl0_cudabuild.log): CPU_Mapped model buffer size =   373.71 MiB   (no CPU_REPACK)
```

The two builds would therefore run different CPU kernels for the same layers. All
calibration and test runs use the CUDA build, so the CPU part of a split model
uses the same kernels as the CPU-only calibration point. The CPU-only build is run
once per Q4_K_M model as a side result (phase `build_check`).

The load-log captures use `llama-completion` with the same `-ngl`, threads,
`-fa` and `--no-op-offload`. In this build `llama-completion --fit` can adjust unset arguments to
device memory, so it is switched off explicitly (`--fit off`).

## 6. Usable VRAM

At start, llama.cpp reports the free memory of the device:

```
llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4060 Laptop GPU) (0000:01:00.0) - 7106 MiB free
```

The board has 8187 MiB; Windows and the driver keep about 1 GB. The study plans
with 7100 MiB, and labels each run with the value printed at that run's load
(`vram_free_at_load_mib`). CUDA sysmem fallback is disabled for the llama.cpp
executables, so allocations beyond this limit fail instead of spilling into host
memory.

Pilot calibration of the VRAM accounting (`docs/PILOT_REPORT.md`, section 4):

- llama-bench's `CUDA0 compute buffer` is 76.0 MiB at every split configuration
  of the 7B models and 76.2–85.4 MiB at full offload. The compute allowance is
  therefore **96 MiB**. `llama-completion` reserves about twice as much, for a
  256-token ubatch.
- A llama.cpp process uses **about 101 MiB** of VRAM outside its reported buffers
  (CUDA context, cuBLAS workspaces): 96.6–104.6 MiB over 13 fully resident runs.
  This constant (`gguf_bytes.PROCESS_OVERHEAD_MIB`) is used only by the
  sysmem-fallback detector, not by the fits/exceeds label.
- Under WDDM, total VRAM use stopped at about 7750 MiB in the two runs whose
  buffers did not fit; the driver placed the rest in host memory while fallback
  was still enabled. `memory.used` therefore never approaches `memory.total`, and
  the detector compares predicted with observed VRAM use instead.

## 6a. GPU power states at low duty cycle

With the driver's default power management, the GPU's P-state follows its share
of each token. Medians over the 7B Q8_0 pilot sweep:

| ngl | P-state | SM clock | Memory clock |
|---|---|---|---|
| 1 | P8 | 210 MHz | 405 MHz |
| 7–14 | P4 | 300–450 MHz | 6001 MHz |
| 21 | P0 | ~1150 MHz | 8501 MHz |
| ≥ 25 | P0 | 2640 MHz | 8501 MHz |

At 405 MHz memory clock, reading the 579 MB output matrix at ngl 1 takes about
46.7 ms instead of 2.2 ms, which accounts for most of the measured +58 ms
residual. The setting that controls this is the per-program "Power management
mode" (NVAPI `PREFERRED_PSTATE_ID = 0x1057EB71`; `env/NVIDIA_SETTINGS.md`). The
main study keeps the default; the `maxperf` intervention sets "Prefer maximum
performance".

## 7. Observed rates (self-test, 2026-11-09; not study data)

| Quantity | Value | Script |
|---|---|---|
| GPU read bandwidth | 260.1 GB/s (fp32 sum over 1 GiB, L2 flushed) | `bw_gpu.py` |
| GPU memory clock under load | 8501 MHz, i.e. 17 Gbps, a 272 GB/s peak (published spec 256 GB/s at 16 Gbps) | `bw_gpu.py` |
| CPU read bandwidth, 6 P-cores | 36.0 GB/s (70 % of 51.2 GB/s) | `bw_cpu_numba.py` |
| CPU read bandwidth, 3 P-cores | 30.8 GB/s | `bw_cpu_numba.py` |
| H2D + kernel + D2H + sync round trip | median 29-36 us, mean 34-51 us (multi-modal) | `split_overhead.py` |
| CPU read bandwidth, pilot (10 runs each) | 6 P-cores 38.97 GB/s (CV 4.8 %), 3 P-cores 38.51 GB/s | `bw_cpu_numba.py` |
| 0.5B Q4_K_M, all GPU (smoke test) | 331 tokens/s = 3.0 ms per token for 374 MiB: an effective 124 GB/s, half of the measured read bandwidth, so overhead per layer matters | `env/smoke_bench_cuda.json` |
