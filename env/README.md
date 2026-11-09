# Environment: llm-roofline (set up 2026-11-09)

## Hardware
- CPU: Intel i7-13700H, 6 P-cores (HT) + 8 E-cores, 20 logical CPUs, 24 MB L3, AVX2/FMA/AVX-VNNI, no AVX-512.
  P-cores are logical **0-11** (HT pairs 0/1 ... 10/11), E-cores are **12-19**. See `cpu_topology.md` and `coreinfo.txt`.
- RAM: 2 x 16 GB Crucial CT16G4SFRA32A DDR4-3200 (configured at 3200 MT/s, 1.2 V), one DIMM per controller
  (dual channel). Theoretical peak bandwidth is **51.2 GB/s**. See `memory.txt`.
- GPU: RTX 4060 Laptop GPU, 8 GB (8188 MiB), driver **617.14** (nvidia-smi reports CUDA UMD 13.4), VBIOS 95.07.16.80.e0,
  max SM clock 3105 MHz, max memory clock 8001 MHz, default power limit 115 W (max 140 W), PCIe Gen4 x8.
  See `nvidia-smi.txt`.
- Power: "Balanced" plan (Dengeli, 381b4222-...) with the Windows 11 power-mode overlay **Best performance** on AC.
  The laptop was on AC at 100 % during setup. See `powerplan.txt`.

## llama.cpp
- Build **b12224**, commit **806b3c2be**, version string `0.9.0-dev`, built with Clang 20.1.8 (`llama-cli --version`).
- `C:/Users/ankal/tools/llama.cpp/cpu/` comes from `llama-b12224-bin-win-cpu-x64.zip`.
- `C:/Users/ankal/tools/llama.cpp/cuda/` comes from `llama-b12224-bin-win-cuda-12.4-x64.zip` plus `cudart-llama-bin-win-cuda-12.4-x64.zip`
  (cudart64_12.dll 12.4.x [file version 6.14.11.12040], cublas64_12 / cublasLt64_12 12.4.5 [6.14.11.1245]).
- The original zips are in `C:/Users/ankal/tools/llama.cpp/dl/`. SHA256 values are in `llamacpp_zip_sha256.txt`, and full file lists are in `llamacpp_files.txt`.
- The CPU backend auto-selects `ggml-cpu-alderlake.dll` in both builds.
- The CUDA build sees `CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8187 MiB, ~7106 MiB free)`, compute capability 8.9, VMM yes.
- Full `llama-bench --help` is in `llama-bench_help.txt`. Defaults: `-t 14`, `-C 0x0`, `--cpu-strict 0`, `--poll 50`, `-r 5`.
- `cuda/` also contains `llama-connect.exe` (11 MB, dated 2026-09-03, part of the release zip). It was not run.

## Smoke test (not a measurement; 0.5B Q4_K_M, n=32, r=1)
- CUDA, `-ngl 99`: avg_ts ~ 332 tok/s, backends "CUDA", gpu_info "NVIDIA GeForce RTX 4060 Laptop GPU". Output: `smoke_bench_cuda.json`.
- CPU build, `-t 6 -ngl 0`: avg_ts ~ 78 tok/s, backends "CPU". Output: `smoke_bench_cpu.json`.
- Buffer and offload log lines come from **`llama-bench -v`** on stderr. Logs: `smoke_0.5B_ngl99.log`, `smoke_0.5B_ngl0.log`
  (CPU build) and `smoke_0.5B_ngl0_cudabuild.log` (CUDA build with -ngl 0).

## Other tools
- Sysinternals Coreinfo v4.02: `C:/Users/ankal/tools/sysinternals/Coreinfo64.exe` (signed by Microsoft).
- HWiNFO 8.54 portable (8.54-6090, signed by REALiX s.r.o.): `C:/Users/ankal/tools/hwinfo/HWiNFO64.exe`. Not run yet.
  It is free only for non-commercial use, which covers this project. The zip is in `tools/hwinfo/_dl/`.
- Intel MLC: **not downloaded** because Intel returns 403 to scripted requests. See `TOOLS_TODO.md`.
- Python 3.10.11, torch 2.5.1+cu121, huggingface_hub 1.33.0 (downloads went through hf_xet; hf_transfer is not installed).

## Models
`C:/Users/ankal/models/gguf/`. The manifest with sizes, sha256 and licenses is `../models.json`
(every sha256 is checked against the HF LFS sha256).

| File | Bytes | SHA256 (prefix) | License |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | 397,808,192 | 6eb923e7... | Apache-2.0 |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 986,048,768 | 1adf0b11... | Apache-2.0 |
| Qwen2.5-3B-Instruct-Q4_K_M.gguf | 1,929,903,264 | 9c9f56a3... | **Qwen Research License** (non-commercial) |
| Qwen2.5-7B-Instruct-Q4_K_M.gguf | 4,683,074,240 | 65b8fcd9... | Apache-2.0 |
| Qwen2.5-7B-Instruct-Q8_0.gguf | 8,098,525,888 | 9c6a6e61... | Apache-2.0 |
| Qwen2.5-14B-Instruct-Q4_K_M.gguf | 8,988,110,976 | e47ad95d... | Apache-2.0 |

All files come from the bartowski repos via hf_xet (2026-11-09, 15:46-17:12, average about 5-6 MB/s). Size and SHA256 both match the HF LFS metadata.

## Byte-counting notes (from the smoke logs)
- `llama-bench` JSON `model_size` is the **tensor bytes**, not the file size. For 0.5B, `model_size` is 391,859,712 B
  (= 373.71 MiB, the "file size" line in the log), while the file is 397,808,192 B; the ~5.9 MB difference is GGUF header and metadata.
- Qwen2.5 0.5B/1.5B/3B use **tied embeddings**: `output.weight` reuses `token_embd.weight` (q8_0 in these files). With `-ngl 99`
  the embedding table stays in `CPU_Mapped` (137.94 MiB for 0.5B, used only for row lookups) and a second copy is loaded as the
  GPU output layer, so `CUDA0 model buffer` (373.73 MiB) is about the whole `model_size`. 7B/14B are untied.
- The **CPU build** splits `CPU_Mapped model buffer size` across many lines (14 for 0.5B) and adds a `CPU_REPACK` buffer
  (Q4_K tensors repacked to q4_K_8x8). Sum **all** "model buffer size" lines per buffer type; for 0.5B they total 373.71 MiB.
- The CUDA build with `-ngl 0` does **not** repack and keeps one 373.71 MiB `CPU_Mapped` buffer. Use the `cpu/` build for CPU-only runs.
