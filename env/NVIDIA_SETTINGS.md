# NVIDIA driver settings for the llama.cpp executables

Two per-program settings matter for this study. Both apply only to
`llama-bench.exe`, `llama-cli.exe` and `llama-completion.exe` in
`C:\Users\ankal\tools\llama.cpp\cuda\`. Other programs (ComfyUI and so on) are
not affected. The driver reads them when a CUDA context is created, so restart
the program after any change.

| Setting | NVAPI ID | Values | Study condition |
|---|---|---|---|
| CUDA - Sysmem Fallback Policy | `0x10ECECC9` (283962569) | 0 = driver default, **1 = Prefer No Sysmem Fallback**, 2 = Prefer Sysmem Fallback | always 1 |
| Power management mode (`PREFERRED_PSTATE`) | `0x1057EB71` (274197361) | 0 adaptive, **1 prefer maximum performance**, 2 driver controlled, 3 prefer consistent performance, 4 prefer minimum, **5 optimal power (= driver default)** | default (5) for the main study; 1 for the `maxperf` intervention |

Sources:
- Power management mode: NVIDIA NVAPI header `NvApiDriverSettings.h`
  (<https://raw.githubusercontent.com/NVIDIA/nvapi/main/NvApiDriverSettings.h>,
  read 2026-11-09). It defines `PREFERRED_PSTATE_ID = 0x1057EB71`,
  `PREFERRED_PSTATE_STRING = L"Power management mode"`,
  `PREFERRED_PSTATE_PREFER_MAX = 0x00000001` and
  `PREFERRED_PSTATE_DEFAULT = PREFERRED_PSTATE_OPTIMAL_POWER (0x00000005)`.
- Sysmem fallback: not in that header. The ID comes from
  <https://github.com/Orbmu2k/nvidiaProfileInspector/issues/166> and NVIDIA
  knowledge-base article 5490
  (<https://nvidia.custhelp.com/app/answers/detail/a_id/5490>).

## Why

- **Sysmem fallback.** When VRAM is full, the driver otherwise moves the rest
  silently into system memory. A configuration that does not fit then runs slowly
  instead of failing, and "does not fit" cannot be told apart from "predicted
  badly". The pilot saw exactly this: 14B ngl 99 ran at 5.56 t/s with about
  1060 MiB not resident (`docs/PILOT_REPORT.md`, section 5).
- **Power management mode.** Under the default mode the driver keeps the GPU in a
  low power state (P8/P4) when its share of each token is small, so the GPU part
  runs at a fraction of its memory bandwidth (pilot section 14). The main study
  measures this default behaviour, because it is what users get. The `maxperf`
  intervention sets "Prefer maximum performance" to test that explanation.

## Two experimental conditions

| Condition | Sysmem fallback | Power management mode | Used for |
|---|---|---|---|
| **default** | Prefer No Sysmem Fallback (1) | driver default / optimal power (5) | calibration, test, diagnostic, build_check |
| **maxperf** | Prefer No Sysmem Fallback (1) | Prefer maximum performance (1) | phase `maxperf` only |

`run_bench.py` records the GPU memory and SM clocks of every run (`nvidia.csv`,
summarised in `results.jsonl`). The condition is verified from data: a batch
counts as **maxperf** if the median memory clock during generation is at least
8000 MHz at ngl 1. Under the default mode the pilot measured 405 MHz there.
Switch back to **default** after the maxperf batch.

## Way A: NVIDIA Control Panel (GUI)

1. Right-click the desktop, then NVIDIA Control Panel → Manage 3D Settings →
   **Program Settings** tab.
2. **Add** → Browse → select `C:\Users\ankal\tools\llama.cpp\cuda\llama-bench.exe`.
3. Set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**.
4. Set **Power management mode** to the condition: **Normal** (the default) for
   the main study, **Prefer maximum performance** for the maxperf batch. Apply.
5. Repeat for `llama-completion.exe` (and `llama-cli.exe`).

## Way B: NVIDIA Profile Inspector (command line, no administrator rights)

Profile Inspector is MIT-licensed and installed at
`C:\Users\ankal\tools\nvidiaProfileInspector\`. All three files define the same
profile ("llama-bench (no sysmem fallback)") for the same three executables:

| File | Sysmem fallback | Power management mode |
|---|---|---|
| `llama-bench_no_sysmem_fallback.nip` | 1 | not set (driver default) |
| `llama-bench_default_power.nip` | 1 | 5 (optimal power = driver default, set explicitly) |
| `llama-bench_maxperf.nip` | 1 | 1 (prefer maximum performance) |

```
C:\Users\ankal\tools\nvidiaProfileInspector\nvidiaProfileInspector.exe -silentImport "C:\Users\ankal\Desktop\dev\llm-roofline\env\llama-bench_maxperf.nip"
C:\Users\ankal\tools\nvidiaProfileInspector\nvidiaProfileInspector.exe -silentImport "C:\Users\ankal\Desktop\dev\llm-roofline\env\llama-bench_default_power.nip"
```

**Not verified:** whether `-silentImport` replaces or merges an existing profile
of the same name. To return to the default condition, import
`llama-bench_default_power.nip`, which sets the value explicitly rather than
relying on a missing entry. Then check the result in the Control Panel (Way A,
step 4) or in the Profile Inspector GUI.

## Owner step for diagnostic D2: lock the GPU clocks (administrator)

D2 runs 7B Q8_0 at ngl 1 and 14 with the GPU clocks locked (plan entries ending
in `/clocks_locked`) and unlocked (`/control`). Run them as two batches:

1. Open an **administrator** prompt and lock the graphics clock range:
   `nvidia-smi -lgc 2600,3105`. 2600 MHz is just below the 2625–2655 MHz seen
   under load in the pilot; 3105 MHz is `clocks.max.sm`.
2. Check: `nvidia-smi --query-gpu=clocks.sm --format=csv` at idle should show at
   least 2400 MHz. `run_bench.py` performs the same check (`lock_min_mhz` = 2400)
   and skips a locked run with status `skipped_clocks_not_locked` if it fails.
3. Run the locked entries, then reset with `nvidia-smi -rgc` in the administrator
   prompt.
4. Run the `/control` entries with the clocks unlocked.

The idle-clock check has not yet been tried with a real lock. If the locked GPU
still idles below 2400 MHz, `--assume-clocks-locked` skips the check; the
measured SM clock of the run is in `results.jsonl` either way.

## Checks (part of the experiment)

- **Sysmem fallback off:** 14B Q4_K_M at `-ngl 99` must fail with an OOM
  (`cudaMalloc failed` / `out of memory`) instead of running. 7B Q8_0 at ngl 28
  and 29 are re-run once as well (pre-registration, G1).
- **maxperf on:** 7B Q8_0 at ngl 1 shows a median memory clock ≥ 8000 MHz in
  `nvidia.csv`. Under the default mode it is 405 MHz (P8).
