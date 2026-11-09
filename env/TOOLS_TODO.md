# Tools that need a manual download

## Intel Memory Latency Checker (MLC): NOT downloaded
Intel's site (Akamai) returns **HTTP 403** to every scripted request (curl with a browser User-Agent),
both on the article page and on `downloadmirror.intel.com` (tried: `763324/mlc_v3.10.tgz`, plus guessed
v3.11/v3.11b/v3.12 paths). A browser session is required.

Manual steps (about 1 minute):
1. Open https://www.intel.com/content/www/us/en/download/736633/intel-memory-latency-checker-intel-mlc.html
   (article: https://www.intel.com/content/www/us/en/developer/articles/tool/intelr-memory-latency-checker.html).
2. Download the latest version (v3.12 is current; anything **v3.11b or newer** is fine, because older versions
   are covered by CVE-2024-32941 / INTEL-SA-01238). It is a `mlc_v3.xx.tgz` file of about 1 MB and holds both Linux and Windows builds.
3. Extract it to `C:/Users/ankal/tools/mlc/`; the Windows binary is `Windows/mlc.exe`.
4. MLC needs an **elevated (Administrator) prompt** on Windows to load its driver for
   prefetcher control. Without admin it still runs but warns, and latency numbers include prefetch effects.
   Typical runs: `mlc.exe --max_bandwidth`, `mlc.exe --idle_latency`, `mlc.exe --loaded_latency`.

Fallback until then: Numba STREAM (owned by the measurement team).
Theoretical peak for this machine: 2 channels x 64 bit x 3200 MT/s = **51.2 GB/s** (see `memory.txt`).

## CPU package power and core temperature logging (HWiNFO64): needs a one-time manual step

What is already logged without any extra tool: `scripts/monitor_cpu.py` (started by
`run_bench.py` for every run) writes `cpu.csv` every 200 ms. It holds the load per logical CPU,
the effective clock per logical CPU (Windows PDH counter "% Processor Performance" ×
"Processor Frequency"), and the ACPI thermal-zone temperatures. It needs no administrator
rights. What it cannot give is **CPU package power** and **per-core temperatures**: those need a
kernel driver.

Facts checked on 2026-11-09:
- `C:/Users/ankal/tools/hwinfo/HWiNFO64.exe` (8.54) has the manifest entry
  `requestedExecutionLevel level="requireAdministrator"`, so it always starts with a UAC prompt.
  Unattended logging without administrator rights is therefore **not possible** with HWiNFO.
- HWiNFO's command-line switches (sensors-only start, CSV logging, poll rate) could **not be
  verified**: hwinfo.com returns HTTP 403 to scripted requests, and the executable is packed.
  The steps below therefore use only the GUI.

One-time steps for Efe, before a measurement session (about 2 minutes):
1. Start `C:\Users\ankal\tools\hwinfo\HWiNFO64.exe` and accept the UAC prompt.
2. In the start dialog, tick **Sensors-only** and press **Start**.
3. In the sensor window, open **Settings** (gear button) and set the polling period to **500 ms**
   or the smallest offered.
4. Press the **Logging start** button (bottom toolbar). Save the CSV as
   `C:\Users\ankal\Desktop\dev\llm-roofline\data\raw\hwinfo_<date>.csv`.
5. Start the batch (`run_bench.py`). The run timestamps in `results.jsonl` are local time, the same
   as the HWiNFO CSV, so the two can be aligned afterwards.
6. After the batch, press **Logging stop** and close HWiNFO.

Columns of interest: "CPU Package Power", "IA Cores Power", "CPU Package" temperature,
"Core Temperatures", "Core Effective Clocks", "PL1/PL2 Power Limit" and the throttling flags.
HWiNFO is free for non-commercial use, which covers this project.

If the UAC prompt is not wanted, skip this: D1 (`diagnostic`) and the PDH effective clocks in
`cpu.csv` test the power-budget mechanism (ii) without package power.
