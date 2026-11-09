"""Monitor CSV summaries, including the generation-window filter."""

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import monitor_cpu  # noqa: E402
import monitor_nvidia  # noqa: E402

NV = """timestamp, memory.used, memory.total, clocks.gr, clocks.sm, clocks.mem, power.draw, temperature.gpu, utilization.gpu, utilization.memory, pstate, clocks_event_reasons.active
2026/11/09 18:00:00.000, 500, 8188, 210, 210, 405, 2.0, 45, 0, 0, P8, 0x1
2026/11/09 18:00:01.000, 7000, 8188, 2640, 2640, 8501, 70.0, 55, 99, 80, P0, 0x0
2026/11/09 18:00:02.000, 7000, 8188, 2640, 2640, 8501, 72.0, 56, 99, 80, P0, 0x0
"""


def test_nvidia_summary_and_window(tmp_path):
    p = tmp_path / "nvidia.csv"
    p.write_text(NV, encoding="utf-8")
    s = monitor_nvidia.summarize_csv(p)
    assert s["samples"] == 3 and s["vram_used_peak_mib"] == 7000 and s["pstate_mode"] == "P0"
    w = monitor_nvidia.summarize_csv(p, dt.datetime(2026, 11, 9, 18, 0, 0, 500000),
                                     dt.datetime(2026, 11, 9, 18, 0, 3))
    assert w["samples"] == 2 and w["clock_mem_median_mhz"] == 8501 and w["clock_sm_median_mhz"] == 2640


def test_cpu_summary_window(tmp_path):
    p = tmp_path / "cpu.csv"
    p.write_text("timestamp,load_total_pct,load_0_pct,load_2_pct,perf_total_pct,perf_0_pct,perf_2_pct,base_mhz,tz_x_c\n"
                 "2026-11-09T18:00:00.000,10,5,5,100,100,100,2400,50\n"
                 "2026-11-09T18:00:01.000,40,90,90,150,150,150,2400,60\n", encoding="utf-8")
    s = monitor_cpu.summarize_csv(p, [0, 2], dt.datetime(2026, 11, 9, 18, 0, 0, 500000))
    assert s["samples"] == 1 and s["cpu_load_mask_mean_pct"] == 90
    assert s["cpu_eff_mhz_mask_mean"] == 3600 and s["acpi_tz_max_c"] == 60
