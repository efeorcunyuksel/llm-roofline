"""Background nvidia-smi logger (memory, clocks, power, temperature) to CSV.

Used by run_bench.py around every llama-bench run (200 ms sampling, nvidia-smi
pinned to an E-core); can also be run alone:
  python scripts/monitor_nvidia.py --out data/raw/monitor.csv --duration 10

nvidia-smi itself does the sampling (`-lms <interval>`), so the logger costs
one sleeping process and no Python polling loop.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FIELDS = ["timestamp", "memory.used", "memory.total", "clocks.gr", "clocks.sm", "clocks.mem",
          "power.draw", "temperature.gpu", "utilization.gpu", "utilization.memory",
          "pstate", "clocks_event_reasons.active"]


class NvidiaMonitor:
    """Context manager: starts `nvidia-smi --query-gpu=... -lms N` writing to a CSV file."""

    def __init__(self, path: Path | str, interval_ms: int = 200, fields=FIELDS,
                 pin_cpu: int | None = None):
        self.path = Path(path)
        self.interval_ms = interval_ms
        self.pin_cpu = pin_cpu
        self.fields = list(fields)
        self.proc: subprocess.Popen | None = None
        self._fh = None

    def start(self) -> "NvidiaMonitor":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8", newline="")
        self._fh.write(",".join(self.fields) + "\n")
        self._fh.flush()
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={','.join(self.fields)}",
                 "--format=csv,noheader,nounits", f"-lms={self.interval_ms}"],
                stdout=self._fh, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        except FileNotFoundError:
            self.proc = None
        if self.proc is not None and self.pin_cpu is not None:
            try:
                import psutil
                psutil.Process(self.proc.pid).cpu_affinity([self.pin_cpu])
            except Exception:  # affinity is a nicety; logging still works
                pass
        return self

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._fh:
            self._fh.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def parse_ts(s: str) -> dt.datetime | None:
    """nvidia-smi timestamp '2026/11/09 18:29:26.160' -> naive local datetime."""
    try:
        return dt.datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f")
    except (ValueError, AttributeError):
        return None


def summarize_csv(path: Path | str, t_from: dt.datetime | None = None,
                  t_to: dt.datetime | None = None) -> dict:
    """Peak / median values of a monitor CSV, optionally only between t_from and t_to
    (naive local time). Missing or empty file -> {'samples': 0}."""
    path = Path(path)
    if not path.exists():
        return {"samples": 0}
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, skipinitialspace=True)]
    if t_from or t_to:
        def inside(r):
            t = parse_ts(r.get("timestamp", ""))
            return t is not None and (not t_from or t >= t_from) and (not t_to or t <= t_to)
        rows = [r for r in rows if inside(r)]
    if not rows:
        return {"samples": 0}

    def col(name):
        vals = []
        for r in rows:
            v = common.to_number((r.get(name) or "").strip())
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return vals

    import statistics

    def med(v):
        return statistics.median(v) if v else None

    mem, power, temp = col("memory.used"), col("power.draw"), col("temperature.gpu")
    gr, sm, memclk = col("clocks.gr"), col("clocks.sm"), col("clocks.mem")
    total, util = col("memory.total"), col("utilization.gpu")
    pstates = [(r.get("pstate") or "").strip() for r in rows if (r.get("pstate") or "").strip()]
    reasons = sorted({(r.get("clocks_event_reasons.active") or "").strip() for r in rows} - {""})
    return {
        "samples": len(rows),
        "vram_used_first_mib": mem[0] if mem else None,
        "vram_used_peak_mib": max(mem) if mem else None,
        "vram_total_mib": total[0] if total else None,
        "power_mean_w": sum(power) / len(power) if power else None,
        "power_median_w": med(power),
        "power_max_w": max(power) if power else None,
        "temp_max_c": max(temp) if temp else None,
        "clock_sm_median_mhz": med(sm),
        "clock_gr_max_mhz": max(gr) if gr else None,
        "clock_mem_max_mhz": max(memclk) if memclk else None,
        "clock_mem_median_mhz": med(memclk),
        "util_gpu_median_pct": med(util),
        "pstate_mode": statistics.mode(pstates) if pstates else None,
        "clock_event_reasons_seen": reasons,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--duration", type=float, default=10.0, help="seconds to log")
    a = ap.parse_args(argv)
    with NvidiaMonitor(a.out, a.interval_ms):
        time.sleep(a.duration)
    print(summarize_csv(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
