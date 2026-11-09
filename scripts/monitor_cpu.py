"""CPU load, effective clock and ACPI temperature logger (no administrator rights needed).

Every --interval-ms (default 200 ms) one CSV row is written with:
  load_total_pct, load_<i>_pct   psutil.cpu_percent (busy share since the last sample)
  perf_total_pct, perf_<i>_pct   Windows PDH "% Processor Performance": the effective clock
                                 relative to the base clock (100 % = base; above = turbo)
  base_mhz                       PDH "Processor Frequency" (base clock)
  tz_<name>_c                    ACPI thermal zones, PDH "High Precision Temperature"
                                 (deci-Kelvin -> deg C). These are firmware zones, often
                                 updated slowly; they are NOT the package temperature.
CPU package power and core temperatures need a kernel driver (administrator rights),
see env/TOOLS_TODO.md.

The logger runs as its own process; run_bench.py pins it to an E-core so that it
does not disturb the P-cores used by llama.cpp. English PDH counter names are
used (PdhAddEnglishCounterW), so the logger works on localised Windows.

Usage: python scripts/monitor_cpu.py --out cpu.csv [--interval-ms 200] [--duration 10] [--pin 19]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


class Pdh:
    """Minimal PDH wrapper for wildcard English counters (Windows only)."""

    def __init__(self, paths: dict[str, str]):
        import ctypes
        import ctypes.wintypes as wt
        self.ct, self.wt = ctypes, wt
        self.pdh = ctypes.WinDLL("pdh")
        self.q = wt.HANDLE()
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.q)) != 0:
            raise OSError("PdhOpenQuery failed")
        self.h = {}
        for key, path in paths.items():
            h = wt.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.q, path, 0, ctypes.byref(h)) == 0:
                self.h[key] = h
        self.pdh.PdhCollectQueryData(self.q)

    def collect(self) -> dict[str, dict[str, float]]:
        ct, wt = self.ct, self.wt

        class Val(ct.Structure):
            _fields_ = [("CStatus", wt.DWORD), ("pad", wt.DWORD), ("doubleValue", ct.c_double)]

        class Item(ct.Structure):
            _fields_ = [("szName", wt.LPWSTR), ("FmtValue", Val)]

        self.pdh.PdhCollectQueryData(self.q)
        out = {}
        for key, h in self.h.items():
            size, count = wt.DWORD(0), wt.DWORD(0)
            PDH_FMT_DOUBLE, PDH_MORE_DATA = 0x200, 0x800007D2
            r = self.pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE, ct.byref(size),
                                                      ct.byref(count), None)
            if (r & 0xFFFFFFFF) != PDH_MORE_DATA:
                continue
            buf = (ct.c_byte * size.value)()
            if self.pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE, ct.byref(size),
                                                     ct.byref(count), buf) != 0:
                continue
            items = ct.cast(buf, ct.POINTER(Item))
            out[key] = {items[i].szName: items[i].FmtValue.doubleValue for i in range(count.value)}
        return out


COUNTERS = {
    "perf": r"\Processor Information(*)\% Processor Performance",
    "freq": r"\Processor Information(*)\Processor Frequency",
    "tz": r"\Thermal Zone Information(*)\High Precision Temperature",
}


def _cpu_index(name: str) -> int | None:
    """PDH instance '0,7' -> logical CPU 7 (single processor group)."""
    if "," in name and not name.endswith("_Total"):
        try:
            return int(name.split(",")[1])
        except ValueError:
            return None
    return None


def run_logger(out: Path, interval_ms: int, duration: float | None) -> None:
    import psutil
    n = psutil.cpu_count()
    pdh = Pdh(COUNTERS) if sys.platform == "win32" else None
    psutil.cpu_percent(percpu=True)
    first = pdh.collect() if pdh else {}
    tz_names = sorted(first.get("tz", {}))
    cols = (["timestamp", "load_total_pct"] + [f"load_{i}_pct" for i in range(n)]
            + ["perf_total_pct"] + [f"perf_{i}_pct" for i in range(n)] + ["base_mhz"]
            + [f"tz_{t.strip(chr(92)).replace('.', '_')}_c" for t in tz_names])
    out.parent.mkdir(parents=True, exist_ok=True)
    t_end = time.time() + duration if duration else None
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        next_t = time.perf_counter()
        while t_end is None or time.time() < t_end:
            next_t += interval_ms / 1000
            time.sleep(max(0.0, next_t - time.perf_counter()))
            per = psutil.cpu_percent(percpu=True)
            row = [dt.datetime.now().isoformat(timespec="milliseconds"),
                   round(sum(per) / len(per), 1)] + per
            d = pdh.collect() if pdh else {}
            perf = {(_cpu_index(k)): v for k, v in d.get("perf", {}).items()}
            row.append(round(d.get("perf", {}).get("_Total", float("nan")), 1))
            row += [round(perf.get(i, float("nan")), 1) for i in range(n)]
            freqs = [v for k, v in d.get("freq", {}).items() if _cpu_index(k) is not None]
            row.append(round(statistics.median(freqs), 0) if freqs else "")
            row += [round(d.get("tz", {}).get(t, float("nan")) / 10 - 273.15, 1) for t in tz_names]
            w.writerow(row)
            f.flush()


def summarize_csv(path: Path | str, cpus: list[int] | None = None,
                  t_from: dt.datetime | None = None, t_to: dt.datetime | None = None) -> dict:
    """Mean load (total and over `cpus`), mean effective clock over `cpus`, max zone temp,
    optionally only between t_from and t_to (naive local time)."""
    path = Path(path)
    if not path.exists():
        return {"samples": 0}
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if t_from or t_to:
        def inside(r):
            try:
                t = dt.datetime.fromisoformat(r["timestamp"])
            except (KeyError, ValueError):
                return False
            return (not t_from or t >= t_from) and (not t_to or t <= t_to)
        rows = [r for r in rows if inside(r)]
    if not rows:
        return {"samples": 0}

    def col(name):
        vals = []
        for r in rows:
            v = common.to_number(r.get(name, ""))
            if isinstance(v, (int, float)) and v == v:
                vals.append(float(v))
        return vals

    def mean(v):
        return sum(v) / len(v) if v else None

    out = {"samples": len(rows), "cpu_load_mean_pct": mean(col("load_total_pct"))}
    base = col("base_mhz")
    if cpus:
        out["cpus"] = cpus
        out["cpu_load_mask_mean_pct"] = mean([x for c in cpus for x in col(f"load_{c}_pct")])
        perf = [x for c in cpus for x in col(f"perf_{c}_pct")]
        out["cpu_perf_mask_mean_pct"] = mean(perf)
        if perf and base:
            out["cpu_eff_mhz_mask_mean"] = statistics.median(base) * mean(perf) / 100
    tz = [c for c in rows[0] if c.startswith("tz_")]
    out["acpi_tz_max_c"] = max((x for c in tz for x in col(c)), default=None)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--duration", type=float, default=None, help="seconds (default: until killed)")
    ap.add_argument("--pin", type=int, default=None, help="logical CPU to run this logger on")
    a = ap.parse_args(argv)
    if a.pin is not None:
        import psutil
        psutil.Process().cpu_affinity([a.pin])
    try:
        run_logger(a.out, a.interval_ms, a.duration)
    except KeyboardInterrupt:
        pass
    if a.duration:
        print(summarize_csv(a.out, common.p_core_cpus() if sys.platform == "win32" else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
