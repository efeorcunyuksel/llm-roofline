"""CPU (DRAM) bandwidth, STREAM-style, with Numba parallel loops.

Kernels on float64 arrays of --size-gib each (far larger than the 24 MB L3):
  read    s += a[i]              bytes counted = 8 N     (read only; the headline value)
  copy    c[i] = a[i]            bytes counted = 16 N
  scale   b[i] = q * c[i]        bytes counted = 16 N
  triad   a[i] = b[i] + q * c[i] bytes counted = 24 N
Byte counts follow the STREAM convention (write-allocate traffic not counted).

Thread placement: the process affinity is restricted to --cpus BEFORE Numba
starts its worker threads, and the number of threads is set to --threads
(default: one per listed CPU). On this machine one logical CPU per P-core is
0,2,4,6,8,10 (`--cpus p` picks them from the OS topology).

Optional: --mlc PATH runs Intel MLC (--max_bandwidth and
--peak_injection_bandwidth) and stores its raw output and parsed numbers.

Usage: python scripts/bw_cpu_numba.py --cpus p [--size-gib 1] [--reps 10]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SPEC_GBS = 51.2  # DDR4-3200, 2 channels x 64 bit: 3200e6 * 8 B * 2 = 51.2 GB/s


def set_affinity(cpus: list[int]) -> list[int]:
    import psutil
    p = psutil.Process()
    p.cpu_affinity(cpus)
    return p.cpu_affinity()


def build_kernels():
    import numba
    import numpy as np
    from numba import njit, prange

    @njit(parallel=True, fastmath=True, cache=False)
    def k_read(a):
        s = 0.0
        for i in prange(a.size):
            s += a[i]
        return s

    @njit(parallel=True, cache=False)
    def k_copy(a, c):
        for i in prange(a.size):
            c[i] = a[i]

    @njit(parallel=True, cache=False)
    def k_scale(b, c, q):
        for i in prange(c.size):
            b[i] = q * c[i]

    @njit(parallel=True, cache=False)
    def k_triad(a, b, c, q):
        for i in prange(a.size):
            a[i] = b[i] + q * c[i]

    @njit(parallel=True, cache=False)
    def k_init(x, v):
        for i in prange(x.size):
            x[i] = v

    return numba, np, k_read, k_copy, k_scale, k_triad, k_init


def parse_mlc(text: str) -> dict:
    """Pull 'name : number' bandwidth lines (MB/s) out of MLC output."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*([A-Za-z0-9 :\-/]+?)\s*:\s*([\d.]+)\s*$", line)
        if m:
            out[m.group(1).strip()] = float(m.group(2))
    return out


def run_mlc(exe: Path) -> dict:
    res = {"exe": str(exe)}
    for flag in ("--max_bandwidth", "--peak_injection_bandwidth"):
        rc, out, err = common.run_cmd([str(exe), flag], timeout=900)
        res[flag] = {"returncode": rc, "raw": out + err, "parsed_MBps": parse_mlc(out)}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpus", default="p",
                    help="logical CPU list ('0,2,4,6,8,10', '0-11') or 'p' = one per P-core (default)")
    ap.add_argument("--threads", type=int, default=None, help="default: number of CPUs given")
    ap.add_argument("--size-gib", type=float, default=1.0, help="size of EACH array (3 arrays)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--kernels", default="read,copy,scale,triad")
    ap.add_argument("--mlc", type=Path, default=None, help="path to Intel mlc.exe (optional)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.cpus == "p":
        cpus, cpus_source = common.p_core_cpus(), "OS topology (one logical CPU per P-core)"
    else:
        cpus, cpus_source = common.parse_cpu_list(a.cpus), "command line"
    affinity = set_affinity(cpus)  # must precede numba thread-pool start
    threads = a.threads or len(cpus)

    numba, np, k_read, k_copy, k_scale, k_triad, k_init = build_kernels()
    numba.set_num_threads(threads)

    n = int(a.size_gib * common.GIB) // 8
    kinds = [k.strip() for k in a.kernels.split(",") if k.strip()]
    A = np.empty(n)
    B = np.empty(n)
    C = np.empty(n)
    for arr, v in ((A, 1.0), (B, 2.0), (C, 0.5)):
        k_init(arr, v)  # parallel first touch

    q = 3.0
    ops = {
        "read": (lambda: k_read(A), 8 * n),
        "copy": (lambda: k_copy(A, C), 16 * n),
        "scale": (lambda: k_scale(B, C, q), 16 * n),
        "triad": (lambda: k_triad(A, B, C, q), 24 * n),
    }
    results = {}
    for name in kinds:
        fn, nb = ops[name]
        fn()  # compile + warm
        fn()
        samples = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            fn()
            samples.append(nb / (time.perf_counter() - t0) / 1e9)
        results[name] = {"bytes_per_rep": nb, "summary_gbs": common.summarize(samples),
                         "samples_gbs": samples}
        print(f"{name:6s} median {results[name]['summary_gbs']['median']:6.2f} GB/s  "
              f"IQR {results[name]['summary_gbs']['iqr']:5.2f}")

    out = {
        "kind": "bw_cpu",
        "timestamp": common.now_iso(),
        "cpus": cpus,
        "cpus_source": cpus_source,
        "affinity_applied": affinity,
        "threads": threads,
        "numba_version": numba.__version__,
        "numba_threading_layer": numba.threading_layer(),
        "array_bytes": 8 * n,
        "reps": a.reps,
        "units": "GB/s (1e9 bytes per second), STREAM byte convention",
        "spec_gbs": SPEC_GBS,
        "read_gbs": results.get("read", {}).get("summary_gbs", {}).get("median"),
        "read_iqr_gbs": results.get("read", {}).get("summary_gbs", {}).get("iqr"),
        "kernels": results,
        "fingerprint": common.machine_fingerprint(),
    }
    if out["read_gbs"]:
        out["read_frac_of_spec"] = out["read_gbs"] / SPEC_GBS
    if a.mlc:
        out["mlc"] = run_mlc(a.mlc) if a.mlc.exists() else {"error": f"{a.mlc} not found"}
    path = a.out or common.DATA_RAW / f"bw_cpu_{len(cpus)}cpu_{common.stamp()}.json"
    common.write_json(path, out)
    print(f"read bandwidth {out['read_gbs']:.2f} GB/s with {threads} threads on CPUs {affinity} "
          f"(spec {SPEC_GBS} GB/s) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
