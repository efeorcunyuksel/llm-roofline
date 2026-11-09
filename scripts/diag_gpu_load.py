"""Diagnostic GPU load: keep the GPU busy for a fixed time without using the P-cores.

Used only in the pilot follow-up (docs/PILOT_REPORT.md section 14) to test whether
a busy GPU slows the CPU-resident llama.cpp work through a shared laptop power
budget. It runs fp16 matrix multiplications in a loop, pins itself to one E-core
(logical CPU 19 by default, outside the llama-bench mask 0x555), and waits on
blocking CUDA events so that the host thread sleeps instead of spinning.
It writes a JSON log with the achieved matmul rate per second.

Usage: python scripts/diag_gpu_load.py --seconds 200 [--size 4096] [--cpu 19] --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--size", type=int, default=4096, help="square fp16 matrix size")
    ap.add_argument("--batch", type=int, default=20, help="matmuls queued per blocking wait")
    ap.add_argument("--cpu", type=int, default=19, help="logical CPU to pin this process to")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    psutil.Process().cpu_affinity([a.cpu])
    dev = torch.device("cuda")
    x = torch.randn(a.size, a.size, device=dev, dtype=torch.float16)
    y = torch.randn(a.size, a.size, device=dev, dtype=torch.float16)
    z = torch.empty_like(x)
    ev = torch.cuda.Event(blocking=True)
    flop = 2.0 * a.size ** 3
    per_s: list[dict] = []
    t_start = time.perf_counter()
    t_mark, n_mark = t_start, 0
    n = 0
    while time.perf_counter() - t_start < a.seconds:
        for _ in range(a.batch):
            torch.matmul(x, y, out=z)
        ev.record()
        ev.synchronize()
        n += a.batch
        now = time.perf_counter()
        if now - t_mark >= 1.0:
            per_s.append({"t_s": round(now - t_start, 3),
                          "tflops": (n - n_mark) * flop / (now - t_mark) / 1e12})
            t_mark, n_mark = now, n
    common.write_json(a.out, {
        "kind": "diag_gpu_load", "timestamp": common.now_iso(), "seconds": a.seconds,
        "size": a.size, "cpu_affinity": [a.cpu], "matmuls": n, "per_second": per_s,
        "fingerprint": common.machine_fingerprint()})
    print(f"{n} matmuls in {time.perf_counter() - t_start:.1f} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
