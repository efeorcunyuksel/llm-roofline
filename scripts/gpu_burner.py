"""Keep the GPU busy (fp16 matmuls, ~100 % utilisation) until a stop file appears.

Used by the diagnostic run D1 (run_bench.py, plan field "background": "gpu_burner"):
a CPU-only llama-bench run while the GPU draws power, to test whether CPU and GPU
share a power budget (pre-registered mechanism ii).

Design: the tensors are allocated once (no memory growth; about 100 MiB of VRAM
plus the CUDA context). Kernels are queued in batches with one synchronisation
per batch, so the burner's host thread is idle most of the time; it is pinned to
one E-core (--pin) to stay off the P-cores llama.cpp uses. A file <stop>.ready is
written once the GPU is busy, and the burner exits when <stop> exists or after
--max-s seconds.

Usage: python scripts/gpu_burner.py --stop path/to/stop.flag [--pin 17] [--size 4096]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stop", type=Path, required=True, help="the burner exits when this file exists")
    ap.add_argument("--size", type=int, default=4096, help="square matrix size (fp16)")
    ap.add_argument("--batch", type=int, default=20, help="matmuls queued per synchronisation")
    ap.add_argument("--pin", type=int, default=None, help="logical CPU for the host thread")
    ap.add_argument("--max-s", type=float, default=3600.0, help="safety limit in seconds")
    a = ap.parse_args(argv)
    if a.pin is not None:
        import psutil
        psutil.Process().cpu_affinity([a.pin])
    import torch
    if not torch.cuda.is_available():
        print("CUDA not available", file=sys.stderr)
        return 2
    x = torch.randn(a.size, a.size, device="cuda", dtype=torch.float16)
    y = torch.randn(a.size, a.size, device="cuda", dtype=torch.float16)
    out = torch.empty_like(x)
    torch.cuda.synchronize()
    ready = a.stop.with_name(a.stop.name + ".ready")
    t0, n = time.time(), 0
    while not a.stop.exists() and time.time() - t0 < a.max_s:
        for _ in range(a.batch):
            torch.matmul(x, y, out=out)
        torch.cuda.synchronize()
        n += a.batch
        if n == a.batch:
            ready.write_text(f"{time.time()}\n", encoding="utf-8")
    secs = time.time() - t0
    tflops = 2 * a.size ** 3 * n / secs / 1e12 if secs > 0 else 0.0
    print(f"gpu_burner: {n} matmuls in {secs:.1f} s ({tflops:.1f} TFLOP/s fp16)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
