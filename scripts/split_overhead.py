"""Cost of crossing the CPU<->GPU boundary once per token (independent estimate of d in M2).

For each hidden size h, a pinned host tensor of h float16 values (h * 2 bytes,
one token's activation vector) is moved through:

  round_trip  H2D copy -> trivial kernel (x += 1) -> D2H copy -> synchronize
  h2d_sync    H2D copy -> synchronize
  kernel_sync trivial kernel -> synchronize
  sync_only   synchronize with nothing queued

Each pattern is timed on the host with perf_counter_ns (the host thread is what
waits in llama.cpp). The GPU is first held busy for --prewarm-s seconds so it
leaves its idle power state (as it would during token generation), and the
sizes are measured interleaved in --rounds rounds of reps/rounds calls each, so
slow drifts in clocks affect all sizes equally.

Model M2 adds d per token when the model is split (0 < ngl < n_layer + 1):
  d = crossings * (round_trip / 2)
round_trip contains two one-way hand-offs. A fully offloaded model already pays
one H2D copy (embedding row) and one D2H copy (logits) per token, which are part
of the calibrated overhead; a split adds at most one more hand-off inside the
graph, so the default is crossings = 1. predict.py recomputes d from the stored
round-trip statistics (--extra-crossings), so this value is informative only.

The latency distribution on Windows (WDDM) is multi-modal (modes near 22, 33,
42 and 85 us were seen), so the MEAN is the default statistic for d: the model
adds expected time per token, and llama-bench reports mean throughput. The
median-based value is stored as well (`d_us_median`).

Usage: python scripts/split_overhead.py [--sizes 896,1536,2048,3584,5120] [--reps 1000]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

# Qwen2.5 hidden sizes: 0.5B 896, 1.5B 1536, 3B 2048, 7B 3584, 14B 5120
DEFAULT_SIZES = "896,1024,1536,2048,3584,5120"


def bench(fn, reps: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append((time.perf_counter_ns() - t0) / 1e3)  # microseconds
    return out


def prewarm(dev, seconds: float) -> None:
    import torch
    a = torch.randn(2048, 2048, device=dev)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        for _ in range(10):
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()


def summary_us(s: list[float]) -> dict:
    import numpy as np
    d = common.summarize(s)
    d["p10"], d["p90"] = (float(v) for v in np.percentile(s, [10, 90]))
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default=DEFAULT_SIZES, help="hidden sizes (elements of fp16)")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--crossings", type=float, default=1.0,
                    help="extra one-way hand-offs per token in a split model (default 1)")
    ap.add_argument("--rounds", type=int, default=10, help="interleaved rounds over all sizes")
    ap.add_argument("--prewarm-s", type=float, default=2.0, help="busy GPU time before measuring")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    import torch
    if not torch.cuda.is_available():
        print("CUDA not available", file=sys.stderr)
        return 2
    dev = torch.device(a.device)
    torch.cuda.init()
    sync = torch.cuda.synchronize
    torch.cuda.set_device(dev)

    sizes = [int(x) for x in a.sizes.split(",")]
    bufs = {h: (torch.ones(h, dtype=torch.float16).pin_memory(),
                torch.empty(h, dtype=torch.float16).pin_memory(),
                torch.empty(h, dtype=torch.float16, device=dev)) for h in sizes}

    def patterns(h):
        host, back, dbuf = bufs[h]

        def round_trip():
            dbuf.copy_(host, non_blocking=True)
            dbuf.add_(1)
            back.copy_(dbuf, non_blocking=True)
            sync()

        def h2d_sync():
            dbuf.copy_(host, non_blocking=True)
            sync()

        def kernel_sync():
            dbuf.add_(1)
            sync()

        return {"round_trip": round_trip, "h2d_sync": h2d_sync, "kernel_sync": kernel_sync}

    clocks_before = common.nvidia_smi_query(["clocks.gr", "clocks.mem", "pstate"])
    prewarm(dev, a.prewarm_s)
    samples = {("sync_only", 0): []}
    for h in sizes:
        for name in ("round_trip", "h2d_sync", "kernel_sync"):
            samples[(name, h)] = []
    per_round = max(1, a.reps // a.rounds)
    for r in range(a.rounds):
        samples[("sync_only", 0)] += bench(sync, per_round, a.warmup if r == 0 else 10)
        for h in sizes:
            for name, fn in patterns(h).items():
                samples[(name, h)] += bench(fn, per_round, a.warmup if r == 0 else 10)
        prewarm(dev, 0.2)  # keep the GPU out of its idle state between rounds
    clocks_after = common.nvidia_smi_query(["clocks.gr", "clocks.mem", "pstate"])

    s0 = samples[("sync_only", 0)]
    results = {"sync_only": {"summary_us": summary_us(s0), "samples_us": s0}}
    print(f"sync_only            median {results['sync_only']['summary_us']['median']:7.2f} us")
    per_size = {}
    for h in sizes:
        entry = {"bytes": 2 * h}
        for name in ("round_trip", "h2d_sync", "kernel_sync"):
            s = samples[(name, h)]
            entry[name] = {"summary_us": summary_us(s), "samples_us": s}
        rt = entry["round_trip"]["summary_us"]["median"]
        entry["d_us_mean"] = a.crossings * entry["round_trip"]["summary_us"]["mean"] / 2
        entry["d_us_median"] = a.crossings * rt / 2
        entry["d_us"] = entry["d_us_mean"]
        per_size[str(h)] = entry
        print(f"h={h:5d} ({2 * h:6d} B)  round_trip {rt:7.2f} us (IQR {entry['round_trip']['summary_us']['iqr']:5.2f})  "
              f"h2d+sync {entry['h2d_sync']['summary_us']['median']:7.2f} us  "
              f"kernel+sync {entry['kernel_sync']['summary_us']['median']:7.2f} us  -> d mean {entry['d_us_mean']:.2f} us, median {entry['d_us_median']:.2f} us")

    out = {
        "kind": "split_overhead",
        "timestamp": common.now_iso(),
        "device_name": torch.cuda.get_device_name(dev),
        "reps": a.reps,
        "warmup": a.warmup,
        "rounds": a.rounds,
        "prewarm_s": a.prewarm_s,
        "clocks_before": clocks_before,
        "clocks_after": clocks_after,
        "units": "microseconds per call, host wall clock",
        "crossings": a.crossings,
        "d_definition": "d_us = d_us_mean = crossings * mean(round_trip) / 2; "
                        "d_us_median uses the median",
        "sync_only": results["sync_only"],
        "sizes": per_size,
        "fingerprint": common.machine_fingerprint(),
    }
    path = a.out or common.DATA_RAW / f"split_overhead_{common.stamp()}.json"
    common.write_json(path, out)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
