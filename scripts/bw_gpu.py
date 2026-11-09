"""GPU (VRAM) read bandwidth with PyTorch and CUDA events.

Kernels (all on a buffer much larger than the 32 MB L2 cache):
  read_sum_f32   x.view(float32).sum()            bytes = size        (read only)
  read_amax_f16  x.view(float16).amax()           bytes = size        (read only)
  read_sum_i32   x.view(int32).sum(dtype=int64)   bytes = size        (read only)
  copy_d2d       y.copy_(x)                       bytes = 2 * size    (read + write)

The headline value `read_gbs` is the highest median among the read-only
kernels: a read-only kernel that reaches it is not compute-limited, so it is the
best available estimate of the sustainable read bandwidth that token generation
sees. All raw samples are stored so the choice can be redone.

Usage: python scripts/bw_gpu.py [--size-gib 1.0] [--reps 50] [--warmup 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SPEC_GBS = 256.0  # RTX 4060 Laptop: 128-bit GDDR6 at 16 Gbps -> 16 * 128 / 8 = 256 GB/s
BUS_WIDTH_BITS = 128
# nvidia-smi clocks.mem is half the GDDR6 data rate (8001 MHz <-> 16 Gbps). The clock
# observed under load can exceed the published rate (8501 MHz seen on this laptop), so
# the peak implied by the observed clock is reported next to the published spec.
CLOCK_FIELDS = ["clocks.gr", "clocks.sm", "clocks.mem", "power.draw", "temperature.gpu",
                "pstate", "memory.used", "clocks_event_reasons.active"]


def time_kernel(fn, nbytes: int, reps: int, warmup: int, flush=None) -> list[float]:
    """Run fn warmup+reps times, return achieved GB/s (1e9 bytes/s) per timed rep.

    `flush` (untimed) runs before every rep to evict the L2 cache, so no part of
    the buffer is served from L2 left over from the previous rep.
    """
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        if flush is not None:
            flush()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)
        out.append(nbytes / (ms * 1e-3) / 1e9)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size-gib", type=float, default=1.0, help="buffer size in GiB (default 1)")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--flush-mib", type=int, default=128,
                    help="L2 flush buffer written before each rep (0 = no flush; L2 is 32 MB)")
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default data/raw/bw_gpu_<ts>.json)")
    a = ap.parse_args(argv)

    import torch
    if not torch.cuda.is_available():
        print("CUDA not available", file=sys.stderr)
        return 2
    dev = torch.device(a.device)
    nbytes = int(a.size_gib * common.GIB) // 4 * 4
    clocks_before = common.nvidia_smi_query(CLOCK_FIELDS)

    x = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    x.view(torch.float32).uniform_(-1, 1)  # finite values; avoids denormal/NaN paths
    y = torch.empty_like(x)
    f32, f16, i32 = x.view(torch.float32), x.view(torch.float16), x.view(torch.int32)
    scratch = torch.empty(a.flush_mib * common.MIB, dtype=torch.uint8, device=dev)
    flush = (lambda: scratch.zero_()) if a.flush_mib > 0 else None

    kernels = {
        "read_sum_f32": (lambda: f32.sum(), nbytes),
        "read_amax_f16": (lambda: f16.amax(), nbytes),
        "read_sum_i32": (lambda: i32.sum(dtype=torch.int64), nbytes),
        "copy_d2d": (lambda: y.copy_(x), 2 * nbytes),
    }
    results = {}
    for name, (fn, nb) in kernels.items():
        s = time_kernel(fn, nb, a.reps, a.warmup, flush)
        results[name] = {"bytes_per_rep": nb, "summary_gbs": common.summarize(s), "samples_gbs": s}
        print(f"{name:14s} median {results[name]['summary_gbs']['median']:7.1f} GB/s  "
              f"IQR {results[name]['summary_gbs']['iqr']:5.1f}")

    clocks_after = common.nvidia_smi_query(CLOCK_FIELDS)
    mem_mhz = (clocks_after or {}).get("clocks.mem")
    clock_peak = (mem_mhz * 2 * BUS_WIDTH_BITS / 8 / 1000) if isinstance(mem_mhz, (int, float)) else None
    reads = {k: v["summary_gbs"]["median"] for k, v in results.items() if k.startswith("read_")}
    best = max(reads, key=reads.get)
    out = {
        "kind": "bw_gpu",
        "timestamp": common.now_iso(),
        "device_name": torch.cuda.get_device_name(dev),
        "size_bytes": nbytes,
        "reps": a.reps,
        "warmup": a.warmup,
        "l2_flush_mib": a.flush_mib,
        "units": "GB/s (1e9 bytes per second)",
        "spec_gbs": SPEC_GBS,
        "read_gbs": reads[best],
        "read_kernel": best,
        "read_iqr_gbs": results[best]["summary_gbs"]["iqr"],
        "copy_gbs": results["copy_d2d"]["summary_gbs"]["median"],
        "read_frac_of_spec": reads[best] / SPEC_GBS,
        "mem_clock_mhz_after": mem_mhz,
        "clock_derived_peak_gbs": clock_peak,
        "read_frac_of_clock_peak": reads[best] / clock_peak if clock_peak else None,
        "kernels": results,
        "clocks_before": clocks_before,
        "clocks_after": clocks_after,
        "fingerprint": common.machine_fingerprint(),
    }
    path = a.out or common.DATA_RAW / f"bw_gpu_{common.stamp()}.json"
    common.write_json(path, out)
    print(f"read bandwidth {out['read_gbs']:.1f} GB/s ({best}), copy {out['copy_gbs']:.1f} GB/s, "
          f"spec {SPEC_GBS:.0f} GB/s, clock-derived peak {clock_peak} GB/s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
