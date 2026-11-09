"""Run a randomised llama-bench plan and log everything needed to analyse it.

For each run of the plan (config/sweep_plan.json, made by make_plan.py):
  * nvidia-smi is logged at 1 s intervals to <run dir>/nvidia.csv
  * llama-bench runs as
        llama-bench -m <gguf> -ngl <n> -t <threads> -C <mask> --cpu-strict <0|1>
                    -p 0 -n <n_gen> -r <reps> -o json -v
    stdout (JSON) and stderr (verbose log with buffer sizes) are both saved
  * the verbose log is parsed for model/KV/compute buffer sizes, the number of
    offloaded layers, free VRAM at start and the number of graph splits
  * out-of-memory failures are detected and recorded as status "oom" (a
    physical limit, not a prediction error); the run does not stop the batch
  * one JSON line per run is appended to <batch dir>/results.jsonl
The order of runs is shuffled with a logged seed. Between runs the script waits
--cooldown seconds so that every run starts from a similar thermal state.

Output layout:  data/raw/<batch_id>/batch.json          plan, seed, order, machine fingerprint
                data/raw/<batch_id>/results.jsonl       one line per run
                data/raw/<batch_id>/<run_id>/           cmd.txt, bench.json, bench_stderr.log,
                                                        nvidia.csv, load_log.txt (optional)

Usage:
  python scripts/run_bench.py --phase calibration --dry-run
  python scripts/run_bench.py --phase calibration --session day1 [--pilot] [--capture-load-log]
  python scripts/run_bench.py --phase test --resume data/raw/<batch_id>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import gguf_bytes  # noqa: E402
from monitor_nvidia import NvidiaMonitor, summarize_csv  # noqa: E402

OOM_RE = re.compile(
    r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate|"
    r"alloc_buffer: allocating .* failed|CUDA error: out of memory|cudaErrorMemoryAllocation",
    re.IGNORECASE)
LOAD_FAIL_RE = re.compile(r"failed to load model|error: failed to create context", re.IGNORECASE)
# Environment variables that would let llama.cpp silently use host memory as VRAM.
STRIP_ENV = ("GGML_CUDA_ENABLE_UNIFIED_MEMORY",)


def build_bench_cmd(run: dict, model_file: Path, verbose: bool = True) -> list[str]:
    exe = common.llama_exe(run["exe"], "llama-bench")
    cmd = [str(exe), "-m", model_file.as_posix(), "-ngl", str(run["ngl"]),
           "-t", str(run["threads"]), "-p", str(run.get("n_prompt", 0)),
           "-n", str(run["n_gen"]), "-r", str(run["reps"]), "-o", "json"]
    if run.get("cpu_mask"):
        cmd += ["-C", run["cpu_mask"], "--cpu-strict", str(int(run.get("cpu_strict", 1)))]
    if run.get("flash_attn") is not None:
        cmd += ["-fa", str(run["flash_attn"])]
    if run.get("no_op_offload") is not None:
        cmd += ["-nopo", str(int(run["no_op_offload"]))]
    cmd += [str(x) for x in run.get("extra_args", [])]
    if verbose:
        cmd.append("-v")
    return cmd


def build_load_log_cmd(run: dict, model_file: Path) -> list[str]:
    """One short llama-completion load (1 token) whose verbose log shows buffer sizes."""
    exe = common.llama_exe(run["exe"], "llama-completion")
    n_ctx = gguf_bytes.padded_ctx(run.get("n_prompt", 0) + run["n_gen"], 256)
    cmd = [str(exe), "-m", model_file.as_posix(), "-ngl", str(run["ngl"]),
           "-t", str(run["threads"]), "-c", str(n_ctx), "-n", "1", "-p", "x",
           "-no-cnv", "--no-warmup", "--fit", "off", "-v"]
    if run.get("flash_attn") is not None:
        cmd += ["-fa", str(run["flash_attn"])]
    if run.get("no_op_offload"):
        cmd.append("--no-op-offload")
    return cmd


def classify(rc: int, stderr: str, bench_rows: list | None) -> str:
    """ok | oom | timeout | load_failed | error.

    A run that exits 0 with results is "ok" even if the log contains allocation
    warnings that llama.cpp recovers from (e.g. "failed to allocate the layer input
    device buffer, using host copies"); those are reported by `oom_warnings`.
    """
    if rc == 0 and bench_rows:
        return "ok"
    if rc == 124 and "[timeout]" in stderr:
        return "timeout"
    if OOM_RE.search(stderr):
        return "oom"
    if rc != 0:
        return "load_failed" if LOAD_FAIL_RE.search(stderr) else "error"
    return "error"


def oom_warnings(stderr: str) -> list[str]:
    return [ln.strip() for ln in stderr.splitlines() if OOM_RE.search(ln)][:20]


def child_env() -> dict:
    env = dict(os.environ)
    for k in STRIP_ENV:
        env.pop(k, None)
    return env


def run_process(cmd: list[str], stdout_path: Path, stderr_path: Path, timeout: float) -> tuple[int, float]:
    t0 = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open("w", encoding="utf-8") as err:
        try:
            p = subprocess.run(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                               env=child_env(), timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            err.write("\n[timeout]\n")
            rc = 124
    return rc, time.perf_counter() - t0


def expected_label(model_key: str, ngl: int) -> dict:
    """VRAM estimate and pre-run fits label from data/processed/bytes_<model>.json, if present."""
    p = common.DATA_PROCESSED / f"bytes_{model_key}.json"
    if not p.exists():
        return {}
    b = common.read_json(p)
    n_total = b["hparams"]["n_layer"] + 1
    row = b["table"][min(max(ngl, 0), n_total)]
    return {"expected_vram_label": row["vram_label"], "expected_vram_est_mib": row["vram_est_mib"],
            "B_gpu": row["B_gpu"], "B_cpu": row["B_cpu"], "n_layer": b["hparams"]["n_layer"],
            "gguf_tensor_bytes": b["tensor_bytes"],
            "_borderline_mib": b["assumptions"].get("borderline_mib", 256.0)}


def label_at_load(est_mib: float, free_mib: float, borderline_mib: float) -> str:
    """fits / borderline / exceeds against the free VRAM llama.cpp reported for this run."""
    margin = free_mib - est_mib
    return "borderline" if abs(margin) <= borderline_mib else ("fits" if margin > 0 else "exceeds")


def load_plan(path: Path) -> dict:
    plan = common.read_json(path)
    defaults = plan.get("defaults", {})
    plan["runs"] = [{**defaults, **r} for r in plan["runs"]]
    return plan


def select_runs(plan: dict, a) -> list[dict]:
    runs = [r for r in plan["runs"] if r["phase"] == a.phase]
    if a.session:
        runs = [r for r in runs if r.get("session") == a.session]
    if a.models:
        names = set(a.models.split(","))
        runs = [r for r in runs if r["model"] in names]
    return runs


def resolve_model(run: dict) -> Path:
    if run.get("model_path"):
        return Path(run["model_path"])
    return common.model_path(common.find_model(run["model"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=common.CONFIG_DIR / "sweep_plan.json")
    ap.add_argument("--phase", required=True,
                    choices=["calibration", "test", "intervention", "build_check", "pilot"],
                    help="which part of the plan to run")
    ap.add_argument("--session", default=None, help="only runs of this session tag (e.g. day1)")
    ap.add_argument("--models", default=None, help="comma-separated model names to keep")
    ap.add_argument("--pilot", action="store_true",
                    help="record these runs as phase 'pilot' (excluded from the analysis)")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N after shuffling")
    ap.add_argument("--seed", type=int, default=None, help="shuffle seed (default: from clock, logged)")
    ap.add_argument("--cooldown", type=float, default=20.0, help="seconds between runs")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds per llama-bench run")
    ap.add_argument("--capture-load-log", action="store_true",
                    help="also run llama-completion once per config to record its load log")
    ap.add_argument("--no-verbose", action="store_true", help="omit -v from llama-bench")
    ap.add_argument("--max-used-vram-mib", type=float, default=1500.0,
                    help="VRAM in use before a run (other programs) above this aborts the batch; "
                         "for pilot batches it only warns (default %(default)s)")
    ap.add_argument("--out-dir", type=Path, default=common.DATA_RAW)
    ap.add_argument("--resume", type=Path, default=None,
                    help="existing batch dir: skip runs already finished there, same order")
    ap.add_argument("--dry-run", action="store_true", help="print the shuffled commands only")
    a = ap.parse_args(argv)

    plan = load_plan(a.plan)
    runs = select_runs(plan, a)
    if not runs:
        print("no runs selected", file=sys.stderr)
        return 1

    if a.resume:
        batch_dir = a.resume
        batch = common.read_json(batch_dir / "batch.json")
        seed, order = batch["seed"], batch["order"]
        by_key = {r["key"]: r for r in runs}
        runs = [by_key[k] for k in order if k in by_key]
        done = {r["key"] for r in common.read_jsonl([batch_dir / "results.jsonl"])} \
            if (batch_dir / "results.jsonl").exists() else set()
        batch_id = batch["batch_id"]
        recorded_phase = batch["recorded_phase"]
    else:
        seed = a.seed if a.seed is not None else int(time.time()) % 2**31
        random.Random(seed).shuffle(runs)
        if a.limit:
            runs = runs[:a.limit]
        recorded_phase = "pilot" if a.pilot else a.phase
        batch_id = f"{common.stamp()}_{recorded_phase}" + (f"_{a.session}" if a.session else "")
        batch_dir = a.out_dir / batch_id
        done = set()

    print(f"batch {batch_id}: {len(runs)} runs, seed {seed}, cooldown {a.cooldown:.0f} s")
    if a.dry_run:
        for i, r in enumerate(runs):
            try:
                mf = resolve_model(r)
            except KeyError:
                mf = Path(f"<{r['model']}: not in manifest>")
            print(f"{i:3d} {r['key']}\n    {' '.join(build_bench_cmd(r, mf, not a.no_verbose))}")
        return 0

    if not a.resume:
        common.write_json(batch_dir / "batch.json", {
            "batch_id": batch_id, "created": common.now_iso(), "seed": seed,
            "phase": a.phase, "recorded_phase": recorded_phase,
            "session": a.session, "plan_file": a.plan.as_posix(),
            "plan_sha256": common.sha256_file(a.plan), "argv": sys.argv,
            "order": [r["key"] for r in runs], "fingerprint": common.machine_fingerprint(),
        })
    results_path = batch_dir / "results.jsonl"
    captured: set[tuple] = set()
    todo = [r for r in runs if r["key"] not in done]
    for i, run in enumerate(todo):
        run_id = f"{batch_id}-{runs.index(run):03d}"
        rdir = batch_dir / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        rec: dict = {"run_id": run_id, "batch_id": batch_id, "key": run["key"],
                     "phase": recorded_phase, "plan_phase": run["phase"],
                     "session": run.get("session"), "seed": seed, "plan": run}
        try:
            mf = resolve_model(run)
        except KeyError:
            mf = None
        if mf is None or not mf.exists():
            rec.update(status="missing_model", timestamp=common.now_iso())
            common.append_jsonl(results_path, rec)
            print(f"[{i + 1}/{len(todo)}] {run['key']}: model file missing, skipped")
            continue
        model_key = common.model_key(mf)
        rec.update(model_key=model_key, model_file=mf.as_posix(),
                   **expected_label(model_key, int(run["ngl"])))

        if a.capture_load_log:
            cfg = (run["model"], run["exe"], run["ngl"])
            if cfg not in captured:
                captured.add(cfg)
                lcmd = build_load_log_cmd(run, mf)
                lrc, _ = run_process(lcmd, rdir / "load_stdout.txt", rdir / "load_log.txt", 600)
                ltext = (rdir / "load_log.txt").read_text(encoding="utf-8", errors="replace")
                rec["load_log"] = {"cmd": lcmd, "returncode": lrc,
                                   "status": classify(lrc, ltext, [1] if lrc == 0 else None),
                                   "parsed": gguf_bytes.parse_llama_log(ltext)}
                time.sleep(min(a.cooldown, 5.0))

        cmd = build_bench_cmd(run, mf, not a.no_verbose)
        (rdir / "cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
        pre = common.nvidia_smi_query(["memory.used", "memory.total", "temperature.gpu",
                                       "clocks.gr", "clocks.mem", "pstate"])
        if pre and isinstance(pre.get("memory.used"), (int, float)) and \
                pre["memory.used"] > a.max_used_vram_mib:
            msg = (f"{pre['memory.used']} MiB VRAM already in use before {run['key']} "
                   f"(limit {a.max_used_vram_mib:.0f} MiB): close other GPU programs")
            if recorded_phase != "pilot":
                print(f"ABORT: {msg}; resume with --resume {batch_dir}", file=sys.stderr)
                return 3
            print(f"  warning: {msg}")
        rec.update(timestamp=common.now_iso(), cmd=cmd, gpu_before=pre)
        with NvidiaMonitor(rdir / "nvidia.csv", 1000):
            rc, wall = run_process(cmd, rdir / "bench.json", rdir / "bench_stderr.log", a.timeout)
        stderr = (rdir / "bench_stderr.log").read_text(encoding="utf-8", errors="replace")
        try:
            bench_rows = json.loads((rdir / "bench.json").read_text(encoding="utf-8") or "null")
        except json.JSONDecodeError:
            bench_rows = None
        status = classify(rc, stderr, bench_rows)
        mon = summarize_csv(rdir / "nvidia.csv")
        log = gguf_bytes.parse_llama_log(stderr)
        rec.update(status=status, returncode=rc, wall_s=wall, bench=bench_rows, monitor=mon,
                   oom_warnings=oom_warnings(stderr),
                   log={k: log.get(k) for k in ("offloaded", "offloadable", "free_mib",
                                                 "model_buffers_mib", "model_gpu_mib", "model_cpu_mib",
                                                 "kv_gpu_mib", "kv_cpu_mib", "compute_buffers_mib",
                                                 "graph_splits", "graph_splits_pp", "n_ctx", "n_loads")},
                   vram_free_at_load_mib=log.get("free_mib"))
        if log.get("free_mib") and "expected_vram_est_mib" in rec:
            rec["vram_label_at_load"] = label_at_load(rec["expected_vram_est_mib"], log["free_mib"],
                                                      rec.get("_borderline_mib", 256.0))
        rec.pop("_borderline_mib", None)
        if status == "ok":
            b = bench_rows[0]
            n_gen = b.get("n_gen", run["n_gen"])
            samples = b.get("samples_ns") or [b["avg_ns"]]
            rec["t_token_s_mean"] = b["avg_ns"] / n_gen / 1e9
            rec["t_token_s_median"] = sorted(samples)[len(samples) // 2] / n_gen / 1e9
            rec["tg_ts"] = b["avg_ts"]
            # llama-bench model_size is the sum of tensor bytes (not the file size)
            rec["model_size"] = b.get("model_size")
            rec["model_n_params"] = b.get("model_n_params")
            if rec["model_size"] and rec.get("gguf_tensor_bytes"):
                rec["model_size_vs_gguf_pct"] = 100 * (rec["model_size"] - rec["gguf_tensor_bytes"])                     / rec["gguf_tensor_bytes"]
            total = mon.get("vram_total_mib")
            peak = mon.get("vram_used_peak_mib")
            # With sysmem fallback disabled, a full VRAM together with an "exceeds" label
            # suggests the driver setting is not in effect for this executable.
            rec["suspect_sysmem_fallback"] = bool(
                total and peak and peak >= total - 64 and rec.get("expected_vram_label") == "exceeds")
        common.append_jsonl(results_path, rec)
        msg = f"{rec.get('tg_ts', 0):8.2f} t/s" if status == "ok" else status.upper()
        print(f"[{i + 1}/{len(todo)}] {run['key']}: {msg}  (peak VRAM {mon.get('vram_used_peak_mib')} MiB, "
              f"{wall:.0f} s)")
        if i + 1 < len(todo):
            time.sleep(a.cooldown)
    print(f"results: {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
