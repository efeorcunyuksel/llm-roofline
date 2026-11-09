"""Run a randomised llama-bench plan and log everything needed to analyse it.

For each run of the plan (config/sweep_plan.json, made by make_plan.py):
  * nvidia-smi (memory, SM/memory clocks, P-state, utilisation, power, temperature)
    and a CPU logger (load per logical CPU, effective clock, ACPI temperature) are
    sampled every 200 ms into <run dir>/nvidia.csv and cpu.csv; both loggers are
    pinned to E-cores, away from the P-cores llama.cpp uses
  * llama-bench runs as
        llama-bench -m <gguf> -ngl <n> -t <threads> -C <mask> --cpu-strict 1
                    -p 0 -n <n_gen> -r <reps> -o json -fa off -nopo 1 -v
    stdout (JSON) and stderr (verbose log with buffer sizes) are both saved
  * the verbose log is parsed for model/KV/compute buffer sizes, the number of
    offloaded layers, free VRAM at load and the number of graph splits
  * out-of-memory failures are recorded as status "oom" (a physical limit, not a
    prediction error); the batch continues
  * a WDDM-aware check flags runs whose buffers were probably not all resident in
    VRAM (CUDA sysmem fallback), see `fallback_check`
  * one JSON line per run is appended to <batch dir>/results.jsonl
Runs are shuffled with a logged seed; --cooldown seconds separate runs.

Diagnostic runs (phase "diagnostic") may carry two plan fields:
  "background": "gpu_load"        run scripts/diag_gpu_load.py (GPU at ~100 %) during the bench
  "requires_locked_clocks": true  GPU clocks must be locked beforehand with
                                  `nvidia-smi -lgc <mhz>,<mhz>` (administrator); the run is
                                  skipped (status "skipped_clocks_not_locked") if the idle SM
                                  clock is below "lock_min_mhz"
Phase "maxperf" runs under the driver setting "Power management mode = Prefer
maximum performance" (env/NVIDIA_SETTINGS.md). The condition is verified from data:
the batch counts as maxperf if every ngl 1 run had a median memory clock of at
least 8000 MHz during generation (written to <batch dir>/condition_check.json).

Generation window: the monitor CSVs are also summarised over the token-generation
part of each run only (monitor_gen, cpu_monitor_gen): the last sum(samples_ns)
seconds before llama-bench exited, minus 0.5 s at the start of the window, which
excludes model loading and the warm-up run.

Output layout:  data/raw/<batch_id>/batch.json          plan, seed, order, machine fingerprint
                data/raw/<batch_id>/results.jsonl       one line per run
                data/raw/<batch_id>/<run_id>/           cmd.txt, bench.json, bench_stderr.log,
                                                        nvidia.csv, cpu.csv, load_log.txt (optional)

Usage:
  python scripts/run_bench.py --phase calibration --dry-run
  python scripts/run_bench.py --phase calibration --session day1 [--capture-load-log]
  python scripts/run_bench.py --phase test --resume data/raw/<batch_id>
"""

from __future__ import annotations

import argparse
import datetime as dt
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
import monitor_cpu  # noqa: E402
from monitor_nvidia import NvidiaMonitor, summarize_csv  # noqa: E402

PHASES = ["calibration", "test", "maxperf", "build_check", "diagnostic", "pilot", "intervention"]
MAXPERF_MEM_MHZ = 8000.0   # memory clock at ngl 1 that identifies "Prefer maximum performance"
OOM_RE = re.compile(
    r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate|"
    r"alloc_buffer: allocating .* failed|CUDA error: out of memory|cudaErrorMemoryAllocation",
    re.IGNORECASE)
LOAD_FAIL_RE = re.compile(r"failed to load model|error: failed to create context", re.IGNORECASE)
# Environment variables that would let llama.cpp silently use host memory as VRAM.
STRIP_ENV = ("GGML_CUDA_ENABLE_UNIFIED_MEMORY",)
# Gap between predicted and observed VRAM use above which a run is flagged as
# probable sysmem fallback (pilot: fully resident runs agree within ~10 MiB).
FALLBACK_GAP_MIB = 200.0


def e_cores() -> list[int]:
    topo = common.cpu_topology() or []
    return [c["logical_cpus"][0] for c in topo if c.get("type") == "E"]


_E = e_cores()
PIN_BURNER, PIN_GPU_MON, PIN_CPU_MON = (_E[-3], _E[-2], _E[-1]) if len(_E) >= 3 else (None,) * 3


# --------------------------------------------------------------------------- commands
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


# --------------------------------------------------------------------------- classification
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


def fallback_check(expected: dict, log: dict, baseline_mib: float | None,
                   peak_mib: float | None) -> dict:
    """Probable CUDA sysmem fallback under WDDM (where VRAM use saturates near 7750 MiB).

    (a) predicted resident VRAM - observed increase > FALLBACK_GAP_MIB, with
        predicted = GPU weights + GPU KV (byte model) + CUDA0 compute buffers (log, or
        the allowance) + PROCESS_OVERHEAD_MIB, observed = peak - VRAM in use before;
    (b) free VRAM at load - (CUDA0 model + KV + compute buffers from the log) < 0.
    """
    out: dict = {"process_overhead_mib": gguf_bytes.PROCESS_OVERHEAD_MIB,
                 "gap_threshold_mib": FALLBACK_GAP_MIB}
    compute = log.get("compute_gpu_mib")
    if not compute:
        compute = gguf_bytes.DEFAULTS["compute_mib"] if log.get("offloaded") else 0.0
    wkv = expected.get("expected_gpu_weights_kv_mib")
    if wkv is not None and baseline_mib is not None and peak_mib is not None:
        predicted = wkv + compute + gguf_bytes.PROCESS_OVERHEAD_MIB
        observed = peak_mib - baseline_mib
        out.update(predicted_resident_mib=predicted, observed_increase_mib=observed,
                   gap_mib=predicted - observed, criterion_a=predicted - observed > FALLBACK_GAP_MIB)
    free = log.get("free_mib")
    if free:
        alloc = (log.get("model_gpu_mib") or 0) + (log.get("kv_gpu_mib") or 0) + (log.get("compute_gpu_mib") or 0)
        out.update(allocated_gpu_buffers_mib=alloc, free_minus_buffers_mib=free - alloc,
                   criterion_b=free - alloc < 0)
    out["suspect"] = bool(out.get("criterion_a") or out.get("criterion_b"))
    return out


# --------------------------------------------------------------------------- processes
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


class CpuLogger:
    """monitor_cpu.py as a separate process, pinned to an E-core."""

    def __init__(self, path: Path, interval_ms: int = 200, pin: int | None = PIN_CPU_MON):
        self.cmd = [sys.executable, str(Path(__file__).with_name("monitor_cpu.py")),
                    "--out", str(path), "--interval-ms", str(interval_ms)]
        if pin is not None:
            self.cmd += ["--pin", str(pin)]
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        time.sleep(0.5)  # first row after one interval
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class GpuLoad:
    """scripts/diag_gpu_load.py in the background; waits until the GPU is busy."""

    def __init__(self, rdir: Path):
        self.stop = rdir / "gpu_load.stop"
        self.log = rdir / "gpu_load.log"
        self.proc = None

    def __enter__(self):
        cmd = [sys.executable, str(Path(__file__).with_name("diag_gpu_load.py")),
               "--seconds", "3600", "--stop", str(self.stop), "--out", str(self.stop.with_name("gpu_load.json"))]
        if PIN_BURNER is not None:
            cmd += ["--cpu", str(PIN_BURNER)]
        self._fh = self.log.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=self._fh, stderr=self._fh)
        ready = self.stop.with_name(self.stop.name + ".ready")
        t0 = time.time()
        while not ready.exists() and time.time() - t0 < 120 and self.proc.poll() is None:
            time.sleep(0.2)
        time.sleep(3.0)  # let clocks and power settle under load
        self.started = ready.exists()
        return self

    def __exit__(self, *exc):
        self.stop.write_text("stop\n", encoding="utf-8")
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._fh.close()


# --------------------------------------------------------------------------- plan
def expected_label(model_key: str, ngl: int) -> dict:
    """VRAM estimate and pre-run fits label from data/processed/bytes_<model>.json, if present."""
    p = common.DATA_PROCESSED / f"bytes_{model_key}.json"
    if not p.exists():
        return {}
    b = common.read_json(p)
    n_total = b["hparams"]["n_layer"] + 1
    row = b["table"][min(max(ngl, 0), n_total)]
    return {"expected_vram_label": row["vram_label"], "expected_vram_est_mib": row["vram_est_mib"],
            "expected_gpu_weights_kv_mib": (row["resident_gpu_weights"] + row["kv_gpu"]) / common.MIB,
            "B_gpu": row["B_gpu"], "B_cpu": row["B_cpu"], "n_layer": b["hparams"]["n_layer"],
            "gguf_tensor_bytes": b["tensor_bytes"],
            "_borderline_mib": b["assumptions"].get("borderline_mib", 256.0)}


def label_at_load(est_mib: float, free_mib: float, borderline_mib: float) -> str:
    """fits / borderline / exceeds against the free VRAM llama.cpp reported for this run."""
    margin = free_mib - est_mib
    return "borderline" if abs(margin) <= borderline_mib else ("fits" if margin > 0 else "exceeds")


def uniquify_keys(runs: list[dict]) -> list[dict]:
    """Duplicate plan keys get a suffix '#2', '#3', ... (each entry is a separate run)."""
    seen: dict[str, int] = {}
    out = []
    for r in runs:
        n = seen.get(r["key"], 0) + 1
        seen[r["key"]] = n
        out.append(r if n == 1 else {**r, "key": f"{r['key']}#{n}"})
    return out


def load_plan(path: Path) -> dict:
    plan = common.read_json(path)
    defaults = plan.get("defaults", {})
    plan["runs"] = uniquify_keys([{**defaults, **r} for r in plan["runs"]])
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


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=common.CONFIG_DIR / "sweep_plan.json")
    ap.add_argument("--phase", required=True, choices=PHASES, help="which part of the plan to run")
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
    ap.add_argument("--assume-clocks-locked", action="store_true",
                    help="skip the idle-clock check of runs that require locked GPU clocks")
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
            extra = "".join(f"  [{k}={r[k]}]" for k in ("background", "requires_locked_clocks") if r.get(k))
            print(f"{i:3d} {r['key']}{extra}\n    {' '.join(build_bench_cmd(r, mf, not a.no_verbose))}")
        return 0

    if not a.resume:
        common.write_json(batch_dir / "batch.json", {
            "batch_id": batch_id, "created": common.now_iso(), "seed": seed,
            "phase": a.phase, "recorded_phase": recorded_phase,
            "session": a.session, "plan_file": a.plan.as_posix(),
            "plan_sha256": common.sha256_file(a.plan), "argv": sys.argv,
            "order": [r["key"] for r in runs],
            "monitor_pins": {"gpu_burner": PIN_BURNER, "nvidia_smi": PIN_GPU_MON, "cpu_logger": PIN_CPU_MON},
            "fingerprint": common.machine_fingerprint(),
        })
    results_path = batch_dir / "results.jsonl"
    captured: set[tuple] = set()
    todo = [(idx, r) for idx, r in enumerate(runs) if r["key"] not in done]
    for i, (idx, run) in enumerate(todo):
        run_id = f"{batch_id}-{idx:03d}"   # position in the shuffled order: unique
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
        expected = expected_label(model_key, int(run["ngl"]))
        borderline = expected.pop("_borderline_mib", 256.0)
        rec.update(model_key=model_key, model_file=mf.as_posix(), **expected)

        gate = common.nvidia_smi_query(["memory.used", "memory.total", "temperature.gpu",
                                        "clocks.gr", "clocks.sm", "clocks.mem", "pstate"])
        if gate and isinstance(gate.get("memory.used"), (int, float)) and \
                gate["memory.used"] > a.max_used_vram_mib:
            msg = (f"{gate['memory.used']} MiB VRAM already in use before {run['key']} "
                   f"(limit {a.max_used_vram_mib:.0f} MiB): close other GPU programs")
            if recorded_phase != "pilot":
                print(f"ABORT: {msg}; resume with --resume {batch_dir}", file=sys.stderr)
                return 3
            print(f"  warning: {msg}")
        if run.get("requires_locked_clocks"):
            idle_sm = (gate or {}).get("clocks.sm")
            locked = a.assume_clocks_locked or (isinstance(idle_sm, (int, float))
                                                and idle_sm >= run.get("lock_min_mhz", 2400))
            rec.update(gpu_clocks_locked=bool(locked), idle_sm_mhz=idle_sm,
                       clocks_lock_assumed=a.assume_clocks_locked)
            if not locked:
                rec.update(status="skipped_clocks_not_locked", timestamp=common.now_iso(), gpu_before=gate)
                common.append_jsonl(results_path, rec)
                print(f"[{i + 1}/{len(todo)}] {run['key']}: GPU clocks not locked (idle SM {idle_sm} MHz), "
                      f"skipped; see README 'Diagnostic runs'")
                continue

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
        burner = GpuLoad(rdir) if run.get("background") == "gpu_load" else None
        if burner:
            burner.__enter__()
            rec["gpu_load"] = {"started": burner.started, "pin": PIN_BURNER,
                               "script": "scripts/diag_gpu_load.py"}
        try:
            pre = common.nvidia_smi_query(["memory.used", "memory.total", "temperature.gpu",
                                           "clocks.gr", "clocks.sm", "clocks.mem", "pstate"])
            rec.update(timestamp=common.now_iso(), cmd=cmd, gpu_before=pre)
            with NvidiaMonitor(rdir / "nvidia.csv", 200, pin_cpu=PIN_GPU_MON), \
                    CpuLogger(rdir / "cpu.csv"):
                rc, wall = run_process(cmd, rdir / "bench.json", rdir / "bench_stderr.log", a.timeout)
                t_exit = dt.datetime.now()
        finally:
            if burner:
                burner.__exit__(None, None, None)
        stderr = (rdir / "bench_stderr.log").read_text(encoding="utf-8", errors="replace")
        try:
            bench_rows = json.loads((rdir / "bench.json").read_text(encoding="utf-8") or "null")
        except json.JSONDecodeError:
            bench_rows = None
        status = classify(rc, stderr, bench_rows)
        mon = summarize_csv(rdir / "nvidia.csv")
        mask_cpus = common.mask_to_cpus(run["cpu_mask"]) if run.get("cpu_mask") else None
        cpu_mon = monitor_cpu.summarize_csv(rdir / "cpu.csv", mask_cpus)
        log = gguf_bytes.parse_llama_log(stderr)
        rec.update(status=status, returncode=rc, wall_s=wall, bench=bench_rows,
                   monitor=mon, cpu_monitor=cpu_mon, oom_warnings=oom_warnings(stderr),
                   log={k: log.get(k) for k in ("offloaded", "offloadable", "free_mib",
                                                 "model_buffers_mib", "model_gpu_mib", "model_cpu_mib",
                                                 "kv_gpu_mib", "kv_cpu_mib", "compute_buffers_mib",
                                                 "compute_gpu_mib", "graph_splits", "graph_splits_pp",
                                                 "n_ctx", "n_loads")},
                   vram_free_at_load_mib=log.get("free_mib"))
        if log.get("free_mib") and "expected_vram_est_mib" in rec:
            rec["vram_label_at_load"] = label_at_load(rec["expected_vram_est_mib"], log["free_mib"],
                                                      borderline)
        if run["exe"] == "cuda":
            baseline = (pre or {}).get("memory.used")
            if not isinstance(baseline, (int, float)):
                baseline = mon.get("vram_used_first_mib")
            rec["fallback_check"] = fallback_check(expected, log, baseline, mon.get("vram_used_peak_mib"))
            rec["suspect_sysmem_fallback"] = rec["fallback_check"]["suspect"]
        if status == "ok":
            gen_s = sum((bench_rows[0].get("samples_ns") or [])) / 1e9
            if gen_s > 1.0:
                t_from = t_exit - dt.timedelta(seconds=gen_s - 0.5)
                rec["gen_window"] = {"from": t_from.isoformat(timespec="milliseconds"),
                                     "to": t_exit.isoformat(timespec="milliseconds")}
                rec["monitor_gen"] = summarize_csv(rdir / "nvidia.csv", t_from, t_exit)
                rec["cpu_monitor_gen"] = monitor_cpu.summarize_csv(rdir / "cpu.csv", mask_cpus,
                                                                   t_from, t_exit)
                mem = rec["monitor_gen"].get("clock_mem_median_mhz")
                if run["exe"] == "cuda" and int(run["ngl"]) >= 1 and mem is not None:
                    rec["gpu_power_condition"] = "maxperf_like" if mem >= MAXPERF_MEM_MHZ else "default_like"
            if run.get("power_mode"):
                rec["power_mode_expected"] = run["power_mode"]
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
                rec["model_size_vs_gguf_pct"] = (100 * (rec["model_size"] - rec["gguf_tensor_bytes"])
                                                 / rec["gguf_tensor_bytes"])
        common.append_jsonl(results_path, rec)
        msg = f"{rec.get('tg_ts', 0):8.2f} t/s" if status == "ok" else status.upper()
        flag = "  SUSPECT SYSMEM FALLBACK" if rec.get("suspect_sysmem_fallback") else ""
        print(f"[{i + 1}/{len(todo)}] {run['key']}: {msg}  (peak VRAM {mon.get('vram_used_peak_mib')} MiB, "
              f"SM {mon.get('clock_sm_median_mhz')} MHz, CPU load {cpu_mon.get('cpu_load_mean_pct')}%, "
              f"{wall:.0f} s){flag}")
        if i + 1 < len(todo):
            time.sleep(a.cooldown)
    if a.phase == "maxperf" and results_path.exists():
        check = maxperf_check(common.read_jsonl([results_path]))
        common.write_json(batch_dir / "condition_check.json", check)
        print(f"maxperf condition verified: {check['verified']} ({check['detail']})")
    print(f"results: {results_path}")
    return 0


def maxperf_check(recs: list[dict]) -> dict:
    """The batch is "maxperf" if every ok ngl 1 run had a generation-window median
    memory clock >= MAXPERF_MEM_MHZ (the default mode gave 405 MHz in the pilot)."""
    ngl1 = [r for r in recs if r.get("status") == "ok" and int(r["plan"]["ngl"]) == 1]
    clocks = [(r["key"], (r.get("monitor_gen") or {}).get("clock_mem_median_mhz")) for r in ngl1]
    ok = bool(clocks) and all(c is not None and c >= MAXPERF_MEM_MHZ for _, c in clocks)
    return {"verified": ok, "threshold_mhz": MAXPERF_MEM_MHZ, "ngl1_mem_clock_mhz": dict(clocks),
            "detail": f"{len(clocks)} ngl 1 runs" if clocks else "no ok ngl 1 run in this batch",
            "checked": common.now_iso()}


if __name__ == "__main__":
    sys.exit(main())
