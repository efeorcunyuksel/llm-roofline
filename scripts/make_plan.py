"""Generate the run plans: config/sweep_plan.json (main study) and config/pilot_plan.json.

Main plan phases
  calibration   the four Q4_K_M models, fully resident: -ngl 0 and -ngl 99, in two
                sessions (day1, day2)
  maxperf       intervention under the driver setting "Power management mode = Prefer
                maximum performance": 7B Q8_0 and 7B Q4_K_M at ngl {0, 1, 2, 4, 8, 15,
                21, 25, 29} plus the four GPU-only calibration points (to re-fit the GPU
                overhead under that setting). Replaces the 3-P-core intervention, which
                the pilot showed cannot discriminate (3 P-cores: 38.5 GB/s, 6: 39.0 GB/s).
  test          -ngl sweep for the three test models, in two sessions (day1, day2)
  build_check   optional side result: the CPU-only build at -ngl 0 for the four
                Q4_K_M models. That build repacks Q4_K weights (CPU_REPACK buffer),
                the CUDA build at -ngl 0 does not.
  diagnostic    six runs that test pre-named residual mechanisms, each with a paired
                control in the same batch (7B Q8_0):
                D1  ngl 0 with scripts/diag_gpu_load.py loading the GPU, and without
                    (mechanism ii: shared CPU/GPU power budget)
                D2  ngl 1 and ngl 14 with GPU clocks locked (`nvidia-smi -lgc`, manual
                    administrator step) and unlocked (mechanism i: GPU clock ramp at
                    low duty cycle)

Every run except build_check uses the CUDA build, also at -ngl 0, so the CPU-side
kernels are the same in calibration and in the split sweep.

-ngl values of the test sweep (llama.cpp b12224 offloads the output layer first, so
ngl = 1 moves only the output matrix, and full offload is ngl = n_layer + 1):
  0, 1, 2                                   output-layer step at the start
  4, 8, ... up to n_layer - 4               coarse steps
  n_layer - 4 ... n_layer + 1               every value (partial -> full transition)
  fit boundary - 3 ... fit boundary + 2     every value around the largest ngl that is
                                            predicted to fit in VRAM (needs the bytes table)
  n_layer // 2 + 1                          H2 half point: half of the blocks on the GPU
                                            (the output unit is offloaded first)
n_layer comes from data/processed/bytes_<model>.json when gguf_bytes.py has been
run on the file; otherwise from config/models.template.json (marked in the plan).

Pilot plan (phase "pilot", excluded from all analyses): micro-benchmark repeats
(executed by run_pilot.py) and a short llama-bench set.

All runs use -fa off and -nopo 1 (see README). The run order is NOT decided here;
run_bench.py shuffles at run time.

Usage: python scripts/make_plan.py [--pilot-out config/pilot_plan.json]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

CALIBRATION_MODELS = ["qwen2.5-0.5b-instruct-q4_k_m", "qwen2.5-1.5b-instruct-q4_k_m",
                      "qwen2.5-3b-instruct-q4_k_m", "qwen2.5-7b-instruct-q4_k_m"]
TEST_MODELS = ["qwen2.5-7b-instruct-q8_0", "qwen2.5-14b-instruct-q4_k_m",
               "qwen2.5-7b-instruct-q4_k_m"]
DEFAULTS = {"n_prompt": 0, "n_gen": 128, "reps": 5, "threads": 6, "cpu_mask": "0x555",
            "cpu_strict": 1, "flash_attn": "off", "no_op_offload": 1, "extra_args": []}
MAXPERF_MODELS = ["qwen2.5-7b-instruct-q8_0", "qwen2.5-7b-instruct-q4_k_m"]
MAXPERF_NGL = [0, 1, 2, 4, 8, 15, 21, 25, 29]

# Rough constants for the wall-time estimate only (not used by any analysis).
EST = {"bw_cpu_gbs": 33.0, "bw_gpu_gbs": 230.0, "overhead_s": 1.5e-3, "load_gbs": 1.5,
       "fixed_s": 4.0, "cooldown_s": 20.0, "load_log_s": 5.0}

PILOT_MICRO = [
    {"name": "bw_gpu", "repeats": 10, "args": ["scripts/bw_gpu.py"], "est_s": 20},
    {"name": "bw_cpu_6p", "repeats": 10,
     "args": ["scripts/bw_cpu_numba.py", "--cpus", "0,2,4,6,8,10"], "est_s": 40},
    {"name": "bw_cpu_3p", "repeats": 10,
     "args": ["scripts/bw_cpu_numba.py", "--cpus", "0,2,4"], "est_s": 45},
    {"name": "split_overhead", "repeats": 1,
     "args": ["scripts/split_overhead.py", "--sizes", "3584,5120"], "est_s": 25},
]
PILOT_SWEEPS = {"qwen2.5-7b-instruct-q8_0": [0, 1, 7, 14, 21, 25, 27, 28, 29],
                "qwen2.5-7b-instruct-q4_k_m": [0, 14, 29],
                "qwen2.5-14b-instruct-q4_k_m": [99, 0]}


def model_info(name: str) -> dict:
    entry = next((m for m in common.load_models() if m["name"] == name), {"name": name})
    bpath = common.DATA_PROCESSED / f"bytes_{name}.json"
    info = {"name": name, "n_layer": entry.get("n_layer"),
            "n_layer_source": "template (TODO: verify)", "fit_boundary": None,
            "bytes": entry.get("bytes") or entry.get("approx_bytes")}
    if bpath.exists():
        b = common.read_json(bpath)
        info["n_layer"] = b["hparams"]["n_layer"]
        info["n_layer_source"] = f"GGUF ({bpath.name})"
        info["bytes"] = b["tensor_bytes"]
        fitting = [r["ngl"] for r in b["table"] if r["vram_label"] != "exceeds"]
        info["fit_boundary"] = max(fitting) if fitting else 0
        info["first_not_fitting"] = next((r["ngl"] for r in b["table"]
                                          if r["vram_label"] == "exceeds"), None)
        info["vram_budget_mib"] = b["assumptions"]["vram_budget_mib"]
    if info["n_layer"] is None:
        raise SystemExit(f"{name}: n_layer unknown")
    return info


def half_point(n_layer: int) -> int:
    """ngl with n_layer/2 blocks on the GPU (ngl counts the output unit first)."""
    return n_layer // 2 + 1


def sweep_values(n_layer: int, fit_boundary: int | None, coarse: int = 4) -> list[int]:
    n_total = n_layer + 1
    vals = {0, 1, 2, half_point(n_layer) - 1, half_point(n_layer)}
    vals |= set(range(coarse, n_layer - coarse + 1, coarse))
    vals |= set(range(max(0, n_layer - coarse), n_total + 1))
    if fit_boundary is not None and fit_boundary < n_total:
        vals |= set(range(max(0, fit_boundary - 3), min(n_total, fit_boundary + 2) + 1))
    return sorted(v for v in vals if 0 <= v <= n_total)


def estimate_run_s(run: dict, info: dict, load_log: bool = True) -> float:
    """Rough wall time of one run: load + 5 x n_gen tokens + cooldown (+ load-log capture)."""
    size = float(info.get("bytes") or 1e9)
    n_total = info["n_layer"] + 1
    load_s = size / (EST["load_gbs"] * 1e9) + EST["fixed_s"]
    bpath = common.DATA_PROCESSED / f"bytes_{info['name']}.json"
    if bpath.exists():
        row = common.read_json(bpath)["table"][min(int(run["ngl"]), n_total)]
        if row["vram_label"] == "exceeds":
            return load_s + EST["cooldown_s"] + (load_s if load_log else 0)  # expected OOM
        bg, bc = row["B_gpu"], row["B_cpu"]
    else:
        frac = min(int(run["ngl"]), n_total) / n_total if run["exe"] == "cuda" else 0.0
        bg, bc = size * frac, size * (1 - frac)
    bw_cpu = EST["bw_cpu_gbs"] * (run.get("threads", 6) / 6) ** 0.3
    t_tok = bg / (EST["bw_gpu_gbs"] * 1e9) + bc / (bw_cpu * 1e9) + EST["overhead_s"]
    gen_s = (run.get("reps", 5) + 0.1) * run.get("n_gen", 128) * t_tok
    return load_s + gen_s + EST["cooldown_s"] + ((load_s + EST["load_log_s"]) if load_log else 0)


DIAG_MODEL = "qwen2.5-7b-instruct-q8_0"
LOCK_MIN_MHZ = 2400   # idle SM clock at or above this counts as "locked"


def _add(runs, phase, session, model, exe, ngl, variant=None, **kw):
    threads = kw.get("threads", DEFAULTS["threads"])
    key = f"{phase}/{session}/{model}/{exe}/ngl{ngl}/t{threads}" + (f"/{variant}" if variant else "")
    runs.append({"key": key, "phase": phase, "session": session, "model": model,
                 "exe": exe, "ngl": ngl, **kw})


def summarize_time(runs: list[dict], models: dict) -> dict:
    out: dict[str, float] = {}
    for r in runs:
        out[r["phase"]] = out.get(r["phase"], 0.0) + estimate_run_s({**DEFAULTS, **r}, models[r["model"]])
    return {k: round(v / 3600, 2) for k, v in out.items()}


def make_plan(sessions=("day1", "day2")) -> dict:
    runs: list[dict] = []
    models = {}
    for m in CALIBRATION_MODELS:
        models[m] = model_info(m)
        for s in sessions:
            _add(runs, "calibration", s, m, "cuda", 0)
            _add(runs, "calibration", s, m, "cuda", 99)
        _add(runs, "maxperf", "maxperf", m, "cuda", 99, power_mode="maxperf")
        _add(runs, "build_check", sessions[0], m, "cpu", 0)
    for m in TEST_MODELS:
        info = models.get(m) or model_info(m)
        models[m] = info
        info["sweep"] = sweep_values(info["n_layer"], info["fit_boundary"])
        info["h2_half_point_ngl"] = half_point(info["n_layer"])
        for s in sessions:
            for ngl in info["sweep"]:
                _add(runs, "test", s, m, "cuda", ngl)
    for m in MAXPERF_MODELS:
        for ngl in MAXPERF_NGL:
            _add(runs, "maxperf", "maxperf", m, "cuda", ngl, power_mode="maxperf")
    # diagnostic runs, each with its control in the same batch
    _add(runs, "diagnostic", "diag", DIAG_MODEL, "cuda", 0, variant="gpu_load", background="gpu_load")
    _add(runs, "diagnostic", "diag", DIAG_MODEL, "cuda", 0, variant="control")
    for ngl in (1, 14):
        _add(runs, "diagnostic", "diag", DIAG_MODEL, "cuda", ngl, variant="clocks_locked",
             requires_locked_clocks=True, lock_min_mhz=LOCK_MIN_MHZ)
        _add(runs, "diagnostic", "diag", DIAG_MODEL, "cuda", ngl, variant="control")
    return {
        "plan_version": 2,
        "created": common.now_iso(),
        "generator": "scripts/make_plan.py",
        "notes": [
            "run_bench.py shuffles the selected runs with a logged seed",
            "ngl 99 = full offload (llama.cpp caps it at n_layer + 1)",
            "test sweep ngl = n_layer + 1 is full offload; ngl = 1 offloads only the output layer",
            "flash attention pinned off (-fa off) and op offload disabled (-nopo 1) for every run",
            "CUDA build for every run except phase build_check (CPU build, repacked weights)",
            "maxperf: set 'Power management mode = Prefer maximum performance' for llama-bench.exe "
            "before the batch and the driver default after it (env/NVIDIA_SETTINGS.md); every other "
            "phase runs under the driver default",
            "diagnostic: clocks_locked runs need `nvidia-smi -lgc 2600,3105` (administrator) "
            "before the batch and `nvidia-smi -rgc` after; control runs need unlocked clocks, "
            "so run the two variants as separate batches (--models / key filter) or reset in between",
        ],
        "defaults": DEFAULTS,
        "models": models,
        "estimated_hours": summarize_time(runs, models),
        "runs": runs,
    }


def make_pilot_plan() -> dict:
    runs: list[dict] = []
    models = {}
    for m in CALIBRATION_MODELS:
        models[m] = model_info(m)
        _add(runs, "pilot", "pilot", m, "cuda", 0)
        _add(runs, "pilot", "pilot", m, "cuda", 99)
    for m, ngls in PILOT_SWEEPS.items():
        models[m] = models.get(m) or model_info(m)
        for ngl in ngls:
            _add(runs, "pilot", "pilot", m, "cuda", ngl)
    bench_h = summarize_time(runs, models)["pilot"]
    micro_h = sum(x["repeats"] * x["est_s"] for x in PILOT_MICRO) / 3600
    return {
        "plan_version": 2,
        "created": common.now_iso(),
        "generator": "scripts/make_plan.py",
        "notes": ["phase 'pilot' is excluded from calibration and evaluation",
                  "run end-to-end with: python scripts/run_pilot.py"],
        "defaults": DEFAULTS,
        "microbench": PILOT_MICRO,
        "models": models,
        "estimated_hours": {"microbench": round(micro_h, 2), "llama_bench": bench_h,
                            "total": round(micro_h + bench_h, 2)},
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=common.CONFIG_DIR / "sweep_plan.json")
    ap.add_argument("--pilot-out", type=Path, default=None,
                    help="also write the pilot plan here (config/pilot_plan.json is the record of "
                         "the pilot that was run; do not overwrite it)")
    ap.add_argument("--sessions", default="day1,day2", help="calibration session tags")
    a = ap.parse_args(argv)
    outputs = [(a.out, make_plan(tuple(a.sessions.split(","))))]
    if a.pilot_out:
        outputs.append((a.pilot_out, make_pilot_plan()))
    for path, plan in outputs:
        common.write_json(path, plan)
        by_phase: dict[str, int] = {}
        for r in plan["runs"]:
            by_phase[r["phase"]] = by_phase.get(r["phase"], 0) + 1
        print(f"wrote {path}: runs {by_phase}, estimated hours {plan['estimated_hours']}")
    for m, info in make_plan()["models"].items():
        if "sweep" in info:
            print(f"  {m}: n_layer {info['n_layer']} ({info['n_layer_source']}), largest fitting ngl "
                  f"{info['fit_boundary']}, first not fitting {info.get('first_not_fitting')}, "
                  f"ngl {info['sweep']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
