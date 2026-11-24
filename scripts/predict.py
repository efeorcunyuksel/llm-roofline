"""Fit the two-bandwidth model on fully resident runs, predict the -ngl sweeps, evaluate.

Model M1   t(ngl) = B_gpu/BW_gpu + B_cpu/BW_cpu + overhead(ngl)
Model M2   t(ngl) = M1 + d * [0 < ngl < N]          (N = n_layer + 1 offloadable units)
Model M3   t(ngl) = max(B_gpu/BW_gpu, B_cpu/BW_cpu) + overhead(ngl)
           (overlap alternative in the style of FlexGen: CPU and GPU work would run
           concurrently; same parameters as M1, which coincide on fully resident runs)
Baseline   tokens/s interpolates linearly between the CPU-only and the GPU-only
           endpoint in the fraction f = min(ngl, N)/N of offloaded units

B_gpu/B_cpu come from gguf_bytes.py. d comes from split_overhead.py and is never
fitted: d = extra_crossings * mean(round trip)/2, with extra_crossings = 1 (a
fully offloaded model already pays one H2D copy for the embedding row and one D2H
copy for the logits per token; a split adds at most one more hand-off).

Overhead forms (--overhead), with n_c / n_g = units (blocks + output unit) on CPU / GPU:
  shared       + c
  per_device   + c_cpu*[n_c > 0] + c_gpu*[n_g > 0]
  per_layer    + n_c*c_cpu_unit + n_g*c_gpu_unit
The form is chosen on pilot data (AIC and leave-one-model-out error, both printed
by `fit`) and then fixed in PREREGISTRATION.md.

Parameter sets (both always produced):
  fixed  (PRIMARY) BW_gpu, BW_cpu fixed to the micro-benchmark values, only the
         overhead parameters fitted. This is the genuinely predictive version.
  free   (diagnostic) bandwidths fitted too; fitted/measured bandwidth is reported
         as "effective bandwidth efficiency".
Fits minimise squared relative error by default (--loss absolute for seconds).

Subcommands
  fit       calibration runs + bytes tables + micro-benchmarks
            -> data/processed/predictions_<model>.csv, predictions_committed.json
  evaluate  committed predictions + test runs -> residual table and error metrics.
            The measured value of a configuration is the mean over sessions (day1, day2)
            of the per-session median token time (--sessions mean, pre-registered), or
            one session only (--sessions day1|day2); the between-session difference is
            reported per configuration and per model
            (OOM runs are a physical limit: reported, never counted as prediction error),
            H2 half point, H3 break regions (a)-(d), and the P-state check of mechanism (i):
              dt_i = B_gpu * (1/BW_gpu(f_mem) - 1/BW_gpu,peak) + oh_gpu * (f_sm,peak/f_sm - 1)
            with BW_gpu(f_mem) = BW_gpu,peak * f_mem / f_mem,peak (weight reads scale with the
            memory clock) and oh_gpu the fitted GPU overhead of the configuration (n_g *
            c_gpu_unit for per_layer; launch/sync latency scales inversely with the SM clock).
            f_mem, f_sm: medians during generation; f_mem,peak, f_sm,peak: median clocks of the
            full-offload runs being evaluated (P0), or --sm-peak-mhz

maxperf intervention: `fit --gpu-calib-phase maxperf` takes the GPU-only points from the
maxperf batch (c_gpu re-fitted under "Prefer maximum performance") and the CPU-only
points from the calibration; `evaluate --phase maxperf` scores the maxperf sweep.

Usage:
  python scripts/predict.py fit [--overhead per_layer] [--phase calibration]
  python scripts/predict.py fit --phase pilot --results "data/raw/*pilot*/results.jsonl" \\
      --bw-gpu "data/raw/pilot_*/micro/bw_gpu_*.json" ... --out data/processed/pilot
  python scripts/predict.py evaluate
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TEST_MODELS = ["qwen2.5-7b-instruct-q8_0", "qwen2.5-14b-instruct-q4_k_m",
               "qwen2.5-7b-instruct-q4_k_m"]
CALIBRATION_MODELS = ["qwen2.5-0.5b-instruct-q4_k_m", "qwen2.5-1.5b-instruct-q4_k_m",
                      "qwen2.5-3b-instruct-q4_k_m", "qwen2.5-7b-instruct-q4_k_m"]
FORMS = ("shared", "per_device", "per_layer")
OVERHEAD_PARAMS = {"shared": ["c_s"], "per_device": ["c_cpu_s", "c_gpu_s"],
                   "per_layer": ["c_cpu_unit_s", "c_gpu_unit_s"]}
SETS = ("fixed", "free")
PEAK_MEM_MHZ = 8501.0          # fallback P0 memory clock (pilot); evaluate uses the full-offload median
DUTY_MAX = 0.25               # break region (d): 0 < GPU share of memory time <= this
METHODS = ["M1_fixed", "M2_fixed", "M3_fixed", "M1_free", "M2_free", "M3_free", "LIN_pred"]


# --------------------------------------------------------------------------- inputs
def expand(patterns: list[str] | None) -> list[Path]:
    out: list[Path] = []
    for p in patterns or []:
        hits = sorted(glob.glob(p))
        out += [Path(h) for h in hits] if hits else ([Path(p)] if Path(p).exists() else [])
    return out


def load_bytes(model_key: str, bytes_dir: Path) -> dict:
    p = bytes_dir / f"bytes_{model_key}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run gguf_bytes.py on the model first")
    return common.read_json(p)


def features(btab: dict, ngl: int, include_kv: bool) -> dict:
    """Byte and unit counts of one configuration."""
    n_total = btab["hparams"]["n_layer"] + 1
    row = btab["table"][min(max(int(ngl), 0), n_total)]
    bg, bc = float(row["B_gpu"]), float(row["B_cpu"])
    if include_kv:
        bg += row["kv_read_gpu"]
        bc += row["kv_read_cpu"]
    n_g = int(row["offloaded_units"])
    return {"B_gpu": bg, "B_cpu": bc, "n_g": n_g, "n_c": n_total - n_g, "N": n_total, "row": row}


def bw_value(paths: list[Path], key: str = "read_gbs") -> tuple[float | None, list]:
    vals = [(p.as_posix(), common.read_json(p).get(key)) for p in paths]
    vals = [(p, v) for p, v in vals if v]
    return (float(np.median([v for _, v in vals])) if vals else None), vals


def d_for_hidden(split_paths: list[Path], hidden: int, stat: str, crossings: float) -> float | None:
    """d in seconds: crossings * stat(round trip)/2, interpolated in hidden size, median over files."""
    if not split_paths:
        return None
    ds = []
    for p in split_paths:
        js = common.read_json(p)
        sizes = sorted((int(h), e) for h, e in js["sizes"].items())
        hs = np.array([h for h, _ in sizes], dtype=float)
        rt = np.array([e["round_trip"]["summary_us"][stat] for _, e in sizes])
        ds.append(crossings * float(np.interp(hidden, hs, rt)) / 2 * 1e-6)
    return float(np.median(ds))


def t_of(r: dict) -> float:
    return float(r["t_token_s_mean"])


# --------------------------------------------------------------------------- model
def overhead_cols(form: str, n_c: int, n_g: int) -> list[float]:
    if form == "shared":
        return [1.0]
    if form == "per_device":
        return [float(n_c > 0), float(n_g > 0)]
    if form == "per_layer":
        return [float(n_c), float(n_g)]
    raise ValueError(form)


def overhead(p: dict, form: str, f: dict) -> float:
    return sum(p[name] * x for name, x in
               zip(OVERHEAD_PARAMS[form], overhead_cols(form, f["n_c"], f["n_g"])))


def t_model(p: dict, form: str, f: dict) -> float:
    """M1: memory times of the two devices add (sequential execution)."""
    return f["B_gpu"] * p["inv_bw_gpu"] + f["B_cpu"] * p["inv_bw_cpu"] + overhead(p, form, f)


def t_overlap(p: dict, form: str, f: dict) -> float:
    """M3: memory times overlap (concurrent CPU and GPU work), overhead as in M1."""
    return max(f["B_gpu"] * p["inv_bw_gpu"], f["B_cpu"] * p["inv_bw_cpu"]) + overhead(p, form, f)


def fit(points: list[dict], form: str, pset: str, loss: str,
        inv_bw: tuple[float, float] | None) -> dict:
    """Least squares on the calibration points. pset 'fixed' needs inv_bw."""
    y = np.array([pt["t"] for pt in points])
    w = 1.0 / y if loss == "relative" else np.ones_like(y)
    B = np.array([[pt["B_gpu"], pt["B_cpu"]] for pt in points])
    O = np.array([overhead_cols(form, pt["n_c"], pt["n_g"]) for pt in points])
    if pset == "free":
        X = np.hstack([B, O])
        coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        a, b, oc = coef[0], coef[1], coef[2:]
        k = X.shape[1]
    else:
        a, b = inv_bw
        oc, *_ = np.linalg.lstsq(O * w[:, None], (y - B @ np.array([a, b])) * w, rcond=None)
        k = O.shape[1]
    p = {"inv_bw_gpu": float(a), "inv_bw_cpu": float(b), "n_fitted": int(k),
         "bw_gpu_gbs": (1 / a / 1e9) if a > 0 else None,
         "bw_cpu_gbs": (1 / b / 1e9) if b > 0 else None}
    p.update({name: float(v) for name, v in zip(OVERHEAD_PARAMS[form], oc)})
    return p


def rel_errors(p: dict, form: str, points: list[dict]) -> list[float]:
    return [(t_model(p, form, pt) - pt["t"]) / pt["t"] for pt in points]


def aic(rel: list[float], k: int) -> float | None:
    """AIC of a least-squares fit on relative residuals: n ln(RSS/n) + 2k."""
    n = len(rel)
    rss = float(np.sum(np.square(rel)))
    if n <= k or rss <= 0:
        return None
    return n * math.log(rss / n) + 2 * k


def lomo(points: list[dict], form: str, pset: str, loss: str, inv_bw) -> dict:
    """Leave-one-model-out: fit without model m, predict m's points."""
    errs, per_model = [], {}
    n_par = 2 * (pset == "free") + len(OVERHEAD_PARAMS[form])
    for m in sorted({pt["model"] for pt in points}):
        train = [pt for pt in points if pt["model"] != m]
        test = [pt for pt in points if pt["model"] == m]
        if len(train) < n_par:
            continue
        e = rel_errors(fit(train, form, pset, loss, inv_bw), form, test)
        per_model[m] = 100 * float(np.mean(np.abs(e)))
        errs += e
    return {"mape_pct": 100 * float(np.mean(np.abs(errs))) if errs else None,
            "max_abs_pct": 100 * float(np.max(np.abs(errs))) if errs else None,
            "per_model_mape_pct": per_model}


def is_calibration_shaped(r: dict, models: list[str], exe: str = "cuda") -> bool:
    """One of the calibration models, on the calibration build (fully resident is checked later)."""
    return r.get("model_key") in models and r["plan"].get("exe") == exe


def calibration_points(rows: list[dict], bytes_dir: Path, include_kv: bool) -> list[dict]:
    pts = []
    for r in rows:
        b = load_bytes(r["model_key"], bytes_dir)
        f = features(b, int(r["plan"]["ngl"]), include_kv)
        if f["n_g"] not in (0, f["N"]):
            continue  # only fully resident configurations calibrate the model
        pts.append({"model": r["model_key"], "exe": r["plan"]["exe"], "ngl": int(r["plan"]["ngl"]),
                    "session": r.get("session"), "phase": r.get("phase"), "t": t_of(r),
                    **{k: f[k] for k in ("B_gpu", "B_cpu", "n_g", "n_c", "N")}})
    return pts


def _fmt(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "n/a"


# --------------------------------------------------------------------------- fit command
def cmd_fit(a) -> int:
    res_paths = expand(a.results)
    gpu_phase = a.gpu_calib_phase or a.phase
    rows = [r for r in common.read_jsonl(res_paths)
            if r.get("phase") in (a.phase, gpu_phase) and r.get("status") == "ok"]
    if a.calib_only:
        # e.g. a pilot batch also holds sweep points, the 14B, and the CPU-build check
        rows = [r for r in rows if is_calibration_shaped(r, a.calib_models.split(","))]
    rows = [r for r in rows if not r.get("suspect_sysmem_fallback")]
    pts = calibration_points(rows, a.bytes_dir, a.include_kv)
    # CPU-only points from --phase, GPU-only points from --gpu-calib-phase (default: same)
    pts = [p for p in pts if p["phase"] == (a.phase if p["n_g"] == 0 else gpu_phase)]
    if len(pts) < 4:
        print(f"only {len(pts)} fully resident '{a.phase}' runs found", file=sys.stderr)
        return 1
    bwg, bwg_src = bw_value(expand(a.bw_gpu))
    bwc, bwc_src = bw_value(expand(a.bw_cpu))
    inv_bw = (1 / (bwg * 1e9), 1 / (bwc * 1e9)) if bwg and bwc else None
    psets = [s for s in SETS if s == "free" or inv_bw]
    if inv_bw is None:
        print("warning: micro-benchmark bandwidths missing; only the 'free' set is fitted",
              file=sys.stderr)
    primary = "fixed" if inv_bw else "free"

    # overhead-form comparison (used to choose the form on pilot data)
    comparison = {}
    for form in FORMS:
        for ps in psets:
            p = fit(pts, form, ps, a.loss, inv_bw)
            rel = rel_errors(p, form, pts)
            comparison[f"{form}/{ps}"] = {
                "params": p, "calibration_mape_pct": 100 * float(np.mean(np.abs(rel))),
                "aic": aic(rel, p["n_fitted"]), "lomo": lomo(pts, form, ps, a.loss, inv_bw)}
    print(f"{len(pts)} calibration points ({a.phase}); measured BW: GPU {_fmt(bwg, 1)} GB/s, "
          f"CPU {_fmt(bwc, 1)} GB/s")
    print(f"  {'form/set':20s} {'calib MAPE %':>12s} {'AIC':>8s} {'LOMO MAPE %':>12s} {'LOMO max %':>11s}")
    for key, c in comparison.items():
        print(f"  {key:20s} {_fmt(c['calibration_mape_pct']):>12s} {_fmt(c['aic']):>8s} "
              f"{_fmt(c['lomo']['mape_pct']):>12s} {_fmt(c['lomo']['max_abs_pct']):>11s}")

    form = a.overhead
    sets = {}
    for ps in psets:
        c = comparison[f"{form}/{ps}"]
        p = c["params"]
        sets[ps] = {"params": p, "calibration_mape_pct": c["calibration_mape_pct"],
                    "aic": c["aic"], "lomo": c["lomo"],
                    "calibration_fit": [{**pt, "t_pred": t_model(p, form, pt)} for pt in pts]}
        if ps == "free" and bwg and bwc:
            sets[ps]["effective_bw_efficiency"] = {
                "gpu": (p["bw_gpu_gbs"] / bwg) if p["bw_gpu_gbs"] else None,
                "cpu": (p["bw_cpu_gbs"] / bwc) if p["bw_cpu_gbs"] else None}
        oh = ", ".join(f"{n} {p[n] * 1e3:.4f} ms" for n in OVERHEAD_PARAMS[form])
        print(f"[{ps}{' PRIMARY' if ps == primary else ''}] overhead {form}: BW_gpu "
              f"{_fmt(p['bw_gpu_gbs'], 1)} GB/s, BW_cpu {_fmt(p['bw_cpu_gbs'], 1)} GB/s, {oh}")

    split_paths = expand(a.split)
    models_out = {}
    stem = "predictions" if a.name == "predictions_committed.json" else Path(a.name).stem
    for mk in a.test_models.split(","):
        b = load_bytes(mk, a.bytes_dir)
        n_total = b["hparams"]["n_layer"] + 1
        d = d_for_hidden(split_paths, b["hparams"]["n_embd"], a.d_stat, a.extra_crossings)
        if d is None:
            print(f"warning: no split_overhead file; M2 = M1 for {mk}", file=sys.stderr)
        rows_out = []
        for ngl in range(n_total + 1):
            f = features(b, ngl, a.include_kv)
            split = 0 < f["n_g"] < n_total
            out = {"model": mk, "ngl": ngl, "n_layers_gpu": f["row"]["n_layers_gpu"],
                   "output_on_gpu": f["row"]["output_on_gpu"], "n_units_gpu": f["n_g"],
                   "n_units_cpu": f["n_c"], "f_units": f["n_g"] / n_total, "split": split,
                   "B_gpu": f["B_gpu"], "B_cpu": f["B_cpu"],
                   "vram_est_mib": f["row"]["vram_est_mib"], "vram_label": f["row"]["vram_label"],
                   "d_s": d or 0.0}
            for ps in psets:
                t1 = t_model(sets[ps]["params"], form, f)
                out[f"t_M1_{ps}"] = t1
                out[f"t_M2_{ps}"] = t1 + (d or 0.0) * split
                out[f"t_M3_{ps}"] = t_overlap(sets[ps]["params"], form, f)
            rows_out.append(out)
        s0, s1 = 1 / rows_out[0][f"t_M1_{primary}"], 1 / rows_out[n_total][f"t_M1_{primary}"]
        for r in rows_out:
            r["t_LIN_pred"] = 1 / (s0 + (s1 - s0) * r["f_units"])
            for k in [k for k in r if k.startswith("t_")]:
                r["ts_" + k[2:]] = 1 / r[k]
        models_out[mk] = rows_out
        csv_path = a.out / f"{stem}_{mk}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"  {mk}: d = {(d or 0) * 1e6:.1f} us, wrote {csv_path.name}")

    inputs = res_paths + expand(a.bw_gpu) + expand(a.bw_cpu) + split_paths + \
        sorted({a.bytes_dir / f"bytes_{m}.json" for m in a.test_models.split(",")} |
               {a.bytes_dir / f"bytes_{pt['model']}.json" for pt in pts})
    committed = {
        "kind": "predictions",
        "created": common.now_iso(),
        "repo_commit": common.git_commit(),
        "calibration_phase": a.phase,
        "gpu_calibration_phase": gpu_phase,
        "primary": {"parameter_set": primary, "overhead": form, "model": f"M1_{primary}"},
        "settings": {"overhead": form, "loss": a.loss, "include_kv": a.include_kv,
                     "d_stat": a.d_stat, "extra_crossings": a.extra_crossings},
        "microbench": {"bw_gpu_gbs": bwg, "bw_gpu_sources": bwg_src,
                       "bw_cpu_gbs": bwc, "bw_cpu_sources": bwc_src},
        "parameter_sets": sets,
        "overhead_form_comparison": comparison,
        "inputs_sha256": {p.as_posix(): common.sha256_file(p) for p in inputs if p.exists()},
        "predictions": models_out,
    }
    out_json = a.out / a.name
    common.write_json(out_json, committed)
    print(f"wrote {out_json}")
    return 0


# --------------------------------------------------------------------------- evaluate
def vram_label(vram_est_mib: float, free_mib: float, borderline_mib: float) -> str:
    margin = free_mib - vram_est_mib
    return "borderline" if abs(margin) <= borderline_mib else ("fits" if margin > 0 else "exceeds")


def run_cv(r: dict) -> float | None:
    """Coefficient of variation of the per-repetition times of one llama-bench run."""
    s = ((r.get("bench") or [{}])[0] or {}).get("samples_ns") or []
    return float(np.std(s, ddof=1) / np.mean(s)) if len(s) > 1 else None


def gpu_overhead(params: dict, form: str, n_g: int) -> float:
    """The GPU part of the fitted overhead for a configuration with n_g units on the GPU."""
    if n_g <= 0:
        return 0.0
    if form == "per_layer":
        return n_g * params["c_gpu_unit_s"]
    if form == "per_device":
        return params["c_gpu_s"]
    return params["c_s"]  # shared: the whole constant


def pstate_dt(b_gpu: float, n_g: int, bw_peak: float, f_mem: float, f_sm: float,
              f_sm_peak: float, oh_gpu: float, f_mem_peak: float = PEAK_MEM_MHZ) -> float:
    """Mechanism (i): extra time per token when the GPU runs below its P0 clocks.

    Weight reads scale with the memory clock; per-unit launch/sync latency scales
    inversely with the SM clock. Clocks above the reference count as the reference.
    """
    bw_f = bw_peak * min(f_mem, f_mem_peak) / f_mem_peak
    mem_term = b_gpu * (1 / bw_f - 1 / bw_peak)
    sm_term = oh_gpu * (f_sm_peak / min(f_sm, f_sm_peak) - 1)
    return mem_term + sm_term


def full_offload_sm_mhz(rows: list[dict], bytes_dir: Path,
                        field: str = "clock_sm_median_mhz") -> float | None:
    """Median generation-window clock (`field`) of the ok full-offload runs among `rows`."""
    vals = []
    for r in rows:
        if r.get("status") != "ok":
            continue
        try:
            n_total = load_bytes(r["model_key"], bytes_dir)["hparams"]["n_layer"] + 1
        except (FileNotFoundError, KeyError):
            continue
        sm = (r.get("monitor_gen") or {}).get(field)
        if int(r["plan"]["ngl"]) >= n_total and sm:
            vals.append(sm)
    return float(np.median(vals)) if vals else None


def session_summary(lines: list[dict]) -> dict:
    """Between-session reproducibility: (day2 - day1) / day1 per configuration."""
    d = [l["session_diff_pct"] for l in lines if l.get("session_diff_pct") is not None]
    if not d:
        return {"n": 0}
    return {"n": len(d), "mean_pct": float(np.mean(d)), "median_abs_pct": float(np.median(np.abs(d))),
            "max_abs_pct": float(np.max(np.abs(d)))}


def h3_summary(lines: list[dict], prim: str, thr: float) -> dict:
    """Where are the large residuals? Counts per break region and the regular band."""
    errs = [(l["break_point"], l[f"err_pct_{prim}"]) for l in lines if l.get(f"err_pct_{prim}") is not None]
    large = [bp for bp, e in errs if abs(e) > thr]
    regular = [e for bp, e in errs if bp == "regular"]
    return {"threshold_pct": thr, "n_large": len(large),
            "n_large_in_regions": sum(bp != "regular" for bp in large),
            "large_by_region": {bp: large.count(bp) for bp in sorted(set(large))},
            "regular_n": len(regular),
            "regular_within_band": all(abs(e) <= thr for e in regular) if regular else None,
            "regular_max_abs_pct": max((abs(e) for e in regular), default=None)}


def cmd_evaluate(a) -> int:
    pred = common.read_json(a.predictions)
    rows = [r for r in common.read_jsonl(expand(a.results)) if r.get("phase") == a.phase]
    if not rows:
        print(f"no '{a.phase}' runs found", file=sys.stderr)
        return 1
    bw_peak = (pred.get("microbench") or {}).get("bw_gpu_gbs")
    bw_cpu = (pred.get("microbench") or {}).get("bw_cpu_gbs")
    form = pred["primary"]["overhead"]
    pparams = pred["parameter_sets"][pred["primary"]["parameter_set"]]["params"]
    sm_peak = a.sm_peak_mhz or full_offload_sm_mhz(rows, a.bytes_dir) or 2640.0
    # P0 memory clock of this machine state: taken from the full-offload runs, like the SM
    # peak. The laptop ran at 8501 MHz in the pilot and at 8001 MHz in the G1 re-run.
    mem_peak = (full_offload_sm_mhz(rows, a.bytes_dir, "clock_mem_median_mhz")
                or PEAK_MEM_MHZ)
    by_cfg: dict[tuple, list[dict]] = {}
    for r in rows:
        by_cfg.setdefault((r.get("model_key"), int(r["plan"]["ngl"])), []).append(r)
    prim = pred["primary"]["model"]

    residuals, summary = [], {}
    for mk, prow in pred["predictions"].items():
        n_total = len(prow) - 1
        meas = {}
        for ngl in range(n_total + 1):
            runs = by_cfg.get((mk, ngl), [])
            if ngl == n_total:  # ngl 99 etc. is the same full-offload configuration
                runs = runs + [r for (k, n), rs in by_cfg.items() if k == mk and n > n_total for r in rs]
            ok = [r for r in runs if r["status"] == "ok"]
            frees = [r["vram_free_at_load_mib"] for r in runs if r.get("vram_free_at_load_mib")]
            mems = [((r.get("monitor_gen") or {}).get("clock_mem_median_mhz")
                     or (r.get("monitor") or {}).get("clock_mem_median_mhz")) for r in ok]
            mems = [m for m in mems if m]
            sms = [((r.get("monitor_gen") or {}).get("clock_sm_median_mhz")
                    or (r.get("monitor") or {}).get("clock_sm_median_mhz")) for r in ok]
            sms = [x for x in sms if x]
            cvs = [c for c in (run_cv(r) for r in ok) if c is not None]
            # A run with CV > 3 % is repeated once (pre-registration, section 9); the
            # repeat replaces it, so each session counts its latest run of the
            # configuration. The replaced run stays in the raw data.
            by_session: dict[str, list[dict]] = {}
            for r in ok:
                by_session.setdefault(r.get("session") or "none", []).append(r)
            used = {s: max(v, key=lambda r: r.get("timestamp") or "")
                    for s, v in sorted(by_session.items())}
            t_sess = {s: float(t_of(r)) for s, r in used.items()}
            cvs_used = [c for c in (run_cv(r) for r in used.values()) if c is not None]
            # Section 9: runs flagged suspect_sysmem_fallback are reported apart, not used for H1-H3
            flagged = any(r.get("suspect_sysmem_fallback") for r in used.values())
            if a.sessions == "mean":
                t_meas = float(np.mean(list(t_sess.values()))) if t_sess else None
            else:
                t_meas = t_sess.get(a.sessions)
            d1, d2 = t_sess.get("day1"), t_sess.get("day2")
            meas[ngl] = {"n_ok": len(ok), "statuses": sorted({r["status"] for r in runs}),
                         "t_meas": t_meas, "t_sessions": t_sess,
                         "session_diff_pct": 100 * (d2 - d1) / d1 if d1 and d2 else None,
                         "free_mib": float(np.median(frees)) if frees else None,
                         "mem_mhz": float(np.median(mems)) if mems else None,
                         "sm_mhz": float(np.median(sms)) if sms else None,
                         "cv_max": max(cvs) if cvs else None,
                         "cv_used_max": max(cvs_used) if cvs_used else None,
                         "flagged": flagged}
        e0, e1 = meas[0]["t_meas"], meas[n_total]["t_meas"]
        for ngl, p in enumerate(prow):
            m = meas[ngl]
            free = m["free_mib"]
            share = None
            if bw_peak and bw_cpu and (p["B_gpu"] + p["B_cpu"]) > 0:
                tg, tc = p["B_gpu"] / (bw_peak * 1e9), p["B_cpu"] / (bw_cpu * 1e9)
                share = tg / (tg + tc)
            if ngl == 1:
                bp = "a_output_unit_only"
            elif ngl == n_total:
                bp = "c_final_step"
            elif free and abs(free - p["vram_est_mib"]) <= a.near_limit_mib:
                bp = "b_near_vram_limit"
            elif share is not None and 0 < share <= DUTY_MAX:
                bp = "d_low_gpu_duty"
            else:
                bp = "regular"
            # mechanism (i): extra GPU time at the measured memory and SM clocks
            dt_i = frac_i = None
            if bw_peak and m["mem_mhz"] and m["sm_mhz"] and p["B_gpu"] > 0 and m["t_meas"]:
                dt_i = pstate_dt(p["B_gpu"], p["n_units_gpu"], bw_peak * 1e9, m["mem_mhz"],
                                 m["sm_mhz"], sm_peak, gpu_overhead(pparams, form, p["n_units_gpu"]),
                                 mem_peak)
                resid = m["t_meas"] - p[f"t_{prim}"]
                frac_i = dt_i / resid if resid else None
            line = {"model": mk, "ngl": ngl, "n_layers_gpu": p["n_layers_gpu"], "split": p["split"],
                    "vram_label": p["vram_label"], "vram_free_at_load_mib": free,
                    "vram_label_at_load": (vram_label(p["vram_est_mib"], free, a.borderline_mib)
                                           if free else None),
                    "break_point": bp, "gpu_time_share": share,
                    "mem_clock_mhz": m["mem_mhz"], "sm_clock_mhz": m["sm_mhz"], "pstate_dt_s": dt_i, "pstate_explained_frac": frac_i,
                    "pstate_supported": bool(frac_i is not None and frac_i >= 0.5),
                    "statuses": "|".join(m["statuses"]), "n_ok": m["n_ok"],
                    "cv_max": m["cv_max"], "cv_used_max": m["cv_used_max"],
                    # unstable: the run kept for the evaluation (after the one repeat) is above the limit
                    "unstable": bool(m["cv_used_max"] is not None and m["cv_used_max"] > a.cv_max),
                    "suspect_sysmem_fallback": m["flagged"],
                    "t_day1": m["t_sessions"].get("day1"), "t_day2": m["t_sessions"].get("day2"),
                    "session_diff_pct": m["session_diff_pct"],
                    "t_meas": m["t_meas"]}
            preds = {k: p.get(f"t_{k}") for k in METHODS}
            preds["LIN_meas"] = (1 / (1 / e0 + (1 / e1 - 1 / e0) * p["f_units"])
                                 if e0 and e1 else None)
            for k, tp in preds.items():
                line[f"t_{k}"] = tp
                line[f"err_pct_{k}"] = (100 * (tp - m["t_meas"]) / m["t_meas"]
                                        if tp is not None and m["t_meas"] else None)
            line["oom"] = "oom" in m["statuses"]
            residuals.append(line)

    methods = METHODS + ["LIN_meas"]

    def metrics(lines, k):
        errs = [abs(l[f"err_pct_{k}"]) for l in lines if l.get(f"err_pct_{k}") is not None]
        return {"n": len(errs), "mape_pct": float(np.mean(errs)) if errs else None,
                "max_abs_pct": float(np.max(errs)) if errs else None}

    def counted(l):
        return a.include_flagged or not l["suspect_sysmem_fallback"]

    for mk, prow in pred["predictions"].items():
        lines = [l for l in residuals if l["model"] == mk and counted(l)]
        flagged_lines = [l for l in residuals if l["model"] == mk and l["suspect_sysmem_fallback"]
                         and l["t_meas"]]
        n_layer = len(prow) - 2
        measured = [l for l in lines if l["t_meas"]]
        half = min(measured, key=lambda l: abs(l["n_layers_gpu"] - n_layer / 2), default=None)
        h2 = None
        if half:  # H2: configuration closest to half of the blocks on the GPU
            ts_meas, ts_lin = 1 / half["t_meas"], 1 / half["t_LIN_pred"]
            h2 = {"ngl": half["ngl"], "n_layers_gpu": half["n_layers_gpu"],
                  "below_linear_pct": 100 * (ts_lin - ts_meas) / ts_lin,
                  "primary_err_pct": half[f"err_pct_{prim}"]}
        summary[mk] = {
            "all": {k: metrics(lines, k) for k in methods},
            "split_only": {k: metrics([l for l in lines if l["split"]], k) for k in methods},
            "primary_by_break_point": {
                bp: metrics([l for l in lines if l["break_point"] == bp], prim)
                for bp in ("a_output_unit_only", "b_near_vram_limit", "c_final_step",
                           "d_low_gpu_duty", "regular")},
            "h3": h3_summary(lines, prim, a.h3_threshold),
            "h2_half_point": h2,
            "between_sessions": session_summary(lines),
            # reported apart (section 9); empty when --include-flagged puts them in the metrics
            "fallback_flagged": [] if a.include_flagged else [
                {"ngl": l["ngl"], "t_meas": l["t_meas"],
                 **{f"err_pct_{k}": l[f"err_pct_{k}"] for k in methods}} for l in flagged_lines],
        }
    summary["overall_split_only"] = {k: metrics([l for l in residuals if l["split"] and counted(l)], k)
                                     for k in methods}
    conf: dict[str, dict[str, int]] = {}
    for l in residuals:
        outcome = "oom" if l["oom"] else (("ok_flagged" if l["suspect_sysmem_fallback"] else "ok")
                                          if l["n_ok"] else "not_run")
        lab = l["vram_label_at_load"] or l["vram_label"]
        conf.setdefault(lab, {}).setdefault(outcome, 0)
        conf[lab][outcome] += 1
    out = {"kind": "evaluation", "created": common.now_iso(), "repo_commit": common.git_commit(),
           "predictions_file": Path(a.predictions).as_posix(),
           "predictions_sha256": common.sha256_file(a.predictions), "primary": pred["primary"],
           "settings": {"sessions": a.sessions, "near_limit_mib": a.near_limit_mib,
                        "borderline_mib": a.borderline_mib,
                        "duty_max": DUTY_MAX, "sm_peak_mhz": sm_peak, "peak_mem_mhz": mem_peak,
                        "cv_max": a.cv_max, "include_flagged": a.include_flagged},
           "metrics": summary, "vram_label_vs_outcome": conf}
    stamp = a.tag or common.stamp()
    common.write_json(a.out / f"evaluation_{stamp}.json", out)
    with (a.out / f"residuals_{stamp}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(residuals[0].keys()))
        w.writeheader()
        w.writerows(residuals)
    for mk, s in summary.items():
        if not mk.startswith("overall"):
            print(mk, "split-config MAPE %:",
                  {k: (round(v["mape_pct"], 2) if v["mape_pct"] is not None else None)
                   for k, v in s["split_only"].items()})
    print("fits label vs outcome:", conf)
    print(f"wrote evaluation_{stamp}.json and residuals_{stamp}.csv in {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="calibrate and write predictions")
    f.add_argument("--phase", default="calibration", choices=["calibration", "pilot"],
                   help="which runs calibrate the model (pilot: only for choosing the form)")
    f.add_argument("--results", nargs="+", default=[str(common.DATA_RAW / "*" / "results.jsonl")])
    f.add_argument("--bytes-dir", type=Path, default=common.DATA_PROCESSED)
    f.add_argument("--bw-gpu", nargs="*", default=[str(common.DATA_RAW / "bw_gpu_*.json")])
    f.add_argument("--bw-cpu", nargs="*", default=[str(common.DATA_RAW / "bw_cpu_6cpu_*.json")])
    f.add_argument("--split", nargs="*", default=[str(common.DATA_RAW / "split_overhead_*.json")])
    f.add_argument("--test-models", default=",".join(TEST_MODELS))
    f.add_argument("--calib-only", action=argparse.BooleanOptionalAction, default=True,
                   help="use only calibration-shaped runs: --calib-models on the CUDA build at "
                        "ngl 0 or full offload (default on; --no-calib-only takes every "
                        "fully resident run of the phase)")
    f.add_argument("--calib-models", default=",".join(CALIBRATION_MODELS))
    f.add_argument("--gpu-calib-phase", default=None,
                   help="take the GPU-only calibration points from this phase (e.g. maxperf)")
    f.add_argument("--overhead", choices=FORMS, default="per_layer",
                   help="overhead form (provisional default; fixed after the pilot)")
    f.add_argument("--loss", choices=["relative", "absolute"], default="relative")
    f.add_argument("--include-kv", action="store_true", help="add KV-cache reads to B_gpu/B_cpu")
    f.add_argument("--d-stat", choices=["mean", "median"], default="mean")
    f.add_argument("--extra-crossings", type=float, default=1.0,
                   help="extra one-way CPU<->GPU hand-offs per token in a split model (default 1)")
    f.add_argument("--out", type=Path, default=common.DATA_PROCESSED)
    f.add_argument("--name", default="predictions_committed.json")
    f.set_defaults(fn=cmd_fit)

    e = sub.add_parser("evaluate", help="compare committed predictions with test runs")
    e.add_argument("--predictions", type=Path,
                   default=common.DATA_PROCESSED / "predictions_committed.json")
    e.add_argument("--results", nargs="+", default=[str(common.DATA_RAW / "*" / "results.jsonl")])
    e.add_argument("--phase", default="test", choices=["test", "maxperf", "pilot"],
                   help="which runs to score (default: test)")
    e.add_argument("--sessions", default="mean", choices=["mean", "day1", "day2"],
                   help="measured value: mean of the per-session medians (pre-registered), "
                        "or one session only")
    e.add_argument("--bytes-dir", type=Path, default=common.DATA_PROCESSED)
    e.add_argument("--sm-peak-mhz", type=float, default=None,
                   help="P0 SM clock for mechanism (i) (default: median of the full-offload runs, "
                        "else 2640)")
    e.add_argument("--h3-threshold", type=float, default=10.0,
                   help="H3: residual threshold and regular band in %% (pre-registered 10)")
    e.add_argument("--near-limit-mib", type=float, default=256.0,
                   help="H3 break point (b): |free VRAM - estimate| below this (TBD after pilot)")
    e.add_argument("--borderline-mib", type=float, default=256.0)
    e.add_argument("--cv-max", type=float, default=0.03,
                   help="CV over repetitions above this flags a run unstable (pre-registered 3 %%)")
    e.add_argument("--tag", default=None,
                   help="name the outputs evaluation_<tag>.json / residuals_<tag>.csv (default: time stamp)")
    e.add_argument("--include-flagged", action="store_true",
                   help="count runs flagged suspect_sysmem_fallback in the metrics (default: report "
                        "them apart, as section 9 of the preregistration prescribes)")
    e.add_argument("--out", type=Path, default=common.DATA_PROCESSED)
    e.set_defaults(fn=cmd_evaluate)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
