"""Fit the two-bandwidth model on fully resident runs, predict the -ngl sweeps, evaluate.

Model M1   t(ngl) = B_gpu(ngl) / BW_gpu + B_cpu(ngl) / BW_cpu + c
Model M2   t(ngl) = M1 + d * [0 < ngl < n_layer + 1]
Baseline   tokens/s interpolates linearly between the CPU-only and the GPU-only
           endpoint in the fraction f = min(ngl, N)/N of offloaded units (N = n_layer + 1)

B_gpu/B_cpu come from gguf_bytes.py, d from split_overhead.py (never fitted).

Two parameter sets are always produced:
  free   BW_gpu, BW_cpu and c fitted to the calibration runs (effective bandwidths)
  fixed  BW_gpu, BW_cpu fixed to the micro-benchmark values (bw_gpu.py, bw_cpu_numba.py),
         only c fitted
Fits minimise squared RELATIVE error by default (all models count equally;
`--loss absolute` for ordinary least squares on seconds).

c modes:  single      one c for every configuration (pre-registered form)
          per_device  c_cpu for CPU-only, c_gpu for GPU-only; a split configuration gets
                      c_cpu + (c_gpu - c_cpu) * f  (sensitivity analysis only)

Subcommands
  fit       calibration results + bytes tables + micro-benchmarks
            -> data/processed/predictions_<model>.csv and predictions_committed.json
  evaluate  committed predictions + test results -> residual table and error metrics
            (OOM runs are a physical limit: reported, never counted as prediction error)

Usage:
  python scripts/predict.py fit --results "data/raw/*/results.jsonl" \\
      --bw-gpu "data/raw/bw_gpu_*.json" --bw-cpu "data/raw/bw_cpu_6cpu_*.json" \\
      --split "data/raw/split_overhead_*.json"
  python scripts/predict.py evaluate --results "data/raw/*_test*/results.jsonl"
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TEST_MODELS = ["qwen2.5-7b-instruct-q8_0", "qwen2.5-14b-instruct-q4_k_m",
               "qwen2.5-7b-instruct-q4_k_m"]
METHODS = ["M1_free", "M2_free", "M1_fixed", "M2_fixed", "LIN_pred"]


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


def B_for(btab: dict, ngl: int, include_kv: bool) -> tuple[float, float, dict]:
    n_total = btab["hparams"]["n_layer"] + 1
    row = btab["table"][min(max(int(ngl), 0), n_total)]
    bg, bc = float(row["B_gpu"]), float(row["B_cpu"])
    if include_kv:
        bg += row["kv_read_gpu"]
        bc += row["kv_read_cpu"]
    return bg, bc, row


def bw_value(paths: list[Path], key: str = "read_gbs") -> tuple[float | None, list]:
    vals = [(p.as_posix(), common.read_json(p)[key]) for p in paths]
    vals = [(p, v) for p, v in vals if v]
    return (float(np.median([v for _, v in vals])) if vals else None), vals


def d_for_hidden(split_paths: list[Path], hidden: int, stat: str, crossings: int | None) -> float | None:
    """d in seconds for this hidden size: median over files, linear interpolation in size."""
    if not split_paths:
        return None
    ds = []
    for p in split_paths:
        js = common.read_json(p)
        sizes = sorted((int(h), e) for h, e in js["sizes"].items())
        hs = np.array([h for h, _ in sizes], dtype=float)
        rt = np.array([e["round_trip"]["summary_us"][stat] for _, e in sizes])
        k = crossings if crossings is not None else js.get("crossings", 2)
        ds.append(k * float(np.interp(hidden, hs, rt)) / 2 * 1e-6)
    return float(np.median(ds))


def results_rows(paths: list[Path], phase: str) -> list[dict]:
    rows = [r for r in common.read_jsonl(paths) if r.get("phase") == phase]
    return rows


def t_of(r: dict) -> float:
    return float(r["t_token_s_mean"])


# --------------------------------------------------------------------------- fitting
def is_full(ngl: int, n_layer: int) -> bool:
    return int(ngl) >= n_layer + 1


def design(rows: list[dict], bytes_dir: Path, include_kv: bool, c_mode: str):
    X, y, meta = [], [], []
    for r in rows:
        b = load_bytes(r["model_key"], bytes_dir)
        nl = b["hparams"]["n_layer"]
        ngl = int(r["plan"]["ngl"])
        if not (ngl == 0 or is_full(ngl, nl)):
            continue  # only fully resident configurations calibrate the model
        bg, bc, _ = B_for(b, ngl, include_kv)
        if c_mode == "single":
            X.append([bg, bc, 1.0])
        else:
            X.append([bg, bc, 1.0 if ngl == 0 else 0.0, 0.0 if ngl == 0 else 1.0])
        y.append(t_of(r))
        meta.append({"model": r["model_key"], "exe": r["plan"]["exe"], "ngl": ngl,
                     "session": r.get("session"), "t": t_of(r)})
    return np.array(X), np.array(y), meta


def weights(y: np.ndarray, loss: str) -> np.ndarray:
    return 1.0 / y if loss == "relative" else np.ones_like(y)


def fit_free(X, y, loss):
    w = weights(y, loss)
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return coef


def fit_fixed(X, y, inv_bw_gpu, inv_bw_cpu, loss):
    """Fit only the intercept column(s) with the bandwidth terms fixed."""
    w = weights(y, loss)
    resid = y - X[:, 0] * inv_bw_gpu - X[:, 1] * inv_bw_cpu
    C = X[:, 2:]
    cc, *_ = np.linalg.lstsq(C * w[:, None], resid * w, rcond=None)
    return np.concatenate([[inv_bw_gpu, inv_bw_cpu], cc])


def params_dict(coef, c_mode) -> dict:
    a, b = coef[0], coef[1]
    d = {"inv_bw_gpu_s_per_byte": a, "inv_bw_cpu_s_per_byte": b,
         "bw_gpu_gbs": (1 / a / 1e9) if a > 0 else None,
         "bw_cpu_gbs": (1 / b / 1e9) if b > 0 else None}
    if c_mode == "single":
        d["c_s"] = coef[2]
    else:
        d["c_cpu_s"], d["c_gpu_s"] = coef[2], coef[3]
    return d


def c_at(p: dict, c_mode: str, f_units: float) -> float:
    if c_mode == "single":
        return p["c_s"]
    return p["c_cpu_s"] + (p["c_gpu_s"] - p["c_cpu_s"]) * f_units


def t_m1(p: dict, c_mode: str, bg: float, bc: float, f_units: float) -> float:
    return bg * p["inv_bw_gpu_s_per_byte"] + bc * p["inv_bw_cpu_s_per_byte"] + c_at(p, c_mode, f_units)


def fit_report(X, y, meta, coef, c_mode) -> list[dict]:
    pred = X @ coef
    return [{**m, "t_pred": float(tp), "err_pct": 100 * (tp - m["t"]) / m["t"]}
            for m, tp in zip(meta, pred)]


# --------------------------------------------------------------------------- fit command
def cmd_fit(a) -> int:
    res_paths = expand(a.results)
    rows = [r for r in results_rows(res_paths, "calibration") if r.get("status") == "ok"]
    if not rows:
        print("no ok calibration runs found", file=sys.stderr)
        return 1
    X, y, meta = design(rows, a.bytes_dir, a.include_kv, a.c_mode)
    if len(y) < X.shape[1]:
        print(f"only {len(y)} fully resident calibration runs; need >= {X.shape[1]}", file=sys.stderr)
        return 1

    bwg, bwg_src = bw_value(expand(a.bw_gpu))
    bwc, bwc_src = bw_value(expand(a.bw_cpu))
    sets = {}
    coef_free = fit_free(X, y, a.loss)
    sets["free"] = {"params": params_dict(coef_free, a.c_mode),
                    "calibration_fit": fit_report(X, y, meta, coef_free, a.c_mode)}
    if bwg and bwc:
        coef_fix = fit_fixed(X, y, 1 / (bwg * 1e9), 1 / (bwc * 1e9), a.loss)
        sets["fixed"] = {"params": params_dict(coef_fix, a.c_mode),
                         "calibration_fit": fit_report(X, y, meta, coef_fix, a.c_mode)}
    else:
        print("warning: micro-benchmark bandwidths missing; 'fixed' set skipped", file=sys.stderr)
    for name, s in sets.items():
        errs = [abs(e["err_pct"]) for e in s["calibration_fit"]]
        s["calibration_mape_pct"] = float(np.mean(errs))
        p = s["params"]
        print(f"[{name}] BW_gpu {p['bw_gpu_gbs']} GB/s, BW_cpu {p['bw_cpu_gbs']} GB/s, "
              + (f"c {p['c_s'] * 1e3:.3f} ms" if a.c_mode == "single"
                 else f"c_cpu {p['c_cpu_s'] * 1e3:.3f} ms, c_gpu {p['c_gpu_s'] * 1e3:.3f} ms")
              + f", calibration MAPE {s['calibration_mape_pct']:.2f}%")

    split_paths = expand(a.split)
    models_out = {}
    for mk in a.test_models.split(","):
        b = load_bytes(mk, a.bytes_dir)
        nl = b["hparams"]["n_layer"]
        n_total = nl + 1
        d = d_for_hidden(split_paths, b["hparams"]["n_embd"], a.d_stat, a.crossings)
        if d is None:
            print(f"warning: no split_overhead file; M2 = M1 for {mk}", file=sys.stderr)
        rows_out = []
        for ngl in range(n_total + 1):
            bg, bc, row = B_for(b, ngl, a.include_kv)
            f = min(ngl, n_total) / n_total
            split = 0 < ngl < n_total
            out = {"model": mk, "ngl": ngl, "n_layers_gpu": row["n_layers_gpu"],
                   "output_on_gpu": row["output_on_gpu"], "f_units": f, "split": split,
                   "B_gpu": bg, "B_cpu": bc, "vram_est_mib": row["vram_est_mib"],
                   "vram_label": row["vram_label"], "d_s": d or 0.0}
            for name, s in sets.items():
                t1 = t_m1(s["params"], a.c_mode, bg, bc, f)
                out[f"t_M1_{name}"] = t1
                out[f"t_M2_{name}"] = t1 + (d or 0.0) * split
            rows_out.append(out)
        # linear baseline on predicted endpoints of the primary M1
        prim = f"t_M1_{a.primary}" if a.primary in sets else "t_M1_free"
        s0, s1 = 1 / rows_out[0][prim], 1 / rows_out[n_total][prim]
        for r in rows_out:
            r["t_LIN_pred"] = 1 / (s0 + (s1 - s0) * r["f_units"])
            for k in [k for k in r if k.startswith("t_")]:
                r["ts_" + k[2:]] = 1 / r[k]
        models_out[mk] = rows_out
        stem = "predictions" if a.name == "predictions_committed.json" else Path(a.name).stem
        csv_path = a.out / f"{stem}_{mk}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"  {mk}: d = {(d or 0) * 1e6:.1f} us, wrote {csv_path.name}")

    inputs = res_paths + expand(a.bw_gpu) + expand(a.bw_cpu) + split_paths + \
        [a.bytes_dir / f"bytes_{m}.json" for m in a.test_models.split(",")] + \
        sorted({a.bytes_dir / f"bytes_{m['model']}.json" for m in meta})
    committed = {
        "kind": "predictions",
        "created": common.now_iso(),
        "repo_commit": common.git_commit(),
        "settings": {"c_mode": a.c_mode, "loss": a.loss, "include_kv": a.include_kv,
                     "primary": a.primary, "d_stat": a.d_stat, "crossings": a.crossings},
        "microbench": {"bw_gpu_gbs": bwg, "bw_gpu_sources": bwg_src,
                       "bw_cpu_gbs": bwc, "bw_cpu_sources": bwc_src},
        "parameter_sets": sets,
        "inputs_sha256": {p.as_posix(): common.sha256_file(p) for p in inputs if p.exists()},
        "predictions": models_out,
    }
    out_json = a.out / a.name
    common.write_json(out_json, committed)
    print(f"wrote {out_json}")
    return 0


# --------------------------------------------------------------------------- evaluate
def cmd_evaluate(a) -> int:
    pred = common.read_json(a.predictions)
    rows = results_rows(expand(a.results), "test")
    if not rows:
        print("no test runs found", file=sys.stderr)
        return 1
    by_cfg: dict[tuple, list[dict]] = {}
    for r in rows:
        by_cfg.setdefault((r["model_key"], int(r["plan"]["ngl"])), []).append(r)

    residuals, summary = [], {}
    for mk, prow in pred["predictions"].items():
        n_total = len(prow) - 1
        meas = {}
        for ngl in range(n_total + 1):
            runs = by_cfg.get((mk, ngl), [])
            ok = [t_of(r) for r in runs if r["status"] == "ok"]
            meas[ngl] = {"n_runs": len(runs), "n_ok": len(ok),
                         "statuses": sorted({r["status"] for r in runs}),
                         "t_meas": float(np.median(ok)) if ok else None}
        # linear baseline from measured endpoints, where both endpoints exist
        e0, e1 = meas[0]["t_meas"], meas[n_total]["t_meas"]
        for ngl, p in enumerate(prow):
            m = meas[ngl]
            line = {"model": mk, "ngl": ngl, "split": p["split"], "vram_label": p["vram_label"],
                    "statuses": "|".join(m["statuses"]), "n_ok": m["n_ok"], "t_meas": m["t_meas"]}
            preds = {k: p.get(f"t_{k}") for k in METHODS}
            preds["LIN_meas"] = (1 / (1 / e0 + (1 / e1 - 1 / e0) * p["f_units"])
                                 if e0 and e1 else None)
            for k, tp in preds.items():
                line[f"t_{k}"] = tp
                line[f"err_pct_{k}"] = (100 * (tp - m["t_meas"]) / m["t_meas"]
                                        if tp is not None and m["t_meas"] else None)
            line["oom"] = "oom" in m["statuses"]
            residuals.append(line)

    def metrics(lines, k):
        errs = [abs(l[f"err_pct_{k}"]) for l in lines if l.get(f"err_pct_{k}") is not None]
        return {"n": len(errs), "mape_pct": float(np.mean(errs)) if errs else None,
                "max_abs_pct": float(np.max(errs)) if errs else None}

    methods = METHODS + ["LIN_meas"]
    for mk in pred["predictions"]:
        lines = [l for l in residuals if l["model"] == mk]
        summary[mk] = {
            "all": {k: metrics(lines, k) for k in methods},
            "split_only": {k: metrics([l for l in lines if l["split"]], k) for k in methods},
        }
    summary["overall_split_only"] = {k: metrics([l for l in residuals if l["split"]], k)
                                     for k in methods}
    # fits label versus what happened (physical limit check)
    conf: dict[str, dict[str, int]] = {}
    for l in residuals:
        outcome = "oom" if l["oom"] else ("ok" if l["n_ok"] else "not_run")
        conf.setdefault(l["vram_label"], {}).setdefault(outcome, 0)
        conf[l["vram_label"]][outcome] += 1
    out = {"kind": "evaluation", "created": common.now_iso(), "repo_commit": common.git_commit(),
           "predictions_file": Path(a.predictions).as_posix(),
           "predictions_sha256": common.sha256_file(a.predictions),
           "metrics": summary, "vram_label_vs_outcome": conf}
    stamp = common.stamp()
    common.write_json(a.out / f"evaluation_{stamp}.json", out)
    with (a.out / f"residuals_{stamp}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(residuals[0].keys()))
        w.writeheader()
        w.writerows(residuals)
    for mk, s in summary.items():
        if mk.startswith("overall"):
            continue
        print(mk, {k: (round(v["mape_pct"], 2) if v["mape_pct"] is not None else None)
                   for k, v in s["split_only"].items()})
    print("fits label vs outcome:", conf)
    print(f"wrote evaluation_{stamp}.json and residuals_{stamp}.csv in {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="calibrate and write predictions")
    f.add_argument("--results", nargs="+", default=[str(common.DATA_RAW / "*" / "results.jsonl")])
    f.add_argument("--bytes-dir", type=Path, default=common.DATA_PROCESSED)
    f.add_argument("--bw-gpu", nargs="*", default=[str(common.DATA_RAW / "bw_gpu_*.json")])
    f.add_argument("--bw-cpu", nargs="*", default=[str(common.DATA_RAW / "bw_cpu_6cpu_*.json")])
    f.add_argument("--split", nargs="*", default=[str(common.DATA_RAW / "split_overhead_*.json")])
    f.add_argument("--test-models", default=",".join(TEST_MODELS))
    f.add_argument("--c-mode", choices=["single", "per_device"], default="single")
    f.add_argument("--loss", choices=["relative", "absolute"], default="relative")
    f.add_argument("--include-kv", action="store_true", help="add KV-cache reads to B_gpu/B_cpu")
    f.add_argument("--primary", choices=["free", "fixed"], default="free",
                   help="parameter set whose endpoints feed the linear baseline")
    f.add_argument("--d-stat", choices=["mean", "median"], default="mean")
    f.add_argument("--crossings", type=int, default=None,
                   help="override the crossing count stored by split_overhead.py")
    f.add_argument("--out", type=Path, default=common.DATA_PROCESSED)
    f.add_argument("--name", default="predictions_committed.json")
    f.set_defaults(fn=cmd_fit)

    e = sub.add_parser("evaluate", help="compare committed predictions with test runs")
    e.add_argument("--predictions", type=Path, default=common.DATA_PROCESSED / "predictions_committed.json")
    e.add_argument("--results", nargs="+", default=[str(common.DATA_RAW / "*" / "results.jsonl")])
    e.add_argument("--out", type=Path, default=common.DATA_PROCESSED)
    e.set_defaults(fn=cmd_evaluate)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
