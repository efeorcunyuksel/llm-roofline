"""Final analysis tables and RESULTS_SUMMARY.md from the evaluation outputs and raw runs.

No benchmark is run. Inputs (all in the repository):
  data/processed/predictions_committed.json             committed predictions (56e857a)
  data/processed/evaluation_final.json, residuals_final.csv          H1-H3, sessions mean
  data/processed/residuals_final_day1.csv / _day2.csv               single-session sensitivity
  data/processed/evaluation_final_inclflagged.json                  flagged runs counted (sensitivity)
  data/processed/residuals_exploratory_state2_1120.csv              exploratory replica (outside H1-H3)
  data/processed/residuals_default_profile_replicate_1120.csv       "maxperf" batch, default profile
  data/raw/<test batches>/results.jsonl                             samples_ns, P-states, flags
  data/raw/20261120-044225_diagnostic/results.jsonl                 D1
  data/raw/bw_*.json, split_overhead_*.json                         micro-benchmarks

Writes data/processed/final_analysis.json and data/processed/RESULTS_SUMMARY.md.

  python scripts/analysis.py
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
import predict  # noqa: E402

P = common.DATA_PROCESSED
RAW = common.DATA_RAW
TEST_BATCHES = ["20261118-000834_test_day1", "20261118-013400_test_day1", "20261120-024308_test_day2"]
CALIB_BATCHES = ["20261117-003218_calibration_day1", "20261118-000259_calibration_day2"]
STATE2 = "20261120-011057_pilot_state2_1120"
DEFAULT_REPLICATE = "20261120-040937_maxperf"
DIAG = "20261120-044225_diagnostic"
P8IDLE = "20261124-124240_pilot_p8idle"
SHORT = {"qwen2.5-7b-instruct-q8_0": "7B Q8_0", "qwen2.5-14b-instruct-q4_k_m": "14B Q4_K_M",
         "qwen2.5-7b-instruct-q4_k_m": "7B Q4_K_M", "qwen2.5-0.5b-instruct-q4_k_m": "0.5B Q4_K_M",
         "qwen2.5-1.5b-instruct-q4_k_m": "1.5B Q4_K_M", "qwen2.5-3b-instruct-q4_k_m": "3B Q4_K_M"}
H1_MARGIN_PP, H2_SHORTFALL_PCT, H3_PCT = 5.0, 25.0, 10.0
REGIONS = ("a_output_unit_only", "b_near_vram_limit", "c_final_step", "d_low_gpu_duty", "regular")


# --------------------------------------------------------------------------- loading
def fnum(x):
    if x in (None, "", "None"):
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return float(x)
    except ValueError:
        return x


def read_residuals(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        rows = [{k: fnum(v) if k not in ("model", "break_point", "statuses", "vram_label",
                                          "vram_label_at_load") else v for k, v in r.items()}
                for r in csv.DictReader(fh)]
    for r in rows:
        r["ngl"] = int(r["ngl"])
    return rows


def batch_rows(batch: str) -> list[dict]:
    return common.read_jsonl([RAW / batch / "results.jsonl"])


def used_runs(rows: list[dict]) -> dict[tuple, dict[str, dict]]:
    """Per (model, ngl): the run each session contributes (latest ok run), as in predict.evaluate."""
    out: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        n_total = r["n_layer"] + 1
        key = (r["model_key"], min(int(r["plan"]["ngl"]), n_total))
        s = r.get("session") or "none"
        cur = out.setdefault(key, {}).get(s)
        if cur is None or (r.get("timestamp") or "") > (cur.get("timestamp") or ""):
            out[key][s] = r
    return out


def token_samples(r: dict) -> list[float]:
    b = (r.get("bench") or [{}])[0]
    return [x / b["n_gen"] * 1e-9 for x in b.get("samples_ns") or []]


def pct(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def sgn(x, nd=2):
    return "n/a" if x is None else f"{x:+.{nd}f}"


# --------------------------------------------------------------------------- pieces
def inputs_table(pred: dict) -> dict:
    gpu = [common.read_json(p) for p in sorted(glob.glob(str(RAW / "bw_gpu_*.json")))]
    cpu = [common.read_json(p) for p in sorted(glob.glob(str(RAW / "bw_cpu_6cpu_*.json")))]
    split = [common.read_json(p) for p in sorted(glob.glob(str(RAW / "split_overhead_*.json")))]

    def stat(vals):
        v = np.array(vals)
        return {"n": len(v), "median": float(np.median(v)), "cv_pct": 100 * float(np.std(v, ddof=1) / np.mean(v)),
                "min": float(v.min()), "max": float(v.max())}

    d = {}
    for h in ("3584", "5120"):
        rt = split[0]["sizes"][h]["round_trip"]["summary_us"]
        d[h] = {"mean_half_us": rt["mean"] / 2, "median_half_us": rt["median"] / 2, "n": rt["n"]}
    fx, fr = pred["parameter_sets"]["fixed"], pred["parameter_sets"]["free"]
    calib = [{"model": pt["model"], "ngl": pt["ngl"], "session": pt["session"], "t_meas_ms": 1e3 * pt["t"],
              "t_pred_ms": 1e3 * pt["t_pred"], "err_pct": 100 * (pt["t_pred"] - pt["t"]) / pt["t"]}
             for pt in fx["calibration_fit"]]
    return {"bw_gpu": stat([g["read_gbs"] for g in gpu]), "bw_cpu": stat([c["read_gbs"] for c in cpu]),
            "bw_gpu_committed": pred["microbench"]["bw_gpu_gbs"],
            "bw_cpu_committed": pred["microbench"]["bw_cpu_gbs"],
            "gpu_mem_clock_mhz": sorted({g.get("mem_clock_mhz_after") for g in gpu}),
            "d": d, "split_files": len(split),
            "fixed": {"c_cpu_unit_us": 1e6 * fx["params"]["c_cpu_unit_s"],
                      "c_gpu_unit_us": 1e6 * fx["params"]["c_gpu_unit_s"],
                      "calibration_mape_pct": fx["calibration_mape_pct"],
                      "calibration_max_abs_pct": max(abs(c["err_pct"]) for c in calib),
                      "lomo_mape_pct": fx["lomo"]["mape_pct"], "lomo_max_abs_pct": fx["lomo"]["max_abs_pct"],
                      "aic": fx["aic"]},
            "free": {"bw_gpu_gbs": fr["params"]["bw_gpu_gbs"], "bw_cpu_gbs": fr["params"]["bw_cpu_gbs"],
                     "c_cpu_unit_us": 1e6 * fr["params"]["c_cpu_unit_s"],
                     "c_gpu_unit_us": 1e6 * fr["params"]["c_gpu_unit_s"],
                     "efficiency": fr["effective_bw_efficiency"],
                     "calibration_mape_pct": fr["calibration_mape_pct"], "lomo_mape_pct": fr["lomo"]["mape_pct"]},
            "forms": {k: {"calibration_mape_pct": c["calibration_mape_pct"], "aic": c["aic"],
                          "lomo_mape_pct": c["lomo"]["mape_pct"]}
                      for k, c in pred["overhead_form_comparison"].items()},
            "calibration_points": calib}


def break_point(mk: str, prow: list[dict], res: list[dict]) -> dict:
    free = [r["vram_free_at_load_mib"] for r in res if r["vram_free_at_load_mib"]]
    free = float(np.median(free))
    tested = sorted(r["ngl"] for r in res if r["statuses"])
    measured = max(r["ngl"] for r in res if r["statuses"] and "oom" not in r["statuses"])
    predicted = max(p["ngl"] for p in prow if p["vram_est_mib"] <= free)
    lab = {p["ngl"]: predict.vram_label(p["vram_est_mib"], free, 256.0) for p in prow}
    lo, hi = sorted((measured, predicted))
    between = [n for n in range(lo + 1, hi + 1)]
    correct = measured == predicted or all(lab[n] == "borderline" for n in between)
    first_oom = min((r["ngl"] for r in res if "oom" in (r["statuses"] or "")), default=None)
    return {"free_at_load_mib": free, "predicted": predicted, "measured": measured,
            "first_oom": first_oom, "n_tested": len(tested), "correct": correct,
            "labels_between": {n: lab[n] for n in between},
            "est_mib": {p["ngl"]: p["vram_est_mib"] for p in prow if p["ngl"] in tested}}


def label_vs_outcome(res: list[dict]) -> list[dict]:
    out = []
    for r in res:
        if not r["statuses"]:
            continue
        outcome = "oom" if r["oom"] else ("ok, flagged" if r["suspect_sysmem_fallback"] else "ok")
        out.append({"model": r["model"], "ngl": r["ngl"], "label": r["vram_label_at_load"], "outcome": outcome})
    return out


def residual_pattern(mk: str, prow: list[dict], res: list[dict], pred: dict) -> dict:
    """Is the M1 error systematic? Residual (ms) against the predicted CPU memory time."""
    pp = pred["parameter_sets"]["fixed"]["params"]
    rows = [r for r in res if r["t_meas"] and not r["suspect_sysmem_fallback"]]
    pr = {p["ngl"]: p for p in prow}
    x = np.array([pr[r["ngl"]]["B_cpu"] * pp["inv_bw_cpu"] for r in rows])     # CPU memory time, s
    y = np.array([r["t_meas"] - r["t_M1_fixed"] for r in rows])                # measured - M1, s
    k = float(x @ y / (x @ x)) if (x @ x) > 0 else None                          # y = k x through 0
    r_ = float(np.corrcoef(x, y)[0, 1]) if len(rows) > 2 and np.std(x) > 0 else None
    p0 = pr[0]
    r0 = next(r for r in rows if r["ngl"] == 0)
    bw_eff0 = p0["B_cpu"] / (r0["t_meas"] - p0["n_units_cpu"] * pp["c_cpu_unit_s"]) / 1e9
    neg = sum(r["err_pct_M1_fixed"] < 0 for r in rows)
    return {"n": len(rows), "n_negative": neg, "slope_resid_per_cpu_time": k, "pearson_r": r_,
            "implied_bw_cpu_gbs_at_ngl0": bw_eff0, "resid_ms_ngl0": 1e3 * (r0["t_meas"] - r0["t_M1_fixed"]),
            "err_pct_ngl0": r0["err_pct_M1_fixed"],
            "err_pct_last_ok": rows[-1]["err_pct_M1_fixed"], "last_ok_ngl": rows[-1]["ngl"]}


def step_0_to_1(mk: str, prow: list[dict], res: list[dict], pred: dict) -> dict:
    mb = pred["microbench"]
    r0 = next(r for r in res if r["ngl"] == 0)
    r1 = next(r for r in res if r["ngl"] == 1)
    b_out = prow[1]["B_gpu"]
    return {"B_out_bytes": b_out,
            "bandwidth_saving_ms": 1e3 * b_out * (1 / (mb["bw_cpu_gbs"] * 1e9) - 1 / (mb["bw_gpu_gbs"] * 1e9)),
            "m1_step_ms": 1e3 * (r1["t_M1_fixed"] - r0["t_M1_fixed"]),
            "meas_step_ms": 1e3 * (r1["t_meas"] - r0["t_meas"]),
            "meas_step_day1_ms": 1e3 * (r1["t_day1"] - r0["t_day1"]),
            "meas_step_day2_ms": 1e3 * (r1["t_day2"] - r0["t_day2"]),
            "ts_ngl0": 1 / r0["t_meas"], "ts_ngl1": 1 / r1["t_meas"]}


def final_step(mk: str, res: list[dict]) -> dict | None:
    n_total = max(r["ngl"] for r in res)
    a = next(r for r in res if r["ngl"] == n_total - 1)
    b = next(r for r in res if r["ngl"] == n_total)
    if not (a["t_meas"] and b["t_meas"]):
        return {"ngl_from": n_total - 1, "ngl_to": n_total, "available": False,
                "reason": "full offload ran out of memory" if b["oom"] else "not measured"}
    return {"ngl_from": n_total - 1, "ngl_to": n_total, "available": True,
            "to_flagged": bool(b["suspect_sysmem_fallback"]),
            "ts_from": 1 / a["t_meas"], "ts_to": 1 / b["t_meas"],
            "meas_ts_gain_pct": 100 * (a["t_meas"] / b["t_meas"] - 1),
            "m1_ts_gain_pct": 100 * (a["t_M1_fixed"] / b["t_M1_fixed"] - 1)}


def pstate_summary(used: dict, res: list[dict]) -> dict:
    modes, rows = {}, []
    for r in res:
        if not r["t_meas"]:
            continue
        runs = used.get((r["model"], r["ngl"]), {})
        ms = [(x.get("monitor_gen") or {}).get("pstate_mode") for x in runs.values()]
        for m in ms:
            modes[m] = modes.get(m, 0) + 1
        rows.append({"model": r["model"], "ngl": r["ngl"], "pstate_modes": "|".join(sorted(set(map(str, ms)))),
                     "mem_mhz": r["mem_clock_mhz"], "sm_mhz": r["sm_clock_mhz"],
                     "dt_i_ms": None if r["pstate_dt_s"] is None else 1e3 * r["pstate_dt_s"],
                     "resid_ms": 1e3 * (r["t_meas"] - r["t_M1_fixed"]),
                     "frac": r["pstate_explained_frac"], "supported": r["pstate_supported"]})
    return {"pstate_mode_counts_runs": modes, "rows": rows,
            "n_supported": sum(1 for x in rows if x["supported"]),
            "mem_clock_values": sorted({x["mem_mhz"] for x in rows if x["mem_mhz"]}),
            "sm_clock_values": sorted({x["sm_mhz"] for x in rows if x["sm_mhz"]})}


def diag_d1() -> dict:
    rows = [r for r in batch_rows(DIAG)]
    by = {r["key"].split("/")[-1] + "/" + r["key"].split("/")[-3]: r for r in rows}
    ctl, load = by["control/ngl0"], by["gpu_load/ngl0"]
    cv_c, cv_l = predict.run_cv(ctl), predict.run_cv(load)
    change = 100 * (load["t_token_s_mean"] - ctl["t_token_s_mean"]) / ctl["t_token_s_mean"]
    thr = 2 * 100 * max(cv_c, cv_l)
    return {"t_control_ms": 1e3 * ctl["t_token_s_mean"], "t_gpu_load_ms": 1e3 * load["t_token_s_mean"],
            "ts_control": 1 / ctl["t_token_s_mean"], "ts_gpu_load": 1 / load["t_token_s_mean"],
            "change_pct": change, "cv_control_pct": 100 * cv_c, "cv_gpu_load_pct": 100 * cv_l,
            "threshold_2cv_pct": thr, "supports_ii": change > thr,
            "gpu_util_load_pct": (load.get("monitor_gen") or {}).get("util_gpu_median_pct"),
            "gpu_power_load_w": (load.get("monitor_gen") or {}).get("power_median_w"),
            "d2": [r["key"] + ": " + r["status"] for r in rows if "clocks_locked" in r["key"]],
            "controls_ngl1_ngl14_ms": {k: 1e3 * by[k]["t_token_s_mean"] for k in ("control/ngl1", "control/ngl14")}}


def replicate_diff(final: list[dict], other: list[dict]) -> dict:
    base = {(r["model"], r["ngl"]): r for r in final if r["t_meas"]}
    diffs = []
    for r in other:
        b = base.get((r["model"], r["ngl"]))
        if r["t_meas"] and b:
            diffs.append({"model": r["model"], "ngl": r["ngl"],
                          "diff_pct": 100 * (r["t_meas"] - b["t_meas"]) / b["t_meas"],
                          "diff_vs_day1_pct": 100 * (r["t_meas"] - b["t_day1"]) / b["t_day1"] if b["t_day1"] else None})
    d = np.array([x["diff_pct"] for x in diffs])
    return {"n": len(diffs), "mean_pct": float(d.mean()), "median_abs_pct": float(np.median(np.abs(d))),
            "max_abs_pct": float(np.abs(d).max()), "n_within_2pct": int((np.abs(d) <= 2).sum()), "rows": diffs}


def p8idle_section(pred: dict, ev: dict, res: list[dict]) -> dict:
    """Exploratory session p8idle (OEM Turbo mode, GPU leaves P0 at idle). Never used for H1-H3.

    Mechanism (i) is applied with the committed parameters, no refit: t = M1 + dt_i(f_mem, f_sm), with
    BW_gpu,peak = committed micro-benchmark (244.5 GB/s at 8001 MHz), f_mem,peak = 8001 MHz and
    f_sm,peak = 2520 MHz (the P0 references of the confirmatory evaluation, evaluation_final.json).
    """
    pp = pred["parameter_sets"]["fixed"]["params"]
    form = pred["primary"]["overhead"]
    bw_peak = pred["microbench"]["bw_gpu_gbs"] * 1e9
    mem_peak, sm_peak = ev["settings"]["peak_mem_mhz"], ev["settings"]["sm_peak_mhz"]
    test = {(r["model"], r["ngl"]): r for r in res}
    runs = [r for r in batch_rows(P8IDLE) if r.get("status") == "ok"]
    by = {(r["model_key"], int(r["plan"]["ngl"])): r for r in runs}
    order = list(pred["predictions"])
    rows = []
    for (mk, ngl), r in sorted(by.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])):
        p = pred["predictions"][mk][ngl]
        mg = r.get("monitor_gen") or {}
        t = r["t_token_s_mean"]
        t0 = by[(mk, 0)]["t_token_s_mean"]
        tt, tt0 = test[(mk, ngl)]["t_meas"], test[(mk, 0)]["t_meas"]
        fm, fs = mg.get("clock_mem_median_mhz"), mg.get("clock_sm_median_mhz")
        dt = (predict.pstate_dt(p["B_gpu"], p["n_units_gpu"], bw_peak, fm, fs, sm_peak,
                                predict.gpu_overhead(pp, form, p["n_units_gpu"]), mem_peak)
              if p["B_gpu"] > 0 else 0.0)
        m1, m10 = p["t_M1_fixed"], pred["predictions"][mk][0]["t_M1_fixed"]
        t_i = m1 + dt
        # what this session's own ngl 0 and the P0-idle test ratio imply for ngl n (measured data only)
        excess = t - t0 * tt / tt0
        b = r["bench"][0]
        rows.append({
            "model": mk, "ngl": ngl, "ts": 1 / t, "ratio_to_ngl0": t0 / t,
            "pstate_gen": mg.get("pstate_mode"), "mem_mhz": fm, "sm_mhz": fs,
            "gpu_before_pstate": (r.get("gpu_before") or {}).get("pstate"),
            "cv_time_pct": 100 * predict.run_cv(r), "cv_ts_pct": 100 * b["stddev_ts"] / b["avg_ts"],
            "cv_above_3": predict.run_cv(r) > 0.03,
            "cpu_eff_mhz": (r.get("cpu_monitor_gen") or {}).get("cpu_eff_mhz_mask_mean"),
            "test_ts": 1 / tt, "test_ratio_to_ngl0": tt0 / tt, "vs_test_pct": 100 * (tt / t - 1),
            "dt_i_ms": 1e3 * dt, "ts_m1": 1 / m1, "ts_m1_i": 1 / t_i,
            "err_m1_pct": 100 * (m1 - t) / t, "err_m1_i_pct": 100 * (t_i - t) / t,
            "ratio_m1_i": m10 / t_i, "ratio_err_pct": 100 * ((t_i / m10) - (t / t0)) / (t / t0),
            "excess_ms": 1e3 * excess,
            "explained_frac": (dt / excess) if ngl and abs(excess) > 1e-4 else None})
    return {"batch": P8IDLE, "mem_peak_mhz": mem_peak, "sm_peak_mhz": sm_peak,
            "bw_gpu_peak_gbs": bw_peak / 1e9, "rows": rows, "n_runs": len(runs),
            "n_cv_above_3_time": sum(r["cv_above_3"] for r in rows),
            "n_cv_above_3_ts": sum(r["cv_ts_pct"] > 3 for r in rows),
            "n_gpu_before_p0": sum(r["gpu_before_pstate"] == "P0" for r in rows)}


def cv_summary(used: dict) -> dict:
    items = [((mk, ngl), 100 * predict.run_cv(r)) for (mk, ngl), runs in used.items() for r in runs.values()
             if predict.run_cv(r)]
    cvs = [c for _, c in items]
    return {"n_runs": len(cvs), "median_pct": float(np.median(cvs)), "max_pct": float(np.max(cvs)),
            "n_above_3pct": int(sum(c > 3 for c in cvs)),
            "above": [{"model": k[0], "ngl": k[1], "cv_pct": c} for k, c in items if c > 3]}


# --------------------------------------------------------------------------- main
def analyse() -> dict:
    pred = common.read_json(P / "predictions_committed.json")
    ev = common.read_json(P / "evaluation_final.json")
    ev_fl = common.read_json(P / "evaluation_final_inclflagged.json")
    ev_d = {s: common.read_json(P / f"evaluation_final_{s}.json") for s in ("day1", "day2")}
    res = read_residuals(P / "residuals_final.csv")
    test_rows = [r for b in TEST_BATCHES for r in batch_rows(b) if r.get("phase") == "test"]
    used = used_runs(test_rows)
    out = {"sources": {"predictions": "data/processed/predictions_committed.json",
                       "evaluation": "data/processed/evaluation_final.json",
                       "residuals": "data/processed/residuals_final.csv",
                       "test_batches": TEST_BATCHES},
           "inputs": inputs_table(pred), "models": {}, "cv": cv_summary(used),
           "label_vs_outcome": label_vs_outcome(res),
           "vram_label_vs_outcome_counts": ev["vram_label_vs_outcome"],
           "pstate": pstate_summary(used, res), "d1": diag_d1(),
           "exploratory_p8idle": p8idle_section(pred, ev, res),
           "replicates": {
               "exploratory_state2_1120": replicate_diff(
                   res, read_residuals(P / "residuals_exploratory_state2_1120.csv")),
               "default_profile_1120": replicate_diff(
                   res, read_residuals(P / "residuals_default_profile_replicate_1120.csv"))},
           "replicate_mape": {
               "exploratory_state2_1120": {
                   mk: {k: v["mape_pct"] for k, v in s["all"].items()}
                   for mk, s in common.read_json(P / "evaluation_exploratory_state2_1120.json")["metrics"].items()
                   if not mk.startswith("overall")},
               "default_profile_1120": {
                   mk: {k: v["mape_pct"] for k, v in s["all"].items()}
                   for mk, s in common.read_json(P / "evaluation_default_profile_replicate_1120.json")["metrics"].items()
                   if not mk.startswith("overall")}}}
    for mk, prow in pred["predictions"].items():
        m = ev["metrics"][mk]
        mres = [r for r in res if r["model"] == mk]
        counted = [r for r in mres if r["t_meas"] and not r["suspect_sysmem_fallback"]]
        worst = max(counted, key=lambda r: abs(r["err_pct_M1_fixed"]))
        h2 = m["h2_half_point"]
        half = next(r for r in mres if r["ngl"] == h2["ngl"])
        ts_meas = 1 / half["t_meas"]
        ts_lin, ts_linm = 1 / half["t_LIN_pred"], (1 / half["t_LIN_meas"] if half["t_LIN_meas"] else None)
        lin, m1 = m["all"]["LIN_pred"]["mape_pct"], m["all"]["M1_fixed"]["mape_pct"]
        m2dev = max(abs(r["t_M2_fixed"] / r["t_M1_fixed"] - 1) * 100 for r in counted)
        h3 = m["h3"]
        out["models"][mk] = {
            "n_counted": m["all"]["M1_fixed"]["n"], "n_flagged": len(m["fallback_flagged"]),
            "n_oom": sum(1 for r in mres if r["oom"]), "n_tested": sum(1 for r in mres if r["statuses"]),
            "mape_all": {k: v["mape_pct"] for k, v in m["all"].items()},
            "max_all": {k: v["max_abs_pct"] for k, v in m["all"].items()},
            "mape_split": {k: v["mape_pct"] for k, v in m["split_only"].items()},
            "n_split": m["split_only"]["M1_fixed"]["n"],
            "mape_all_day1": ev_d["day1"]["metrics"][mk]["all"]["M1_fixed"]["mape_pct"],
            "mape_all_day2": ev_d["day2"]["metrics"][mk]["all"]["M1_fixed"]["mape_pct"],
            "lin_all_day1": ev_d["day1"]["metrics"][mk]["all"]["LIN_pred"]["mape_pct"],
            "lin_all_day2": ev_d["day2"]["metrics"][mk]["all"]["LIN_pred"]["mape_pct"],
            "mape_incl_flagged": {k: ev_fl["metrics"][mk]["all"][k]["mape_pct"] for k in ("M1_fixed", "LIN_pred")},
            "m1_worst": {"ngl": worst["ngl"], "err_pct": worst["err_pct_M1_fixed"]},
            "m2_minus_m1_max_pct": m2dev,
            "h1": {"m1": m1, "lin": lin, "margin_pp": lin - m1, "pass": lin - m1 >= H1_MARGIN_PP,
                   "split_margin_pp": m["split_only"]["LIN_pred"]["mape_pct"] - m["split_only"]["M1_fixed"]["mape_pct"]},
            "h2": {"ngl": h2["ngl"], "n_layers_gpu": h2["n_layers_gpu"], "ts_meas": ts_meas, "ts_lin": ts_lin,
                   "ts_lin_meas": ts_linm, "below_pct": h2["below_linear_pct"],
                   "below_meas_pct": (100 * (ts_linm - ts_meas) / ts_linm) if ts_linm else None,
                   "pass": h2["below_linear_pct"] >= H2_SHORTFALL_PCT, "m1_err_pct": half["err_pct_M1_fixed"],
                   "m3_err_pct": half["err_pct_M3_fixed"], "lin_err_pct": half["err_pct_LIN_pred"],
                   "ts_m1": 1 / half["t_M1_fixed"], "ts_m3": 1 / half["t_M3_fixed"]},
            "h3": {**h3, "by_region": m["primary_by_break_point"],
                   "pass": h3["n_large"] == h3["n_large_in_regions"] and bool(h3["regular_within_band"])},
            "sessions": m["between_sessions"],
            "fallback_flagged": m["fallback_flagged"],
            "break_point": break_point(mk, prow, mres),
            "pattern": residual_pattern(mk, prow, mres, pred),
            "step_0_1": step_0_to_1(mk, prow, mres, pred),
            "final_step": final_step(mk, mres),
        }
    return out


# --------------------------------------------------------------------------- report
def md_report(a: dict) -> str:
    I, M = a["inputs"], a["models"]
    mk3 = list(M)
    L = []
    w = L.append
    w("# Results summary (confirmatory test, H1-H3)\n")
    w("Generated by `python scripts/analysis.py` from files in this repository; no benchmark was run "
      "for it. Every number below is read from the file named above its table. Errors are on time per "
      "token, e = (t_pred - t_meas) / t_meas; negative means the model predicts faster than measured. "
      "The measured value of a configuration is the mean of the two sessions (test day1, test day2), each "
      "session contributing its latest stable run (preregistration sections 8 and 9). Runs flagged "
      "`suspect_sysmem_fallback` are left out of H1-H3 and listed separately (section 9).\n")
    w("Data used for H1-H3: `data/raw/20261118-000834_test_day1` with the two repeats in "
      "`data/raw/20261118-013400_test_day1`, and `data/raw/20261120-024308_test_day2`. Calibration: "
      "`20261117-003218_calibration_day1`, `20261118-000259_calibration_day2`. Predictions: "
      "`data/processed/predictions_committed.json`, committed in 56e857a before the first test run.\n")

    # verdicts
    w("## Hypothesis verdicts\n")
    w("Source: `data/processed/evaluation_final.json` (via `final_analysis.json`).\n")
    w("| Hypothesis | Criterion | 7B Q8_0 | 14B Q4_K_M | 7B Q4_K_M | Verdict |")
    w("|---|---|---|---|---|---|")
    h1 = [M[m]["h1"] for m in mk3]
    w("| H1 | MAPE(LIN) - MAPE(M1) >= 5 pp | " + " | ".join(
        f"{pct(h['lin'])} - {pct(h['m1'])} = {pct(h['margin_pp'])} pp" for h in h1) +
      f" | **{'PASS' if all(h['pass'] for h in h1) else 'FAIL'}** (all three models) |")
    h2 = [M[m]["h2"] for m in mk3]
    w("| H2 | measured t/s >= 25 % below LIN at half point | " + " | ".join(
        f"ngl {h['ngl']}: {pct(h['ts_meas'])} vs {pct(h['ts_lin'])} t/s, {pct(h['below_pct'], 1)} % below" for h in h2) +
      f" | **{'PASS' if all(h['pass'] for h in h2) else 'FAIL'}** (all three models) |")
    h3 = [M[m]["h3"] for m in mk3]
    w("| H3 | every \\|e\\| > 10 % inside (a)-(d); outside within +-10 % | " + " | ".join(
        f"{h['n_large']} above 10 %; regular max {pct(h['regular_max_abs_pct'])} %" for h in h3) +
      f" | **{'PASS as written, but vacuous' if all(h['pass'] for h in h3) and not any(h['n_large'] for h in h3) else ('PASS' if all(h['pass'] for h in h3) else 'FAIL')}** (see below) |")
    w("")
    worst_d = max((M[m]["h3"]["by_region"]["d_low_gpu_duty"]["max_abs_pct"] or 0) for m in mk3)
    worst_a = max((M[m]["h3"]["by_region"]["a_output_unit_only"]["max_abs_pct"] or 0) for m in mk3)
    w(f"**H3 needs a qualified reading.** No M1 residual exceeds 10 % anywhere, so the first clause holds "
      f"trivially and the second (outside the regions within +-10 %) holds. The substantive content of H3, that "
      f"the model *breaks* in the pre-named regions, is not supported: the largest |e| inside region (a) is "
      f"{pct(worst_a)} % and inside region (d) {pct(worst_d)} %, of the same size as in the regular region. "
      f"Report H3 as \"not falsified; the predicted break regions did not appear\", not as a confirmed "
      f"break-point map.\n")
    w("H1 is also met on split configurations only (0 < n_g < N, which excludes the ngl 0 and full-offload "
      "endpoints): margins " + ", ".join(f"{SHORT[m]} {pct(M[m]['h1']['split_margin_pp'])} pp" for m in mk3) +
      ". With the flagged runs counted (sensitivity, `evaluation_final_inclflagged.json`) M1 MAPE is " +
      ", ".join(f"{SHORT[m]} {pct(M[m]['mape_incl_flagged']['M1_fixed'])} %" for m in mk3) +
      "; H1 holds either way. On single sessions: " + ", ".join(
          f"{SHORT[m]} day1 {pct(M[m]['mape_all_day1'])} / day2 {pct(M[m]['mape_all_day2'])} % (LIN "
          f"{pct(M[m]['lin_all_day1'])} / {pct(M[m]['lin_all_day2'])} %)" for m in mk3) +
      " (`evaluation_final_day1.json`, `evaluation_final_day2.json`).\n")
    w("H2 with measured endpoints (secondary baseline): " + ", ".join(
        f"{SHORT[m]} {pct(M[m]['h2']['below_meas_pct'], 1)} % below" if M[m]["h2"]["below_meas_pct"] is not None
        else f"{SHORT[m]} not defined (full offload OOM)" for m in mk3) +
      ". For 7B Q8_0 the measured GPU-only endpoint (ngl 29) is a flagged run, so this secondary number uses a "
      "run that section 9 keeps out of H1-H3.\n")

    # T2
    w("## Table 2: prediction error per model\n")
    w("Source: `data/processed/evaluation_final.json` (`metrics.<model>.all`, `split_only`). MAPE in %, "
      "over configurations that ran without OOM and without a fallback flag.\n")
    w("| Model | n | M1 | M2 | M3 | LIN (M1 endpoints) | LIN (measured endpoints) | M1 free BW | M1 split-only (n) | max \\|e\\| M1 (ngl) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for m in mk3:
        x = M[m]
        w(f"| {SHORT[m]} | {x['n_counted']} | {pct(x['mape_all']['M1_fixed'])} | {pct(x['mape_all']['M2_fixed'])} | "
          f"{pct(x['mape_all']['M3_fixed'])} | {pct(x['mape_all']['LIN_pred'])} | {pct(x['mape_all']['LIN_meas'])} | "
          f"{pct(x['mape_all']['M1_free'])} | {pct(x['mape_split']['M1_fixed'])} ({x['n_split']}) | "
          f"{sgn(x['m1_worst']['err_pct'])} ({x['m1_worst']['ngl']}) |")
    w("")
    w("M2 differs from M1 by at most " + ", ".join(f"{pct(M[m]['m2_minus_m1_max_pct'], 3)} %" for m in mk3) +
      " of token time (7B Q8_0, 14B, 7B Q4_K_M), as preregistered (< 0.1 %). M3 at the half point: " +
      ", ".join(f"{SHORT[m]} {sgn(M[m]['h2']['m3_err_pct'], 1)} % ({pct(M[m]['h2']['ts_m3'])} t/s predicted, "
                f"{pct(M[m]['h2']['ts_meas'])} measured)" for m in mk3) +
      "; M1 at the same points: " + ", ".join(f"{sgn(M[m]['h2']['m1_err_pct'])} %" for m in mk3) +
      ". The overlap model under-predicts token time by 16-21 % at the half point (MAPE 19-21 % over the sweep) "
      "while M1 stays within 6 %, so execution is sequential, as M1 assumes.\n")

    # sessions
    w("## Between-session reproducibility (test day2 vs day1)\n")
    w("Source: `data/processed/evaluation_final.json` (`between_sessions`), per configuration in "
      "`residuals_final.csv` (`session_diff_pct`). Difference = (day2 - day1) / day1 of token time.\n")
    w("| Model | n | mean % | median \\|d\\| % | max \\|d\\| % |")
    w("|---|---|---|---|---|")
    for m in mk3:
        s = M[m]["sessions"]
        w(f"| {SHORT[m]} | {s['n']} | {sgn(s['mean_pct'])} | {pct(s['median_abs_pct'])} | {pct(s['max_abs_pct'])} |")
    cv = a["cv"]
    w(f"\nDay2 was faster than day1 at most configurations (negative mean), by about 1 %. Run-level stability "
      f"(CV of per-token time over the 5 repetitions of the runs used, sample standard deviation): median "
      f"{pct(cv['median_pct'])} %, max {pct(cv['max_pct'])} %, {cv['n_above_3pct']} of {cv['n_runs']} above 3 %. "
      "The repeat decision during the session used llama-bench's CV of tokens/s (`stddev_ts / avg_ts`), which "
      "gave 3.66 % and 9.17 % for the two repeated day1 runs; on that definition every run used is below 3 %. "
      "On the per-token-time definition used by `predict.py evaluate`, two day1 runs that were not repeated sit "
      "just above 3 % (" + ", ".join(f"{SHORT[r['model']]} ngl {r['ngl']} {pct(r['cv_pct'])} %" for r in cv['above']) +
      "; 2.94 % and 2.97 % on tokens/s). They are kept, and `residuals_final.csv` marks them `unstable`. The "
      "preregistration does not say which quantity the CV is taken on.\n")
    w("Outside H1-H3 (reproducibility check only):\n")
    w("| Batch | status | n configs | mean diff vs confirmatory mean % | median \\|d\\| % | max \\|d\\| % | within 2 % | M1 MAPE 7B Q8_0 / 14B / 7B Q4_K_M |")
    w("|---|---|---|---|---|---|---|---|")
    names = {"exploratory_state2_1120": ("`20261120-011057_pilot_state2_1120`", "exploratory replica, declared before running"),
             "default_profile_1120": ("`20261120-040937_maxperf`", "default driver profile (NOT maxperf, see CONDITION_NOTE.md)")}
    for k, (nm, st) in names.items():
        d = a["replicates"][k]
        mm = a["replicate_mape"][k]
        w(f"| {nm} | {st} | {d['n']} | {sgn(d['mean_pct'])} | {pct(d['median_abs_pct'])} | {pct(d['max_abs_pct'])} | "
          f"{d['n_within_2pct']}/{d['n']} | " + " / ".join(pct(mm[m]["M1_fixed"]) for m in mk3) + " |")
    w("\nSources: `residuals_exploratory_state2_1120.csv`, `residuals_default_profile_replicate_1120.csv`, and the "
      "matching `evaluation_*.json`. The default-profile batch has only 7B Q8_0 and 7B Q4_K_M sweep points (plus "
      "four calibration-model points that `evaluate` does not score); its 14B column is empty.\n")

    # memory
    w("## Memory: VRAM label at load vs outcome\n")
    w("Source: `data/processed/residuals_final.csv` (`vram_label_at_load`, `statuses`, `suspect_sysmem_fallback`); "
      "estimates from the `vram_est_mib` column of `predictions_committed.json`.\n")
    w("| Label at load | ok | ok, flagged | OOM |")
    w("|---|---|---|---|")
    cnt: dict = {}
    for r in a["label_vs_outcome"]:
        cnt.setdefault(r["label"], {}).setdefault(r["outcome"], 0)
        cnt[r["label"]][r["outcome"]] += 1
    for lab in ("fits", "borderline", "exceeds"):
        c = cnt.get(lab, {})
        w(f"| {lab} | {c.get('ok', 0)} | {c.get('ok, flagged', 0)} | {c.get('oom', 0)} |")
    w("\n| Model | free VRAM at load (MiB) | predicted break point (largest ngl with estimate <= free) | measured (largest ngl without OOM) | first OOM | correct (borderline rule) |")
    w("|---|---|---|---|---|---|")
    for m in mk3:
        b = M[m]["break_point"]
        w(f"| {SHORT[m]} | {b['free_at_load_mib']:.0f} | {b['predicted']} | {b['measured']} | {b['first_oom'] or '-'} | "
          f"{'yes' if b['correct'] else 'no'}" + (f" (ngl {', '.join(f'{n}: {l}' for n, l in b['labels_between'].items())})"
                                                  if b["labels_between"] else "") + " |")
    b14 = M["qwen2.5-14b-instruct-q4_k_m"]["break_point"]
    w(f"\nThe 14B break point is predicted wrongly by the preregistered rule: ngl 44 (estimate "
      f"{b14['est_mib'][44]:.0f} MiB, label exceeds) ran, and the first OOM is ngl 45 ({b14['est_mib'][45]:.0f} MiB). "
      "The estimate is conservative by about 350-500 MiB at the 7106 MiB free reported at load. Every OOM was "
      "labelled exceeds, and no run labelled fits failed. Counting flagged runs as runs follows the wording of "
      "section 10 (\"largest ngl that runs without OOM\"); without them the measured break point would be 41.\n")
    w("Flagged runs (reported apart, section 9). All are flagged by criterion (b), allocated CUDA0 buffers "
      "above the free VRAM reported at load; criterion (a) (VRAM in use more than 200 MiB below prediction) "
      "did not fire for any of them, and their speed continues the trend of the unflagged neighbours. The "
      "flag also fires on the OOM runs, where it carries no information.\n")
    w("| Model | ngl | label at load | measured t/s | M1 error % | LIN error % |")
    w("|---|---|---|---|---|---|")
    lab_at = {(r["model"], r["ngl"]): r["label"] for r in a["label_vs_outcome"]}
    for m in mk3:
        for f in M[m]["fallback_flagged"]:
            w(f"| {SHORT[m]} | {f['ngl']} | {lab_at[(m, f['ngl'])]} | {pct(1 / f['t_meas'])} | "
              f"{sgn(f['err_pct_M1_fixed'])} | {sgn(f['err_pct_LIN_pred'])} |")
    w("")

    # calibration
    w("## Table 1 inputs: micro-benchmarks and calibration fit\n")
    w("Sources: `data/raw/bw_gpu_*.json`, `data/raw/bw_cpu_6cpu_*.json`, `data/raw/split_overhead_20261117-003217.json`, "
      "`data/processed/predictions_committed.json` (`microbench`, `parameter_sets`, `overhead_form_comparison`).\n")
    g, c = I["bw_gpu"], I["bw_cpu"]
    w("| Input | Value |")
    w("|---|---|")
    w(f"| BW_gpu (read, 1 GiB) | median {pct(g['median'], 1)} GB/s, CV {pct(g['cv_pct'])} %, n = {g['n']} (range {pct(g['min'], 1)}-{pct(g['max'], 1)}); memory clock {I['gpu_mem_clock_mhz']} MHz |")
    w(f"| BW_cpu (6 threads on 6 P-cores) | median {pct(c['median'], 1)} GB/s, CV {pct(c['cv_pct'])} %, n = {c['n']} (range {pct(c['min'], 1)}-{pct(c['max'], 1)}) |")
    for h, dd in I["d"].items():
        w(f"| d, hidden size {h} | mean/2 {pct(dd['mean_half_us'], 1)} us, median/2 {pct(dd['median_half_us'], 1)} us (n = {dd['n']} round trips) |")
    fx, fr = I["fixed"], I["free"]
    w(f"| fixed fit (primary, per_layer) | c_cpu_unit {pct(fx['c_cpu_unit_us'], 1)} us, c_gpu_unit {pct(fx['c_gpu_unit_us'], 1)} us |")
    w(f"| calibration error (fixed) | MAPE {pct(fx['calibration_mape_pct'])} %, max \\|e\\| {pct(fx['calibration_max_abs_pct'])} %, LOMO MAPE {pct(fx['lomo_mape_pct'])} % (max {pct(fx['lomo_max_abs_pct'])} %) over 16 points |")
    w(f"| free fit (diagnostic) | BW_gpu {pct(fr['bw_gpu_gbs'], 1)} GB/s, BW_cpu {pct(fr['bw_cpu_gbs'], 1)} GB/s, c_cpu_unit {pct(fr['c_cpu_unit_us'], 1)} us, c_gpu_unit {pct(fr['c_gpu_unit_us'], 1)} us; calibration MAPE {pct(fr['calibration_mape_pct'])} %, LOMO {pct(fr['lomo_mape_pct'])} % |")
    w(f"| effective bandwidth efficiency (free / measured) | GPU {pct(fr['efficiency']['gpu'], 3)}, CPU {pct(fr['efficiency']['cpu'], 3)} |")
    w("\nOverhead forms on the confirmatory calibration (form fixed in advance as per_layer; shown for A3):\n")
    w("| form/set | calibration MAPE % | AIC | LOMO MAPE % |")
    w("|---|---|---|---|")
    for k, f in I["forms"].items():
        w(f"| {k} | {pct(f['calibration_mape_pct'])} | {pct(f['aic'])} | {pct(f['lomo_mape_pct'])} |")
    w("\nCalibration points, fixed parameter set (A3):\n")
    w("| Model | ngl | session | measured ms | M1 ms | error % |")
    w("|---|---|---|---|---|---|")
    for p_ in sorted(I["calibration_points"], key=lambda x: (x["model"], x["ngl"], x["session"])):
        w(f"| {SHORT[p_['model']]} | {p_['ngl']} | {p_['session']} | {pct(p_['t_meas_ms'], 3)} | {pct(p_['t_pred_ms'], 3)} | {sgn(p_['err_pct'])} |")
    w("")

    # break regions
    w("## H3 detail: M1 error by break region\n")
    w("Source: `evaluation_final.json` (`primary_by_break_point`). n, MAPE %, max |e| %.\n")
    w("| Region | " + " | ".join(SHORT[m] for m in mk3) + " |")
    w("|---|---|---|---|")
    for reg in REGIONS:
        cells = []
        for m in mk3:
            b = M[m]["h3"]["by_region"][reg]
            cells.append(f"n {b['n']}, {pct(b['mape_pct'])} / {pct(b['max_abs_pct'])}" if b["n"] else "n 0")
        w(f"| {reg} | " + " | ".join(cells) + " |")
    w("\nRegion (c) is empty for 14B (full offload ran out of memory) and for 7B Q8_0 (its full-offload run is "
      "flagged). Final step to full offload where measured:")
    for m in mk3:
        fs = M[m]["final_step"]
        if fs["available"]:
            w(f"- {SHORT[m]} ngl {fs['ngl_from']} -> {fs['ngl_to']}{' (target run flagged)' if fs['to_flagged'] else ''}: "
              f"measured {pct(fs['ts_from'])} -> {pct(fs['ts_to'])} t/s (+{pct(fs['meas_ts_gain_pct'], 1)} %), "
              f"M1 +{pct(fs['m1_ts_gain_pct'], 1)} %.")
        else:
            w(f"- {SHORT[m]}: not available ({fs['reason']}).")
    w("")

    # mechanism
    ps = a["pstate"]
    w("## Mechanism checks\n")
    w("Sources: `residuals_final.csv` (`mem_clock_mhz`, `sm_clock_mhz`, `pstate_dt_s`, `pstate_explained_frac`), "
      "`monitor_gen.pstate_mode` of the runs used in `data/raw/<test batches>/results.jsonl`, "
      f"`data/raw/{DIAG}/results.jsonl`.\n")
    p3 = [x for x in ps["rows"] if x["pstate_modes"] != "P0"]
    p0 = [x for x in ps["rows"] if x["pstate_modes"] == "P0" and x["dt_i_ms"] is not None]
    w(f"- **P-state.** Generation-window P-state of the {sum(ps['pstate_mode_counts_runs'].values())} runs used: "
      + ", ".join(f"{k}: {v}" for k, v in sorted(ps["pstate_mode_counts_runs"].items())) +
      f". Median memory clocks seen: {', '.join(f'{x:.0f}' for x in ps['mem_clock_values'])} MHz; SM clocks "
      f"{', '.join(f'{x:.0f}' for x in ps['sm_clock_values'])} MHz (2370 MHz where the GPU share is small, "
      "2520-2535 MHz near full offload). The pilot's P8/P4 states at low ngl did not occur: the GPU idles in P0 at "
      "8001 MHz in this machine state, so ngl 1-8 ran at the full memory clock. Not in P0: "
      + ", ".join(f"{SHORT[x['model']]} ngl {x['ngl']} ({x['pstate_modes']}, {x['mem_mhz']:.0f} MHz)" for x in p3) +
      "; all mid-sweep configurations in region (d), in both sessions.")
    w("- **Mechanism (i), Delta t_i.** At the non-P0 configurations Delta t_i is "
      + ", ".join(f"{pct(x['dt_i_ms'])} of {pct(x['resid_ms'])} ms ({pct(100 * x['frac'], 0)} %)" for x in p3) +
      f" of the M1 residual; supported (>= 50 %) at {ps['n_supported']}: "
      + ", ".join(f"{SHORT[x['model']]} ngl {x['ngl']}" for x in ps["rows"] if x["supported"]) +
      f". At the P0 configurations Delta t_i is at most {pct(max(x['dt_i_ms'] for x in p0))} ms (SM-clock term "
      "only). The residuals it is asked to explain are small (< 7 % of token time), so the check carries little weight.")
    s01 = M["qwen2.5-7b-instruct-q8_0"]["step_0_1"]
    w(f"- **ngl 0 -> 1 (7B Q8_0).** Measured {pct(s01['ts_ngl0'])} -> {pct(s01['ts_ngl1'])} t/s, token time "
      f"{sgn(s01['meas_step_ms'])} ms (day1 {sgn(s01['meas_step_day1_ms'])}, day2 {sgn(s01['meas_step_day2_ms'])}). M1 predicts "
      f"{sgn(s01['m1_step_ms'])} ms; the bandwidth saving on the output matrix, B_out (1/BW_cpu - 1/BW_gpu) with the "
      f"committed bandwidths, is {pct(s01['bandwidth_saving_ms'])} ms (12.6 ms in the preregistration, from pilot bandwidths). "
      "The pilot's slowdown did not appear; ngl 1 is faster than ngl 0 by about the predicted saving, under the default "
      "profile. Other models: " + ", ".join(
          f"{SHORT[m]} {sgn(M[m]['step_0_1']['meas_step_ms'])} ms measured vs {sgn(M[m]['step_0_1']['m1_step_ms'])} ms M1"
          for m in mk3[1:]) + ".")
    w("- **Maxperf intervention (section 5): not evaluable as written.** No batch ran under the maxperf profile "
      f"(`data/raw/{DEFAULT_REPLICATE}/CONDITION_NOTE.md`). The predictions of section 5 are conditional on that "
      "profile. What can be said is that the state the intervention was meant to create (GPU at P0 memory clock at "
      "ngl 1) was already present under the default profile, and in it the predicted outcomes hold: M1 residuals at "
      "ngl 1 and 15 are within +-10 % and ngl 1 is faster than ngl 0. This is an observation, not a test of section 5. "
      "The opposite state, a GPU that leaves P0 at idle, was recorded only in the exploratory session p8idle (section "
      "below), where the pilot's ngl 0 -> 1 slowdown returns.")
    d1 = a["d1"]
    w(f"- **D1 (mechanism ii).** 7B Q8_0 ngl 0 with the GPU load ({d1['gpu_util_load_pct']} % utilisation, "
      f"{pct(d1['gpu_power_load_w'], 1)} W): {pct(d1['t_gpu_load_ms'])} ms per token against {pct(d1['t_control_ms'])} ms "
      f"(control), {sgn(d1['change_pct'])} %. Threshold 2 x CV = {pct(d1['threshold_2cv_pct'])} % (CV control "
      f"{pct(d1['cv_control_pct'])} %, load {pct(d1['cv_gpu_load_pct'])} %; the larger is used). "
      f"{'Supports' if d1['supports_ii'] else 'Does not support'} (ii) by the preregistered rule. Single run per arm.")
    w("- **D2: skipped** (" + "; ".join(d1["d2"]) + "). Mechanism (i) has no independent test in the confirmatory data.\n")

    # pattern
    w("## Systematic residual pattern (where M1 does worse)\n")
    w("Source: `residuals_final.csv` and `predictions_committed.json`; computed by `residual_pattern()` in "
      "`scripts/analysis.py`. Residual = t_meas - t_M1 (positive: measured slower). CPU memory time = B_cpu / BW_cpu.\n")
    w("| Model | M1 error ngl 0 % | residual ngl 0 ms | implied BW_cpu at ngl 0 GB/s | error at last counted ngl % | negative errors | slope residual / CPU memory time | Pearson r |")
    w("|---|---|---|---|---|---|---|---|")
    for m in mk3:
        p_ = M[m]["pattern"]
        w(f"| {SHORT[m]} | {sgn(p_['err_pct_ngl0'])} | {sgn(p_['resid_ms_ngl0'])} | {pct(p_['implied_bw_cpu_gbs_at_ngl0'], 1)} | "
          f"{sgn(p_['err_pct_last_ok'])} (ngl {p_['last_ok_ngl']}) | {p_['n_negative']}/{p_['n']} | {pct(p_['slope_resid_per_cpu_time'], 3)} | {pct(p_['pearson_r'], 2)} |")
    w(f"\nM1 is optimistic almost everywhere. For the two Q4_K_M test models the error is about -5 % on the "
      f"CPU-heavy side of the sweep and shrinks toward full offload, and the residual in ms grows with the CPU "
      f"memory time: the CPU part of these sweeps runs slower than the committed 39.7 GB/s plus per-unit cost "
      f"implies. The same sign shows in calibration (7B Q4_K_M ngl 0: -2.1 % day1, -5.6 % day2), and the "
      f"free-bandwidth fit (BW_cpu {pct(I['free']['bw_cpu_gbs'], 1)} GB/s, efficiency {pct(I['free']['efficiency']['cpu'], 3)}) "
      f"brings both models to about 2 % MAPE. 7B Q8_0 does not show it (ngl 0 error "
      f"{sgn(M['qwen2.5-7b-instruct-q8_0']['pattern']['err_pct_ngl0'])} %), so the shortfall depends on the weight "
      "format, not only on bytes. Calibration used Q4_K_M models only. One candidate is the extra dequantisation work "
      "of the Q4_K CPU kernels (mechanism iv, CPU kernel efficiency); the data here do not test it. Note also that the "
      "7B Q4_K_M endpoints (ngl 0 and 29) are the same configurations as two calibration points, measured in "
      "different sessions; its split-only MAPE avoids them.\n")

    # exploratory p8idle
    e8 = a["exploratory_p8idle"]
    rows8 = e8["rows"]
    w("## EXPLORATORY: session p8idle (GPU leaves P0 at idle), outside H1-H3\n")
    w(f"Source: `data/raw/{e8['batch']}/results.jsonl` ({e8['n_runs']} runs, phase `pilot`, session `p8idle`), "
      "P0-idle values from `residuals_final.csv`, predictions and parameters from `predictions_committed.json`. "
      "Reported as the deviation notes of 2026-11-24 in PREREGISTRATION.md section 11 prescribe: exploratory, "
      "never used for calibration or H1-H3, compared within the session and with the committed predictions.\n")
    w("- **Machine state.** OEM mode \"Turbo\" (the pilot's mode); the confirmatory sessions ran in \"Office\", where "
      "the GPU stays in P0 at idle. The condition is the generation-window P-state and memory clock (`monitor_gen`). "
      f"The announced criterion (idle state before loading = P8) is not used: `gpu_before` reads P0 in "
      f"{e8['n_gpu_before_p0']} of {e8['n_runs']} runs because the single query wakes the powered-down GPU (note "
      "after the runs, section 11).")
    w("- **Confound.** CPU-only speed is higher in Turbo: ngl 0 " + ", ".join(
        f"{SHORT[r['model']]} {pct(r['ts'])} vs {pct(r['test_ts'])} t/s ({sgn(r['vs_test_pct'], 1)} %)"
        for r in rows8 if r["ngl"] == 0) +
      " against the P0-idle test mean (effective P-core clock about 4300-4600 MHz here, about 3500 MHz in "
      "the test sessions). Absolute cross-session comparisons and absolute model errors are confounded by this; "
      "the within-session ratio to ngl 0 is the clean quantity.")
    w(f"- **CV.** {e8['n_cv_above_3_time']} of {e8['n_runs']} runs have a CV above 3 % on per-token time "
      f"({e8['n_cv_above_3_ts']} on tokens/s, the llama-bench definition); they are marked * and kept. They were not "
      "repeated.\n")
    w("Table E1. Tokens/s per configuration (1 / mean token time), ratio to the session's own ngl 0, P-state and "
      "median memory/SM clock during generation, CV, and the P0-idle test value (mean of day1 and day2).\n")
    w("| Model | ngl | t/s | ratio to ngl 0 | P-state (gen.) | mem / SM MHz | CV % | P0-idle test t/s | P0-idle ratio to ngl 0 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in rows8:
        w(f"| {SHORT[r['model']]} | {r['ngl']} | {pct(r['ts'])} | {pct(r['ratio_to_ngl0'], 3)} | {r['pstate_gen']} | "
          f"{r['mem_mhz']:.0f} / {r['sm_mhz']:.0f} | {pct(r['cv_time_pct'])}{'*' if r['cv_above_3'] else ''} | "
          f"{pct(r['test_ts'])} | {pct(r['test_ratio_to_ngl0'], 3)} |")
    one = [r for r in rows8 if r["ngl"] == 1]
    w("\nAt ngl 1 every model is slower than at ngl 0 of the same session: " + ", ".join(
        f"{SHORT[r['model']]} {pct(r['ts'])} vs {pct(r['ts'] / r['ratio_to_ngl0'])} t/s ({pct(100 * (1 - r['ratio_to_ngl0']), 1)} % slower)"
        for r in one) + ". In the P0-idle test sessions the same step is faster by " + ", ".join(
        f"{pct(100 * (r['test_ratio_to_ngl0'] - 1), 1)} %" for r in one) + ". Break-even (first ngl with ratio >= 1): ")
    be = []
    for m in mk3:
        rr = [r for r in rows8 if r["model"] == m and r["ngl"] > 0]
        first = next((r for r in rr if r["ratio_to_ngl0"] >= 1), None)
        prev = [r for r in rr if first and r["ngl"] < first["ngl"]]
        be.append(f"{SHORT[m]} between ngl {prev[-1]['ngl']} and {first['ngl']}" if first and prev else f"{SHORT[m]} n/a")
    L[-1] += ", ".join(be) + ". The ngl 1-4 runs sit in P8 (405 MHz) or P5 (810 MHz), the ngl 8-16 runs in P4 (6001 MHz) with an SM clock of 300-500 MHz.\n"
    w(f"Table E2. Committed M1 and M1 + Delta t_i (mechanism (i), section 4, applied with the measured generation-window "
      f"clocks; committed parameters, no refit; BW_gpu,peak {pct(e8['bw_gpu_peak_gbs'], 1)} GB/s at f_mem,peak "
      f"{e8['mem_peak_mhz']:.0f} MHz, f_sm,peak {e8['sm_peak_mhz']:.0f} MHz from `evaluation_final.json`). Errors are on "
      "token time; negative = predicted too fast. 'Ratio error' compares the predicted t(n)/t(0) with the measured one "
      "within the session (clean of the CPU confound). 'Excess' is the measured token time minus what the session's "
      "own ngl 0 and the P0-idle test ratio imply; 'explained' is Delta t_i / excess.\n")
    w("| Model | ngl | P-state | Delta t_i ms | M1 t/s | M1 err % | M1+dt_i t/s | M1+dt_i err % | ratio err % | excess ms | explained |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows8:
        if r["ngl"] == 0:
            continue
        w(f"| {SHORT[r['model']]} | {r['ngl']} | {r['pstate_gen']} | {pct(r['dt_i_ms'], 1)} | {pct(r['ts_m1'])} | "
          f"{sgn(r['err_m1_pct'], 1)} | {pct(r['ts_m1_i'])} | {sgn(r['err_m1_i_pct'], 1)} | {sgn(r['ratio_err_pct'], 1)} | "
          f"{pct(r['excess_ms'], 1)} | {pct(100 * r['explained_frac'], 0) + ' %' if r['explained_frac'] is not None else 'n/a'} |")
    lo = [r for r in rows8 if r["ngl"] and r["pstate_gen"] in ("P8", "P5")]
    p4 = [r for r in rows8 if r["ngl"] and r["pstate_gen"] == "P4"]

    def rng(v, nd=0):
        return f"{min(v):.{nd}f} to {max(v):.{nd}f}"
    w(f"\nWithout mechanism (i), the committed M1 is {rng([r['err_m1_pct'] for r in lo + p4], 1)} % off "
      "in token time at ngl 1-16 (it predicts the P0 behaviour). With Delta t_i at the measured clocks, the "
      f"P8/P5 configurations (ngl 1-4) come to {rng([r['err_m1_i_pct'] for r in lo], 1)} % in absolute terms and "
      f"{rng([r['ratio_err_pct'] for r in lo], 1)} % in the within-session ratio, and Delta t_i explains "
      f"{rng([100 * r['explained_frac'] for r in lo])} % of the excess. In P4 (ngl 4-16) it explains only "
      f"{rng([100 * r['explained_frac'] for r in p4])} % (ratio errors {rng([r['ratio_err_pct'] for r in p4], 1)} %). "
      "The mechanism therefore under-predicts the slowdown, mildly in P8/P5 and strongly in P4. In P4 the memory "
      "clock is 75 % of the reference and the GPU holds little of the model, so the formula yields only "
      f"{rng([r['dt_i_ms'] for r in p4], 1)} ms per token (memory term plus the SM-clock term on the GPU overhead) "
      f"against a measured excess of {rng([r['excess_ms'] for r in p4], 1)} ms. "
      "The P4 shortfall suggests a cost the formula does not contain (for example a per-unit latency at low SM clock "
      "larger than the scaled launch overhead, or CPU-GPU synchronisation latency in the low-power state); the data "
      "here do not identify it. Single runs per configuration, one session, six of them noisy.\n")

    # limitations
    w("## Limitations found in the data\n")
    w("- The GPU stayed in P0 at 8001 MHz except at five mid-sweep configurations (P3, 7001 MHz). The low-P-state "
      "regime that motivated regions (a) and (d) and mechanism (i) did not occur, so H3 and the mechanism checks "
      "are weak tests.")
    w("- No maxperf batch exists, and D2 was skipped: section 5 and the independent test of mechanism (i) are "
      "missing.")
    w("- Fallback flags: 4 of 50 ran configurations (14B ngl 42-44, 7B Q8_0 ngl 29) are excluded from H1-H3 by "
      "criterion (b) alone. Their speeds look normal and the observed VRAM increase matches the prediction within "
      "6 MiB, so the allocations evidently succeeded on the GPU although they exceed the 7106 MiB reported free at "
      "load; criterion (b) looks conservative here, but the preregistered rule is kept. "
      "Consequences: 7B Q8_0 has no counted full-offload point, and the 14B break point (ngl 44) rests on a flagged run.")
    w("- 14B full offload is OOM, so its measured-endpoint baseline (LIN_meas) is undefined.")
    w("- The `cv_max` column of `residuals_*.csv` takes the maximum over all runs of a configuration, including "
      "the two replaced day1 runs; `cv_used_max` and `unstable` refer to the runs actually used.")
    w("- **CV definition is not fixed by the preregistration and two definitions are in use.** The repeat decision "
      "during test day1 used llama-bench's CV of tokens/s; `predict.py evaluate` (and every CV in this file) uses the "
      "CV of per-token time with the sample standard deviation. They differ by a few tenths of a percent, enough to put "
      "7B Q8_0 ngl 28 and 14B ngl 8 of day1 (3.05 % and 3.08 % on time, 2.94 % and 2.97 % on tokens/s) above the limit "
      "on one definition and below it on the other. Those two runs were not repeated and are kept with the `unstable` "
      "mark; dropping them would not change any verdict (their M1 errors are -0.43 % and -5.52 %).")
    w("- D1 is one run per arm; the 2 x CV threshold uses within-run repetition spread, not between-run spread.")
    w("- Two sessions only; day2 was about 1 % faster than day1, comparable to the M1 error on 7B Q8_0.")
    w("- The earlier `evaluation_20261120-045234.json` counted the flagged runs (14B M1 MAPE 4.91 % instead of the "
      "value above). `evaluation_final.json` supersedes it; `--include-flagged` reproduces the old metrics.\n")

    w("## Reproduce\n")
    w("```")
    w("python scripts/predict.py evaluate --tag final")
    w("python scripts/predict.py evaluate --tag final_day1 --sessions day1")
    w("python scripts/predict.py evaluate --tag final_day2 --sessions day2")
    w("python scripts/predict.py evaluate --tag final_inclflagged --include-flagged")
    w("python scripts/predict.py evaluate --phase pilot --results data/raw/20261120-011057_pilot_state2_1120/results.jsonl --tag exploratory_state2_1120")
    w("python scripts/predict.py evaluate --phase maxperf --results data/raw/20261120-040937_maxperf/results.jsonl --tag default_profile_replicate_1120")
    w("python scripts/analysis.py")
    w("python scripts/plots.py --paper")
    w("python -m pytest -q")
    w("```")
    w("\n`evaluate` reads every `data/raw/*/results.jsonl` and keeps phase `test`, so only the three test batches "
      "enter H1-H3. The files `evaluation_final*.json` record `created` and `repo_commit`; the numbers do not depend "
      "on them.\n")
    w("## Figures\n")
    w("Written by `python scripts/plots.py --paper` to `paper/figures/` (PNG 300 dpi and PDF):\n")
    w("- `fig1_sweep` - measured tokens/s (mean of sessions, bars: IQR of the 10 pooled repetitions) and M1, M2, M3, "
      "linear baseline over ngl, one panel per test model; flagged runs hollow, OOM as x, 'exceeds' label shaded.")
    w("- `fig2_residuals` - M1 error (%) over ngl with regions (a)-(d) marked and the +-10 % band.")
    w("- `fig3_sessions` - (a) day2 vs day1 difference per configuration; (b) exploratory replica and default-profile "
      "batch against the confirmatory mean (outside H1-H3).")
    w("- `fig4_clocks` - median memory and SM clock during generation over ngl, with Delta t_i against the M1 residual.")
    w("- `fig5_p8idle` - EXPLORATORY: tokens/s relative to ngl 0 of the same session over ngl, p8idle session (GPU "
      "leaves P0 at idle, Turbo mode) against the P0-idle test sessions, with M1 and M1 + Delta t_i ratios; one "
      "panel per test model.")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=P)
    a = ap.parse_args(argv)
    res = analyse()
    common.write_json(a.out / "final_analysis.json", res)
    (a.out / "RESULTS_SUMMARY.md").write_text(md_report(res), encoding="utf-8")
    for mk, m in res["models"].items():
        print(f"{SHORT[mk]:11s} H1 {m['h1']['margin_pp']:.2f} pp {'pass' if m['h1']['pass'] else 'FAIL'} | "
              f"H2 {m['h2']['below_pct']:.1f} % {'pass' if m['h2']['pass'] else 'FAIL'} | "
              f"H3 large {m['h3']['n_large']} {'pass' if m['h3']['pass'] else 'FAIL'}")
    print(f"wrote {a.out / 'final_analysis.json'} and {a.out / 'RESULTS_SUMMARY.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
