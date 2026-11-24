"""Fit recovers known parameters; sweep values and run classification behave."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_plan  # noqa: E402
import predict  # noqa: E402
import run_bench  # noqa: E402

A, B = 1 / 250e9, 1 / 35e9
MODELS = [("m05", 0.4e9, 25), ("m15", 1.0e9, 29), ("m3", 1.9e9, 37), ("m7", 4.4e9, 29)]


def points(form, true_oh, noise=0.001):
    rng = np.random.default_rng(0)
    pts = []
    for name, size, n in MODELS:
        for n_g in (0, n):   # CPU only, GPU only
            f = {"B_gpu": size if n_g else 0.0, "B_cpu": 0.0 if n_g else size,
                 "n_g": n_g, "n_c": n - n_g}
            p = {"inv_bw_gpu": A, "inv_bw_cpu": B, **true_oh}
            t = predict.t_model(p, form, f) * (1 + noise * rng.standard_normal())
            pts.append({"model": name, "t": t, **f})
    return pts


TRUE = {"shared": {"c_s": 2e-3},
        "per_device": {"c_cpu_s": 1e-3, "c_gpu_s": 3e-3},
        "per_layer": {"c_cpu_unit_s": 30e-6, "c_gpu_unit_s": 80e-6}}


@pytest.mark.parametrize("form", predict.FORMS)
def test_free_fit_recovers_parameters(form):
    pts = points(form, TRUE[form])
    p = predict.fit(pts, form, "free", "relative", None)
    assert abs(p["inv_bw_gpu"] / A - 1) < 0.05 and abs(p["inv_bw_cpu"] / B - 1) < 0.05
    for k, v in TRUE[form].items():
        assert abs(p[k] / v - 1) < 0.15, (k, p[k], v)


@pytest.mark.parametrize("form", predict.FORMS)
def test_fixed_fit_only_fits_overhead(form):
    pts = points(form, TRUE[form])
    p = predict.fit(pts, form, "fixed", "relative", (A, B))
    assert p["inv_bw_gpu"] == A and p["inv_bw_cpu"] == B
    assert p["n_fitted"] == len(predict.OVERHEAD_PARAMS[form])
    for k, v in TRUE[form].items():
        assert abs(p[k] / v - 1) < 0.05


def test_overhead_under_partial_offload():
    f = {"B_gpu": 0.0, "B_cpu": 0.0, "n_g": 10, "n_c": 19}
    pd = {"inv_bw_gpu": 0, "inv_bw_cpu": 0, "c_cpu_s": 1.0, "c_gpu_s": 3.0}
    assert predict.t_model(pd, "per_device", f) == 4.0          # both devices active
    pl = {"inv_bw_gpu": 0, "inv_bw_cpu": 0, "c_cpu_unit_s": 1.0, "c_gpu_unit_s": 2.0}
    assert predict.t_model(pl, "per_layer", f) == 19 + 20


def test_lomo_and_aic_prefer_true_form():
    pts = points("per_layer", TRUE["per_layer"])
    lomo = {form: predict.lomo(pts, form, "fixed", "relative", (A, B))["mape_pct"]
            for form in predict.FORMS}
    assert min(lomo, key=lomo.get) == "per_layer"
    aics = {}
    for form in predict.FORMS:
        p = predict.fit(pts, form, "fixed", "relative", (A, B))
        aics[form] = predict.aic(predict.rel_errors(p, form, pts), p["n_fitted"])
    assert min(aics, key=aics.get) == "per_layer"


def test_sweep_values():
    v = make_plan.sweep_values(28, None)
    assert v[:3] == [0, 1, 2] and v[-6:] == [24, 25, 26, 27, 28, 29]
    assert all(b > a for a, b in zip(v, v[1:]))
    v2 = make_plan.sweep_values(48, 37)
    assert set(range(34, 40)) <= set(v2) and v2[-1] == 49


def test_classify_and_label():
    assert run_bench.classify(0, "", [{"avg_ts": 1}]) == "ok"
    # recoverable allocation warning in a successful run stays ok
    assert run_bench.classify(0, "failed to allocate the layer input device buffer", [{}]) == "ok"
    assert run_bench.classify(1, "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB "
                                 "on device 0: cudaMalloc failed: out of memory", None) == "oom"
    assert run_bench.classify(1, "error: failed to load model", None) == "load_failed"
    assert run_bench.classify(124, "[timeout]", None) == "timeout"
    assert run_bench.label_at_load(6000, 7106, 256) == "fits"
    assert run_bench.label_at_load(7000, 7106, 256) == "borderline"
    assert run_bench.label_at_load(7500, 7106, 256) == "exceeds"


def test_bench_command_pins_flash_attention_off_and_no_op_offload():
    run = {**make_plan.DEFAULTS, "exe": "cuda", "ngl": 5}
    cmd = run_bench.build_bench_cmd(run, Path("m.gguf"))
    assert cmd[cmd.index("-fa") + 1] == "off"
    assert cmd[cmd.index("-nopo") + 1] == "1"
    assert "cuda" in cmd[0]
    assert cmd[cmd.index("-C") + 1] == "0x555" and cmd[cmd.index("--cpu-strict") + 1] == "1"
    assert cmd[-1] == "-v"


def test_overlap_model_equals_m1_when_resident_and_is_smaller_when_split():
    p = {"inv_bw_gpu": A, "inv_bw_cpu": B, "c_s": 1e-3}
    resident = {"B_gpu": 4e9, "B_cpu": 0.0, "n_g": 29, "n_c": 0}
    split = {"B_gpu": 2e9, "B_cpu": 2e9, "n_g": 15, "n_c": 14}
    assert predict.t_overlap(p, "shared", resident) == predict.t_model(p, "shared", resident)
    assert predict.t_overlap(p, "shared", split) == pytest.approx(2e9 * B + 1e-3)
    assert predict.t_overlap(p, "shared", split) < predict.t_model(p, "shared", split)


def test_plan_uses_cuda_build_except_build_check():
    plan = make_plan.make_plan()
    for r in plan["runs"]:
        assert (r["exe"] == "cpu") == (r["phase"] == "build_check"), r["key"]


def test_unique_keys_for_duplicate_plan_entries():
    runs = [{"key": "a"}, {"key": "b"}, {"key": "a"}, {"key": "a"}]
    assert [r["key"] for r in run_bench.uniquify_keys(runs)] == ["a", "b", "a#2", "a#3"]


def test_fallback_check_criteria():
    exp = {"expected_gpu_weights_kv_mib": 7000.0}
    log = {"offloaded": 29, "compute_gpu_mib": 80.0, "free_mib": 7106,
           "model_gpu_mib": 6900.0, "kv_gpu_mib": 14.0}
    # fully resident: observed increase = weights + KV + compute + ~101 MiB process overhead
    ok = run_bench.fallback_check(exp, log, 500.0, 500.0 + 7000 + 80 + 101)
    assert not ok["suspect"] and abs(ok["gap_mib"]) < 1
    # 1000 MiB never became resident (VRAM use saturated)
    bad = run_bench.fallback_check(exp, log, 500.0, 500.0 + 6181)
    assert bad["criterion_a"] and bad["suspect"]
    # buffers larger than the free memory at load
    over = run_bench.fallback_check(exp, {**log, "model_gpu_mib": 7100.0}, None, None)
    assert over["criterion_b"] and over["suspect"]


def test_maxperf_condition_check():
    rec = lambda key, ngl, mem: {"key": key, "status": "ok", "plan": {"ngl": ngl},
                                 "monitor_gen": {"clock_mem_median_mhz": mem}}
    assert run_bench.maxperf_check([rec("a", 1, 8501), rec("b", 0, 405)])["verified"]
    assert not run_bench.maxperf_check([rec("a", 1, 405)])["verified"]
    assert not run_bench.maxperf_check([rec("b", 0, 8501)])["verified"]   # no ngl 1 run


def test_plan_phases():
    plan = make_plan.make_plan()
    by = {}
    for r in plan["runs"]:
        by.setdefault(r["phase"], []).append(r)
    assert len(by["maxperf"]) == 22 and all(r.get("power_mode") == "maxperf" for r in by["maxperf"])
    assert "intervention" not in by
    diag = by["diagnostic"]
    assert len(diag) <= 6 and sum(r.get("background") == "gpu_load" for r in diag) == 1
    assert len({r["key"] for r in plan["runs"]}) == len(plan["runs"])
    for m in ("qwen2.5-7b-instruct-q8_0", "qwen2.5-7b-instruct-q4_k_m"):
        ngls = {r["ngl"] for r in by["test"] if r["model"] == m}
        assert {0, 1, 2, 14, 15, 29} <= ngls


def test_h3_summary():
    lines = [{"break_point": "a_output_unit_only", "err_pct_M1_fixed": -24.0},
             {"break_point": "regular", "err_pct_M1_fixed": 4.0},
             {"break_point": "regular", "err_pct_M1_fixed": -6.5},
             {"break_point": "d_low_gpu_duty", "err_pct_M1_fixed": None}]
    h = predict.h3_summary(lines, "M1_fixed", 10.0)
    assert h["n_large"] == 1 and h["n_large_in_regions"] == 1 and h["regular_within_band"]


def test_pstate_dt_both_clocks():
    # pilot 7B Q8_0 ngl 1: 579 MB output matrix at 405 of 8501 MHz memory clock
    dt_mem = predict.pstate_dt(579e6, 1, 260.1e9, 405, 2640, 2640, 50.8e-6)
    assert abs(dt_mem - 579e6 * (8501 / 405 - 1) / 260.1e9) < 1e-12 and 0.044 < dt_mem < 0.046
    # SM term only: 14 units x 50 us at 315 instead of 2640 MHz
    dt_sm = predict.pstate_dt(0.0, 14, 260.1e9, 8501, 315, 2640, 14 * 50e-6)
    assert abs(dt_sm - 14 * 50e-6 * (2640 / 315 - 1)) < 1e-12
    # clocks at or above the reference add nothing
    assert predict.pstate_dt(1e9, 29, 260.1e9, 8501, 2700, 2640, 1e-3) == 0.0


def test_gpu_overhead_by_form():
    assert predict.gpu_overhead({"c_gpu_unit_s": 2.0}, "per_layer", 3) == 6.0
    assert predict.gpu_overhead({"c_gpu_s": 5.0}, "per_device", 3) == 5.0
    assert predict.gpu_overhead({"c_s": 1.0}, "shared", 3) == 1.0
    assert predict.gpu_overhead({"c_gpu_unit_s": 2.0}, "per_layer", 0) == 0.0


def test_test_phase_has_two_sessions():
    plan = make_plan.make_plan()
    test = [r for r in plan["runs"] if r["phase"] == "test"]
    day1 = {(r["model"], r["ngl"]) for r in test if r["session"] == "day1"}
    day2 = {(r["model"], r["ngl"]) for r in test if r["session"] == "day2"}
    assert day1 == day2 and len(day1) * 2 == len(test)


def _synthetic_evaluation(tmp_path, include_flagged):
    """Tiny model (N = 3 units), two sessions; ngl 2 is flagged and measured 2x slower than predicted;
    ngl 1 of day1 has a noisy, wrong first run that a later stable repeat replaces."""
    import json
    mk = "toy"
    prow = []
    for ngl in range(4):
        t = 0.1 - 0.02 * ngl
        prow.append({"ngl": ngl, "n_layers_gpu": max(ngl - 1, 0), "n_units_gpu": ngl, "split": 0 < ngl < 3,
                     "f_units": ngl / 3, "B_gpu": 1e8 * ngl, "B_cpu": 1e8 * (3 - ngl), "vram_est_mib": 100.0 * ngl,
                     "vram_label": "fits", **{f"t_{k}": t for k in predict.METHODS}})
    pred = {"microbench": {"bw_gpu_gbs": 250.0, "bw_cpu_gbs": 40.0},
            "primary": {"parameter_set": "fixed", "overhead": "per_layer", "model": "M1_fixed"},
            "parameter_sets": {"fixed": {"params": {"c_cpu_unit_s": 5e-5, "c_gpu_unit_s": 5e-5}}},
            "predictions": {mk: prow}}
    pp = tmp_path / "pred.json"
    pp.write_text(json.dumps(pred))
    rows = []

    def run(ngl, session, t, ts, flagged=False, noise=0.0):
        s = [t * 128e9 * (1 + noise * (-1) ** i) for i in range(5)]
        rows.append({"phase": "test", "model_key": mk, "plan": {"ngl": ngl}, "status": "ok", "session": session,
                     "timestamp": ts, "t_token_s_mean": t, "suspect_sysmem_fallback": flagged,
                     "vram_free_at_load_mib": 7000, "bench": [{"samples_ns": s, "n_gen": 128}]})
    for session, day in (("day1", "18"), ("day2", "20")):
        for ngl in range(4):
            t = prow[ngl]["t_M1_fixed"] * (2.0 if ngl == 2 else 1.0)
            run(ngl, session, t, f"2026-11-{day}T01:00:{ngl:02d}", flagged=ngl == 2)
    run(1, "day1", 1.0, "2026-11-18T00:00:00", noise=0.1)    # replaced first run (earlier, unstable)
    rp = tmp_path / "results.jsonl"
    rp.write_text("\n".join(json.dumps(r) for r in rows))
    argv = ["evaluate", "--predictions", str(pp), "--results", str(rp), "--bytes-dir", str(tmp_path),
            "--out", str(tmp_path), "--tag", "t"] + (["--include-flagged"] if include_flagged else [])
    assert predict.main(argv) == 0
    ev = json.loads((tmp_path / "evaluation_t.json").read_text())
    return ev["metrics"][mk], ev


def test_evaluate_reports_fallback_flagged_runs_apart(tmp_path):
    m, ev = _synthetic_evaluation(tmp_path, include_flagged=False)
    assert m["all"]["M1_fixed"]["n"] == 3 and m["all"]["M1_fixed"]["mape_pct"] < 1e-9
    assert [f["ngl"] for f in m["fallback_flagged"]] == [2]
    assert abs(m["fallback_flagged"][0]["err_pct_M1_fixed"] + 50.0) < 1e-9
    assert ev["vram_label_vs_outcome"]["fits"]["ok_flagged"] == 1
    m2, _ = _synthetic_evaluation(tmp_path, include_flagged=True)
    assert m2["all"]["M1_fixed"]["n"] == 4 and m2["fallback_flagged"] == []
    assert abs(m2["all"]["M1_fixed"]["mape_pct"] - 12.5) < 1e-9


def test_evaluate_uses_the_repeat_and_its_cv(tmp_path):
    import csv
    _synthetic_evaluation(tmp_path, include_flagged=False)
    with (tmp_path / "residuals_t.csv").open(encoding="utf-8") as fh:
        r1 = next(r for r in csv.DictReader(fh) if r["ngl"] == "1")
    assert abs(float(r1["err_pct_M1_fixed"])) < 1e-9          # the wrong first run is not used
    assert float(r1["cv_max"]) > 0.03 and float(r1["cv_used_max"]) < 1e-9
    assert r1["unstable"] == "False" and r1["suspect_sysmem_fallback"] == "False"


def test_session_summary():
    lines = [{"session_diff_pct": 2.0}, {"session_diff_pct": -4.0}, {"session_diff_pct": None}]
    s = predict.session_summary(lines)
    assert s["n"] == 2 and s["max_abs_pct"] == 4.0 and s["mean_pct"] == -1.0
