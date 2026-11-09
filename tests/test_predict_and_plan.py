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
