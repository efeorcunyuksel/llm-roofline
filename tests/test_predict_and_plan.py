"""Fit recovers known parameters; sweep values and run classification behave."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_plan  # noqa: E402
import predict  # noqa: E402
import run_bench  # noqa: E402


def synthetic(c_mode="single"):
    a, b, c = 1 / 250e9, 1 / 35e9, 2e-3
    rng = np.random.default_rng(0)
    X, y = [], []
    for size in (0.4e9, 1.0e9, 1.9e9, 4.4e9):
        X.append([0.0, size, 1.0])           # CPU only
        X.append([size, 1e3, 1.0])           # GPU only (one embedding row on the CPU)
    X = np.array(X)
    y = X @ np.array([a, b, c]) * (1 + 0.001 * rng.standard_normal(len(X)))
    return X, y, (a, b, c)


def test_free_fit_recovers_parameters():
    X, y, (a, b, c) = synthetic()
    for loss in ("relative", "absolute"):
        coef = predict.fit_free(X, y, loss)
        assert abs(coef[0] / a - 1) < 0.02 and abs(coef[1] / b - 1) < 0.02
        assert abs(coef[2] / c - 1) < 0.1


def test_fixed_fit_only_moves_intercept():
    X, y, (a, b, c) = synthetic()
    coef = predict.fit_fixed(X, y, a, b, "relative")
    assert coef[0] == a and coef[1] == b
    assert abs(coef[2] / c - 1) < 0.05


def test_per_device_intercept_interpolates():
    p = {"inv_bw_gpu_s_per_byte": 0.0, "inv_bw_cpu_s_per_byte": 0.0, "c_cpu_s": 1.0, "c_gpu_s": 3.0}
    assert predict.c_at(p, "per_device", 0.0) == 1.0
    assert predict.c_at(p, "per_device", 0.5) == 2.0
    assert predict.c_at(p, "per_device", 1.0) == 3.0


def test_sweep_values():
    v = make_plan.sweep_values(28, None)
    assert v[:3] == [0, 1, 2] and v[-6:] == [24, 25, 26, 27, 28, 29]
    assert all(b > a for a, b in zip(v, v[1:]))
    v2 = make_plan.sweep_values(48, 37)
    assert set(range(34, 40)) <= set(v2) and v2[-1] == 49


def test_classify():
    assert run_bench.classify(0, "", [{"avg_ts": 1}]) == "ok"
    # recoverable allocation warning in a successful run stays ok
    assert run_bench.classify(0, "failed to allocate the layer input device buffer", [{}]) == "ok"
    assert run_bench.classify(1, "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB "
                                 "on device 0: cudaMalloc failed: out of memory", None) == "oom"
    assert run_bench.classify(1, "error: failed to load model", None) == "load_failed"
    assert run_bench.classify(124, "[timeout]", None) == "timeout"
