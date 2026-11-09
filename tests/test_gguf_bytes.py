"""Unit tests for the byte model (scripts/gguf_bytes.py). Run: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gguf_bytes as gb  # noqa: E402

N_LAYER = 4
LAYER = [10, 20, 30, 40]          # different per layer, so placement order matters
EMBD, VOCAB, OUT, NORM = 1000, 100, 500, 5


def tensors(tied: bool):
    ts = [gb.TensorInfo("token_embd.weight", [8, VOCAB], "Q8_0", 800, EMBD),
          gb.TensorInfo("output_norm.weight", [8], "F32", 8, NORM)]
    if not tied:
        ts.append(gb.TensorInfo("output.weight", [8, VOCAB], "Q6_K", 800, OUT))
    for i, b in enumerate(LAYER):  # split each layer over two tensors
        ts.append(gb.TensorInfo(f"blk.{i}.attn_q.weight", [8, 8], "Q4_K", 64, b - 1))
        ts.append(gb.TensorInfo(f"blk.{i}.attn_norm.weight", [8], "F32", 8, 1))
    return ts


HP = gb.HParams(arch="qwen2", n_layer=N_LAYER, n_embd=8, n_head=2, n_head_kv=1,
                head_dim_k=4, head_dim_v=4, n_vocab=VOCAB)


def table(tied, **kw):
    g = gb.group_tensors(tensors(tied), N_LAYER, VOCAB)
    return g, {r["ngl"]: r for r in gb.bytes_table(g, HP, compute_mib=0, **kw)}


def test_grouping_untied():
    g, _ = table(False)
    assert g.layer_bytes == LAYER
    assert not g.tied_embeddings
    assert g.output_matrix_bytes == OUT
    assert g.embd_row_bytes == EMBD / VOCAB


def test_placement_output_layer_first():
    # llama.cpp b12224: ngl=1 offloads only the output layer, then the last layers
    assert gb.placement(0, 4) == ([], False)
    assert gb.placement(1, 4) == ([], True)
    assert gb.placement(2, 4) == ([3], True)
    assert gb.placement(4, 4) == ([1, 2, 3], True)
    assert gb.placement(5, 4) == ([0, 1, 2, 3], True)
    assert gb.placement(99, 4) == ([0, 1, 2, 3], True)
    assert gb.placement(4, 4, "legacy") == ([0, 1, 2, 3], False)


@pytest.mark.parametrize("ngl,b_gpu,b_cpu", [
    (0, 0, 100 + OUT + NORM + 10),
    (1, OUT + NORM, 100 + 10),
    (2, 40 + OUT + NORM, 60 + 10),
    (4, 90 + OUT + NORM, 10 + 10),
    (5, 100 + OUT + NORM, 10),
])
def test_bytes_per_token_untied(ngl, b_gpu, b_cpu):
    _, t = table(False)
    assert t[ngl]["B_gpu"] == b_gpu
    assert t[ngl]["B_cpu"] == b_cpu
    assert t[ngl]["B_total"] == 100 + OUT + NORM + 10  # constant over ngl


def test_tied_output_reads_token_embd_and_duplicates_it_in_vram():
    _, t = table(True)
    # output matrix = token_embd (1000 B), read in full on the output-layer device
    assert t[0]["B_cpu"] == 100 + EMBD + NORM + 10
    assert t[1]["B_gpu"] == EMBD + NORM
    # VRAM holds a copy, host memory keeps token_embd for the row lookup
    assert t[1]["resident_gpu_weights"] == EMBD + NORM
    assert t[1]["resident_cpu_weights"] == 100 + EMBD
    # no double counting in host memory while the output layer is on the CPU
    assert t[0]["resident_cpu_weights"] == 100 + EMBD + NORM
    assert t[5]["resident_gpu_weights"] + t[5]["resident_cpu_weights"] == 100 + NORM + 2 * EMBD


def test_embd_row_zero():
    g = gb.group_tensors(tensors(False), N_LAYER, VOCAB, embd_row="zero")
    r = gb.bytes_row(g, HP, 5, compute_mib=0)
    assert r["B_cpu"] == 0


def test_kv_and_vram_label():
    g, _ = table(False)
    # 256 cells x 1 kv head x (4 + 4) dims x 2 bytes = 4096 B per layer
    r = gb.bytes_row(g, HP, 3, n_ctx=128, ctx_pad=256, compute_mib=0)
    assert r["kv_cells"] == 256
    assert r["kv_gpu"] == 2 * 4096 and r["kv_cpu"] == 2 * 4096
    small = gb.bytes_row(g, HP, 5, vram_budget_mib=1e-6, borderline_mib=0, compute_mib=0)
    assert small["vram_label"] == "exceeds"
    big = gb.bytes_row(g, HP, 5, vram_budget_mib=100, borderline_mib=1, compute_mib=0)
    assert big["vram_label"] == "fits"


def test_real_gguf_roundtrip(tmp_path):
    """Write a tiny GGUF with the gguf package and read it back through read_gguf."""
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(str(path), "qwen2")
    w.add_block_count(2)
    w.add_embedding_length(8)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_tensor("token_embd.weight", np.zeros((16, 8), dtype=np.float32))
    w.add_tensor("output_norm.weight", np.zeros(8, dtype=np.float32))
    for i in range(2):
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((8, 8), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    ts, hp, meta = gb.read_gguf(path)
    assert hp.n_layer == 2 and hp.n_head_kv == 1 and hp.head_dim_k == 4 and hp.n_vocab == 16
    g = gb.group_tensors(ts, hp.n_layer, hp.n_vocab)
    assert g.tied_embeddings
    assert g.layer_bytes == [128, 128]
    assert g.output_matrix_bytes == 16 * 8 * 4
    assert meta["tensor_bytes"] == 512 + 32 + 256
    assert meta["file_bytes"] > meta["tensor_bytes"]


LOG = """\
llama_model_loader: loaded meta data with 38 key-value pairs and 290 tensors from x.gguf
llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4060 Laptop GPU) (0000:01:00.0) - 7106 MiB free
0.00.279.197 D load_tensors: layer   0 assigned to device CPU, is_swa = 0
0.00.279.197 D load_tensors: layer   1 assigned to device CUDA0, is_swa = 0
load_tensors: offloaded 2/2 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   265.09 MiB
load_tensors:   CPU_Mapped model buffer size =    70.43 MiB
load_tensors:   CPU_REPACK model buffer size =    10.00 MiB
load_tensors:        CUDA0 model buffer size =   176.13 MiB
llama_context: n_ctx                 = 256
llama_kv_cache:      CUDA0 KV buffer size =     0.50 MiB
llama_kv_cache:        CPU KV buffer size =     2.50 MiB
sched_reserve: graph (pp bs=256, tg bs=1): nodes = 825 / 825, splits = 282 / 2, input objects = 4 / 4
sched_reserve:      CUDA0 compute buffer size =   151.88 MiB
sched_reserve:  CUDA_Host compute buffer size =     4.78 MiB
llama_model_loader: loaded meta data with 38 key-value pairs and 290 tensors from x.gguf
load_tensors:        CUDA0 model buffer size =   999.00 MiB
"""


def test_parse_llama_log():
    info = gb.parse_llama_log(LOG)
    assert info["n_loads"] == 2                    # second load ignored
    assert info["offloaded"] == 2 and info["offloadable"] == 2
    assert info["free_mib"] == 7106
    assert info["model_gpu_mib"] == pytest.approx(176.13)
    assert info["model_cpu_mib"] == pytest.approx(265.09 + 70.43 + 10.00)
    assert info["kv_gpu_mib"] == 0.5 and info["kv_cpu_mib"] == 2.5
    assert info["compute_gpu_mib"] == pytest.approx(151.88)   # CUDA_Host is host memory
    assert info["graph_splits"] == 2 and info["graph_splits_pp"] == 282
    assert info["layer_devices"] == {0: "CPU", 1: "CUDA0"}
    assert info["n_ctx"] == 256


def test_gpu_buffer_names():
    assert gb.is_gpu_buffer("CUDA0")
    for name in ("CPU", "CPU_Mapped", "CPU_REPACK", "CUDA_Host"):
        assert not gb.is_gpu_buffer(name)
