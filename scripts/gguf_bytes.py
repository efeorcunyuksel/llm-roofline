"""Bytes of weights read per generated token, split by device, for every -ngl.

Reads only the tensor table and metadata of a GGUF file (tensor data is memory
mapped by the reader and never touched). For each value of llama.cpp's
`-ngl n` (0 .. n_layer+1) it reports

  B_gpu, B_cpu   bytes of weights read per generated token on each device
  resident_*     bytes of weights resident in VRAM / host memory
  kv_*           KV-cache size per device
  vram_est       resident GPU weights + GPU KV cache + compute-buffer allowance
  vram_label     fits / borderline / exceeds, against a usable-VRAM budget

Accounting rules (see README, section "Byte model"):
  * Every tensor of every repeating layer blk.<i>.* (attention, MLP, norms,
    biases) is read once per generated token.
  * The output projection is read in full once per token, on the device that
    holds the output layer. If the file has no `output.weight` (tied
    embeddings, e.g. Qwen2.5 0.5B/1.5B/3B), llama.cpp uses `token_embd.weight`
    as the output matrix, and when the output layer is offloaded it loads a
    second copy of that matrix into VRAM.
  * `token_embd.weight` always stays in host memory; per token only one row is
    gathered (default: counted as one quantised row; `--embd-row zero` drops it).
  * Placement for `-ngl n` (llama.cpp b12224, verified from the per-layer
    "layer i assigned to device" lines of a verbose log): the output layer is
    unit index n_layer, and unit il (0..n_layer) is on the GPU iff
    il >= n_layer + 1 - n. So n = 1 offloads ONLY the output layer (output norm +
    output matrix), n = k offloads the output layer plus the last k-1 repeating
    layers, and full offload is n = n_layer + 1. `--offload-order legacy` gives
    the older rule (last n repeating layers, output only when n > n_layer); it is
    kept so `--validate` can show which rule a given build follows.

Usage:
  python scripts/gguf_bytes.py model.gguf [--n-ctx 128] [--out data/processed]
  python scripts/gguf_bytes.py model.gguf --validate llama_stderr.log [...]
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

MIB = common.MIB
# VRAM a llama.cpp process uses outside its reported buffers (CUDA context, cuBLAS
# workspaces): nvidia-smi increase minus (model + KV + compute buffers) was 96.6-104.6 MiB,
# mean ~101 MiB, over 13 fully resident pilot runs. Used ONLY by the sysmem-fallback
# detector in run_bench.py, not in the fits/exceeds label (the pilot showed the usable
# capacity is ~100 MiB above "free at load + compute").
PROCESS_OVERHEAD_MIB = 101.0
LAYER_RE = re.compile(r"^blk\.(\d+)\.")
OUTPUT_NAMES = ("output.weight", "output.bias")
OUTPUT_NORM_PREFIX = "output_norm."
EMBD_NAME = "token_embd.weight"

DEFAULTS = dict(
    n_ctx=128,              # llama-bench -p 0 -n 128 allocates n_prompt + n_gen = 128 cells ...
    ctx_pad=256,            # ... padded to a multiple of 256 (log: "n_ctx = 256")
    kv_type_bytes=2.0,      # f16 K and V (llama-bench -ctk/-ctv default)
    compute_mib=96.0,       # CUDA compute-buffer allowance, pilot-calibrated: the largest
                            # llama-bench "CUDA0 compute buffer size" was 85.4 MiB (14B, full
                            # offload); 96 MiB reproduces all five pilot boundary outcomes
    vram_budget_mib=7100.0, # usable VRAM: llama.cpp reports ~7106 MiB free of 8187 MiB
    borderline_mib=256.0,   # |budget - estimate| below this is labelled "borderline"
    offload_order="llamacpp",
    embd_row="row",
)


# --------------------------------------------------------------------------- data model
@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    dtype: str
    n_elements: int
    n_bytes: int


@dataclass
class HParams:
    arch: str
    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    n_vocab: int | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Groups:
    """Tensor bytes grouped the way llama.cpp places them on devices."""
    layer_bytes: list[int]          # per repeating layer, index = layer id
    embd_bytes: int                 # token_embd.weight (input layer, always CPU)
    embd_row_bytes: float           # one row of token_embd (gathered per token)
    output_matrix_bytes: int        # output.weight, or token_embd if tied
    output_other_bytes: int         # output_norm.*, output.bias
    other_bytes: int                # tensors in none of the groups (kept on CPU)
    other_names: list[str]
    tied_embeddings: bool

    @property
    def output_layer_bytes(self) -> int:
        return self.output_matrix_bytes + self.output_other_bytes


# --------------------------------------------------------------------------- GGUF reading
def _field(reader, key, default=None):
    f = reader.fields.get(key)
    if f is None:
        return default
    try:
        return f.contents()
    except Exception:  # very old gguf package: scalar in parts[data[0]]
        v = f.parts[f.data[0]]
        return bytes(v).decode() if v.dtype.kind == "u" and len(v) > 1 else v.tolist()[0]


def read_gguf(path: Path | str) -> tuple[list[TensorInfo], HParams, dict]:
    """Tensor table, hyper-parameters and file facts of a GGUF file."""
    from gguf import GGML_QUANT_SIZES, GGUFReader

    path = Path(path)
    reader = GGUFReader(str(path), "r")
    tensors: list[TensorInfo] = []
    for t in reader.tensors:
        n_el = int(t.n_elements)
        n_bytes = int(getattr(t, "n_bytes", 0) or 0)
        if n_bytes == 0:  # compute from GGML block size if the reader does not give it
            block, type_size = GGML_QUANT_SIZES[t.tensor_type]
            n_bytes = n_el // block * type_size
        tensors.append(TensorInfo(t.name, [int(s) for s in t.shape], t.tensor_type.name,
                                  n_el, n_bytes))

    arch = _field(reader, "general.architecture", "llama")
    n_embd = int(_field(reader, f"{arch}.embedding_length"))
    n_head = int(_field(reader, f"{arch}.attention.head_count"))
    n_head_kv = int(_field(reader, f"{arch}.attention.head_count_kv", n_head))
    hd = n_embd // n_head
    embd = next((t for t in tensors if t.name == EMBD_NAME), None)
    hp = HParams(
        arch=arch,
        n_layer=int(_field(reader, f"{arch}.block_count")),
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim_k=int(_field(reader, f"{arch}.attention.key_length", hd)),
        head_dim_v=int(_field(reader, f"{arch}.attention.value_length", hd)),
        n_vocab=embd.shape[1] if embd else None,
        extra={
            "name": _field(reader, "general.name"),
            "file_type": _field(reader, "general.file_type"),
            "context_length": _field(reader, f"{arch}.context_length"),
            "feed_forward_length": _field(reader, f"{arch}.feed_forward_length"),
            "gguf_version": _field(reader, "GGUF.version"),
        },
    )
    tensor_bytes = sum(t.n_bytes for t in tensors)
    file_bytes = path.stat().st_size
    meta = {
        "file": path.as_posix(),
        "file_bytes": file_bytes,
        "tensor_bytes": tensor_bytes,
        "non_tensor_bytes": file_bytes - tensor_bytes,  # header, metadata, tokenizer, padding
        "n_tensors": len(tensors),
        "data_offset": int(getattr(reader, "data_offset", 0)),
    }
    return tensors, hp, meta


# --------------------------------------------------------------------------- grouping
def group_tensors(tensors: list[TensorInfo], n_layer: int, n_vocab: int | None = None,
                  embd_row: str = "row") -> Groups:
    layer_bytes = [0] * n_layer
    embd = 0
    out_w = out_other = other = 0
    has_output_w = False
    other_names: list[str] = []
    embd_rows = n_vocab
    for t in tensors:
        m = LAYER_RE.match(t.name)
        if m:
            i = int(m.group(1))
            if i >= n_layer:
                raise ValueError(f"{t.name}: layer index >= block_count {n_layer}")
            layer_bytes[i] += t.n_bytes
        elif t.name == EMBD_NAME:
            embd = t.n_bytes
            embd_rows = embd_rows or (t.shape[1] if len(t.shape) > 1 else None)
        elif t.name == "output.weight":
            out_w, has_output_w = t.n_bytes, True
        elif t.name in OUTPUT_NAMES or t.name.startswith(OUTPUT_NORM_PREFIX):
            out_other += t.n_bytes
        else:
            other += t.n_bytes
            other_names.append(t.name)
    if not embd:
        raise ValueError("token_embd.weight not found")
    tied = not has_output_w
    row = embd / embd_rows if (embd_row == "row" and embd_rows) else 0.0
    return Groups(layer_bytes, embd, row, embd if tied else out_w, out_other, other,
                  other_names, tied)


# --------------------------------------------------------------------------- placement
OFFLOAD_ORDERS = ("llamacpp", "legacy")


def placement(ngl: int, n_layer: int, order: str = "llamacpp") -> tuple[list[int], bool]:
    """(repeating layers on GPU, output layer on GPU) for llama.cpp -ngl `ngl`.

    'llamacpp' (b12224): units 0..n_layer, unit n_layer = output layer; unit il is
    on the GPU iff il >= n_layer + 1 - ngl (output layer is offloaded first).
    'legacy': the last min(ngl, n_layer) repeating layers, output iff ngl > n_layer.
    """
    ngl = max(0, ngl)
    if order == "llamacpp":
        start = max(n_layer + 1 - ngl, 0)
        return list(range(start, n_layer)), ngl >= 1
    if order == "legacy":
        n_rep = min(ngl, n_layer)
        return list(range(n_layer - n_rep, n_layer)), ngl > n_layer
    raise ValueError(f"unknown offload order {order!r}")


def kv_bytes_per_layer(hp: HParams, n_cells: int, kv_type_bytes: float) -> float:
    return n_cells * hp.n_head_kv * (hp.head_dim_k + hp.head_dim_v) * kv_type_bytes


def padded_ctx(n_ctx: int, pad: int) -> int:
    return int(math.ceil(n_ctx / pad) * pad) if pad > 1 else n_ctx


def bytes_row(g: Groups, hp: HParams, ngl: int, *, n_ctx: int = DEFAULTS["n_ctx"],
              ctx_pad: int = DEFAULTS["ctx_pad"], kv_type_bytes: float = DEFAULTS["kv_type_bytes"],
              compute_mib: float = DEFAULTS["compute_mib"],
              vram_budget_mib: float = DEFAULTS["vram_budget_mib"],
              borderline_mib: float = DEFAULTS["borderline_mib"],
              offload_order: str = DEFAULTS["offload_order"]) -> dict:
    """One row of the per-ngl table (all byte quantities in bytes)."""
    n_layer = hp.n_layer
    gpu_layers, out_gpu = placement(ngl, n_layer, offload_order)
    gpu_set = set(gpu_layers)
    lay_gpu = sum(g.layer_bytes[i] for i in gpu_set)
    lay_cpu = sum(b for i, b in enumerate(g.layer_bytes) if i not in gpu_set)
    out_layer = g.output_layer_bytes

    B_gpu = lay_gpu + (out_layer if out_gpu else 0)
    B_cpu = lay_cpu + (0 if out_gpu else out_layer) + g.embd_row_bytes

    res_gpu = B_gpu  # every GPU-resident weight is read once per token
    # Host memory: CPU layers + token_embd + other; output layer only if not offloaded,
    # and for tied embeddings the output matrix IS token_embd (same mmap, not counted twice).
    res_cpu = lay_cpu + g.embd_bytes + g.other_bytes
    if not out_gpu:
        res_cpu += g.output_other_bytes + (0 if g.tied_embeddings else g.output_matrix_bytes)

    n_cells = padded_ctx(n_ctx, ctx_pad)
    kv_layer = kv_bytes_per_layer(hp, n_cells, kv_type_bytes)
    kv_gpu = kv_layer * len(gpu_set)
    kv_cpu = kv_layer * (n_layer - len(gpu_set))
    vram_est = res_gpu + kv_gpu + compute_mib * MIB
    margin = vram_budget_mib * MIB - vram_est
    label = ("borderline" if abs(margin) <= borderline_mib * MIB
             else "fits" if margin > 0 else "exceeds")
    return {
        "ngl": ngl,
        "n_layers_gpu": len(gpu_set),
        "output_on_gpu": out_gpu,
        "offloaded_units": len(gpu_set) + int(out_gpu),   # what llama.cpp prints as X/Y
        "B_gpu": int(round(B_gpu)),
        "B_cpu": int(round(B_cpu)),
        "B_total": int(round(B_gpu + B_cpu)),
        "frac_bytes_gpu": B_gpu / (B_gpu + B_cpu),
        "resident_gpu_weights": int(res_gpu),
        "resident_cpu_weights": int(res_cpu),
        "kv_cells": n_cells,
        "kv_gpu": int(kv_gpu),
        "kv_cpu": int(kv_cpu),
        # KV bytes read per token if attention scans all n_cells cells (llama.cpp pads the
        # active KV range to 256 cells); NOT included in B_gpu/B_cpu.
        "kv_read_gpu": int(kv_gpu),
        "kv_read_cpu": int(kv_cpu),
        "vram_est": int(vram_est),
        "vram_est_mib": vram_est / MIB,
        "vram_margin_mib": margin / MIB,
        "vram_label": label,
    }


def bytes_table(g: Groups, hp: HParams, **kw) -> list[dict]:
    return [bytes_row(g, hp, ngl, **kw) for ngl in range(hp.n_layer + 2)]


# --------------------------------------------------------------------------- log validation
BUF_RE = re.compile(r"load_tensors:\s+(\S+)\s+model buffer size\s*=\s*([\d.]+)\s*MiB")
KV_RE = re.compile(r"(\S+)\s+KV buffer size\s*=\s*([\d.]+)\s*MiB")
COMPUTE_RE = re.compile(r"sched_reserve:\s+(\S+)\s+compute buffer size\s*=\s*([\d.]+)\s*MiB")
OFFLOADED_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU")
LAYER_DEV_RE = re.compile(r"layer\s+(\d+)\s+assigned to device\s+([^,\s]+)")
FREE_RE = re.compile(r"using device\s+(\S+).*?-\s*(\d+)\s*MiB free")
NCTX_RE = re.compile(r"llama_context:\s+n_ctx\s*=\s*(\d+)")
# "graph: nodes = 825, splits = 2" or "graph (pp bs=256, tg bs=1): nodes = 825 / 825, splits = 282 / 2"
SPLITS_RE = re.compile(r"graph.*?nodes\s*=\s*(\d+)(?:\s*/\s*(\d+))?,\s*splits\s*=\s*(\d+)(?:\s*/\s*(\d+))?")
LOAD_START_RE = re.compile(r"llama_model_loader: loaded meta data")


def is_gpu_buffer(name: str) -> bool:
    """CUDA0, CUDA1, ... are device memory; CPU, CPU_Mapped, CPU_REPACK, CUDA_Host are host."""
    return re.fullmatch(r"(CUDA|ROCm|Vulkan|Metal|SYCL)\d*", name) is not None


def parse_llama_log(text: str) -> dict:
    """Extract buffer sizes, offload counts and per-layer devices from a llama.cpp log.

    If the log holds several model loads (llama-bench with several parameter
    sets), only the first load is parsed; `n_loads` reports how many there were.
    """
    loads = [m.start() for m in LOAD_START_RE.finditer(text)]
    if len(loads) > 1:
        text = text[:loads[1]]
    info: dict = {"n_loads": max(1, len(loads)), "model_buffers_mib": {}, "kv_buffers_mib": {},
                  "compute_buffers_mib": {}, "layer_devices": {}}
    for line in text.splitlines():
        if m := BUF_RE.search(line):
            name, mib = m.group(1), float(m.group(2))  # CPU_Mapped may appear in several chunks
            info["model_buffers_mib"][name] = info["model_buffers_mib"].get(name, 0.0) + mib
        elif m := OFFLOADED_RE.search(line):
            info["offloaded"], info["offloadable"] = int(m.group(1)), int(m.group(2))
        elif m := LAYER_DEV_RE.search(line):
            info["layer_devices"][int(m.group(1))] = m.group(2)
        elif m := KV_RE.search(line):
            info["kv_buffers_mib"][m.group(1)] = float(m.group(2))
        elif m := COMPUTE_RE.search(line):
            info["compute_buffers_mib"][m.group(1)] = float(m.group(2))
        elif m := FREE_RE.search(line):
            info.setdefault("device", m.group(1))
            info.setdefault("free_mib", int(m.group(2)))
        elif m := NCTX_RE.search(line):
            info.setdefault("n_ctx", int(m.group(1)))
        elif m := SPLITS_RE.search(line):
            # with two numbers the second is the token-generation (batch 1) graph
            info.setdefault("graph_nodes", int(m.group(2) or m.group(1)))
            info.setdefault("graph_splits", int(m.group(4) or m.group(3)))
            if m.group(4):
                info.setdefault("graph_splits_pp", int(m.group(3)))
    gpu = sum(v for k, v in info["model_buffers_mib"].items() if is_gpu_buffer(k))
    cpu = sum(v for k, v in info["model_buffers_mib"].items() if not is_gpu_buffer(k))
    info["model_gpu_mib"], info["model_cpu_mib"] = gpu, cpu
    info["kv_gpu_mib"] = sum(v for k, v in info["kv_buffers_mib"].items() if is_gpu_buffer(k))
    info["kv_cpu_mib"] = sum(v for k, v in info["kv_buffers_mib"].items() if not is_gpu_buffer(k))
    info["compute_gpu_mib"] = sum(v for k, v in info["compute_buffers_mib"].items()
                                  if is_gpu_buffer(k))
    return info


def _pct(computed: float, reported: float) -> float | None:
    if reported == 0:
        return 0.0 if abs(computed) < 0.5 else None
    return 100.0 * (computed - reported) / reported


def validate(g: Groups, hp: HParams, log_path: Path, tol_pct: float = 2.0,
             kv_type_bytes: float = DEFAULTS["kv_type_bytes"], ctx_pad: int = 1) -> dict:
    """Compare computed resident bytes with the buffer sizes in a llama.cpp log."""
    info = parse_llama_log(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    if "offloaded" not in info:
        raise ValueError(f"{log_path}: no 'offloaded X/Y layers' line (run with -v?)")
    x, y = info["offloaded"], info["offloadable"]
    if y != hp.n_layer + 1:
        print(f"  warning: log says {y} offloadable layers, GGUF n_layer+1 = {hp.n_layer + 1}")
    # offloaded X = min(ngl, n_layer+1) -> ngl = X reproduces the same placement
    ngl = x
    n_ctx = info.get("n_ctx", DEFAULTS["n_ctx"])
    row = bytes_row(g, hp, ngl, n_ctx=n_ctx, ctx_pad=ctx_pad, kv_type_bytes=kv_type_bytes)
    checks = []

    def check(name, computed_mib, reported_mib):
        pct = _pct(computed_mib, reported_mib)
        ok = pct is not None and abs(pct) <= tol_pct
        checks.append({"item": name, "computed_mib": computed_mib, "reported_mib": reported_mib,
                       "diff_pct": pct, "pass": ok})

    check("model buffers on GPU", row["resident_gpu_weights"] / MIB, info["model_gpu_mib"])
    check("model buffers on host", row["resident_cpu_weights"] / MIB, info["model_cpu_mib"])
    if info["kv_buffers_mib"]:
        check("KV cache on GPU", row["kv_gpu"] / MIB, info["kv_gpu_mib"])
        check("KV cache on host", row["kv_cpu"] / MIB, info["kv_cpu_mib"])

    order_result = None
    if info["layer_devices"]:
        def dev_ok(order):
            gl, out_gpu = placement(ngl, hp.n_layer, order)
            want = {i: (i in gl) for i in range(hp.n_layer)}
            want[hp.n_layer] = out_gpu
            got = {i: is_gpu_buffer(d) for i, d in info["layer_devices"].items()}
            return all(want.get(i) == v for i, v in got.items())
        order_result = {o: dev_ok(o) for o in OFFLOAD_ORDERS}
        checks.append({"item": "per-layer devices match offload order 'llamacpp'",
                       "pass": order_result["llamacpp"], "detail": order_result})
    return {"log": Path(log_path).as_posix(), "ngl_equiv": ngl, "offloaded": f"{x}/{y}",
            "n_ctx_log": info.get("n_ctx"), "free_mib": info.get("free_mib"),
            "graph_splits": info.get("graph_splits"),
            "compute_gpu_mib": info["compute_gpu_mib"],
            "buffers": info["model_buffers_mib"], "checks": checks,
            "all_pass": all(c["pass"] for c in checks)}


# --------------------------------------------------------------------------- output
def analyse(path: Path, **kw) -> dict:
    tensors, hp, meta = read_gguf(path)
    g = group_tensors(tensors, hp.n_layer, hp.n_vocab, kw.get("embd_row", DEFAULTS["embd_row"]))
    table_kw = {k: v for k, v in kw.items() if k != "embd_row"}
    table = bytes_table(g, hp, **table_kw)
    dtypes: dict[str, int] = {}
    for t in tensors:
        dtypes[t.dtype] = dtypes.get(t.dtype, 0) + t.n_bytes
    return {
        "model": common.model_key(path),
        "created": common.now_iso(),
        "repo_commit": common.git_commit(),
        **meta,
        "hparams": asdict(hp),
        "tied_embeddings": g.tied_embeddings,
        "groups": {
            "layer_bytes": g.layer_bytes,
            "token_embd_bytes": g.embd_bytes,
            "token_embd_row_bytes": g.embd_row_bytes,
            "output_matrix_bytes": g.output_matrix_bytes,
            "output_matrix_source": "token_embd.weight (tied)" if g.tied_embeddings
                                    else "output.weight",
            "output_other_bytes": g.output_other_bytes,
            "other_bytes": g.other_bytes,
            "other_names": g.other_names,
        },
        "bytes_by_dtype": dtypes,
        "assumptions": {**DEFAULTS, **kw,
                        "kv_cells": padded_ctx(kw.get("n_ctx", DEFAULTS["n_ctx"]),
                                               kw.get("ctx_pad", DEFAULTS["ctx_pad"])),
                        "compute_mib_status": "pilot-calibrated 2026-11-09 (largest llama-bench "
                                              "CUDA0 compute buffer 85.4 MiB, rounded up)"},
        "table": table,
    }


def write_outputs(result: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = common.write_json(out_dir / f"bytes_{result['model']}.json", result)
    cp = out_dir / f"bytes_{result['model']}.csv"
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(result["table"][0].keys()))
        w.writeheader()
        w.writerows(result["table"])
    return jp, cp


def print_table(result: dict) -> None:
    hp = result["hparams"]
    print(f"\n{result['model']}  ({hp['arch']}, n_layer={hp['n_layer']}, n_embd={hp['n_embd']}, "
          f"heads={hp['n_head']}/{hp['n_head_kv']} kv, vocab={hp['n_vocab']})")
    print(f"  file {result['file_bytes'] / MIB:9.2f} MiB, tensors {result['tensor_bytes'] / MIB:9.2f} MiB, "
          f"non-tensor (metadata) {result['non_tensor_bytes'] / MIB:.2f} MiB")
    gr = result["groups"]
    print(f"  tied embeddings: {'yes' if result['tied_embeddings'] else 'no'}; output matrix "
          f"{gr['output_matrix_bytes'] / MIB:.2f} MiB from {gr['output_matrix_source']}; "
          f"token_embd {gr['token_embd_bytes'] / MIB:.2f} MiB")
    if gr["other_names"]:
        print(f"  unclassified tensors (counted as host-resident, not read): {gr['other_names']}")
    print(f"  {'ngl':>3} {'gpuL':>4} {'out':>3} {'B_gpu MiB':>10} {'B_cpu MiB':>10} "
          f"{'total MiB':>10} {'VRAM est MiB':>12} {'margin':>8}  label")
    for r in result["table"]:
        print(f"  {r['ngl']:>3} {r['n_layers_gpu']:>4} {'G' if r['output_on_gpu'] else 'C':>3} "
              f"{r['B_gpu'] / MIB:10.2f} {r['B_cpu'] / MIB:10.2f} {r['B_total'] / MIB:10.2f} "
              f"{r['vram_est_mib']:12.1f} {r['vram_margin_mib']:8.0f}  {r['vram_label']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", nargs="+", type=Path, help="GGUF file(s)")
    ap.add_argument("--n-ctx", type=int, default=DEFAULTS["n_ctx"],
                    help="context cells requested (llama-bench: n_prompt+n_gen; default %(default)s)")
    ap.add_argument("--ctx-pad", type=int, default=DEFAULTS["ctx_pad"],
                    help="llama.cpp pads n_ctx to this multiple (default %(default)s)")
    ap.add_argument("--kv-type-bytes", type=float, default=DEFAULTS["kv_type_bytes"])
    ap.add_argument("--compute-mib", type=float, default=DEFAULTS["compute_mib"],
                    help="CUDA compute-buffer allowance in MiB (pilot-calibrated; default %(default)s)")
    ap.add_argument("--vram-budget-mib", type=float, default=DEFAULTS["vram_budget_mib"],
                    help="usable VRAM for the fits label (default %(default)s)")
    ap.add_argument("--borderline-mib", type=float, default=DEFAULTS["borderline_mib"])
    ap.add_argument("--offload-order", choices=OFFLOAD_ORDERS, default=DEFAULTS["offload_order"])
    ap.add_argument("--embd-row", choices=["row", "zero"], default=DEFAULTS["embd_row"],
                    help="count one token_embd row per token on the CPU, or zero")
    ap.add_argument("--out", type=Path, default=common.DATA_PROCESSED)
    ap.add_argument("--no-write", action="store_true", help="print only")
    ap.add_argument("--validate", type=Path, nargs="+", metavar="LOG",
                    help="llama.cpp stderr log(s) (verbose) to compare buffer sizes against")
    ap.add_argument("--tol-pct", type=float, default=2.0)
    a = ap.parse_args(argv)

    kw = dict(n_ctx=a.n_ctx, ctx_pad=a.ctx_pad, kv_type_bytes=a.kv_type_bytes,
              compute_mib=a.compute_mib, vram_budget_mib=a.vram_budget_mib,
              borderline_mib=a.borderline_mib, offload_order=a.offload_order, embd_row=a.embd_row)
    rc = 0
    for path in a.gguf:
        res = analyse(path, **kw)
        print_table(res)
        if not a.no_write:
            jp, cp = write_outputs(res, a.out)
            print(f"  wrote {jp} and {cp.name}")
        if a.validate:
            tensors, hp, _ = read_gguf(path)
            g = group_tensors(tensors, hp.n_layer, hp.n_vocab, a.embd_row)
            for log in a.validate:
                v = validate(g, hp, log, a.tol_pct, a.kv_type_bytes, ctx_pad=1)
                print(f"\n  validate {log.name}: offloaded {v['offloaded']} (ngl-equivalent {v['ngl_equiv']}), "
                      f"n_ctx={v['n_ctx_log']}, free={v['free_mib']} MiB, splits={v['graph_splits']}, "
                      f"CUDA compute buffer={v['compute_gpu_mib']:.2f} MiB")
                for c in v["checks"]:
                    if "computed_mib" in c:
                        pct = "n/a" if c["diff_pct"] is None else f"{c['diff_pct']:+.3f}%"
                        print(f"    {'PASS' if c['pass'] else 'FAIL'}  {c['item']:<24} computed "
                              f"{c['computed_mib']:10.2f} MiB  reported {c['reported_mib']:10.2f} MiB  {pct}")
                    else:
                        print(f"    {'PASS' if c['pass'] else 'FAIL'}  {c['item']}  {c['detail']}")
                rc |= 0 if v["all_pass"] else 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
