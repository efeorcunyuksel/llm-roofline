"""Shared helpers: repository paths, JSON I/O, timestamps, statistics and a
machine fingerprint that is stored next to every measurement."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
FIGURES_DIR = REPO_ROOT / "figures"
ENV_DIR = REPO_ROOT / "env"

# External locations. Override with environment variables on another machine.
LLAMA_DIR = Path(os.environ.get("LLM_ROOFLINE_LLAMA_DIR", "C:/Users/ankal/tools/llama.cpp"))
MODELS_DIR = Path(os.environ.get("LLM_ROOFLINE_MODELS_DIR", "C:/Users/ankal/models/gguf"))

MIB = 1024 ** 2
GIB = 1024 ** 3


# --------------------------------------------------------------------------- time
def now_iso() -> str:
    """Local time with UTC offset, ISO 8601, second resolution."""
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def stamp() -> str:
    """Compact local timestamp for file names, e.g. 20261109-153000."""
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


# --------------------------------------------------------------------------- JSON
def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path: Path | str, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n", encoding="utf-8")
    return path


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=_default) + "\n")


def read_jsonl(paths: Iterable[Path | str]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        with Path(p).open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


# --------------------------------------------------------------------------- stats
def summarize(samples: Sequence[float]) -> dict:
    """Median, quartiles, IQR, mean, std, min, max and n of a list of samples."""
    a = np.asarray(samples, dtype=float)
    if a.size == 0:
        return {"n": 0}
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {
        "n": int(a.size),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
    }


# --------------------------------------------------------------------------- shell
def run_cmd(cmd: Sequence[str], timeout: float | None = 60) -> tuple[int, str, str]:
    """Run a command, return (returncode, stdout, stderr). Never raises on failure."""
    try:
        p = subprocess.run(
            list(map(str, cmd)), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
        )
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired as e:
        return 124, str(e.stdout or ""), str(e.stderr or "") + "\n[timeout]"


def git_commit(repo: Path = REPO_ROOT) -> str | None:
    """Short HEAD hash of the repository, with '-dirty' if there are uncommitted changes."""
    rc, out, _ = run_cmd(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], timeout=10)
    if rc != 0:
        return None
    rc2, dirty, _ = run_cmd(["git", "-C", str(repo), "status", "--porcelain",
                             "--untracked-files=no"], timeout=10)
    return out.strip() + ("-dirty" if rc2 == 0 and dirty.strip() else "")


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- nvidia-smi
NVSMI_FIELDS = [
    "name", "driver_version", "memory.total", "memory.used", "clocks.gr", "clocks.sm",
    "clocks.mem", "clocks.max.sm", "clocks.max.mem", "power.draw", "power.limit",
    "temperature.gpu", "pstate", "pcie.link.gen.current", "pcie.link.width.current",
]


def nvidia_smi_query(fields: Sequence[str] = NVSMI_FIELDS) -> dict | None:
    """One nvidia-smi sample as {field: value}; None if nvidia-smi is unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    rc, out, _ = run_cmd(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        timeout=20)
    if rc != 0 or not out.strip():
        return None
    vals = [v.strip() for v in out.strip().splitlines()[0].split(",")]
    text_fields = {"name", "driver_version", "pstate", "vbios_version"}
    return {f: (v if f in text_fields else to_number(v)) for f, v in zip(fields, vals)}


def to_number(v: str) -> Any:
    """'12' -> 12, '1.5' -> 1.5, anything else unchanged (e.g. 'P8', '[N/A]')."""
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


# --------------------------------------------------------------------------- CPU
def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def cpu_topology() -> list[dict] | None:
    """Physical cores with their logical CPUs and efficiency class (Windows only).

    Uses GetLogicalProcessorInformationEx(RelationProcessorCore). On hybrid Intel
    CPUs the P-cores report a higher EfficiencyClass than the E-cores.
    Returns None on other platforms or on failure.
    """
    if sys.platform != "win32":
        return None
    import ctypes
    import ctypes.wintypes as wt
    import struct

    k32 = ctypes.windll.kernel32
    n = wt.DWORD(0)
    k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
        return None
    raw, off, cores = buf.raw, 0, []
    while off < n.value:
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship, Size, then
        # PROCESSOR_RELATIONSHIP: Flags, EfficiencyClass, Reserved[20], GroupCount,
        # GroupMask[] (GROUP_AFFINITY = 8-byte mask, 2-byte group, 6 bytes reserved).
        _rel, size = struct.unpack_from("<II", raw, off)
        flags, eff = struct.unpack_from("<BB", raw, off + 8)
        group_count, = struct.unpack_from("<H", raw, off + 30)
        cpus: list[int] = []
        for g in range(group_count):
            mask, grp = struct.unpack_from("<QH", raw, off + 32 + 16 * g)
            cpus += [i + 64 * grp for i in range(64) if mask >> i & 1]
        cores.append({"core": len(cores), "efficiency_class": eff, "smt": bool(flags & 1),
                      "logical_cpus": cpus})
        off += size
    if cores:
        top = max(c["efficiency_class"] for c in cores)
        for c in cores:
            c["type"] = "P" if c["efficiency_class"] == top else "E"
    return cores


def p_core_cpus(n: int | None = None) -> list[int]:
    """First logical CPU of each P-core (one thread per physical P-core)."""
    topo = cpu_topology()
    if not topo:
        raise RuntimeError("CPU topology unavailable; pass the CPU list explicitly")
    cpus = [c["logical_cpus"][0] for c in topo if c["type"] == "P"]
    return cpus[:n] if n else cpus


def cpus_to_mask(cpus: Iterable[int]) -> str:
    """[0, 2, 4] -> '0x15' (bit i = logical CPU i), the format of llama-bench -C."""
    m = 0
    for c in cpus:
        m |= 1 << int(c)
    return hex(m)


def mask_to_cpus(mask: str) -> list[int]:
    m = int(mask, 16)
    return [i for i in range(m.bit_length()) if m >> i & 1]


def parse_cpu_list(s: str) -> list[int]:
    """'0,2,4' or '0-3,8' -> list of ints."""
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# --------------------------------------------------------------------------- llama.cpp
def llama_exe(build: str, name: str = "llama-bench") -> Path:
    """Path of a llama.cpp executable for build 'cpu' or 'cuda'."""
    suffix = ".exe" if sys.platform == "win32" else ""
    return LLAMA_DIR / build / f"{name}{suffix}"


def llama_version(exe: Path | str) -> dict:
    """Parse 'version: 0.9.0-dev (build 12224, commit 806b3c2be)' from `exe --version`."""
    rc, out, err = run_cmd([str(exe), "--version"], timeout=30)
    text = out + err
    m = re.search(r"version:\s*(\S+)\s*\(build\s*(\d+),\s*commit\s*([0-9a-f]+)\)", text)
    info: dict[str, Any] = {"exe": str(exe), "available": rc == 0 and m is not None}
    if m:
        info.update(version=m.group(1), build_number=int(m.group(2)), build_commit=m.group(3))
    m2 = re.search(r"built with (.+)", text)
    if m2:
        info["compiler"] = m2.group(1).strip()
    return info


# --------------------------------------------------------------------------- models
def _manifest_entries(p: Path) -> list[dict]:
    data = read_json(p)
    entries = data["models"] if isinstance(data, dict) and "models" in data else data
    if isinstance(entries, dict):
        entries = [dict(name=k, **v) for k, v in entries.items()]
    return [dict(e, _manifest=p.name) for e in entries]


def load_models() -> list[dict]:
    """Model list: config/models.template.json, with every field overridden by the
    setup manifest models.json at the repository root (path, bytes, sha256) for the
    models it lists. Each entry has 'name' and 'path' or 'filename'."""
    merged: dict[str, dict] = {}
    for p in (CONFIG_DIR / "models.template.json", REPO_ROOT / "models.json"):
        if p.exists():
            for e in _manifest_entries(p):
                merged[e["name"]] = {**merged.get(e["name"], {}), **e}
    return list(merged.values())


def model_path(entry: dict) -> Path:
    p = entry.get("path")
    if p and Path(p).exists():
        return Path(p)
    return MODELS_DIR / entry.get("filename", Path(p).name if p else entry["name"] + ".gguf")


def find_model(name: str) -> dict:
    for e in load_models():
        if e["name"] == name:
            return e
    raise KeyError(f"model {name!r} not in manifest")


def model_key(path_or_name: str | Path) -> str:
    """Short lower-case key used in output file names, e.g. 'qwen2.5-7b-instruct-q4_k_m'."""
    return Path(str(path_or_name)).name.removesuffix(".gguf").lower()


# --------------------------------------------------------------------------- fingerprint
def machine_fingerprint(llama_builds: Sequence[str] = ("cpu", "cuda")) -> dict:
    """Everything needed to identify the hardware and software stack of a run.

    Personal identifiers (host name, serial numbers, GPU UUID) are deliberately not
    recorded, because the data are published."""
    fp: dict[str, Any] = {
        "timestamp": now_iso(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "repo_commit": git_commit(),
    }
    try:
        import psutil
        fp["ram_bytes"] = psutil.virtual_memory().total
        bat = psutil.sensors_battery()
        if bat is not None:
            fp["on_ac_power"] = bool(bat.power_plugged)
            fp["battery_percent"] = bat.percent
    except Exception:  # psutil missing or no battery sensor
        pass
    topo = cpu_topology()
    if topo:
        fp["cpu_topology"] = topo
    gpu = nvidia_smi_query()
    if gpu:
        fp["gpu"] = gpu
    try:
        import torch
        fp["torch"] = torch.__version__
        fp["torch_cuda"] = torch.version.cuda
    except Exception:
        pass
    fp["llama_cpp"] = {b: llama_version(llama_exe(b)) for b in llama_builds
                       if llama_exe(b).exists()}
    return fp
