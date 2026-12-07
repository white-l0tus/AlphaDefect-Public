"""Shared helpers for the sts2rl core-refactor gate (Wave 0A).

Every gate script resolves the tree under test from ``--root`` (default: the tree this file lives in) and puts
``<root>/python`` first on ``sys.path`` so the *tree under test* is imported, not some other checkout.
Digests are canonical sha256 over a structure walk (dict keys sorted, sets sorted, tensors/arrays by dtype+shape+raw
bytes), so they are independent of pickling details, PYTHONHASHSEED and file paths.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

GATE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = GATE_DIR.parents[1]
BASELINE_DIR = GATE_DIR / "baseline"
# Large fixtures (recorded engine stream, frozen trajectory items) live outside git; their content digest is pinned in baseline/.
CACHE_DIR = Path(os.environ.get("REFACTOR_GATE_CACHE", Path.home() / "refactor_gate_cache"))
# Defaults for sts2-builder; override with STS2_HEADLESS_DLL (dotnet is found by sts2env.runtime).
ENGINE_DLL = Path(os.environ.get("STS2_HEADLESS_DLL", "/home/bluearan/sts2/AlphaDefect-Public/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"))

# Live run10_v4a config (Vast 3-GPU DDP + Rust actors). baseline/run10_v4a_config.json is its byte copy; every gate config
# (F1 variants, F5 dry resume, F6 actor, F0-b/F0-c "prod") is derived from the committed copy so the gate does not move when
# the experiments/ file is edited. config_source_info() reports whether the two still agree.
SOURCE_CONFIG = Path(os.environ.get("REFACTOR_GATE_SOURCE_CONFIG", "/home/bluearan/sts2/experiments/fool114/run10_v4a_config.json"))
BASE_CONFIG = BASELINE_DIR / "run10_v4a_config.json"
# CPU scale-down of the model (F1 replay, F6 actor). xmem_layers must index the 2 layers.
SCALE_MODEL = {"d": 64, "layers": 2, "heads": 4, "ff_mult": 2, "xmem_layers": [1]}

THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1"}


def use_root(root: str | Path | None) -> Path:
    """Put <root>/python and the gate's own tools/ dir first on sys.path; returns the resolved root."""
    root = Path(root or DEFAULT_ROOT).resolve()
    for p in (str(GATE_DIR.parent), str(root / "python")):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    for k, v in THREAD_ENV.items():
        os.environ.setdefault(k, v)
    return root


def child_env(root: Path, **extra) -> dict:
    """Environment for gate subprocesses: tree-under-test first on PYTHONPATH, single-threaded BLAS."""
    pp = os.pathsep.join([str(root / "python"), str(GATE_DIR.parent)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    return {**os.environ, **THREAD_ENV, "PYTHONPATH": pp, "PYTHONHASHSEED": "0", "PYTHONUNBUFFERED": "1", **extra}


class Digest:
    """Canonical structural sha256."""

    def __init__(self):
        self.h = hashlib.sha256()

    def add(self, x) -> "Digest":
        import numpy as np
        try:
            import torch
        except ImportError:     # pragma: no cover
            torch = None
        h = self.h
        if isinstance(x, dict):
            h.update(b"{")
            for k in sorted(x, key=repr):
                self.add(k); self.add(x[k])
            h.update(b"}")
        elif isinstance(x, (set, frozenset)):        # hash-seed independent order
            h.update(b"S")
            for v in sorted(x, key=repr):
                self.add(v)
            h.update(b"$")
        elif isinstance(x, (list, tuple)):
            h.update(b"[" if isinstance(x, list) else b"(")
            for v in x:
                self.add(v)
            h.update(b"]")
        elif torch is not None and isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            h.update(f"T{tuple(t.shape)}{t.dtype}".encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        elif isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            h.update(f"A{a.shape}{a.dtype.str}".encode())
            h.update(a.tobytes() if a.dtype != object else repr(a.tolist()).encode())
        elif isinstance(x, (bytes, bytearray)):
            h.update(b"B" + len(x).to_bytes(8, "little") + bytes(x))
        elif isinstance(x, float):
            h.update(b"F" + float(x).hex().encode())
        elif isinstance(x, (np.generic,)):
            self.add(x.item())
        elif x is None or isinstance(x, (bool, int, str)):
            h.update(repr(x).encode() + b"\0")
        elif hasattr(x, "__dict__") and not isinstance(x, type):
            h.update(f"O{type(x).__name__}".encode())
            self.add(vars(x))
        else:
            h.update(f"R{type(x).__name__}:{x!r}".encode())
        return self

    def hex(self) -> str:
        return self.h.hexdigest()


def digest(x) -> str:
    return Digest().add(x).hex()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host_info() -> dict:
    """CPU / library fingerprint. torch CPU numerics (init, forward, training) depend on it in the low bits: on
    sts2-builder a Spot restart moved the VM from AMD EPYC 7B12 to Intel Xeon (both AVX2) and every numeric digest changed
    while the actor's discrete actions stayed identical. Numeric baselines are therefore only comparable on the same host key."""
    import platform

    import numpy
    import torch
    cpu = {}
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition(":")
                k = k.strip()
                if k in ("vendor_id", "cpu family", "model", "model name") and k not in cpu:
                    cpu[k] = v.strip()
                if not line.strip() and cpu:
                    break
    except OSError:
        cpu["model name"] = platform.processor()
    info = {"cpu": cpu.get("model name", ""), "vendor": cpu.get("vendor_id", ""), "family": cpu.get("cpu family", ""),
            "model": cpu.get("model", ""), "isa": torch.backends.cpu.get_cpu_capability(), "torch": torch.__version__,
            "numpy": numpy.__version__, "python": platform.python_version(),
            "env": {k: os.environ[k] for k in ("ATEN_CPU_CAPABILITY", "MKL_CBWR", "DNNL_MAX_CPU_ISA") if k in os.environ}}
    info["key"] = digest(info)[:16]
    return info


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run10_config() -> dict:
    """The committed run10_v4a config (TrainConfig fields + "model")."""
    return read_json(BASE_CONFIG)


def config_source_info() -> dict:
    info = {"path": "tools/refactor_gate/baseline/run10_v4a_config.json", "sha256": file_sha256(BASE_CONFIG), "source": str(SOURCE_CONFIG)}
    if SOURCE_CONFIG.exists():
        info["source_sha256"] = file_sha256(SOURCE_CONFIG)
        info["same_as_source"] = info["source_sha256"] == info["sha256"]
    return info
