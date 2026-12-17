"""BenchmarkLoader: unified interface for reading normalized RTL benchmarks.

Expected default layout:
  data/<name>/<split>.jsonl
Each JSONL row uses the benchmark's native fields and is normalized into an ``RTLSpec``.
Override the default ``data/`` directory via environment variable ``RTLSTRATEGIST_DATA_ROOT``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Literal, Optional

from src.types import RTLSpec


BenchmarkName = Literal[
    "cvdp", "chipbench", "cfa", "rtllm-v2", "rtllm-v2.0",
    "verilogeval-v2-ext", "verilogeval-v2",
    "synth",
]
Split = Literal["train", "valid", "test"]


_DIR_MAP: dict[BenchmarkName, str] = {
    "cvdp": "cvdp",
    "chipbench": "chipbench",
    "cfa": "cfa",
    "rtllm-v2": "rtllm_v2",
    "rtllm-v2.0": "rtllm_v2",
    "verilogeval-v2-ext": "verilogeval_v2_ext",
    "verilogeval-v2": "verilogeval_v2",
    "synth": "synth",
}


def _data_root() -> Path:
    return Path(os.environ.get("RTLSTRATEGIST_DATA_ROOT", "data"))


def _read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _coerce(d: dict, key: str, default=None):
    return d[key] if key in d and d[key] is not None else default


def _normalize_cvdp(d: dict) -> RTLSpec:
    md = dict(_coerce(d, "metadata", {}) or {})
    md.update({
        "benchmark": "cvdp",
        "category": _coerce(d, "category", md.get("category")),
        "subset": _coerce(d, "subset", md.get("subset")),
        "difficulty": _coerce(d, "difficulty", md.get("difficulty")),
    })
    return {
        "task_id": str(_coerce(d, "task_id", _coerce(d, "id", ""))),
        "description": str(_coerce(d, "description", _coerce(d, "prompt", ""))),
        "module_signature": str(_coerce(d, "module_signature", _coerce(d, "header", ""))),
        "testbench": _coerce(d, "testbench"),
        "reference_rtl": _coerce(d, "reference_rtl", _coerce(d, "ref")),
        "metadata": md,
    }


def _normalize_cfa(d: dict) -> RTLSpec:
    md = dict(_coerce(d, "metadata", {}) or {})
    md["benchmark"] = "cfa"
    return {
        "task_id": str(_coerce(d, "task_id", "")),
        "description": str(_coerce(d, "description", "")),
        "module_signature": str(_coerce(d, "module_signature", "")),
        "testbench": _coerce(d, "testbench"),
        "reference_rtl": _coerce(d, "reference_rtl"),
        "metadata": md,
    }


def _normalize_rtllm(d: dict) -> RTLSpec:
    md = dict(_coerce(d, "metadata", {}) or {})
    return {
        "task_id": str(_coerce(d, "task_id", _coerce(d, "name", ""))),
        "description": str(_coerce(d, "description", _coerce(d, "spec", ""))),
        "module_signature": str(_coerce(d, "module_signature", _coerce(d, "header", ""))),
        "testbench": _coerce(d, "testbench", _coerce(d, "tb")),
        "reference_rtl": _coerce(d, "reference_rtl", _coerce(d, "golden")),
        "metadata": {**md, "benchmark": md.get("benchmark", "rtllm-v2")},
    }


def _normalize_verilogeval(d: dict) -> RTLSpec:
    md = dict(_coerce(d, "metadata", {}) or {})
    return {
        "task_id": str(_coerce(d, "task_id", _coerce(d, "name", ""))),
        "description": str(_coerce(d, "description", _coerce(d, "detail_description", ""))),
        "module_signature": str(_coerce(d, "module_signature", _coerce(d, "prompt", ""))),
        "testbench": _coerce(d, "testbench", _coerce(d, "test")),
        "reference_rtl": _coerce(d, "reference_rtl", _coerce(d, "canonical_solution")),
        "metadata": {**md, "benchmark": md.get("benchmark") or "verilogeval"},
    }


def _normalize_chipbench(d: dict) -> RTLSpec:
    md = dict(_coerce(d, "metadata", {}) or {})
    md.update({
        "benchmark": "chipbench",
        "category": _coerce(d, "category"),
        "difficulty": _coerce(d, "difficulty"),
    })
    return {
        "task_id": str(_coerce(d, "task_id", _coerce(d, "id", ""))),
        "description": str(_coerce(d, "description", _coerce(d, "prompt", ""))),
        "module_signature": str(_coerce(d, "module_signature", _coerce(d, "signature", ""))),
        "testbench": _coerce(d, "testbench", _coerce(d, "test")),
        "reference_rtl": _coerce(d, "reference_rtl", _coerce(d, "ref")),
        "metadata": md,
    }


def _normalize_synth(d: dict) -> RTLSpec:
    return {
        "task_id": str(d.get("task_id", "")),
        "description": str(d.get("description", "")),
        "module_signature": str(d.get("module_signature", "")),
        "testbench": d.get("testbench"),
        "reference_rtl": d.get("reference_rtl"),
        "metadata": {**dict(d.get("metadata") or {}), "benchmark": "synth"},
    }


_NORMALIZERS: dict[BenchmarkName, Callable[[dict], RTLSpec]] = {
    "cvdp": _normalize_cvdp,
    "chipbench": _normalize_chipbench,
    "cfa": _normalize_cfa,
    "rtllm-v2": _normalize_rtllm,
    "rtllm-v2.0": _normalize_rtllm,
    "verilogeval-v2-ext": _normalize_verilogeval,
    "verilogeval-v2": _normalize_verilogeval,
    "synth": _normalize_synth,
}


class BenchmarkLoader:
    @staticmethod
    def load(
        name: BenchmarkName,
        split: Split,
        subset: Optional[str] = None,
        source_path: Optional[Path] = None,
    ) -> list[RTLSpec]:
        if name not in _DIR_MAP:
            raise ValueError(f"unknown benchmark: {name}")
        root = _data_root() / _DIR_MAP[name]
        path = Path(source_path) if source_path is not None else root / f"{split}.jsonl"
        if source_path is None and not path.exists() and name == "rtllm-v2":
            legacy_path = _data_root() / "rtllm" / f"{split}.jsonl"
            if legacy_path.exists():
                path = legacy_path
        if not path.exists():
            raise FileNotFoundError(f"benchmark file missing: {path}")
        records = _read_jsonl(path)
        normalize = _NORMALIZERS[name]
        specs = [normalize(r) for r in records]
        if subset is not None:
            specs = [s for s in specs if s["metadata"].get("category") == subset
                     or s["metadata"].get("subset") == subset]
        return specs
