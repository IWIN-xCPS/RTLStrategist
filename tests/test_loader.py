"""Unit tests for BenchmarkLoader."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.loader import BenchmarkLoader


@pytest.fixture
def fake_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RTLSTRATEGIST_DATA_ROOT", str(tmp_path))
    return tmp_path


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def test_loader_unknown_benchmark_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        BenchmarkLoader.load("notabench", "test")  # type: ignore[arg-type]


def test_loader_missing_file_raises(fake_data_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        BenchmarkLoader.load("cvdp", "test")


def test_loader_cvdp(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "cvdp" / "test.jsonl", [
        {"task_id": "c1", "description": "desc", "module_signature": "module m;",
         "testbench": "tb", "category": "arith", "difficulty": "easy"},
        {"task_id": "c2", "description": "d2", "module_signature": "module n;",
         "category": "ctrl"},
    ])
    specs = BenchmarkLoader.load("cvdp", "test")
    assert len(specs) == 2
    assert specs[0]["task_id"] == "c1"
    assert specs[0]["description"] == "desc"
    assert specs[0]["metadata"]["category"] == "arith"
    assert specs[1]["testbench"] is None


def test_loader_subset_filter(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "cvdp" / "test.jsonl", [
        {"task_id": "c1", "description": "x", "module_signature": "",
         "category": "arith"},
        {"task_id": "c2", "description": "y", "module_signature": "",
         "category": "ctrl"},
    ])
    out = BenchmarkLoader.load("cvdp", "test", subset="arith")
    assert len(out) == 1 and out[0]["task_id"] == "c1"


def test_loader_rtllm_alternate_keys(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "rtllm" / "test.jsonl", [
        {"name": "alu", "spec": "do alu", "header": "module alu;",
         "tb": "tb code", "golden": "ref code"},
    ])
    specs = BenchmarkLoader.load("rtllm-v2", "test")
    assert specs[0]["task_id"] == "alu"
    assert specs[0]["description"] == "do alu"
    assert specs[0]["module_signature"] == "module alu;"
    assert specs[0]["testbench"] == "tb code"
    assert specs[0]["reference_rtl"] == "ref code"
    assert specs[0]["metadata"]["benchmark"] == "rtllm-v2"


def test_loader_rtllm_v20_preserves_benchmark_name(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "rtllm_v2" / "test.jsonl", [
        {"name": "alu", "spec": "do alu", "header": "module alu;",
         "tb": "tb code", "golden": "ref code",
         "metadata": {"benchmark": "rtllm-v2.0", "top_module": "alu"}},
    ])
    specs = BenchmarkLoader.load("rtllm-v2.0", "test")
    assert specs[0]["metadata"]["benchmark"] == "rtllm-v2.0"
    assert specs[0]["metadata"]["top_module"] == "alu"


def test_import_cvdp_cid03_from_official_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    script = Path(__file__).resolve().parent.parent / "scripts" / "import_cvdp_cid03.py"
    spec = importlib.util.spec_from_file_location("import_cvdp_cid03", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw = tmp_path / "raw" / "cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl"
    _write_jsonl(raw, [
        {
            "id": "cvdp_copilot_fifo_0001",
            "categories": ["cid003", "hard"],
            "input": {"prompt": "Design RTL.\nModule Name:\n`fifo_core`\n"},
            "output": {"response": "", "context": {"rtl/fifo_core.sv": ""}},
            "harness": {"files": {
                "src/.env": "VERILOG_SOURCES = /code/rtl/fifo_core.sv\nTOPLEVEL = fifo_core\n",
                "src/test_fifo.py": "def test_placeholder(): pass\n",
            }},
        },
        {
            "id": "cvdp_other",
            "categories": ["cid004", "easy"],
            "input": {"prompt": "not cid003"},
        },
    ])
    out = tmp_path / "data" / "cvdp" / "test.jsonl"

    mod.import_cvdp_cid03(tmp_path / "raw", out)

    monkeypatch.setenv("RTLSTRATEGIST_DATA_ROOT", str(tmp_path / "data"))
    specs = BenchmarkLoader.load("cvdp", "test", subset="cid003")
    assert len(specs) == 1
    assert specs[0]["task_id"] == "cvdp_copilot_fifo_0001"
    assert specs[0]["module_signature"] == "module fifo_core"
    assert specs[0]["metadata"]["benchmark"] == "cvdp"
    assert specs[0]["metadata"]["subset"] == "cid003"
    assert specs[0]["metadata"]["difficulty"] == "hard"
    assert specs[0]["metadata"]["cvdp_target_files"] == ["rtl/fifo_core.sv"]
    assert "src/test_fifo.py" in specs[0]["metadata"]["cvdp_harness"]["files"]


def test_loader_verilogeval_v2_ext_alternate_keys(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "verilogeval_v2_ext" / "valid.jsonl", [
        {"name": "v1", "detail_description": "stuff", "prompt": "module v1;",
         "test": "tb", "canonical_solution": "soln"},
    ])
    specs = BenchmarkLoader.load("verilogeval-v2-ext", "valid")
    assert specs[0]["task_id"] == "v1"
    assert specs[0]["module_signature"] == "module v1;"
    assert specs[0]["reference_rtl"] == "soln"


def test_loader_chipbench_minimal(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "chipbench" / "train.jsonl", [
        {"id": "x", "description": "d", "module_signature": "m"},
    ])
    specs = BenchmarkLoader.load("chipbench", "train")
    assert specs[0]["task_id"] == "x"
    assert specs[0]["metadata"]["benchmark"] == "chipbench"


def test_loader_skips_blank_lines(fake_data_root: Path) -> None:
    p = fake_data_root / "cvdp" / "test.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('{"task_id":"a","description":"","module_signature":""}\n\n\n')
    assert len(BenchmarkLoader.load("cvdp", "test")) == 1


def test_loader_cfa_preserves_frozen_judges_and_name(fake_data_root: Path) -> None:
    _write_jsonl(fake_data_root / "cfa" / "test.jsonl", [
        {
            "task_id": "cfa-1",
            "description": "counterfactual task",
            "module_signature": "module cfa_1;",
            "testbench": "frozen tb",
            "reference_rtl": "frozen ref",
            "metadata": {"benchmark": "verilogeval", "pool_fingerprint": "fp-1"},
        }
    ])
    specs = BenchmarkLoader.load("cfa", "test")
    assert specs[0]["task_id"] == "cfa-1"
    assert specs[0]["testbench"] == "frozen tb"
    assert specs[0]["reference_rtl"] == "frozen ref"
    assert specs[0]["metadata"]["benchmark"] == "cfa"
    assert specs[0]["metadata"]["pool_fingerprint"] == "fp-1"
