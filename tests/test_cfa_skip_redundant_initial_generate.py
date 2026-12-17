from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.meta_agent.strategy_sketch import StrategySketch, normalize_strategy_sketch
from src.train import paper_training_harness as harness
from src.types import RTLSpec
from src.utils.operation_ledger import OperationLedger, guarded_call


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_runtime(tmp_path: Path):
    with patch("src.workers.designer.OpenAI"), \
         patch("src.workers.sva_writer.OpenAI"), \
         patch("src.workers.waveform_localizer.OpenAI"), \
         patch("src.workers.planner.OpenAI"):
        from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime
        cfg = LLMConfig(backend="vllm-local", model="worker-a")
        return WorkflowRuntime(cfg, workdir=tmp_path)


def _cfa_spec(task_id: str, variant: str) -> RTLSpec:
    return {
        "task_id": task_id,
        "description": "matched",
        "module_signature": "module m;",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {
            "grpo_cfa_original_task_id": "original-task",
            "grpo_cfa_repeat_index": 0,
            "grpo_cfa_variant": variant,
        },
    }


def test_skip_redundant_initial_generate_off_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_CFA_SKIP_REDUNDANT_INITIAL_GENERATE", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "cache"))

    rt = _make_runtime(tmp_path)
    rt.designer.generate = MagicMock(side_effect=[
        "module baseline; endmodule",
        "module candidate_discarded; endmodule",
    ])
    code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate('prompt')\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )
    baseline = rt.execute_workflow(code, _cfa_spec("base", "__baseline__"))
    candidate = rt.execute_workflow(code, _cfa_spec("cand", "strategy.max_refine_rounds"))

    assert baseline.success and candidate.success
    assert candidate.rtl == baseline.rtl
    assert rt.designer.generate.call_count == 2
    proof = candidate.token_usage["cfa_initial_rtl"]
    assert proof.get("initial_generate_reused_from_cache") is None
    assert proof["worker_calls"] == 1


def test_skip_redundant_initial_generate_opt_in_skips_fixed_field_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CFA_SKIP_REDUNDANT_INITIAL_GENERATE", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "cache"))

    rt = _make_runtime(tmp_path)
    rt.designer.generate = MagicMock(side_effect=[
        "module baseline; endmodule",
        "module family_candidate; endmodule",
    ])
    code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate('prompt')\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )
    baseline = rt.execute_workflow(code, _cfa_spec("base", "__baseline__"))
    fixed = rt.execute_workflow(code, _cfa_spec("fixed", "strategy.max_refine_rounds"))
    family = rt.execute_workflow(code, _cfa_spec("family", "workflow_family"))

    assert baseline.success and fixed.success and family.success
    assert fixed.rtl == baseline.rtl
    assert fixed.intermediate_rtls == [baseline.rtl]
    assert family.rtl == "module family_candidate; endmodule"
    # inner.generate called only twice: baseline + workflow_family (NOT fixed candidate)
    assert rt.designer.generate.call_count == 2

    proof = fixed.token_usage["cfa_initial_rtl"]
    assert proof["mode"] == "candidate_reuse"
    assert proof["initial_generate_reused_from_cache"] is True
    assert proof["reused_initial_calls"] == 1
    assert proof["worker_calls"] == 0
    assert proof["sequence_length"] == 1
    assert proof["generated_sha256"] == f"reused_from_baseline:{proof['returned_sha256']}"
    cache_path = Path(proof["cache_path"])
    assert cache_path.is_file()
    assert _sha256_bytes(cache_path.read_bytes()) == proof["cache_sha256"]


def test_validate_execution_receipt_accepts_cached_candidate_without_worker_ops_and_rejects_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_id = "verimm:unit:cached"
    artifact_id = "verimm_unit_cached__cfa__deadbeef01"
    desc = "Design a 1-bit wire."
    sig = "module top_module(input a, output b);"
    sketch = normalize_strategy_sketch(StrategySketch().to_dict()).to_dict()

    harness_path = tmp_path / "harness.jsonl"
    harness_bytes = (json.dumps({
        "task_id": task_id,
        "partition": "cfa_train",
        "description": desc,
        "module_signature": sig,
        "testbench": "module tb; endmodule",
        "reference_rtl": "module top_module(input a, output b); assign b = a; endmodule",
    }) + "\n").encode("utf-8")
    harness_path.write_bytes(harness_bytes)
    harness_sha = _sha256_bytes(harness_bytes)

    preflight_path = tmp_path / "preflight.json"
    preflight_path.write_bytes(b'{"status":"verified"}\n')
    preflight_sha = _sha256_bytes(preflight_path.read_bytes())

    worker_model_dir = tmp_path / "worker_model"
    worker_model_dir.mkdir()
    (worker_model_dir / "config.json").write_bytes(b'{"model_type":"qwen3_5"}\n')
    worker_cfg_sha = _sha256_bytes((worker_model_dir / "config.json").read_bytes())

    rtl_text = "module top_module(input a, output b); assign b = a; endmodule\n"
    rtl_sha = hashlib.sha256(rtl_text.encode("utf-8")).hexdigest()
    cache_key = hashlib.sha256(f"Qwen/Qwen2.5-Coder-14B-Instruct\nconfig={worker_cfg_sha}\n{task_id}\nrepeat=0".encode()).hexdigest()
    cache_path = tmp_path / "matched-initial-rtl" / f"{cache_key}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "schema_version": "cfa_matched_initial_rtl_v3",
        "original_task_id": task_id,
        "repeat_index": 0,
        "worker_model": "Qwen/Qwen2.5-Coder-14B-Instruct",
        "worker_config_sha256": worker_cfg_sha,
        "cache_key": cache_key,
        "complete": True,
        "rtl_sequence": [{"index": 0, "rtl": rtl_text, "rtl_sha256": rtl_sha}],
    }
    cache_path.write_text(json.dumps(cache_payload) + "\n", encoding="utf-8")
    cache_sha = _sha256_bytes(cache_path.read_bytes())

    artifacts_root = tmp_path / "cfa_artifacts"
    monkeypatch.setenv("RTLSTRATEGIST_CFA_TRAINING_HARNESS", str(harness_path))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_TRAINING_HARNESS_SHA256", harness_sha)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT", str(preflight_path))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256", preflight_sha)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL_PATH", str(worker_model_dir))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", worker_cfg_sha)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_BASE_URL", "http://127.0.0.1:18813/v1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_MODEL", "reference-realizer")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_API_KEY_ENV", "OPENAI_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS", str(artifacts_root))

    class FakeResponse:
        def __init__(self, prompt_t: int, comp_t: int) -> None:
            self.usage = SimpleNamespace(
                prompt_tokens=prompt_t, completion_tokens=comp_t, total_tokens=prompt_t + comp_t,
            )

        def model_dump(self) -> dict:
            return {"ok": True}

    class FakeEvalRunner:
        def __init__(self, realizer, runtime, artifacts_dir, config) -> None:
            self.artifacts_dir = Path(artifacts_dir)

        def run_one(self, spec: dict):
            import os
            ledger = OperationLedger(os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH"))
            guarded_call(
                lambda: FakeResponse(100, 20),
                provider="openai-compatible",
                model="reference-realizer",
                request={"role": "realizer"},
                ledger=ledger,
            )
            tdir = self.artifacts_dir / spec["task_id"]
            tdir.mkdir(parents=True, exist_ok=True)
            verdict = {"passed": True}
            verdict_bytes = (json.dumps(verdict) + "\n").encode("utf-8")
            (tdir / "sealed_official_verdict.json").write_bytes(verdict_bytes)
            sealed_receipt = {
                "schema_version": "rtlstrategist.sealed_judge_receipt.v1",
                "status": "succeeded",
                "verdict": verdict,
                "verdict_sha256": _sha256_bytes(verdict_bytes),
            }
            (tdir / "sealed_official_receipt.json").write_text(json.dumps(sealed_receipt) + "\n", encoding="utf-8")
            rtl_bytes = rtl_text.encode("utf-8")
            (tdir / "final_selected_rtl.sv").write_bytes(rtl_bytes)
            (tdir / "final_selected_rtl.sha256").write_text(_sha256_bytes(rtl_bytes) + "\n", encoding="utf-8")
            result_payload = {
                "task_id": spec["task_id"],
                "pass_at_k": {"1": True},
                "eval_status": "pass",
                "candidates": [{
                    "success": True,
                    "infra_unresolved": False,
                    "generator_metadata": {"model": "reference-realizer", "fallback": False},
                    "trace_summary": {"total_calls": 1, "successful_calls": 1, "failed_calls": 0, "success_rate": 1.0},
                    "sea": {"alignment": 0.5},
                    "reward": {"sim": 1.0},
                    "token_usage": {
                        "prompt": 0,
                        "completion": 0,
                        "by_model": {},
                        "cfa_initial_rtl": {
                            "mode": "candidate_reuse",
                            "initial_generate_reused_from_cache": True,
                            "reused_initial_calls": 1,
                            "worker_calls": 0,
                            "cache_key": cache_key,
                            "cache_path": str(cache_path),
                            "cache_sha256": cache_sha,
                        },
                    },
                    "strategy_sketch": sketch,
                }],
            }
            (tdir / "result.json").write_text(json.dumps(result_payload) + "\n", encoding="utf-8")

            @dataclass
            class FakeResult:
                task_id: str
                pass_at_k: dict
                eval_status: str
                candidates: list

            return FakeResult(
                task_id=spec["task_id"],
                pass_at_k={1: True},
                eval_status="pass",
                candidates=result_payload["candidates"],
            )

    monkeypatch.setattr(harness, "WorkflowRealizer", lambda **kw: object())
    monkeypatch.setattr(harness, "WorkflowRuntime", lambda *a, **kw: object())
    monkeypatch.setattr(harness, "EvalRunner", FakeEvalRunner)
    monkeypatch.setattr(harness, "_attach_sea_diagnostics", lambda result: None)

    execute = harness.build_executor(None)
    outcome = execute(
        planner_output=json.dumps(sketch),
        example_type="initial",
        spec={"task_id": task_id, "description": desc, "module_signature": sig},
        previous_sketch=None,
        execution_state={},
        task_id=task_id,
        repeat_index=0,
        artifact_id=artifact_id,
        intervention_field="strategy.max_refine_rounds",
    )

    receipt = harness.validate_execution_receipt(
        outcome["execution_receipt"],
        expected_source_task=task_id,
        expected_artifact_id=artifact_id,
        expected_sketch=sketch,
        expected_harness_sha256=harness_sha,
        expected_worker_model="Qwen/Qwen2.5-Coder-14B-Instruct",
        expected_realizer_model="reference-realizer",
    )
    assert receipt["matched_initial_rtl_cache"]["sha256"] == cache_sha
    assert receipt["usage"]["realizer"]["total_tokens"] == 120
    assert receipt["usage"]["worker"]["total_tokens"] == 0

    # Tampering with cache file must fail validation
    cache_path.write_text(json.dumps({**cache_payload, "complete": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="matched initial RTL cache"):
        harness.validate_execution_receipt(outcome["execution_receipt"])

    # Removing matched_initial_rtl_cache from a realizer-only receipt must also fail
    receipt_path = Path(outcome["execution_receipt"])
    raw_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    raw_receipt.pop("matched_initial_rtl_cache", None)
    receipt_path.write_text(json.dumps(raw_receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="operation set mismatch"):
        harness.validate_execution_receipt(receipt_path)


def test_merge_token_usage_preserves_cfa_initial_rtl_across_replan_merges() -> None:
    from src.eval.runner import _merge_token_usage

    proof = {
        "mode": "candidate_reuse",
        "initial_generate_reused_from_cache": True,
        "reused_initial_calls": 1,
        "worker_calls": 0,
        "cache_key": "k1",
        "cache_path": "/tmp/k1.json",
        "cache_sha256": "b" * 64,
        "returned_sha256": "c" * 64,
        "generated_sha256": "reused_from_baseline:" + "c" * 64,
        "sequence_sha256": "d" * 64,
        "generated_sequence_sha256": "e" * 64,
        "sequence_length": 1,
    }
    first = {
        "prompt": 0,
        "completion": 0,
        "by_model": {},
        "refinement_calls": 0,
        "unknown_usage_calls": 0,
        "lazy_skipped": {"sva": 1, "formal": 0},
        "cfa_initial_rtl": proof,
    }
    replan = {
        "prompt": 120,
        "completion": 45,
        "by_model": {"Qwen/Qwen2.5-Coder-14B-Instruct": {"prompt": 120, "completion": 45, "calls": 1}},
        "refinement_calls": 1,
        "lazy_skipped": {"sva": 0, "formal": 2},
        "early_official_pass": True,
    }
    merged_once = _merge_token_usage({}, first)
    assert merged_once["cfa_initial_rtl"] == proof
    merged_twice = _merge_token_usage(merged_once, replan)
    assert merged_twice["cfa_initial_rtl"] == proof
    assert merged_twice["refinement_calls"] == 1
    assert merged_twice["lazy_skipped"] == {"sva": 1, "formal": 2}
    assert merged_twice["early_official_pass"] is True
    assert merged_twice["by_model"]["Qwen/Qwen2.5-Coder-14B-Instruct"]["calls"] == 1


def _decomposed_workflow_code() -> str:
    return (
        "def run(spec, runtime):\n"
        "    plan = runtime.decomposer.decompose(spec.get('description') or '')\n"
        "    parts = []\n"
        "    if len(plan.submodules) >= 2:\n"
        "        for sm in plan.submodules:\n"
        "            sub = runtime.designer.generate('sub:' + sm.name)\n"
        "            runtime.record_rtl(sub)\n"
        "            parts.append(sub)\n"
        "        top = runtime.designer.generate('top:' + plan.integration_strategy)\n"
        "        runtime.record_rtl(top)\n"
        "        parts.append(top)\n"
        "        rtl = '\\n'.join(parts)\n"
        "    else:\n"
        "        rtl = runtime.designer.generate('mono')\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )


def _make_design_plan(count: int):
    from src.workers.planner import DesignPlan, SubmoduleSpec

    return DesignPlan(
        submodules=[SubmoduleSpec(name=f"sm_{i}", description=f"d_{i}") for i in range(count)],
        integration_strategy="wire all",
    )


@pytest.mark.parametrize(
    ("baseline_submodules", "candidate_submodules", "expected_calls"),
    [
        (4, 5, 5),  # candidate returns 5 vs cached 4 -> truncated to 4 (4 sub + 1 top = 5 calls)
        (5, 4, 6),  # candidate returns 4 vs cached 5 -> padded to 5 (5 sub + 1 top = 6 calls)
        (0, 3, 1),  # candidate returns 3 vs cached non-decomposed 1 call -> cleared to [] (1 call)
    ],
)
def test_cfa_candidate_decomposer_cardinality_aligned_to_baseline_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    baseline_submodules: int,
    candidate_submodules: int,
    expected_calls: int,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CFA_SKIP_REDUNDANT_INITIAL_GENERATE", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_ALIGN_DECOMPOSER_TO_CACHE", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "cache"))

    rt = _make_runtime(tmp_path)
    rt.decomposer.decompose = MagicMock(side_effect=[
        _make_design_plan(baseline_submodules),
        _make_design_plan(candidate_submodules),
    ])
    rt.designer.generate = MagicMock(side_effect=[
        f"module mod_{i}; endmodule" for i in range(expected_calls)
    ])

    code = _decomposed_workflow_code()
    baseline = rt.execute_workflow(code, _cfa_spec("base", "__baseline__"))
    candidate = rt.execute_workflow(code, _cfa_spec("cand", "strategy.max_refine_rounds"))

    assert baseline.success and candidate.success
    assert rt.decomposer.decompose.call_count == 2
    assert rt.designer.generate.call_count == expected_calls
    base_proof = baseline.token_usage["cfa_initial_rtl"]
    cand_proof = candidate.token_usage["cfa_initial_rtl"]
    assert base_proof["sequence_length"] == expected_calls
    assert cand_proof["sequence_length"] == expected_calls
    assert cand_proof["sequence_sha256"] == base_proof["sequence_sha256"]
    assert cand_proof["reused_initial_calls"] == expected_calls
    assert cand_proof["worker_calls"] == 0
    assert cand_proof["initial_generate_reused_from_cache"] is True
