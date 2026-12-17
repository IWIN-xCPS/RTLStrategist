"""Regression checks independent of downloaded benchmarks or API credentials."""
import json
from pathlib import Path

import pytest

from scripts.eval_run import _merge_artifact_results_into_report, _partition_then_resume
from scripts.import_cvdp_cid03 import _normalize_row
from scripts.import_verilogeval import _extract_module_signature
from scripts.validate_imported_benchmarks import _validate_spec
from src.eval.public_testbench import PublicCVDPTestbench
from src.eval.runner import _build_oracle_free_method_spec
from src.eval.rtl_gate import gate_rtl_interface
from src.train.strategy_data import _normalized_outcome


@pytest.mark.parametrize("prompt", ["Design a module named wrong.", "Module Name and Parameters",
                                    "Module Name\nThe module is named dut."])
def test_cvdp_unknown_ports_and_public_top(prompt):
    row = _normalize_row({
        "id": "counter", "categories": ["cid003"], "input": {"prompt": prompt + " Input clk."},
        "harness": {"files": {"src/.env": "TOPLEVEL = dut\n"}},
    }, source_file=Path("example.jsonl"))
    assert row["metadata"]["cvdp_top_module"] == "dut"
    assert not _validate_spec("cvdp", row)
    spec, contract, _ = _build_oracle_free_method_spec(
        row, golden_tb_feedback=False, paper_protocol=True, published_testbench=PublicCVDPTestbench(row))
    assert contract.module_name == "dut"
    assert "dut" in spec["description"] and "();" not in spec["module_signature"]
    assert gate_rtl_interface("module dut(input clk); endmodule", spec["module_signature"]).ok
    assert _validate_spec("cvdp", {**row, "module_signature": "module d();"})


def test_verilog_non_ansi_preserves_only_declarations():
    header = _extract_module_signature("", "module RefModule(a, y); input [7:0] a; "
                                       "output y; assign y=a[0]; endmodule")
    assert "input [7:0] a;" in header and "output y;" in header and "assign" not in header


def test_no_silent_denominator_change(tmp_path):
    tasks = [{"task_id": "t"}, {"task_id": "u"}]
    (tmp_path / "t").mkdir()
    output = tmp_path / "report.json"
    for payload in ("{}", "{", json.dumps({"task_id": "stale", "pass_at_k": {"1": True}})):
        (tmp_path / "t/result.json").write_text(payload, encoding="utf8")
        pending, _, skipped = _partition_then_resume(
            tasks, shard_id=0, num_shards=1, artifacts_dir=tmp_path, resume=True)
        assert pending == tasks and skipped == 0
        with pytest.raises(ValueError):
            _merge_artifact_results_into_report(tasks, tmp_path, None, output)
        assert not output.exists()


def test_stall_is_based_on_actual_repairs():
    assert _normalized_outcome({"stalled": True, "non_improving_attempts": 0})["stall_cost"] == 0
    assert _normalized_outcome({"max_iters": 4, "non_improving_attempts": 1})["stall_cost"] == 1


def test_paper_budget_and_sparse_revisions():
    from src.eval.runner import _paper_resources
    from src.meta_agent.strategy_sketch import StrategySketch, validate_strategy_sketch
    from src.train.strategy_data import apply_strategy_delta

    sketch = StrategySketch()
    sketch.difficulty.tier = "SIMPLE"
    sketch.strategy.num_candidates = 16
    sketch.strategy.max_refine_rounds = 8
    bounded = _paper_resources(sketch, {})
    assert (bounded.strategy.num_candidates, bounded.strategy.max_refine_rounds) == (1, 2)
    record = bounded.to_dict()
    for changes in ({}, {"use_localizer": False}):
        with pytest.raises(ValueError):
            apply_strategy_delta(record, {"strategy": changes})
    record["strategy"]["required_checks"] = ["formal"]
    with pytest.raises(ValueError, match="use_formal"):
        validate_strategy_sketch(record)


def test_verified_merge_binds_identity_and_rtl(tmp_path):
    import hashlib
    from src.eval.artifact_integrity import load_result, task_digest, check_task_ids

    task = {"task_id": "t", "description": "counter"}
    path = tmp_path / "t"
    path.mkdir()
    rtl = b"module t(); endmodule"
    verdict = {"passed": True}
    encoded = json.dumps(verdict).encode()
    receipt = {"status": "succeeded", "verdict": verdict,
               "verdict_sha256": hashlib.sha256(encoded).hexdigest(),
               "inputs": {"candidate_rtl_sha256": hashlib.sha256(rtl).hexdigest()}}
    (path / "result.json").write_text(json.dumps({
        "task_id": "t", "eval_status": "pass", "pass_at_k": {"1": True},
        "sealed_official_verdict": verdict, "run_identity": "run", "spec_digest": task_digest(task),
    }), encoding="utf-8")
    (path / "sealed_official_verdict.json").write_bytes(encoded)
    (path / "sealed_official_receipt.json").write_bytes(json.dumps(receipt).encode())
    (path / "final_selected_rtl.sv").write_bytes(rtl)
    assert load_result(tmp_path, task, "run")["eval_status"] == "pass"
    with pytest.raises(ValueError):
        load_result(tmp_path, task, "old")
    with pytest.raises(ValueError):
        load_result(tmp_path, {**task, "description": "other"}, "run")
    (path / "final_selected_rtl.sv").write_bytes(b"")
    with pytest.raises(ValueError):
        load_result(tmp_path, task, "run")
    for ids in (["a/b", "a_b"], ["t", "t"], [".."], ["COM1"]):
        with pytest.raises(ValueError):
            check_task_ids([{"task_id": i} for i in ids])


def test_pooled_rase_divides_after_aggregation():
    from scripts.summarize_repeats import pooled_rase, RASE_REPORTING_FAMILIES
    records = [{"workflow_family": family, "aligned_success": float(n == 1),
                "raw_model_tokens": n * 1000}
               for family in RASE_REPORTING_FAMILIES for n in (1, 2, 7)]
    assert pooled_rase(records)["rase_at_1m"] == pytest.approx(100)
    with pytest.raises(ValueError):
        pooled_rase(records[3:])


def test_missing_usage_and_empty_planner_choices():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from src.meta_agent.sketch_planner import SketchPlanner

    planner = SketchPlanner(mode="teacher", model="test", base_url="http://localhost:8000/v1")
    planner.client = MagicMock()
    planner.client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
                        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1)),
    ]
    assert planner._chat_json_validated({"messages": []}, json.loads) == {}
    assert planner.usage_total == {"calls": 3, "prompt": 2, "completion": 1, "unknown": 2}


def test_cfa_rejects_mixed_conditions_and_weak_signals(tmp_path):
    from scripts.build_strategy_counterfactual_rollouts import audit_counterfactuals
    rows = [{"task_id": "t", "field": "workflow_family", "candidate_value": "a",
             "field_effect": 0.005, "execution_provenance": {
                 "worker_id": worker, "repeat_index": seed, "seed": seed,
                 "treatment_compliant": True,
             }} for worker in ("a", "b") for seed in range(3)]
    def audit():
        src = tmp_path / "pairs.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        return audit_counterfactuals(src, tmp_path / "audit.jsonl")["rows"]
    assert audit() == 0
    for row in rows:
        row["field_effect"] = 0.15
    assert audit() == 1
    rows[-1]["candidate_value"] = "b"
    assert audit() == 0
    rows[-1]["candidate_value"] = "a"
    rows[-1]["execution_provenance"]["seed"] = 42
    assert audit() == 0


def test_tool_environment_and_workflow_loading():
    from src.utils.subprocess_utils import scrub_sensitive_env
    from src.workflow_runtime.sandbox import load_workflow, SandboxError

    assert scrub_sensitive_env({"PATH": "bin", "CUSTOM_LLM_KEY": "sample", "DB_PASS": "sample"}) == {"PATH": "bin"}
    with pytest.raises(SandboxError):
        load_workflow("x = 3\ndef run(spec, runtime): return x")


def test_pre_teacher_split_and_correctness_first_selection(tmp_path):
    from scripts.build_strategy_clean_splits import build_clean_splits
    from scripts.select_strategy_targets import select

    inputs = tmp_path / "raw.jsonl"
    holdout = tmp_path / "holdout.jsonl"
    held = {"task_id": "hold", "description": "Implement an edge detector."}
    train = {"task_id": "gate", "description": "Compute the AND of two signals.",
             "reference_rtl": "private", "testbench": "private"}
    inputs.write_text(json.dumps(held) + "\n" + json.dumps(train), encoding="utf-8")
    holdout.write_text(json.dumps(held), encoding="utf-8")
    build_clean_splits([inputs], [("final", holdout)], tmp_path, before_teacher=True)
    rows = [json.loads(s) for path in tmp_path.glob("sft_*.jsonl") for s in path.read_bytes().splitlines()]
    assert len(rows) == 1 and rows[0]["task_id"] == "gate"
    assert "private" not in json.dumps(rows)
    result = dict(passed=True, progress=1, risk_alignment=0.1, repair_gain=0.0,
                  model_tokens=900, eda_calls=5, non_improving_attempts=0)
    candidates = [("fast", result), ("slow", {**result, "model_tokens": 5000}),
                  ("fail", {**result, "passed": False, "model_tokens": 1})]
    assert select(candidates)[0] == "fast"
    assert select(candidates, baseline=result) is None


def test_cvdp_named_regex_and_rtllm_directory_mismatch(tmp_path):
    from scripts.import_cvdp_cid03 import _module_name_from_prompt
    from scripts.build_rtllm_v2 import build

    assert _module_name_from_prompt("Make a module named counter.") == "counter"
    assert _module_name_from_prompt("Module Name and Parameters") == ""
    source = tmp_path / "fixed_point_substractor"
    source.mkdir()
    (source / "design_description.txt").write_text("Design fixed_point_subtractor.")
    (source / "testbench.v").write_text("module test; fixed_point_subtractor uut(a, b); endmodule")
    (source / "verified_sub.v").write_text("module fixed_point_subtractor(input a, output b); endmodule")
    output = tmp_path / "panel.jsonl"
    assert build(tmp_path, output) == 1
    row = json.loads(output.read_bytes())
    assert row["task_id"] == source.name
    assert row["metadata"]["top_module"] == "fixed_point_subtractor"


def test_scoring_rejects_candidate_logging_but_ignores_plain_comments():
    from src.eval.sealed_judge import candidate_rtl_is_disallowed
    assert not candidate_rtl_is_disallowed("// PASS: example\nmodule dut; endmodule", scoring=True)
    assert candidate_rtl_is_disallowed('module dut; initial $display("debug"); endmodule', scoring=True)
