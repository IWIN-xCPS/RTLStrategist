from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.build_strategy_counterfactual_rollouts import (
    collect,
    collect_verified,
    freeze_split,
    merge_counterfactuals,
    prepare,
)
from scripts.eval_run import ManifestStrategyPlanner
from src.meta_agent.sketch_planner import heuristic_strategy_sketch
from src.meta_agent.workflow_spec import render_workflow, workflow_spec_from_sketch


def _record() -> dict:
    spec = {
        "task_id": "counter-1",
        "description": "Design a synchronous 4-bit counter.",
        "module_signature": "module top(input clk, input rst, output [3:0] q);",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {},
    }
    return {
        "task_id": spec["task_id"],
        "source": "clean_train",
        "spec": spec,
        "strategy_sketch": heuristic_strategy_sketch(spec).to_dict(),
    }


def test_prepare_builds_one_field_rollouts_and_frozen_manifest(tmp_path: Path) -> None:
    src = tmp_path / "sft.jsonl"
    src.write_text(json.dumps(_record()) + "\n")
    out = tmp_path / "rollouts"
    report = prepare(src, out, ("strategy.use_formal", "strategy.num_candidates"))
    assert report == {
        "tasks": 1,
        "rollouts": 3,
        "fields": ["strategy.use_formal", "strategy.num_candidates"],
        "repeats": 1,
    }
    dataset = [json.loads(x) for x in (out / "dataset.jsonl").read_text().splitlines()]
    assert len({row["task_id"] for row in dataset}) == 3
    sidecar = json.loads((out / "prepare_report.json").read_text())
    assert sidecar["schema_version"] == "grpo_cfa_prepare_report_v2"
    assert sidecar["tasks"] == 1
    assert sidecar["rollouts"] == 3
    assert sidecar["repeats"] == 1
    assert sidecar["external_api_cost_usd"] == 0.0
    assert set(sidecar["output_sha256"]) == {
        "dataset.jsonl", "index.jsonl", "strategy_manifest.json",
    }
    planner = ManifestStrategyPlanner(out / "strategy_manifest.json")
    card = planner.plan(dataset[1])
    assert card.to_dict()["strategy"]["use_formal"] is True


def test_freeze_split_is_task_level_result_blind_and_immutable(tmp_path: Path) -> None:
    index = tmp_path / "index.jsonl"
    rows = [
        {
            "variant_task_id": f"task-{task}__baseline",
            "original_task_id": f"task-{task}",
            "source": "clean_train",
            "field": None,
            "repeat_index": 0,
        }
        for task in range(20)
    ]
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "split.json"

    report = freeze_split(index, output, train_per_mille=500)
    payload = json.loads(output.read_text())

    assert report["tasks"] == 20
    assert report["train_tasks"] + report["holdout_tasks"] == 20
    assert report["train_tasks"] > 0
    assert report["holdout_tasks"] > 0
    assert len(payload["assignments"]) == 20
    assert payload["split_rule"] == "sha256(source::task_id) modulo 1000"
    assert payload["index_sha256"]
    with pytest.raises(FileExistsError):
        freeze_split(index, output, train_per_mille=500)


def test_merge_counterfactuals_is_deduplicated_and_hashed(tmp_path: Path) -> None:
    inputs = []
    for repeat in (0, 1):
        path = tmp_path / f"part-{repeat}.jsonl"
        path.write_text(json.dumps({
            "source": "clean_train",
            "task_id": "task-1",
            "field": "strategy.use_formal",
            "execution_provenance": {"repeat_index": repeat},
        }) + "\n")
        inputs.append(path)
    output = tmp_path / "merged.jsonl"

    report = merge_counterfactuals(inputs, output)

    assert report["rows"] == 2
    assert report["tasks"] == 1
    assert report["fields"] == {"strategy.use_formal": 2}
    assert report["repeat_indices"] == {"0": 1, "1": 1}
    assert report["output_sha256"]
    with pytest.raises(ValueError, match="duplicate counterfactual"):
        merge_counterfactuals([inputs[0], inputs[0]], tmp_path / "bad.jsonl")


def test_prepare_resolves_four_rtl_strategy_intervention_groups(tmp_path: Path) -> None:
    src = tmp_path / "sft.jsonl"
    rec = _record()
    rec["strategy_sketch"]["workflow_family"] = "cycle_timing_sequential"
    rec["strategy_sketch"]["task_profile"]["risk_tags"] = [
        "signature_mismatch",
        "off_by_one_cycle",
    ]
    src.write_text(json.dumps(rec) + "\n")
    out = tmp_path / "rollouts"
    report = prepare(
        src,
        out,
        ("workflow_family", "semantic_risk", "verification_action", "resource_policy"),
    )
    assert report["rollouts"] == 5
    index = [json.loads(x) for x in (out / "index.jsonl").read_text().splitlines()]
    variants = [row for row in index if row["field"] is not None]
    assert {row["intervention_group"] for row in variants} == {
        "workflow_family",
        "semantic_risk",
        "verification_action",
        "resource_policy",
    }
    by_group = {row["intervention_group"]: row for row in variants}
    assert by_group["workflow_family"]["candidate_value"] == "fsm_state_table"
    assert by_group["semantic_risk"]["field"] == "task_profile.risk_tags"
    assert "off_by_one_cycle" not in by_group["semantic_risk"]["candidate_value"]
    assert by_group["verification_action"]["field"].startswith("strategy.use_")
    assert by_group["resource_policy"]["field"] == "strategy.max_refine_rounds"
    manifest = json.loads((out / "strategy_manifest.json").read_text())["tasks"]
    manifest_payload = json.loads((out / "strategy_manifest.json").read_text())
    assert manifest_payload["intervention_fields"] == [
        "workflow_family",
        "semantic_risk",
        "verification_action",
        "resource_policy",
    ]
    assert manifest_payload["repeats"] == 1
    sketches = {row["task_id"]: row["strategy_sketch"] for row in manifest}
    baseline_row = next(row for row in index if row["intervention_group"] == "baseline")
    resource_row = by_group["resource_policy"]
    baseline_spec = workflow_spec_from_sketch(sketches[baseline_row["variant_task_id"]])
    resource_spec = workflow_spec_from_sketch(sketches[resource_row["variant_task_id"]])
    assert baseline_spec.repair_policy["max_refine_rounds"] != resource_spec.repair_policy["max_refine_rounds"]
    assert render_workflow(baseline_spec, sketches[baseline_row["variant_task_id"]]) != render_workflow(
        resource_spec,
        sketches[resource_row["variant_task_id"]],
    )


def test_collect_converts_results_to_execution_counterfactuals(tmp_path: Path) -> None:
    src = tmp_path / "sft.jsonl"
    src.write_text(json.dumps(_record()) + "\n")
    prep = tmp_path / "prep"
    prepare(src, prep, ("strategy.use_formal",))
    index = [json.loads(x) for x in (prep / "index.jsonl").read_text().splitlines()]
    artifacts = tmp_path / "artifacts"
    for i, row in enumerate(index):
        task_dir = artifacts / row["variant_task_id"]
        (task_dir / "live").mkdir(parents=True)
        passed = row["field"] is not None
        initial_progress = 0.1
        final_progress = 0.8 if passed else 0.2
        (task_dir / "live" / "events.jsonl").write_text(
            json.dumps({"event": "sim_done", "candidate": 0, "pass_rate": initial_progress}) + "\n"
            + json.dumps({"event": "sim_done", "candidate": 0, "pass_rate": final_progress}) + "\n"
        )
        (task_dir / "result.json").write_text(json.dumps({
            "pass_at_k": {"1": passed},
            "candidates": [{
                "reward": {"sim": 1.0 if passed else 0.2},
                "trace_summary": {"total_calls": 2 + i},
                "token_usage": {"prompt": 100, "completion": 50},
                "sea": {"alignment": 0.5},
            }],
        }))
    output = tmp_path / "counterfactuals.jsonl"
    report = collect(prep / "index.jsonl", artifacts, output)
    row = json.loads(output.read_text())
    assert report["counterfactuals"] == 1
    assert row["baseline_outcome"]["passed"] is False
    assert row["candidate_outcome"]["passed"] is True
    assert row["baseline_outcome"]["repair_gain"] == pytest.approx(0.1)
    assert row["candidate_outcome"]["repair_gain"] == pytest.approx(0.7)


def test_repeated_rollouts_pair_each_candidate_with_its_matching_baseline(
    tmp_path: Path,
) -> None:
    src = tmp_path / "sft.jsonl"
    src.write_text(json.dumps(_record()) + "\n")
    prep = tmp_path / "prep"
    report = prepare(src, prep, ("strategy.use_formal",), repeats=2)
    assert report["rollouts"] == 4
    assert report["repeats"] == 2
    index = [json.loads(x) for x in (prep / "index.jsonl").read_text().splitlines()]
    assert {row["repeat_index"] for row in index} == {0, 1}
    artifacts = tmp_path / "artifacts"
    for row in index:
        task_dir = artifacts / row["variant_task_id"]
        task_dir.mkdir(parents=True)
        repeat = row["repeat_index"]
        passed = row["field"] is not None and repeat == 1
        (task_dir / "result.json").write_text(json.dumps({
            "eval_status": "pass" if passed else "rtl_fail",
            "pass_at_k": {"1": passed},
            "candidates": [{
                "reward": {"sim": 1.0 if passed else 0.1 * repeat},
                "trace_summary": {"total_calls": 1},
                "token_usage": {"prompt": 10, "completion": 5},
            }],
        }))
    output = tmp_path / "counterfactuals.jsonl"
    collected = collect(prep / "index.jsonl", artifacts, output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert collected["counterfactuals"] == 2
    assert {
        row["execution_provenance"]["protocol"] for row in rows
    } == {"grpo_cfa_rollout_v3_matched_initial"}
    assert {row["execution_provenance"]["repeat_index"] for row in rows} == {0, 1}
    assert rows[0]["candidate_outcome"]["passed"] is False
    assert rows[1]["candidate_outcome"]["passed"] is True


def _write_verified_receipt(
    task_dir: Path,
    *,
    source_task: str,
    artifact_id: str,
    sketch: dict,
    passed: bool,
    harness_path: Path,
    preflight_path: Path,
) -> Path:
    from src.train.paper_training_harness import (
        REALIZER_INPUT_COST_PER_1K,
        REALIZER_OUTPUT_COST_PER_1K,
        REALIZER_PRICE_SOURCE,
    )
    from src.utils.operation_ledger import OperationLedger, request_hash

    task_dir.mkdir(parents=True, exist_ok=True)
    worker_config_path = task_dir / "worker_config.json"
    worker_config_path.write_bytes(b"worker-config")
    worker_config_sha256 = hashlib.sha256(worker_config_path.read_bytes()).hexdigest()
    ledger_path = task_dir / "worker.operations.jsonl"
    ledger = OperationLedger(ledger_path, run_id="counterfactual-test")
    realizer_model = "reference-realizer"
    worker_model = "Qwen/Qwen2.5-Coder-14B-Instruct"
    usage_totals = {
        "realizer": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "worker": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    operations = []
    realizer_cost = 0.0
    for role, model, prompt, completion in (
        ("realizer", realizer_model, 100, 50),
        ("worker", worker_model, 200, 75),
    ):
        operation = ledger.begin(provider="openai-compatible", model=model, request={"role": role})
        operation_id = operation["operation_id"]
        usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        ledger.mark(operation_id, "sent")
        ledger.mark(
            operation_id, "succeeded", usage_status="known", usage=usage,
            response_sha256=hashlib.sha256(f"{role}-response".encode()).hexdigest(),
        )
        if role == "realizer":
            cost = round(
                prompt / 1000 * REALIZER_INPUT_COST_PER_1K
                + completion / 1000 * REALIZER_OUTPUT_COST_PER_1K,
                10,
            )
            cost_status = "estimated_published_rate"
            price_source = REALIZER_PRICE_SOURCE
            quota_status = "preflight_verified"
            quota_hash = hashlib.sha256(preflight_path.read_bytes()).hexdigest()
            realizer_cost += cost
        else:
            cost = 0
            cost_status = "not_applicable_local"
            price_source = None
            quota_status = "not_applicable_local"
            quota_hash = None
        ledger.mark(
            operation_id, "succeeded", cost_status=cost_status,
            estimated_cost_usd=cost, price_source=price_source,
            quota_status=quota_status, quota_preflight_sha256=quota_hash,
        )
        for key in usage_totals[role]:
            usage_totals[role][key] += usage[key]
        operations.append({
            "operation_id": operation_id,
            "role": role,
            "model": model,
            "request_hash": operation["request_hash"],
            "response_sha256": hashlib.sha256(f"{role}-response".encode()).hexdigest(),
            "status": "succeeded",
            "usage": usage,
            "cost_status": cost_status,
            "estimated_cost_usd": cost,
            "price_source": price_source,
            "quota_status": quota_status,
            "quota_preflight_sha256": quota_hash,
        })

    artifact_dir = task_dir / "artifacts" / artifact_id
    artifact_dir.mkdir(parents=True)
    result_path = artifact_dir / "result.json"
    verdict_path = artifact_dir / "sealed_official_verdict.json"
    sealed_receipt_path = artifact_dir / "sealed_official_receipt.json"
    final_rtl_path = artifact_dir / "final_selected_rtl.sv"
    result_path.write_text("{}\n", encoding="utf-8")
    verdict = {"passed": passed}
    verdict_raw = (json.dumps(verdict) + "\n").encode()
    verdict_path.write_bytes(verdict_raw)
    sealed_receipt_path.write_text(json.dumps({
        "schema_version": "rtlstrategist.sealed_judge_receipt.v1",
        "status": "succeeded",
        "verdict_sha256": hashlib.sha256(verdict_raw).hexdigest(),
        "verdict": verdict,
    }) + "\n", encoding="utf-8")
    final_rtl = "module top; endmodule\n"
    final_rtl_path.write_bytes(final_rtl.encode("utf-8"))
    final_rtl_hash = hashlib.sha256(final_rtl.encode()).hexdigest()
    final_rtl_path.with_suffix(".sha256").write_bytes((final_rtl_hash + "\n").encode("utf-8"))
    harness_hash = hashlib.sha256(harness_path.read_bytes()).hexdigest()
    preflight_hash = hashlib.sha256(preflight_path.read_bytes()).hexdigest()
    receipt = {
        "schema": "rtlstrategist.grpo_cfa_execution_receipt.v2",
        "status": "succeeded",
        "source_task": source_task,
        "artifact_id": artifact_id,
        "request_sha256": request_hash({"artifact_id": artifact_id}),
        "planner_output_sha256": hashlib.sha256(json.dumps(sketch, sort_keys=True).encode()).hexdigest(),
        "sketch": sketch,
        "outcome": {
            "passed": passed,
            "progress": 1.0 if passed else 0.2,
            "repair_gain": 0.5,
            "risk_alignment": 0.5,
            "model_tokens": 425,
            "eda_calls": 2,
            "non_improving_attempts": 0,
            "stalled": False,
        },
        "frozen_harness": {"path": str(harness_path), "sha256": harness_hash},
        "realizer_preflight": {"path": str(preflight_path), "sha256": preflight_hash},
        "worker_model_config_sha256": worker_config_sha256,
        "worker_model_config": {
            "path": str(worker_config_path.resolve()), "sha256": worker_config_sha256,
        },
        "models": {"realizer": realizer_model, "worker": worker_model},
        "judge_identity": {
            "task_id": source_task,
            "description_sha256": hashlib.sha256(b"description").hexdigest(),
            "module_signature_sha256": hashlib.sha256(b"signature").hexdigest(),
            "testbench_sha256": hashlib.sha256(b"testbench").hexdigest(),
            "reference_rtl_sha256": hashlib.sha256(b"reference").hexdigest(),
        },
        "operation_ledger": {
            "path": str(ledger_path),
            "sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        },
        "operations": operations,
        "usage": usage_totals,
        "costs": {
            "realizer": {
                "estimated_cost_usd": round(realizer_cost, 10),
                "cost_status": "estimated_published_rate",
                "price_source": REALIZER_PRICE_SOURCE,
            },
            "worker": {"estimated_cost_usd": 0, "cost_status": "not_applicable_local"},
        },
        "artifacts": {
            "result": {"path": str(result_path), "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()},
            "sealed_verdict": {"path": str(verdict_path), "sha256": hashlib.sha256(verdict_raw).hexdigest()},
            "sealed_receipt": {"path": str(sealed_receipt_path), "sha256": hashlib.sha256(sealed_receipt_path.read_bytes()).hexdigest()},
            "final_rtl": {"path": str(final_rtl_path), "sha256": final_rtl_hash},
        },
    }
    receipt_path = task_dir / "receipt.json"
    receipt_path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    return receipt_path


def test_collect_verified_requires_and_binds_execution_receipts(tmp_path: Path) -> None:
    src = tmp_path / "sft.jsonl"
    src.write_text(json.dumps(_record()) + "\n")
    prep = tmp_path / "prep"
    prepare(src, prep, ("strategy.use_formal",), repeats=2, worker_id="Qwen/Qwen2.5-Coder-14B-Instruct")
    index = [json.loads(x) for x in (prep / "index.jsonl").read_text().splitlines()]
    cards = {
        row["task_id"]: row["strategy_sketch"]
        for row in json.loads((prep / "strategy_manifest.json").read_text())["tasks"]
    }
    artifacts = tmp_path / "artifacts"
    harness_path = tmp_path / "harness.jsonl"
    preflight_path = tmp_path / "preflight.json"
    harness_path.write_text("frozen harness\n", encoding="utf-8")
    preflight_path.write_text('{"status":"ok"}\n', encoding="utf-8")
    output = tmp_path / "counterfactuals.jsonl"
    with pytest.raises(ValueError, match="missing verified CFA execution receipt"):
        collect_verified(prep / "index.jsonl", artifacts, output)
    for row in index:
        _write_verified_receipt(
            artifacts / row["variant_task_id"],
            source_task=row["original_task_id"],
            artifact_id=row["variant_task_id"],
            sketch=cards[row["variant_task_id"]],
            passed=row["field"] is not None and row["repeat_index"] == 1,
            harness_path=harness_path,
            preflight_path=preflight_path,
        )
    report = collect_verified(prep / "index.jsonl", artifacts, output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert report["counterfactuals"] == 2
    assert report["missing_rollouts"] == 0
    assert {row["execution_provenance"]["repeat_index"] for row in rows} == {0, 1}
    assert rows[0]["candidate_outcome"]["passed"] is False
    assert rows[1]["candidate_outcome"]["passed"] is True
    assert all(row["execution_provenance"]["baseline_receipt_sha256"] for row in rows)
    assert rows[0]["field_effect"] == 0
    assert rows[1]["field_effect"] > 0
