"""Prepare and collect matched execution rollouts for GRPO-CFA."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.meta_agent.strategy_sketch import (
    normalize_strategy_sketch, validate_strategy_sketch,
)
from src.train.strategy_data import (
    _normalized_outcome, canonical_value, execution_utility,
    get_field_value, normalize_training_record,
)


DEFAULT_FIELDS = (
    "workflow_family",
    "task_profile.risk_tags",
    "strategy.use_planner",
    "strategy.use_synthesis",
    "strategy.use_formal",
    "strategy.max_refine_rounds",
)

PAPER_FIELDS = (
    "task_profile",
    "semantic_risks",
    "workflow_family",
    "verification_utility",
    "resource_policy",
    "constraints",
)

_FAMILY_ALTERNATIVES = {
    "boolean_truth_table": "datapath_arithmetic",
    "datapath_arithmetic": "boolean_truth_table",
    "cycle_timing_sequential": "fsm_state_table",
    "fsm_state_table": "cycle_timing_sequential",
    "protocol_transaction": "storage_pointer",
    "storage_pointer": "protocol_transaction",
    "recurrence_cellular": "cycle_timing_sequential",
}
_SEMANTIC_RISKS = (
    "handshake_violation",
    "state_transition_error",
    "off_by_one_cycle",
    "counter_wraparound",
    "blocking_nonblocking",
    "enable_condition_error",
    "incomplete_case",
    "latch_inference",
    "width_mismatch",
    "reset_value",
    "reset_polarity",
)
_DESIGN_RISK = {
    "protocol": "handshake_violation",
    "fsm": "state_transition_error",
    "counter": "counter_wraparound",
    "sequential": "off_by_one_cycle",
    "shift_register": "off_by_one_cycle",
    "memory": "enable_condition_error",
    "arithmetic": "width_mismatch",
    "pipeline": "off_by_one_cycle",
    "combinational": "latch_inference",
}
_ACTION_UTILITY = (
    ("strategy.use_formal", "formal"),
    ("strategy.use_localizer", "localization"),
    ("strategy.use_synthesis", "synthesis"),
    ("strategy.use_planner", "decomposition"),
)


def _set_field(data: dict, field: str, value) -> None:
    cur = data
    parts = field.split(".")
    for part in parts[:-1]:
        cur = cur[part]
    cur[parts[-1]] = value


def _candidate_value(field: str, value, sketch: dict | None = None):
    if field == "workflow_family":
        return _FAMILY_ALTERNATIVES[str(value)]
    if field == "task_profile.risk_tags":
        risks = list(value or [])
        removable = next((risk for risk in _SEMANTIC_RISKS if risk in risks), None)
        if removable is not None:
            return [risk for risk in risks if risk != removable]
        design_type = str(((sketch or {}).get("task_profile") or {}).get("design_type") or "")
        candidate = _DESIGN_RISK.get(design_type, "off_by_one_cycle")
        return list(dict.fromkeys(risks + [candidate]))
    if isinstance(value, bool):
        return not value
    if field == "strategy.num_candidates":
        return max(1, min(16, int(value) + (2 if int(value) <= 8 else -2)))
    if field == "strategy.max_refine_rounds":
        return max(0, min(8, int(value) + (1 if int(value) <= 3 else -1)))
    if field == "task_profile.complexity_drivers":
        drivers = list(value or [])
        risks = ((sketch or {}).get("task_profile") or {}).get("risk_tags") or []
        driver = {
            "handshake_violation": "protocol_handshake",
            "off_by_one_cycle": "cycle_timing",
            "state_transition_error": "stateful",
        }
        item = next((driver[tag] for tag in risks if tag in driver), None)
        if item is not None and item not in drivers and len(drivers) < 6:
            return drivers + [item]
        return drivers[:-1] if drivers else ["cycle_timing"]
    if field.startswith("verification_utility."):
        x = float(value)
        return round(x + 0.25 if x <= 0.75 else x - 0.25, 6)
    raise ValueError(f"no deterministic intervention for {field}")


def _resolve_intervention(requested: str, sketch: dict) -> tuple[str, str]:
    if requested == "task_profile":
        return "task_profile.complexity_drivers", requested
    if requested in ("semantic_risk", "semantic_risks"):
        return "task_profile.risk_tags", requested
    if requested == "resource_policy":
        return "strategy.max_refine_rounds", requested
    if requested == "verification_action":
        utility = sketch.get("verification_utility") or {}
        field, _ = max(
            _ACTION_UTILITY,
            key=lambda item: float(utility.get(item[1], 0.0) or 0.0),
        )
        return field, requested
    if requested == "verification_utility":
        utility = sketch["verification_utility"]
        name = max(sorted(utility), key=lambda key: float(utility[key]))
        return f"verification_utility.{name}", requested
    if requested == "constraints":
        return "constraints.must_check_width", requested
    return requested, requested


def _variant_id(task_id: str, field: str, value, repeat_index: int = 0,
                worker_id: str = "worker0") -> str:
    digest = hashlib.sha256(
        f"{task_id}\n{field}\n{canonical_value(value)}\n"
        f"worker={worker_id}\nseed={repeat_index}".encode()
    ).hexdigest()[:10]
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in task_id)
    return f"{safe}__cfa__{digest}"


def prepare(input_path: Path, output_dir: Path, fields: tuple[str, ...],
            max_tasks: int | None = None, repeats: int = 1,
            worker_id: str = "worker0") -> dict:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    worker_id = str(worker_id).strip()
    if not worker_id:
        raise ValueError("worker_id must be non-empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_rows = []
    manifest_rows = []
    index_rows = []
    seen_tasks = set()
    with input_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = normalize_training_record(json.loads(line))
            if rec["example_type"] != "initial":
                continue
            original_id = str(rec["spec"].get("task_id") or rec.get("task_id") or "")
            if not original_id or original_id in seen_tasks:
                continue
            seen_tasks.add(original_id)
            source = str(rec.get("source") or "")
            baseline = normalize_strategy_sketch(rec["strategy_sketch"]).to_dict()
            variants = [("__baseline__", baseline, None, "baseline", None, None)]
            for requested_field in fields:
                try:
                    field, intervention_group = _resolve_intervention(requested_field, baseline)
                    baseline_value = get_field_value(baseline, field)
                    candidate_value = _candidate_value(field, baseline_value, baseline)
                except (KeyError, TypeError, ValueError) as exc:
                    if tuple(fields) == PAPER_FIELDS:
                        raise ValueError(f"{original_id}: cannot construct {requested_field}") from exc
                    continue
                candidate = copy.deepcopy(baseline)
                _set_field(candidate, field, candidate_value)
                validate_strategy_sketch(candidate)
                candidate = normalize_strategy_sketch(candidate).to_dict()
                candidate_value = get_field_value(candidate, field)
                expected = copy.deepcopy(baseline)
                _set_field(expected, field, candidate_value)
                if expected != candidate or candidate == baseline:
                    raise ValueError(f"{original_id}: {intervention_group} changes more than one field or is a no-op")
                variants.append((
                    field,
                    candidate,
                    field,
                    intervention_group,
                    baseline_value,
                    candidate_value,
                ))
            for repeat_index in range(repeats):
                for label, sketch, field, intervention_group, baseline_value, candidate_value in variants:
                    variant_id = _variant_id(
                        original_id, label, candidate_value, repeat_index, worker_id,
                    )
                    spec = copy.deepcopy(rec["spec"])
                    spec["task_id"] = variant_id
                    md = dict(spec.get("metadata") or {})
                    md["grpo_cfa_original_task_id"] = original_id
                    md["grpo_cfa_variant"] = label
                    md["grpo_cfa_repeat_index"] = repeat_index
                    md["grpo_cfa_worker_id"] = worker_id
                    spec["metadata"] = md
                    dataset_rows.append(spec)
                    manifest_rows.append({"task_id": variant_id, "strategy_sketch": sketch})
                    index_rows.append({
                        "variant_task_id": variant_id,
                        "original_task_id": original_id,
                        "source": source,
                        "field": field,
                        "intervention_group": intervention_group,
                        "repeat_index": repeat_index,
                        "worker_id": worker_id,
                        "seed": repeat_index,
                        "baseline_value": baseline_value,
                        "candidate_value": candidate_value,
                    })
            if max_tasks is not None and len(seen_tasks) >= max_tasks:
                break

    dataset_path = output_dir / "dataset.jsonl"
    manifest_path = output_dir / "strategy_manifest.json"
    index_path = output_dir / "index.jsonl"
    dataset_path.write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in dataset_rows
    ))
    manifest_path.write_text(json.dumps(
        {
            "schema_version": "grpo_cfa_rollout_v2",
            "intervention_fields": list(fields),
            "repeats": int(repeats),
            "worker_id": worker_id,
            "tasks": manifest_rows,
        },
        ensure_ascii=False, indent=2,
    ) + "\n")
    index_path.write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in index_rows
    ))
    summary = {
        "tasks": len(seen_tasks),
        "rollouts": len(dataset_rows),
        "fields": list(fields),
        "repeats": repeats,
    }
    sidecar = {
        "schema_version": "grpo_cfa_prepare_report_v2",
        "input": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        **summary,
        "worker_id": worker_id,
        "output_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (dataset_path, index_path, manifest_path)
        },
        "external_api_cost_usd": 0.0,
    }
    (output_dir / "prepare_report.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _repair_progress(result_path: Path | None, candidate_index: int) -> tuple[float, int]:
    if result_path is None:
        return 0.0, 0
    events_path = result_path.parent / "live" / "events.jsonl"
    if not events_path.exists():
        return 0.0, 0
    progress = []
    for line in events_path.read_text(errors="ignore").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            event.get("event") != "sim_done"
            or int(event.get("candidate", 0) or 0) != candidate_index
        ):
            continue
        progress.append(max(0.0, min(1.0, float(event.get("pass_rate", 0.0) or 0.0))))
    if len(progress) < 2:
        return 0.0, 0
    gain = max(-1.0, min(1.0, max(progress[1:]) - progress[0]))
    non_improving = sum(
        current <= previous
        for previous, current in zip(progress, progress[1:])
    )
    return gain, non_improving


def _outcome(result: dict, result_path: Path | None = None) -> dict:
    candidates = result.get("candidates") or []
    passed = bool((result.get("pass_at_k") or {}).get("1", False))
    progress = 0.0
    alignment = 0.0
    tokens = 0
    eda_calls = 0
    repair_gain = 0.0
    non_improving_attempts = 0
    selected = next((cand for cand in candidates if cand.get("selected")), None)
    if selected is None and len(candidates) == 1:
        selected = candidates[0]
    for fallback_index, cand in enumerate(candidates):
        candidate_index = int(cand.get("original_candidate_index", fallback_index) or 0)
        candidate_gain, candidate_non_improving = _repair_progress(result_path, candidate_index)
        non_improving_attempts += candidate_non_improving
        if cand is selected:
            progress = float((cand.get("reward") or {}).get("sim", 0.0) or 0.0)
            repair_gain = candidate_gain
            sea = cand.get("sea") or {}
            rase = result.get("rase") or {}
            if sea.get("alignment") is not None:
                alignment = float(sea["alignment"] or 0.0)
            elif rase.get("alignment") is not None:
                alignment = float(rase["alignment"] or 0.0)
            else:
                alignment = float(sea.get("coverage_on_observed", 0.0) or 0.0)
        usage = cand.get("token_usage") or {}
        tokens += int(usage.get("prompt", 0) or 0) + int(usage.get("completion", 0) or 0)
        if "public_eda_calls" in cand:
            eda_calls += int(cand["public_eda_calls"])
        else:
            eda_calls += int((cand.get("trace_summary") or {}).get("total_calls", 0) or 0)
    accounted = result.get("model_token_usage") or {}
    if "raw_model_tokens" in accounted:
        tokens = int(accounted.get("raw_model_tokens", 0) or 0)
    return {
        "passed": passed,
        "progress": progress,
        "repair_gain": repair_gain,
        "risk_alignment": alignment,
        "model_tokens": tokens,
        "eda_calls": eda_calls,
        "non_improving_attempts": non_improving_attempts,
        "stalled": non_improving_attempts > 0,
    }


def collect(index_path: Path, artifacts_root: Path, output_path: Path) -> dict:
    rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    baselines = {}
    results = {}
    for row in rows:
        variant = row["variant_task_id"]
        path = artifacts_root / variant / "result.json"
        if not path.exists():
            path = artifacts_root / variant / "artifacts" / variant / "result.json"
        if not path.exists():
            continue
        results[row["variant_task_id"]] = (path, json.loads(path.read_text()))
        if row["field"] is None:
            baselines[(
                row["source"],
                row["original_task_id"],
                int(row.get("repeat_index", 0) or 0),
                str(row.get("worker_id") or "worker0"),
            )] = row
    output = []
    for row in rows:
        if row["field"] is None or row["variant_task_id"] not in results:
            continue
        repeat_index = int(row.get("repeat_index", 0) or 0)
        key = (row["source"], row["original_task_id"], repeat_index,
               str(row.get("worker_id") or "worker0"))
        baseline = baselines.get(key)
        if baseline is None or baseline["variant_task_id"] not in results:
            continue
        base_path, base_result = results[baseline["variant_task_id"]]
        cand_path, cand_result = results[row["variant_task_id"]]
        output.append({
            "source": row["source"],
            "task_id": row["original_task_id"],
            "field": row["field"],
            "intervention_group": row.get("intervention_group") or row["field"],
            "baseline_value": row["baseline_value"],
            "candidate_value": row["candidate_value"],
            "baseline_outcome": _outcome(base_result, base_path),
            "candidate_outcome": _outcome(cand_result, cand_path),
            "execution_provenance": {
                "protocol": "grpo_cfa_rollout_v3_matched_initial",
                "repeat_index": repeat_index,
                "seed": int(row.get("seed", repeat_index) or 0),
                "worker_id": str(row.get("worker_id") or "worker0"),
                "baseline_artifact": str(base_path),
                "candidate_artifact": str(cand_path),
            },
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output))
    return {"counterfactuals": len(output), "missing_rollouts": len(rows) - len(results)}


def _verified_prepared_manifest(index_path: Path) -> tuple[dict[str, dict], dict]:
    report_path = index_path.parent / "prepare_report.json"
    manifest_path = index_path.parent / "strategy_manifest.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_hashes = report.get("output_sha256") or {}
    for path in (index_path, manifest_path):
        expected = expected_hashes.get(path.name)
        if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"prepared CFA artifact hash mismatch: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cards = {row["task_id"]: row["strategy_sketch"] for row in manifest["tasks"]}
    if len(cards) != len(manifest["tasks"]):
        raise ValueError("prepared CFA manifest has duplicate task IDs")
    return cards, report


def collect_verified(index_path: Path, artifacts_root: Path, output_path: Path) -> dict:
    from src.train.paper_training_harness import validate_execution_receipt

    rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    cards, prepare_report = _verified_prepared_manifest(index_path)
    variants = [str(row["variant_task_id"]) for row in rows]
    if len(set(variants)) != len(variants) or set(variants) != set(cards):
        raise ValueError("CFA index and frozen strategy manifest do not match")
    repeats = int(prepare_report.get("repeats", 0) or 0)
    worker_id = str(prepare_report.get("worker_id") or "")
    if repeats <= 0 or not worker_id:
        raise ValueError("prepared CFA report lacks repeat/worker identity")
    repeat_indices = {
        int(row["repeat_index"]) if row.get("repeat_index") is not None else -1
        for row in rows
    }
    if repeat_indices != set(range(repeats)):
        raise ValueError("CFA index repeat panel does not match its frozen report")
    if {str(row.get("worker_id") or "") for row in rows} != {worker_id}:
        raise ValueError("CFA index worker panel does not match its frozen report")
    receipts: dict[str, dict] = {}
    receipt_paths: dict[str, Path] = {}
    for row in rows:
        variant = str(row["variant_task_id"])
        receipt_path = artifacts_root / variant / "receipt.json"
        if not receipt_path.is_file():
            raise ValueError(f"missing verified CFA execution receipt: {receipt_path}")
        receipt = validate_execution_receipt(
            receipt_path,
            expected_source_task=str(row["original_task_id"]),
            expected_artifact_id=variant,
            expected_sketch=cards[variant],
        )
        receipts[variant] = receipt
        receipt_paths[variant] = receipt_path

    harness_hashes = {receipt["frozen_harness"]["sha256"] for receipt in receipts.values()}
    model_pairs = {
        (receipt["models"]["realizer"], receipt["models"]["worker"])
        for receipt in receipts.values()
    }
    if len(harness_hashes) != 1 or len(model_pairs) != 1:
        raise ValueError("CFA rollouts do not share one frozen harness and model panel")

    baselines: dict[tuple[str, str, int, str], dict] = {}
    for row in rows:
        if row.get("field") is not None:
            continue
        key = (
            str(row.get("source") or ""), str(row["original_task_id"]),
            int(row.get("repeat_index", 0) or 0), str(row.get("worker_id") or "worker0"),
        )
        if key in baselines:
            raise ValueError(f"duplicate matched CFA baseline: {key}")
        baselines[key] = row

    output = []
    for row in rows:
        if row.get("field") is None:
            continue
        repeat_index = int(row.get("repeat_index", 0) or 0)
        worker_id = str(row.get("worker_id") or "worker0")
        key = (str(row.get("source") or ""), str(row["original_task_id"]), repeat_index, worker_id)
        baseline = baselines.get(key)
        if baseline is None:
            raise ValueError(f"counterfactual has no matched baseline: {key}")
        baseline_variant = str(baseline["variant_task_id"])
        candidate_variant = str(row["variant_task_id"])
        baseline_receipt = receipts[baseline_variant]
        candidate_receipt = receipts[candidate_variant]
        if baseline_receipt["judge_identity"] != candidate_receipt["judge_identity"]:
            raise ValueError(f"matched CFA pair uses different judges: {key}")
        baseline_outcome = _normalized_outcome(baseline_receipt["outcome"])
        candidate_outcome = _normalized_outcome(candidate_receipt["outcome"])
        baseline_artifacts = baseline_receipt["artifacts"]
        candidate_artifacts = candidate_receipt["artifacts"]

        def workflow_panel(artifacts):
            result = json.loads(Path(artifacts["result"]["path"]).read_bytes())
            calls = result.get("realizer_calls") or []
            hashes = [call["workflow_sha256"] for call in calls if call.get("phase") == "initial"]
            if hashes:
                return hashes
            for candidate in result.get("candidates", []):
                workflow = (candidate.get("generator_metadata") or {}).get("workflow_spec")
                if not workflow:
                    return []
                encoded = json.dumps(workflow, sort_keys=True, separators=(",", ":")).encode()
                hashes.append(hashlib.sha256(encoded).hexdigest())
            return hashes

        before_panel = workflow_panel(baseline_artifacts)
        after_panel = workflow_panel(candidate_artifacts)
        if candidate_receipt["worker_model_config_sha256"] != baseline_receipt["worker_model_config_sha256"]:
            raise ValueError(f"matched CFA pair uses different worker configurations: {key}")
        output.append({
            "source": str(row.get("source") or ""),
            "task_id": str(row["original_task_id"]),
            "field": str(row["field"]),
            "intervention_group": str(row.get("intervention_group") or row["field"]),
            "baseline_value": row.get("baseline_value"),
            "candidate_value": row.get("candidate_value"),
            "baseline_outcome": baseline_outcome,
            "candidate_outcome": candidate_outcome,
            "field_effect": execution_utility(candidate_outcome) - execution_utility(baseline_outcome),
            "execution_provenance": {
                "protocol": "grpo_cfa_rollout_v3_matched_initial",
                "repeat_index": repeat_index,
                "seed": int(row.get("seed", repeat_index) or 0),
                "worker_id": worker_id,
                "baseline_workflows": before_panel,
                "candidate_workflows": after_panel,
                "treatment_compliant": bool(before_panel and after_panel and before_panel != after_panel),
                "models": candidate_receipt["models"],
                "worker_config_sha256": candidate_receipt["worker_model_config_sha256"],
                "baseline_artifact": str(baseline_artifacts["result"]["path"]),
                "candidate_artifact": str(candidate_artifacts["result"]["path"]),
                "baseline_receipt": str(receipt_paths[baseline_variant]),
                "candidate_receipt": str(receipt_paths[candidate_variant]),
                "baseline_receipt_sha256": hashlib.sha256(receipt_paths[baseline_variant].read_bytes()).hexdigest(),
                "candidate_receipt_sha256": hashlib.sha256(receipt_paths[candidate_variant].read_bytes()).hexdigest(),
                "baseline_operation_ledger": baseline_receipt["operation_ledger"],
                "candidate_operation_ledger": candidate_receipt["operation_ledger"],
                "baseline_request_sha256": baseline_receipt["request_sha256"],
                "candidate_request_sha256": candidate_receipt["request_sha256"],
                "frozen_harness_sha256": next(iter(harness_hashes)),
                "judge_identity": candidate_receipt["judge_identity"],
            },
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output))
    temporary.replace(output_path)
    return {
        "counterfactuals": len(output),
        "rollouts": len(rows),
        "missing_rollouts": 0,
        "output": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "prepare_report_sha256": hashlib.sha256((index_path.parent / "prepare_report.json").read_bytes()).hexdigest(),
        "frozen_harness_sha256": next(iter(harness_hashes)),
        "external_api_cost_usd": 0.0,
    }


def freeze_split(
    index_path: Path,
    output_path: Path,
    *,
    train_per_mille: int = 800,
) -> dict:
    if not 0 < train_per_mille < 1000:
        raise ValueError("train_per_mille must be between 1 and 999")
    if output_path.exists():
        raise FileExistsError(f"refusing to replace frozen split: {output_path}")
    tasks = {}
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source = str(row.get("source") or "")
        task_id = str(row.get("original_task_id") or "")
        if not task_id:
            raise ValueError("index row has no original_task_id")
        tasks[(source, task_id)] = None
    assignments = []
    counts = {"train": 0, "holdout": 0}
    for source, task_id in sorted(tasks):
        bucket = int(
            hashlib.sha256(f"{source}::{task_id}".encode("utf-8")).hexdigest()[:8],
            16,
        ) % 1000
        split = "train" if bucket < train_per_mille else "holdout"
        assignments.append({
            "source": source,
            "task_id": task_id,
            "bucket": bucket,
            "split": split,
        })
        counts[split] += 1
    if not counts["train"] or not counts["holdout"]:
        raise ValueError("frozen split must contain both train and holdout tasks")
    payload = {
        "schema_version": "grpo_cfa_presampling_split_v1",
        "index": str(index_path),
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "split_rule": "sha256(source::task_id) modulo 1000",
        "train_per_mille": int(train_per_mille),
        "assignments": assignments,
        "external_api_cost_usd": 0.0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return {
        "tasks": len(assignments),
        "train_tasks": counts["train"],
        "holdout_tasks": counts["holdout"],
        "output": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "external_api_cost_usd": 0.0,
    }


def merge_counterfactuals(input_paths: list[Path], output_path: Path) -> dict:
    if not input_paths:
        raise ValueError("at least one counterfactual input is required")
    if output_path.exists():
        raise FileExistsError(f"refusing to replace merged counterfactuals: {output_path}")
    merged = []
    seen = set()
    fields = Counter()
    repeats = Counter()
    tasks = set()
    for input_path in input_paths:
        for line in input_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            provenance = row.get("execution_provenance") or {}
            repeat = int(provenance.get("repeat_index", 0) or 0)
            key = (
                str(row.get("source") or ""),
                str(row.get("task_id") or ""),
                str(row.get("field") or ""),
                str(provenance.get("worker_id") or "worker0"),
                repeat,
            )
            if key in seen:
                raise ValueError(f"duplicate counterfactual key: {key}")
            seen.add(key)
            merged.append(row)
            tasks.add(key[:2])
            fields[key[2]] += 1
            repeats[str(repeat)] += 1
    merged.sort(key=lambda row: (
        str(row.get("source") or ""),
        str(row.get("task_id") or ""),
        str(row.get("field") or ""),
        str((row.get("execution_provenance") or {}).get("worker_id") or "worker0"),
        int((row.get("execution_provenance") or {}).get("repeat_index", 0) or 0),
    ))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in merged
        ))
    return {
        "schema_version": "grpo_cfa_counterfactual_merge_v1",
        "inputs": [
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in input_paths
        ],
        "output": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "rows": len(merged),
        "tasks": len(tasks),
        "fields": dict(sorted(fields.items())),
        "repeat_indices": dict(sorted(repeats.items())),
        "external_api_cost_usd": 0.0,
    }


def execute_verified(
    index_path: Path,
    output_root: Path | None = None,
    *,
    continue_on_error: bool = False,
) -> dict:
    """Execute prepared CFA rollout variants through the verified harness executor."""
    from src.train.paper_training_harness import build_executor
    from src.train.strategy_grpo import StrategyGRPOConfig

    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cards, _ = _verified_prepared_manifest(index_path)
    specs_by_key: dict[tuple[str, str], dict] = {}
    dataset_path = index_path.parent / "dataset.jsonl"
    legacy_dataset_path = index_path.parent / "strategy_eval_records.jsonl"
    for candidate_path in (dataset_path, legacy_dataset_path):
        if not candidate_path.is_file():
            continue
        for line in candidate_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            spec = dict(rec.get("spec") if isinstance(rec.get("spec"), dict) else rec)
            md = spec.get("metadata") if isinstance(spec.get("metadata"), dict) else {}
            orig_tid = str(md.get("grpo_cfa_original_task_id") or spec.get("task_id") or rec.get("task_id") or "")
            variant_tid = str(spec.get("task_id") or "")
            src = str(rec.get("source") or md.get("source") or "")
            if orig_tid:
                canonical = {**spec, "task_id": orig_tid}
                specs_by_key.setdefault((src, orig_tid), canonical)
                specs_by_key.setdefault(("", orig_tid), canonical)
            if variant_tid:
                specs_by_key.setdefault((src, variant_tid), {**spec, "task_id": orig_tid or variant_tid})
                specs_by_key.setdefault(("", variant_tid), {**spec, "task_id": orig_tid or variant_tid})
    executor = build_executor(StrategyGRPOConfig(), output_root=output_root)
    resolved_root = Path(getattr(executor, "output_root", output_root or Path(os.environ.get("RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS", ".")))).resolve()
    completed = 0
    failed_variants: list[dict] = []
    for row in rows:
        variant = str(row["variant_task_id"])
        orig_id = str(row["original_task_id"])
        src = str(row.get("source") or "")
        spec = (
            specs_by_key.get((src, variant))
            or specs_by_key.get(("", variant))
            or specs_by_key.get((src, orig_id))
            or specs_by_key.get(("", orig_id))
            or {"task_id": orig_id}
        )
        try:
            executor(
                planner_output=json.dumps(cards[variant], ensure_ascii=False),
                example_type="initial",
                spec=spec,
                previous_sketch=None,
                execution_state=None,
                task_id=orig_id,
                repeat_index=int(row.get("repeat_index", 0) or 0),
                artifact_id=variant,
                intervention_field=row.get("field"),
            )
            completed += 1
        except Exception as exc:
            if not continue_on_error:
                raise
            failed_variants.append({
                "variant_task_id": variant,
                "original_task_id": orig_id,
                "field": row.get("field"),
                "status": "failed",
                "rejection_reason": f"{type(exc).__name__}: {exc}",
            })
    summary = {
        "schema_version": "grpo_cfa_execute_v1",
        "index": str(index_path),
        "attempted": len(rows),
        "executed": completed,
        "failed": len(failed_variants),
        "failed_variants": failed_variants,
        "output_root": str(resolved_root),
    }
    report_path = resolved_root / "execute_report.json"
    tmp_report = resolved_root / ".execute_report.json.tmp"
    resolved_root.mkdir(parents=True, exist_ok=True)
    tmp_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_report.replace(report_path)
    return summary


def audit_counterfactuals(
    input_path: Path,
    output_path: Path,
    *,
    clip: float = 0.50,
    min_abs: float = 0.01,
    min_repeats: int = 6,
    min_workers: int = 2,
    min_support: int = 5,
) -> dict:
    """Aggregate matched worker/seed counterfactual repeats and attach causal_audit."""
    grouped: dict[tuple[str, str, str, str], list[dict]] = {}
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (
            str(row.get("source") or ""),
            str(row.get("task_id") or ""),
            str(row.get("field") or ""),
            str(row.get("intervention_group") or row.get("field") or ""),
        )
        grouped.setdefault(key, []).append(row)

    audited_rows: list[dict] = []
    rejected_rows: list[dict] = []
    for (source, task_id, field, group), items in sorted(grouped.items()):
        effects = [float(it.get("field_effect", 0.0) or 0.0) for it in items]
        workers: dict[str, set[int]] = {}
        worker_effects: dict[str, list[float]] = {}
        matched_repeats: list[dict] = []
        fail_to_pass = 0
        infra_clean = True
        treatment_compliant = True
        pairs = set()
        seeds = {}
        conditions = set()
        worker_models = {}
        panel_valid = True
        for it in items:
            prov = it.get("execution_provenance") or {}
            wid = str(prov.get("worker_id") or "worker0")
            ridx = int(prov.get("repeat_index", 0) or 0)
            eff = float(it.get("field_effect", 0.0) or 0.0)
            seed = int(prov.get("seed", ridx))
            if (wid, ridx) in pairs or seed != seeds.setdefault(ridx, seed):
                panel_valid = False
            pairs.add((wid, ridx))
            models = prov.get("models") or {}
            model_key = (models.get("worker"), prov.get("worker_config_sha256"))
            if model_key != worker_models.setdefault(wid, model_key):
                panel_valid = False
            conditions.add(json.dumps([
                it.get("baseline_value"), it.get("candidate_value"),
                prov.get("judge_identity"), prov.get("frozen_harness_sha256"), models.get("realizer"),
            ], sort_keys=True))
            workers.setdefault(wid, set()).add(ridx)
            worker_effects.setdefault(wid, []).append(eff)
            if not bool(prov.get("infra_clean", True)) or bool(prov.get("infra_failure", False)):
                infra_clean = False
            if prov.get("treatment_compliant") is not True:
                treatment_compliant = False
            matched_repeats.append({
                "worker_id": wid,
                "repeat_index": ridx,
                "seed": int(prov.get("seed", ridx) or 0),
                "field_effect": eff,
                "baseline_receipt_sha256": prov.get("baseline_receipt_sha256"),
                "candidate_receipt_sha256": prov.get("candidate_receipt_sha256"),
            })
            if (not bool((it.get("baseline_outcome") or {}).get("passed"))) and bool((it.get("candidate_outcome") or {}).get("passed")):
                fail_to_pass += 1
        worker_means = [sum(vals) / len(vals) for vals in worker_effects.values() if vals]
        mean_raw = sum(worker_means) / len(worker_means) if worker_means else 0.0
        agg_effect = 0.0 if abs(mean_raw) < float(min_abs) else max(-float(clip), min(float(clip), mean_raw))
        sign_ref = 1.0 if mean_raw > 0 else (-1.0 if mean_raw < 0 else 0.0)
        directional_support = sum(
            1 for eff in effects
            if sign_ref != 0.0 and ((eff > 0 and sign_ref > 0) or (eff < 0 and sign_ref < 0))
        )
        seed_sets = list(workers.values())
        panel_matched = len(workers) <= 1 or all(s == seed_sets[0] for s in seed_sets)
        panel_matched = (panel_matched and panel_valid and len(conditions) == 1
                         and len(set(seeds.values())) == len(seeds))
        if any((r.get("execution_provenance") or {}).get("protocol") == "grpo_cfa_rollout_v3_matched_initial"
               for r in items):
            panel_matched = panel_matched and all(model and cfg for model, cfg in worker_models.values())
            panel_matched = panel_matched and all(
                (r.get("execution_provenance") or {}).get("baseline_workflows")
                and (r.get("execution_provenance") or {}).get("candidate_workflows") for r in items
            )
        if any(model for model, _ in worker_models.values()):
            panel_matched = panel_matched and len({m for m, _ in worker_models.values() if m}) == len(workers)
        n_rep = len(items)
        worker_req = len(workers) >= int(min_workers)
        repeat_req = n_rep >= int(min_repeats)
        if int(min_workers) == 2 and int(min_repeats) == 6:
            panel_matched = panel_matched and len(workers) == 2 and len(items) == 6
        causal_audit = {
            "aggregation": "worker_seed_mean_clip_v1",
            "schema_version": "worker_seed_mean_clip_v1",
            "infra_clean": infra_clean,
            "treatment_compliant": treatment_compliant,
            "repeat_requirement_met": repeat_req,
            "worker_requirement_met": worker_req,
            "matched_repeat_count": n_rep,
            "matched_worker_count": len(workers),
            "worker_seed_panel_matched": panel_matched,
            "directional_support_count": directional_support,
            "directional_support_rate": round(directional_support / n_rep, 6) if n_rep else 0.0,
            "stable_failure_to_pass": fail_to_pass >= int(min_support),
            "mean_raw_effect": round(mean_raw, 6),
        }
        first = dict(items[0])
        prov0 = dict(first.get("execution_provenance") or {})
        prov0["matched_repeats"] = matched_repeats
        first.update({
            "source": source,
            "task_id": task_id,
            "field": field,
            "intervention_group": group,
            "field_effect": agg_effect,
            "execution_provenance": prov0,
            "causal_audit": causal_audit,
        })
        passes_gate = (
            infra_clean
            and treatment_compliant
            and repeat_req
            and worker_req
            and panel_matched
            and (
                causal_audit["stable_failure_to_pass"]
                or (abs(mean_raw) >= float(min_abs) and directional_support >= int(min_support))
            )
        )
        if passes_gate:
            audited_rows.append(first)
        else:
            causal_audit["rejection_reason"] = next(key for key, ok in (
                ("infrastructure", infra_clean), ("workflow_unchanged_or_unverified", treatment_compliant),
                ("incomplete_panel", repeat_req and worker_req), ("mismatched_conditions", panel_matched),
                ("below_threshold", abs(mean_raw) >= float(min_abs)), ("direction", False),
            ) if not ok)
            rejected_rows.append(first)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audited_rows))
    tmp.replace(output_path)
    rejected_path = output_path.with_name(output_path.stem + "_rejected.jsonl")
    tmp_rej = rejected_path.with_suffix(".jsonl.tmp")
    with tmp_rej.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected_rows))
    tmp_rej.replace(rejected_path)
    return {
        "schema_version": "grpo_cfa_causal_audit_v1",
        "total_groups": len(grouped),
        "rows": len(audited_rows),
        "rejected_rows": len(rejected_rows),
        "retained_tasks": len({(r["source"], r["task_id"]) for r in audited_rows}),
        "rejection_counts": dict(Counter(r["causal_audit"]["rejection_reason"] for r in rejected_rows)),
        "input_rows": sum(len(v) for v in grouped.values()),
        "min_repeats": int(min_repeats),
        "min_workers": int(min_workers),
        "output": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--fields", default=",".join(DEFAULT_FIELDS))
    prep.add_argument("--paper-fields", action="store_true",
                      help="intervene once in each of the six tracked strategy field types")
    prep.add_argument("--max-tasks", type=int, default=None)
    prep.add_argument("--repeats", type=int, default=1)
    prep.add_argument("--worker-id", default="worker0")
    exe = sub.add_parser("execute")
    exe.add_argument("--index", type=Path, required=True)
    exe.add_argument("--output-root", type=Path, default=None)
    exe.add_argument("--continue-on-error", action="store_true")
    coll = sub.add_parser("collect")
    coll.add_argument("--index", type=Path, required=True)
    coll.add_argument("--artifacts-root", type=Path, required=True)
    coll.add_argument("--output", type=Path, required=True)
    split = sub.add_parser("freeze-split")
    split.add_argument("--index", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--train-per-mille", type=int, default=800)
    merge = sub.add_parser("merge")
    merge.add_argument("--input", type=Path, action="append", required=True)
    merge.add_argument("--output", type=Path, required=True)
    aud = sub.add_parser("audit")
    aud.add_argument("--input", type=Path, required=True)
    aud.add_argument("--output", type=Path, required=True)
    aud.add_argument("--clip", type=float, default=0.50)
    aud.add_argument("--min-abs", type=float, default=0.01)
    aud.add_argument("--min-repeats", type=int, default=6)
    aud.add_argument("--min-workers", type=int, default=2)
    aud.add_argument("--min-support", type=int, default=5)
    args = ap.parse_args()
    if args.command == "prepare":
        report = prepare(
            args.input, args.output_dir,
            PAPER_FIELDS if args.paper_fields else
            tuple(x.strip() for x in args.fields.split(",") if x.strip()),
            args.max_tasks,
            args.repeats,
            args.worker_id,
        )
    elif args.command == "execute":
        report = execute_verified(
            args.index,
            output_root=args.output_root,
            continue_on_error=args.continue_on_error,
        )
    elif args.command == "collect":
        report = collect_verified(args.index, args.artifacts_root, args.output)
    elif args.command == "freeze-split":
        report = freeze_split(
            args.index,
            args.output,
            train_per_mille=args.train_per_mille,
        )
    elif args.command == "audit":
        report = audit_counterfactuals(
            args.input, args.output,
            clip=args.clip, min_abs=args.min_abs,
            min_repeats=args.min_repeats, min_workers=args.min_workers,
            min_support=args.min_support,
        )
    else:
        report = merge_counterfactuals(args.input, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
