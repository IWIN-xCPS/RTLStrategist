"""Build planner-level GRPO data for StrategySketch optimization.

This is not workflow-policy GRPO data. GRPO-CFA records retain execution-derived
counterfactual field effects for initial StrategySketches or adaptive decisions.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train.strategy_data import normalize_training_record, training_target


REQUIRED_COUNTERFACTUAL_FIELDS = {
    "workflow_family",
    "task_profile.risk_tags",
    "strategy.use_planner",
    "strategy.use_synthesis",
    "strategy.use_formal",
    "strategy.max_refine_rounds",
}
PAPER_COUNTERFACTUAL_GROUPS = {
    "task_profile",
    "semantic_risks",
    "workflow_family",
    "verification_utility",
    "resource_policy",
    "constraints",
}


def _counterfactual_group(field: str) -> str | None:
    if field == "workflow_family":
        return "workflow_family"
    if field == "task_profile.risk_tags":
        return "semantic_risk"
    if field in {"strategy.num_candidates", "strategy.max_refine_rounds"}:
        return "resource_policy"
    if field.startswith("strategy.use_"):
        return "verification_action"
    return None


def _load_trace_prior(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _dedup_key(rec: dict) -> str:
    spec = rec.get("spec") or {}
    task_id = spec.get("task_id") or rec.get("task_id") or ""
    source = rec.get("source") or (spec.get("metadata") or {}).get("source") or ""
    example_type = str(rec.get("example_type") or "initial")
    desc = " ".join(str(spec.get("description") or "").split())[:500]
    sig = " ".join(str(spec.get("module_signature") or "").split())
    state_sig = ""
    if example_type == "adaptive":
        state_sig = json.dumps(rec.get("execution_state") or {}, sort_keys=True, default=str)
    return f"{source}\n{example_type}\n{task_id}\n{sig}\n{desc}\n{state_sig}"


def _task_key(rec: dict) -> str:
    spec = rec.get("spec") or {}
    task_id = spec.get("task_id") or rec.get("task_id") or ""
    source = rec.get("source") or (spec.get("metadata") or {}).get("source") or ""
    return f"{source}::{task_id}"


def _has_strategy_payload(rec: dict) -> bool:
    if not isinstance(rec, dict) or not isinstance(rec.get("spec"), dict):
        return False
    if isinstance(rec.get("strategy_sketch"), dict):
        return True
    state = rec.get("execution_state")
    return bool(
        rec.get("example_type") == "adaptive"
        and isinstance(state, dict)
        and isinstance(state.get("strategy_sketch"), dict)
        and isinstance(rec.get("adaptation_decision"), dict)
    )


def _load_counterfactuals(path: str | None) -> dict[str, list[dict]]:
    if not path:
        return {}
    grouped: dict[str, list[dict]] = {}
    with Path(path).open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("task_key") or "")
            if not key:
                source = str(row.get("source") or "")
                task_id = str(row.get("task_id") or "")
                key = f"{source}::{task_id}"
            attr = row.get("counterfactual_field_attribution")
            if isinstance(attr, list):
                grouped.setdefault(key, []).extend(attr)
            elif isinstance(row.get("field"), str):
                grouped.setdefault(key, []).append(row)
            else:
                raise ValueError(f"counterfactual line {line_no} has no field attribution")
    return grouped


def _validate_counterfactual_task_coverage(
    input_task_keys: set[str],
    external_counterfactuals: dict[str, list[dict]],
    *,
    required: bool,
) -> None:
    if not required:
        return
    if not external_counterfactuals:
        raise ValueError("required external counterfactual input is empty")
    missing = sorted(set(external_counterfactuals) - input_task_keys)
    if missing:
        raise ValueError(
            "counterfactual tasks absent from input records: "
            + ", ".join(missing[:8])
        )


def _prior_for_sketch(sketch: dict, prior: dict) -> tuple[str, dict]:
    tier = sketch["difficulty"]["tier"]
    design_type = sketch["task_profile"]["design_type"]
    key = f"{tier}::{design_type}"
    buckets = prior.get("buckets") or {}
    return key, buckets.get(key) or prior.get("global") or {}


def _row(rec: dict, prior: dict, external_attrs: list[dict] | None = None,
         require_counterfactual: bool = False,
         require_complete_counterfactual: bool = False,
         replace_counterfactual: bool = False) -> dict:
    merged = dict(rec)
    attrs = [] if replace_counterfactual else list(
        merged.get("counterfactual_field_attribution") or []
    )
    attrs.extend(external_attrs or [])
    if require_complete_counterfactual:
        present_fields = {
            field
            for item in attrs
            if isinstance(item, dict)
            for field in [str(item.get("field") or "")]
            if field
        }
        present_groups = {
            group
            for item in attrs
            if isinstance(item, dict)
            for group in [str(item.get("intervention_group") or "")]
            if group
        }
        missing_fields = sorted(REQUIRED_COUNTERFACTUAL_FIELDS - present_fields)
        missing_groups = sorted(PAPER_COUNTERFACTUAL_GROUPS - present_groups)
        if missing_fields and missing_groups:
            raise ValueError(f"missing counterfactual fields: {missing_fields}")
    merged["counterfactual_field_attribution"] = attrs
    normalized = normalize_training_record(
        merged, require_counterfactual=require_counterfactual,
    )
    spec = dict(normalized["spec"])
    kind = normalized["example_type"]
    target = training_target(normalized)
    sketch = (
        target if kind == "initial"
        else normalized["execution_state"]["strategy_sketch"]
    )
    tier = sketch["difficulty"]["tier"]
    prior_key, prior_item = _prior_for_sketch(sketch, prior)
    row = {
        "task_id": spec.get("task_id") or rec.get("task_id"),
        "source": rec.get("source"),
        "example_type": kind,
        "spec": spec,
        "counterfactual_field_attribution": normalized["counterfactual_field_attribution"],
        "reward_context": {
            "action_space": (
                "StrategySketch JSON" if kind == "initial"
                else "feedback-conditioned StrategySketch delta JSON"
            ),
            "reward_terms": [
                "schema_validity",
                "counterfactual_field_attribution",
                "execution_correctness",
                "execution_progress",
                "resource_cost",
            ],
            "trace_prior_key": prior_key,
            "trace_prior": prior_item,
            "reference_tier": tier,
            "reference_num_candidates": sketch["strategy"]["num_candidates"],
            "reference_max_refine_rounds": sketch["strategy"]["max_refine_rounds"],
            "reference_required_checks": sketch["strategy"]["required_checks"],
            "reference_optional_checks": sketch["strategy"]["optional_checks"],
        },
        "grpo_metadata": {
            "dataset_kind": "planner_level_grpo_cfa",
            "not_workflow_policy": True,
            "target_object": "strategy_sketch" if kind == "initial" else "adaptation_decision",
            "source_record_keys": sorted(rec.keys()),
        },
    }
    if isinstance(normalized.get("selection_audit"), dict):
        row["selection_audit"] = normalized["selection_audit"]
    elif normalized.get("cfa_sampling") and normalized["counterfactual_field_attribution"]:
        row["selection_audit"] = {
            "selection_rule": "sampled_sft_sketch_with_executed_counterfactuals_v1",
            "sampling": normalized["cfa_sampling"],
            "execution_pairs": [
                attr.get("execution_provenance") or {}
                for attr in normalized["counterfactual_field_attribution"]
            ],
        }
    if kind == "initial":
        row["strategy_sketch"] = target
    else:
        row["execution_state"] = normalized["execution_state"]
        row["adaptation_decision"] = target
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--trace-prior", default=None)
    ap.add_argument("--counterfactuals", default=None)
    ap.add_argument(
        "--replace-counterfactuals",
        action="store_true",
        help="Discard embedded attributions and use only --counterfactuals evidence",
    )
    ap.add_argument("--require-counterfactual", action="store_true")
    ap.add_argument("--require-complete-counterfactual", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    if args.replace_counterfactuals and not args.counterfactuals:
        raise ValueError("--replace-counterfactuals requires --counterfactuals")

    prior = _load_trace_prior(args.trace_prior)
    external_counterfactuals = _load_counterfactuals(args.counterfactuals)
    input_path = Path(args.input)
    strict_build = bool(
        args.require_counterfactual or args.require_complete_counterfactual
    )
    input_task_keys = set()
    with input_path.open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict_build:
                    raise ValueError(
                        f"invalid JSON at {input_path}:{line_no}: {exc}"
                    ) from exc
                continue
            if _has_strategy_payload(rec):
                input_task_keys.add(_task_key(rec))
    rows = []
    seen = set()
    skipped = Counter()
    tiers = Counter()
    sources = Counter()
    candidates = Counter()
    example_types = Counter()
    counterfactual_fields = Counter()

    with input_path.open() as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if not _has_strategy_payload(rec):
                    if strict_build:
                        raise ValueError(
                            f"missing initial/adaptive strategy payload at {input_path}:{line_no}"
                        )
                    skipped["missing_required_fields"] += 1
                    continue
                key = _dedup_key(rec)
                if key in seen:
                    skipped["duplicate"] += 1
                    continue
                row = _row(
                    rec,
                    prior,
                    external_counterfactuals.get(_task_key(rec)),
                    require_counterfactual=args.require_counterfactual,
                    require_complete_counterfactual=args.require_complete_counterfactual,
                    replace_counterfactual=args.replace_counterfactuals,
                )
            except Exception as exc:
                if strict_build:
                    raise ValueError(
                        f"invalid GRPO-CFA source record at {input_path}:{line_no}: {exc}"
                    ) from exc
                skipped[f"bad_line:{line_no}:{type(exc).__name__}"] += 1
                continue
            rows.append(row)
            seen.add(key)
            sketch = (
                row["strategy_sketch"]
                if row["example_type"] == "initial"
                else row["execution_state"]["strategy_sketch"]
            )
            tiers[sketch["difficulty"]["tier"]] += 1
            example_types[row["example_type"]] += 1
            for attr in row["counterfactual_field_attribution"]:
                counterfactual_fields[attr["field"]] += 1
            sources[row.get("source") or "?"] += 1
            candidates[sketch["strategy"]["num_candidates"]] += 1
            if args.max_rows is not None and len(rows) >= args.max_rows:
                break

    _validate_counterfactual_task_coverage(
        input_task_keys,
        external_counterfactuals,
        required=bool(args.require_counterfactual and args.counterfactuals),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input": args.input,
        "output": str(out),
        "n": len(rows),
        "skipped": dict(skipped),
        "tiers": dict(tiers),
        "sources_top20": sources.most_common(20),
        "num_candidates": dict(candidates),
        "dataset_kind": "planner_level_grpo_cfa",
        "not_workflow_policy": True,
        "trace_prior": args.trace_prior,
        "trace_prior_loaded": bool(prior),
        "counterfactuals": args.counterfactuals,
        "replace_counterfactuals": args.replace_counterfactuals,
        "require_counterfactual": args.require_counterfactual,
        "require_complete_counterfactual": args.require_complete_counterfactual,
        "example_types": dict(example_types),
        "counterfactual_fields": dict(counterfactual_fields),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    rp = Path(args.report) if args.report else out.with_suffix(out.suffix + ".report.json")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(text)


if __name__ == "__main__":
    main()
