"""Shared data contracts for initial and adaptive SketchPlanner training."""
from __future__ import annotations

import copy
import json
from typing import Any

from src.meta_agent.strategy_sketch import normalize_strategy_sketch, validate_strategy_sketch


EXAMPLE_TYPES = ("initial", "adaptive")
COUNTERFACTUAL_FIELDS = (
    "workflow_family",
    "task_profile.complexity_drivers",
    "task_profile.risk_tags",
    "verification_utility.simulation",
    "verification_utility.synthesis",
    "verification_utility.formal",
    "verification_utility.localization",
    "verification_utility.decomposition",
    "strategy.workflow_style",
    "strategy.num_candidates",
    "strategy.max_refine_rounds",
    "strategy.required_checks",
    "strategy.optional_checks",
    "strategy.stop_condition",
    "strategy.use_planner",
    "strategy.use_simulator",
    "strategy.use_synthesis",
    "strategy.use_formal",
    "strategy.use_localizer",
    "constraints.must_check_width",
)


def record_example_type(rec: dict) -> str:
    kind = str(rec.get("example_type") or "").strip().lower()
    if not kind:
        kind = "adaptive" if "adaptation_decision" in rec else "initial"
    if kind not in EXAMPLE_TYPES:
        raise ValueError(f"unsupported example_type: {kind}")
    return kind


def normalize_adaptation_decision(data: dict | None, *, strict: bool = False) -> dict:
    if not isinstance(data, dict):
        raise ValueError("strategy revision must be an object")
    allowed = {"strategy_delta"} if strict else {"strategy_delta", "rationale"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"strategy revision contains unknown fields: {unknown}")
    delta = data.get("strategy_delta") or {}
    if not isinstance(delta, dict) or not delta or any(isinstance(v, dict) and not v for v in delta.values()):
        raise ValueError("revision requires a non-empty strategy_delta")
    return {"strategy_delta": copy.deepcopy(delta)}


def _normalized_outcome(data: dict | None) -> dict:
    if not isinstance(data, dict):
        raise ValueError("counterfactual outcome must be an object")
    def unit(name: str, *aliases: str, default: float = 0.0) -> float:
        value: Any = default
        for key in (name, *aliases):
            if key in data:
                value = data[key]
                break
        return max(0.0, min(1.0, float(value or 0.0)))

    model_tokens = max(0, int(data.get("model_tokens", 0) or 0))
    eda_calls = max(0, int(data.get("eda_calls", 0) or 0))
    # Use the stall flag when the trace omits the repair count.
    non_improving = max(0, int(data.get("non_improving_attempts", int(bool(data.get("stalled")))) or 0))
    stall_default = min(1.0, float(non_improving))
    return {
        "passed": bool(data.get("passed", False)),
        "progress": unit("progress", "P"),
        "repair_gain": unit("repair_gain", "Grepair", "G"),
        "risk_alignment": unit("risk_alignment", "Arisk", "A"),
        # The utility consumes pipeline-normalized terms with bounded raw fallbacks.
        "token_cost": unit(
            "token_cost", "Ctok", default=min(1.0, model_tokens / 10_000.0),
        ),
        "eda_cost": unit(
            "eda_cost", "CEDA", default=min(1.0, eda_calls / 10.0),
        ),
        "stall_cost": unit(
            "stall_cost", "Cstall", default=stall_default,
        ),
        "model_tokens": model_tokens,
        "eda_calls": eda_calls,
        "non_improving_attempts": non_improving,
        "stalled": bool(data.get("stalled", False)),
    }


def execution_utility(outcome: dict, *, scale: float = 1.0) -> float:
    if not 0 <= scale < float("inf"):
        raise ValueError("execution utility scale must be finite and non-negative")
    o = _normalized_outcome(outcome)
    # Paper Eq. (4): B and C are arithmetic means of their three normalized
    # components.  The denominators are fixed before execution and therefore
    # do not introduce a comparison-dependent normalization anchor.
    benefit = (
        o["progress"] + o["repair_gain"] + o["risk_alignment"]
    ) / 3.0
    cost = (
        o["token_cost"] + o["eda_cost"] + o["stall_cost"]
    ) / 3.0
    auxiliary = max(-0.75, min(0.75, scale * (benefit - cost)))
    return 2.0 * float(o["passed"]) + auxiliary


def apply_strategy_delta(strategy_sketch: dict, delta: dict) -> dict:
    """Apply a schema-valid field update (paper's ``s <- s + delta``)."""
    if not isinstance(delta, dict) or not delta or any(isinstance(v, dict) and not v for v in delta.values()):
        raise ValueError("strategy_delta must be a non-empty object")
    out = copy.deepcopy(normalize_strategy_sketch(strategy_sketch).to_dict())
    original = copy.deepcopy(out)
    allowed_top = {
        "difficulty", "task_profile", "verification_utility", "strategy",
        "constraints", "workflow_family",
    }
    unknown = sorted(set(delta) - allowed_top)
    if unknown:
        raise ValueError(f"strategy_delta contains unknown fields: {unknown}")
    for key, value in delta.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            unknown_nested = sorted(set(value) - set(out[key]))
            if unknown_nested:
                raise ValueError(f"strategy_delta.{key} has unknown fields: {unknown_nested}")
            out[key].update(copy.deepcopy(value))
        else:
            out[key] = copy.deepcopy(value)
    validate_strategy_sketch(out)
    normalized = normalize_strategy_sketch(out).to_dict()
    validate_strategy_sketch(normalized)
    for key, value in delta.items():
        if isinstance(value, dict):
            if not value or any(original[key][leaf] == normalized[key][leaf] for leaf in value):
                raise ValueError(f"strategy_delta.{key} contains empty or unchanged fields")
        elif original[key] == normalized[key]:
            raise ValueError(f"strategy_delta.{key} unchanged")
    return normalized


def normalize_counterfactual_attribution(data: Any) -> list[dict]:
    if data in (None, []):
        return []
    if not isinstance(data, list):
        raise ValueError("counterfactual_field_attribution must be a list")
    rows: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("counterfactual attribution row must be an object")
        field = str(item.get("field") or "").strip()
        if field not in COUNTERFACTUAL_FIELDS:
            raise ValueError(f"unsupported counterfactual field: {field}")
        baseline = _normalized_outcome(item.get("baseline_outcome"))
        candidate = _normalized_outcome(item.get("candidate_outcome"))
        provenance = item.get("execution_provenance") or {}
        if not isinstance(provenance, dict):
            raise ValueError("execution_provenance must be an object")
        normalized = {
            "field": field,
            "baseline_value": copy.deepcopy(item.get("baseline_value")),
            "candidate_value": copy.deepcopy(item.get("candidate_value")),
            "baseline_outcome": baseline,
            "candidate_outcome": candidate,
            "field_effect": execution_utility(candidate) - execution_utility(baseline),
            "execution_provenance": copy.deepcopy(provenance),
        }
        if item.get("intervention_group"):
            normalized["intervention_group"] = str(item["intervention_group"])
        causal_audit = item.get("causal_audit")
        if causal_audit is not None:
            if not isinstance(causal_audit, dict):
                raise ValueError("causal_audit must be an object")
            normalized["causal_audit"] = copy.deepcopy(causal_audit)
            if (causal_audit.get("aggregation") or causal_audit.get("schema_version")) == "worker_seed_mean_clip_v1":
                effect = float(item.get("field_effect", 0.0) or 0.0)
                if not -0.5 <= effect <= 0.5:
                    raise ValueError("Eq. (5) aggregate field_effect must be clipped to [-0.5, 0.5]")
                if not causal_audit.get("worker_seed_panel_matched"):
                    raise ValueError("Eq. (5) aggregate requires a matched worker/seed panel")
                normalized["field_effect"] = effect
        rows.append(normalized)
    return rows


def normalize_training_record(rec: dict, *, require_counterfactual: bool = False) -> dict:
    if not isinstance(rec, dict):
        raise ValueError("training record must be an object")
    if not isinstance(rec.get("spec"), dict):
        raise ValueError("missing spec")
    out = copy.deepcopy(rec)
    kind = record_example_type(out)
    out["example_type"] = kind
    if kind == "initial":
        if "strategy_sketch" not in out:
            raise ValueError("initial record missing strategy_sketch")
        validate_strategy_sketch(out["strategy_sketch"])
        out["strategy_sketch"] = normalize_strategy_sketch(out["strategy_sketch"]).to_dict()
    else:
        state = out.get("execution_state")
        if not isinstance(state, dict):
            raise ValueError("adaptive record missing execution_state")
        incumbent = state.get("strategy_sketch") or out.get("strategy_sketch")
        if not isinstance(incumbent, dict):
            raise ValueError("adaptive record missing incumbent strategy_sketch")
        validate_strategy_sketch(incumbent)
        state = copy.deepcopy(state)
        state["strategy_sketch"] = normalize_strategy_sketch(incumbent).to_dict()
        out["execution_state"] = state
        decision = normalize_adaptation_decision(out.get("adaptation_decision"))
        apply_strategy_delta(state["strategy_sketch"], decision["strategy_delta"])
        out["adaptation_decision"] = decision
    attrs = normalize_counterfactual_attribution(
        out.get("counterfactual_field_attribution")
    )
    if require_counterfactual and not attrs:
        raise ValueError("GRPO-CFA record has no counterfactual field attribution")
    out["counterfactual_field_attribution"] = attrs
    return out


def training_target(rec: dict) -> dict:
    normalized = normalize_training_record(rec)
    if normalized["example_type"] == "adaptive":
        return normalized["adaptation_decision"]
    return normalized["strategy_sketch"]


def canonical_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def get_field_value(output: dict, field: str) -> Any:
    cur: Any = output
    for part in field.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(field)
        cur = cur[part]
    return cur
