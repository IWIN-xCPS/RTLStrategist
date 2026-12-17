from __future__ import annotations

import math
import pytest

from src.eval.sea import (
    EvidenceEvent,
    aggregate_coverage,
    drift_detected,
    family_macro_average,
    modality_vector,
    observed_risk_vector,
    planned_observed_hit_rate,
    planned_risk_vector,
    public_task_risk_profile,
    rase_at_1m,
    rase_components,
    residual_vector,
    score_candidate,
)
from src.meta_agent.strategy_sketch import normalize_strategy_sketch


def test_planned_risk_maps_strategy_sketch_to_semantic_basis() -> None:
    sketch = normalize_strategy_sketch({
        "workflow_family": "protocol_transaction",
        "task_profile": {
            "design_type": "protocol",
            "risk_tags": ["handshake_violation", "off_by_one_cycle"],
        },
        "strategy": {
            "use_formal": True,
            "use_localizer": True,
            "required_checks": ["simulation", "formal"],
        },
    })

    risk = planned_risk_vector(sketch)

    assert risk["protocol"] >= 0.8
    assert risk["timing"] > 0.0
    assert risk["state"] > 0.0
    assert all(0.0 <= v <= 1.0 for v in risk.values())


def test_coverage_groups_duplicate_source_before_noisy_or() -> None:
    events = [
        EvidenceEvent("official_trace", {"state": 1.0}, reliability=0.9, dup_key=("official_trace", "same")),
        EvidenceEvent("official_trace", {"state": 1.0}, reliability=0.9, dup_key=("official_trace", "same")),
        EvidenceEvent("formal", {"state": 1.0}, reliability=0.85, dup_key=("formal", "cex")),
    ]

    coverage = aggregate_coverage(events)

    assert math.isclose(coverage["state"], 1.0 - (1.0 - 0.9) * (1.0 - 0.85))


def test_observed_risk_uses_official_trace_and_reference_delta() -> None:
    candidate = {
        "official_verdict": {
            "passed": False,
            "pass_rate": 0.0,
            "trace_report": {
                "fail_outputs": [{"signal": "result", "mismatches": 9}],
                "first_mismatch_time": 25,
                "failed_tests": ["width mismatch after rounding overflow"],
            },
        },
        "repair_delta": {
            "reference_delta_diagnosis": {
                "candidate_only_semantics": [
                    "Candidate contains rounding/guard/sticky logic absent from reference."
                ],
                "failure_signature": "result:mismatch_count=9",
            },
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        },
        "failure_signature": "datapath_arithmetic",
    }

    risk = observed_risk_vector(candidate)

    assert risk["special"] > 0.0
    assert risk["overflow"] > 0.0
    assert risk["width"] > 0.0


def test_drift_requires_repeated_nonref_and_no_official_gain() -> None:
    deltas = [
        {
            "reference_delta_diagnosis": {"candidate_only_semantics": ["extra rounding"]},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        },
        {
            "reference_delta_diagnosis": {"candidate_only_semantics": ["extra subnormal"]},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        },
    ]

    assert drift_detected(deltas, n=2) is True
    assert drift_detected([deltas[0]], n=2) is False


def test_score_candidate_uses_repair_delta_sequence_for_drift() -> None:
    candidate = {
        "reward": {"sim": 0.0},
        "failure_signature": "datapath_arithmetic",
        "failure_signature_history": ["datapath_arithmetic", "datapath_arithmetic"],
        "repair_deltas": [
            {
                "reference_delta_diagnosis": {"candidate_only_semantics": ["extra rounding"]},
                "accepted": False,
                "acceptance_reason": "no_official_improvement",
            },
            {
                "reference_delta_diagnosis": {"candidate_only_semantics": ["extra subnormal"]},
                "accepted": False,
                "acceptance_reason": "no_official_improvement",
            },
        ],
    }

    score = score_candidate(candidate)

    assert score["drift"] is True


def test_score_candidate_reports_components_not_single_headline_scalar() -> None:
    candidate = {
        "reward": {"sim": 0.0},
        "trace_summary": {"tool_calls": {"verilator": 1, "yosys": 1}},
        "official_verdict": {
            "passed": False,
            "pass_rate": 0.0,
            "trace_report": {"failed_tests": ["state transition mismatch at cycle 4"]},
        },
        "failure_signature": "fsm_transition",
        "failure_signature_history": ["fsm_transition", "fsm_transition"],
    }
    sketch = normalize_strategy_sketch({
        "workflow_family": "fsm_state_table",
        "task_profile": {"design_type": "fsm", "risk_tags": ["state_transition_error"]},
    })

    score = score_candidate(candidate, strategy_sketch=sketch)
    residual = residual_vector(score["observed_risk"], score["coverage"])

    assert "sea_train" not in score
    assert 0.0 <= score["coverage_on_observed"] <= 1.0
    assert score["largest_observed_residual"] in residual
    assert planned_observed_hit_rate(score["planned_risk"], score["observed_risk"], top_m=2) > 0.0


def test_public_task_risk_profile_uses_only_public_task_fields() -> None:
    spec = {
        "task_id": "apb_register_bank",
        "description": "Implement an APB register bank with PSEL, PENABLE, PREADY and active-low reset.",
        "module_signature": "module top(input pclk, input presetn, input psel, input penable, output pready);",
        "metadata": {"difficulty": "hard"},
        "strategy_sketch": {
            "workflow_family": "boolean_truth_table",
            "task_profile": {"risk_tags": ["incomplete_case"]},
        },
    }
    without_private = {k: v for k, v in spec.items() if k != "strategy_sketch"}

    profile = public_task_risk_profile(spec)

    assert profile == public_task_risk_profile(without_private)
    assert profile["workflow_family"] == "protocol_transaction"
    assert profile["difficulty"] == "COMPLEX"
    assert profile["risk_vector"]["protocol"] >= 0.9
    assert profile["risk_vector"]["timing"] > 0.0
    assert profile["risk_vector"]["reset"] > 0.0


def test_rase_components_match_canonical_formula() -> None:
    risk = {k: 0.0 for k in (
        "width", "signedness", "overflow", "special", "combinational",
        "state", "timing", "protocol", "storage", "reset",
    )}
    evidence = dict(risk)
    risk.update({"width": 1.0, "overflow": 1.0})
    evidence.update({"width": 1.0, "overflow": 0.5, "protocol": 0.5})

    score = rase_components(
        passed=True,
        task_risk=risk,
        evidence_coverage=evidence,
        raw_model_tokens=500_000,
    )

    component = 1.5 / (2 + 1e-8)
    alignment = 2 * component**2 / (2 * component + 1e-8)
    assert math.isclose(score["coverage"], component)
    assert math.isclose(score["precision"], component)
    assert math.isclose(score["alignment"], alignment)
    assert math.isclose(score["aligned_success"], alignment)
    assert score["raw_model_tokens"] == 500_000


def test_rase_is_zero_when_official_judge_fails() -> None:
    score = rase_components(
        passed=False,
        task_risk={"state": 1.0},
        evidence_coverage={"state": 1.0},
        raw_model_tokens=100_000,
    )

    h = 1 / (1 + 1e-8)
    assert math.isclose(score["alignment"], 2 * h**2 / (2 * h + 1e-8))
    assert score["aligned_success"] == 0.0


def test_rase_at_1m_is_unbounded_family_macro_rate() -> None:
    report = rase_at_1m([
        {"workflow_family": "a", "aligned_success": 1.0, "raw_model_tokens": 10_000},
        {"workflow_family": "a", "aligned_success": 0.5, "raw_model_tokens": 20_000},
        {"workflow_family": "b", "aligned_success": 1.0, "raw_model_tokens": 20_000},
    ])
    assert report["by_family"]["a"] == pytest.approx(50.0)
    assert report["by_family"]["b"] == pytest.approx(50.0)
    assert report["rase_at_1m"] == pytest.approx(50.0)


def test_rase_rejects_positive_success_with_missing_token_accounting() -> None:
    with pytest.raises(ValueError, match="non-zero raw model-token accounting"):
        rase_at_1m([{
            "workflow_family": "a",
            "aligned_success": 1.0,
            "raw_model_tokens": 0,
        }])


def test_family_macro_average_weights_families_not_tasks() -> None:
    records = [
        {"workflow_family": "boolean_truth_table", "rase": 1.0},
        {"workflow_family": "boolean_truth_table", "rase": 1.0},
        {"workflow_family": "boolean_truth_table", "rase": 1.0},
        {"workflow_family": "protocol_transaction", "rase": 0.0},
    ]

    summary = family_macro_average(records)

    assert summary["n_families"] == 2
    assert summary["by_family"]["boolean_truth_table"] == 1.0
    assert summary["by_family"]["protocol_transaction"] == 0.0
    assert summary["macro"] == 0.5


def test_syntax_evidence_has_narrower_semantic_scope_than_simulation() -> None:
    syntax = modality_vector("syntax")
    simulation = modality_vector("official_simulation")

    assert syntax["width"] > 0.0
    assert syntax["combinational"] > 0.0
    assert syntax["protocol"] < simulation["protocol"]
