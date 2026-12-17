from __future__ import annotations

from types import SimpleNamespace

from src.eval.runner import (
    SpecResult,
    _attach_sea_diagnostics,
    _build_runtime_revision_trace,
    _build_sea_replan_trigger,
    _build_summary,
)


def test_attach_sea_diagnostics_adds_candidate_components() -> None:
    spec = SpecResult(task_id="sea-task")
    spec.strategy_sketch = {
        "workflow_family": "fsm_state_table",
        "task_profile": {
            "design_type": "fsm",
            "risk_tags": ["state_transition_error"],
        },
    }
    spec.candidates = [{
        "reward": {"sim": 0.0},
        "trace_summary": {"tool_calls": {"verilator": 1}},
        "official_verdict": {
            "passed": False,
            "pass_rate": 0.0,
            "trace_report": {
                "failed_tests": ["state transition mismatch"],
                "first_mismatch_time": 2,
            },
        },
        "failure_signature": "fsm_transition",
        "failure_signature_history": ["fsm_transition", "fsm_transition"],
    }]

    _attach_sea_diagnostics(spec)

    sea = spec.candidates[0]["sea"]
    assert sea["largest_observed_residual"] in sea["observed_residual"]
    assert "sea_train" not in sea


def test_build_summary_reports_sea_components() -> None:
    spec = SpecResult(task_id="sea-task")
    spec.pass_at_k = {1: False}
    spec.intrinsic_difficulty = "Hard"
    spec.candidates = [{
        "reward": {"sim": 0.0},
        "trace_summary": {"total_calls": 1},
        "token_usage": {},
        "sea": {
            "coverage_on_observed": 0.5,
            "planned_observed_hit_rate": 1.0,
            "drift": True,
            "stall_rate": 1.0,
            "largest_observed_residual": "state",
        },
    }]

    summary = _build_summary(
        [spec],
        {1: 0.0},
        {},
        {"prompt": 0, "completion": 0, "calls": 0},
        {},
        1.0,
    )

    sea = summary["sea_metrics"]["overall"]
    assert sea["coverage_on_observed_avg"] == 0.5
    assert sea["planned_observed_hit_rate_avg"] == 1.0
    assert sea["drift_rate"] == 1.0
    assert sea["top_residual_counts"] == {"state": 1}


def test_sea_replan_trigger_points_to_missing_residual_evidence() -> None:
    trigger = _build_sea_replan_trigger(
        {
            "observed_residual": {
                "protocol": 0.8,
                "state": 0.2,
            },
            "largest_observed_residual": "protocol",
            "coverage": {
                "protocol": 0.0,
            },
            "stall_rate": 1.0,
            "drift": False,
        },
        strategy_sketch={"workflow_family": "boolean_truth_table"},
        current_tool_schedule=["simulation"],
        official_improved=False,
    )

    assert trigger["should_replan"] is True
    assert trigger["reason"] == "sea_residual_gap"
    assert trigger["residual_dimension"] == "protocol"
    assert trigger["suggested_family_switch"] == "protocol_transaction"


def test_sea_rtr_replan_gate_is_feature_flagged(monkeypatch) -> None:
    sea = {
        "revision_trace": {
            "rtr": 0.05,
            "failure_family": "special",
            "rdr": 0.0,
        },
        "observed_residual": {},
        "largest_observed_residual": "",
        "coverage": {},
    }

    monkeypatch.delenv("RTLSTRATEGIST_SEA_RTR_REPLAN_GATE", raising=False)
    off = _build_sea_replan_trigger(
        sea,
        strategy_sketch={"workflow_family": "datapath_arithmetic"},
        current_tool_schedule=["simulation"],
    )
    assert off["should_replan"] is False

    monkeypatch.setenv("RTLSTRATEGIST_SEA_RTR_REPLAN_GATE", "1")
    on = _build_sea_replan_trigger(
        sea,
        strategy_sketch={"workflow_family": "datapath_arithmetic"},
        current_tool_schedule=["simulation"],
    )
    assert on["should_replan"] is True
    assert on["reason"] == "sea_low_rtr"
    assert on["residual_dimension"] == "special"


def test_runtime_revision_trace_scores_candidate_intermediate_edits() -> None:
    wf_res = SimpleNamespace(
        intermediate_rtls=[
            "module top(input [7:0] a, output [7:0] y); assign y = a[2:0]; endmodule",
        ],
        rtl=(
            "module top(input clk, input [7:0] a, output reg [7:0] y); "
            "always @(posedge clk) y <= a[2:0]; endmodule"
        ),
    )
    candidate = {
        "official_verdict": {
            "trace_report": {
                "failed_tests": ["width truncation mismatch on result"],
            },
        },
        "failure_signature": "datapath_arithmetic",
    }

    trace = _build_runtime_revision_trace(wf_res, candidate)

    assert trace is not None
    assert trace["step_count"] == 1
    assert trace["failure_family"] in {"width", "overflow", "special"}
    assert trace["rtr"] < 0.4
