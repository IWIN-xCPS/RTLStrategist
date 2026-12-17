from __future__ import annotations

import json
import importlib.util
import os
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compute_sea.py"
_SPEC = importlib.util.spec_from_file_location("compute_sea", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
compute_sea_report = _MOD.compute_sea_report
extract_process_evidence = _MOD.extract_process_evidence
single_agent_budget_anchor = _MOD.single_agent_budget_anchor
task_cost_usd = _MOD.task_cost_usd
summary_from_steps = _MOD._summary_from_steps


def test_rtr_summary_macro_averages_tasks_not_revision_steps() -> None:
    summary = summary_from_steps(
        [{"rtr": 0.2}, {"rtr": 0.4}, {"rtr": 0.9}],
        rtr_task_values=[0.3, 0.9],
    )
    assert summary["rtr_avg"] == 0.6
    assert summary["rtr_step_count"] == 3
    assert summary["rtr_task_count"] == 2


def test_compute_sea_ignores_nested_judge_retry_results(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task0"
    task_dir.mkdir(parents=True)
    result = {
        "task_id": "task0",
        "pass_at_k": {"1": True},
        "candidates": [{"selected": True, "reward": {"sim": 1.0}}],
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    history_dir = task_dir / "judge_retry_history" / "attempt0"
    history_dir.mkdir(parents=True)
    (history_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert report["summary"]["n_tasks"] == 1


def test_compute_sea_ignores_nested_infra_history_results(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task0"
    task_dir.mkdir(parents=True)
    result = {
        "task_id": "task0",
        "pass_at_k": {"1": False},
        "candidates": [{"selected": True, "reward": {"sim": 0.5}}],
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    history_dir = task_dir / "infra_history" / "verilator_crash"
    history_dir.mkdir(parents=True)
    (history_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert report["summary"]["n_tasks"] == 1


def test_compute_sea_preserves_original_candidate_index_after_reranking(
    tmp_path: Path,
) -> None:
    task_dir = tmp_path / "artifacts" / "task0"
    task_dir.mkdir(parents=True)
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task0",
        "pass_at_k": {"1": True},
        "candidates": [
            {
                "original_candidate_index": 1,
                "selected": True,
                "reward": {"sim": 1.0},
            },
            {
                "original_candidate_index": 0,
                "selected": False,
                "reward": {"sim": 1.0},
            },
        ],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert [candidate["candidate_index"] for candidate in report["tasks"][0]["candidates"]] == [1, 0]


def test_compute_sea_report_from_artifact_result_json(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task0"
    task_dir.mkdir(parents=True)
    trace_path = task_dir / "trace_report_cand0.json"
    trace_path.write_text(json.dumps({
        "passed": False,
        "pass_rate": 0.0,
        "failed_tests": ["state transition mismatch at cycle 3"],
        "first_mismatch_time": 3,
    }), encoding="utf-8")
    repair_path = task_dir / "repair_delta_cand0_repair0.json"
    repair_path.write_text(json.dumps({
        "reference_delta_diagnosis": {
            "candidate_only_semantics": ["extra state behavior"],
        },
        "accepted": False,
        "acceptance_reason": "no_official_improvement",
    }), encoding="utf-8")
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task0",
        "strategy_sketch": {
            "workflow_family": "fsm_state_table",
            "task_profile": {
                "design_type": "fsm",
                "risk_tags": ["state_transition_error"],
            },
        },
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "trace_summary": {"tool_calls": {"verilator": 1}},
            "official_verdict": {
                "passed": False,
                "pass_rate": 0.0,
                "trace_report_path": str(trace_path),
            },
            "repair_delta": str(repair_path),
            "failure_signature": "fsm_transition",
            "failure_signature_history": ["fsm_transition", "fsm_transition"],
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert report["summary"]["n_tasks"] == 1
    assert report["summary"]["n_candidates"] == 1
    assert report["summary"]["planned_observed_hit_rate_avg"] > 0.0
    cand = report["tasks"][0]["candidates"][0]
    assert cand["largest_observed_residual"] in cand["observed_residual"]
    assert "sea_train" not in cand


def test_compute_sea_recovers_manifest_and_repair_files(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task_manifest"
    task_dir.mkdir(parents=True)
    official = task_dir / "official_verdict_cand0.json"
    official.write_text(json.dumps({
        "passed": False,
        "pass_rate": 0.0,
        "failed_tests": ["Mismatches: 4 in 10"],
    }), encoding="utf-8")
    trace = task_dir / "trace_report_cand0.json"
    trace.write_text(json.dumps({
        "passed": False,
        "pass_rate": 0.0,
        "failed_tests": ["valid ready protocol mismatch at cycle 2"],
        "first_mismatch_time": 2,
    }), encoding="utf-8")
    (task_dir / "reference.sv").write_text(
        "module RefModule(input [15:0] a, output [15:0] result); assign result = a; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0_repair0.sv").write_text(
        "module top(input [15:0] a, output [15:0] result); "
        "wire guard_bit; assign result = a + guard_bit; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0_repair1.sv").write_text(
        "module top(input [15:0] a, output [15:0] result); "
        "wire sticky_bit; assign result = a + sticky_bit; endmodule\n",
        encoding="utf-8",
    )
    for i in range(2):
        (task_dir / f"trace_report_cand0_repair{i}.json").write_text(json.dumps({
            "passed": False,
            "pass_rate": 0.0,
            "failed_tests": ["valid ready protocol mismatch at cycle 2"],
            "first_mismatch_time": 2,
        }), encoding="utf-8")
        (task_dir / f"repair_delta_cand0_repair{i}.json").write_text(json.dumps({
            "after_rtl": str(task_dir / f"rtl_cand0_repair{i}.sv"),
            "trace_report": str(trace),
            "official_verdict": {"passed": False, "pass_rate": 0.0},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        }), encoding="utf-8")
    (task_dir / "training_artifacts_manifest.json").write_text(json.dumps({
        "candidate_artifacts": [{
            "original_candidate_index": 0,
            "official_verdict": str(official),
            "trace_report": str(trace),
            "repair_delta": None,
            "selected": True,
        }]
    }), encoding="utf-8")
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_manifest",
        "strategy_sketch": {
            "workflow_family": "protocol_transaction",
            "task_profile": {
                "design_type": "protocol",
                "risk_tags": ["handshake_violation"],
            },
        },
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "trace_summary": {"tool_calls": {"verilator": 1}},
            "failure_signature": "protocol_handshake",
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    cand = report["tasks"][0]["candidates"][0]
    assert cand["coverage_on_observed"] is not None
    assert cand["drift"] is True
    assert cand["stall_rate"] == 1.0
    assert cand["observed_risk"]["protocol"] > 0


def test_compute_sea_reports_black_box_rtr_and_rdr(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task_rtr"
    task_dir.mkdir(parents=True)
    trace = task_dir / "trace_report_cand0.json"
    trace.write_text(json.dumps({
        "passed": False,
        "pass_rate": 0.0,
        "failed_tests": ["width truncation mismatch on result"],
        "fail_outputs": [{"signal": "result"}],
    }), encoding="utf-8")
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input [3:0] a, output [3:0] y); assign y = a[2:0]; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0_replan1.sv").write_text(
        "module top(input [7:0] a, output [7:0] y); assign y = {1'b0, a[6:0]}; endmodule\n",
        encoding="utf-8",
    )
    for i, sem in enumerate(["extra rounding path", "extra denormal path"]):
        (task_dir / f"repair_delta_cand0_repair{i}.json").write_text(json.dumps({
            "reference_delta_diagnosis": {"candidate_only_semantics": [sem]},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        }), encoding="utf-8")
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_rtr",
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "official_verdict": {
                "passed": False,
                "pass_rate": 0.0,
                "trace_report_path": str(trace),
            },
            "failure_signature": "datapath_arithmetic",
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert report["summary"]["rtr_step_count"] == 1
    assert report["summary"]["rdr_repair_step_count"] == 2
    assert report["summary"]["rtr_avg"] > 0.0
    assert report["summary"]["rdr_avg"] == 0.5
    step = report["tasks"][0]["revision_steps"][0]
    assert step["from"] == "rtl_cand0.sv"
    assert step["to"] == "rtl_cand0_replan1.sv"
    assert step["observed_risk"]["width"] > 0.0
    assert step["revision_target"]["width"] > 0.0
    assert step["rtr"] > 0.0


def test_compute_sea_summarizes_rtr_by_run_and_failure_family(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "run_a" / "task0"
    task_dir.mkdir(parents=True)
    trace = task_dir / "trace_report_cand0.json"
    trace.write_text(json.dumps({
        "failed_tests": ["valid ready handshake mismatch at cycle 4"],
        "first_mismatch_time": 4,
    }), encoding="utf-8")
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input valid, output ready); assign ready = 1'b0; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0_replan1.sv").write_text(
        "module top(input valid, output ready); assign ready = valid; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task0",
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "failure_signature": "protocol_handshake",
            "official_verdict": {"trace_report_path": str(trace)},
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert report["summary_by_run"]["run_a"]["rtr_step_count"] == 1
    assert report["summary_by_run"]["run_a"]["rtr_avg"] > 0.0
    assert report["summary_by_failure_family"]["protocol"]["rtr_step_count"] == 1
    assert report["summary_by_failure_family"]["protocol"]["rtr_avg"] > 0.0


def test_compute_sea_does_not_count_intermediate_without_failed_feedback(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "run_b" / "task_intermediate"
    task_dir.mkdir(parents=True)
    (task_dir / "intermediate_cand0_step0.sv").write_text(
        "module top(input clk, output reg y); always @(posedge clk) y <= 1'b0; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "intermediate_cand0_step1.sv").write_text(
        "module top(input clk, input rst, output reg y); always @(posedge clk) if (rst) y <= 1'b0; else y <= 1'b1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input clk, input rst, output reg [1:0] y); always @(posedge clk) if (rst) y <= 2'd0; else y <= 2'd1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_intermediate",
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "failure_signature": "cycle_timing",
            "official_verdict": {"passed": False, "pass_rate": 0.0},
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    steps = report["tasks"][0]["revision_steps"]
    assert steps == []
    assert report["summary"]["rtr_step_count"] == 0
    assert report["summary"]["rtr_avg"] is None


def test_verilogcoder_process_evidence_uses_native_tool_outcomes(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    benchmark = "rtllm-v2.0"
    task_id = "task0"
    log_dir = branch / "logs" / "verilogcoder" / benchmark
    log_dir.mkdir(parents=True)
    (log_dir / f"{task_id}.log").write_text(
        "\n".join([
            ">>>>>>>> EXECUTING FUNCTION verilog_syntax_check_tool...",
            "***** Response from calling tool *****",
            "[Compiled Success Verilog Module]:",
            ">>>>>>>> EXECUTING FUNCTION verilog_syntax_check_tool...",
            "***** Response from calling tool *****",
            "[Compiled Failed Report]",
            "width mismatch near output y",
            ">>>>>>>> EXECUTING FUNCTION verilog_simulation_tool...",
            "***** Response from calling tool *****",
            "[Compiled Success]",
            "[Function Check Failed]",
            "Mismatches: 2 in 10",
        ]),
        encoding="utf-8",
    )
    native = branch / "native" / "verilogcoder" / benchmark / task_id / "tmp" / "snapshots"
    native.mkdir(parents=True)
    (native / "syntax_attempt_0000.sv").write_text(
        "module top(input a, output y); assign y = a; endmodule\n",
        encoding="utf-8",
    )
    (native / "syntax_attempt_0001.sv").write_text(
        "module top(input [1:0] a, output [1:0] y); assign y = a; endmodule\n",
        encoding="utf-8",
    )
    source = tmp_path / "source"
    source.mkdir()

    events = extract_process_evidence(
        method="verilogcoder",
        branch_root=branch,
        benchmark=benchmark,
        task_id=task_id,
        source_task_dir=source,
    )

    assert [(event["modality"], event["failed"]) for event in events] == [
        ("syntax", False),
        ("syntax", True),
        ("official_simulation", True),
    ]
    assert events[0]["source"] == "verilogcoder.native_log"
    assert events[0]["rtl_path"].endswith("syntax_attempt_0000.sv")
    assert events[1]["rtl_path"].endswith("syntax_attempt_0001.sv")
    assert "rtl_path" not in events[2]


def test_verilogcoder_repeated_rtl_uses_native_time_order_for_next_edit(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "verilogcoder" / "bench" / "task0"
    source.mkdir(parents=True)
    native = branch / "native" / "verilogcoder" / "bench" / "task0"
    snapshots = native / "tmp" / "snapshots"
    snapshots.mkdir(parents=True)
    a = "module top(input a, output y); assign y = 1'b0; endmodule\n"
    b = "module top(input a, output y); assign y = a; endmodule\n"
    c = "module top(input a, output y); assign y = ~a; endmodule\n"
    timeline = [
        (snapshots / "cvdp_sim_attempt_0000.sv", a),
        (snapshots / "syntax_attempt_0000.sv", b),
        (snapshots / "syntax_attempt_0001.sv", a),
        (snapshots / "cvdp_sim_attempt_0001.sv", a),
        (snapshots / "syntax_attempt_0002.sv", c),
    ]
    for index, (path, rtl) in enumerate(timeline, start=1):
        path.write_text(rtl, encoding="utf-8")
        os.utime(path, (index, index))
    log = branch / "logs" / "verilogcoder" / "bench"
    log.mkdir(parents=True)
    (log / "task0.log").write_text(
        ">>> EXECUTING FUNCTION verilog_simulation_tool...\n[Function Check Failed]\n"
        ">>> EXECUTING FUNCTION verilog_simulation_tool...\n[Function Check Failed]\n",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="verilogcoder",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    simulation = [event for event in events if event["modality"] == "official_simulation"]
    assert simulation[0]["next_rtl_path"] == str(timeline[1][0])
    assert simulation[1]["next_rtl_path"] == str(timeline[4][0])


def test_compute_sea_does_not_count_passing_intermediate_even_with_reference(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task_passing_reference"
    task_dir.mkdir(parents=True)
    (task_dir / "reference.sv").write_text(
        "module RefModule(input clk, input rst, output reg y); "
        "always @(posedge clk) if (rst) y <= 1'b0; else y <= 1'b1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "intermediate_cand0_step0.sv").write_text(
        "module top(input clk, output reg y); always @(posedge clk) y <= 1'b1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input clk, input rst, output reg y); "
        "always @(posedge clk) if (rst) y <= 1'b0; else y <= 1'b1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_passing_reference",
        "pass_at_k": {"1": True},
        "candidates": [{
            "reward": {"sim": 1.0},
            "official_verdict": {"passed": True, "pass_rate": 1.0},
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    assert report["tasks"][0]["revision_steps"] == []
    assert report["summary"]["rtr_step_count"] == 0


def test_compute_sea_counts_oracle_isolated_failed_steps_before_final_aux_pass(
    tmp_path: Path,
) -> None:
    task_dir = tmp_path / "artifacts" / "task_oracle_isolated_repair"
    (task_dir / "live").mkdir(parents=True)
    revisions = [
        "module TopModule(input a, output y); assign y = missing; endmodule\n",
        "module TopModule(input a, output y); assign y = a & missing; endmodule\n",
        "module TopModule(input a, output y); assign y = a; endmodule\n",
    ]
    for step, rtl in enumerate(revisions):
        (task_dir / f"intermediate_cand0_step{step}.sv").write_text(
            rtl, encoding="utf-8"
        )
    (task_dir / "rtl_cand0.sv").write_text(revisions[-1], encoding="utf-8")
    events = []
    for step, passed in enumerate([False, False, True]):
        events.extend([
            {"event": "rtl_recorded", "candidate": 0, "step": step},
            {
                "event": "sim_done",
                "candidate": 0,
                "passed": passed,
                "error_msg": None if passed else "verilator compile failed",
            },
        ])
    (task_dir / "live" / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_oracle_isolated_repair",
        "oracle_isolated": True,
        "golden_tb_feedback_enabled": False,
        "pass_at_k": {"1": True},
        "candidates": [{
            "original_candidate_index": 0,
            "selected": True,
            "reward": {"sim": 1.0},
            "trace_summary": {"tool_calls": {"verilator": 3}},
            "candidate_feedback": "execution",
            "failure_signature": "generic_sim_failure",
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    steps = report["tasks"][0]["revision_steps"]
    assert [(step["from"], step["to"]) for step in steps] == [
        ("intermediate_cand0_step0.sv", "intermediate_cand0_step1.sv"),
        ("intermediate_cand0_step1.sv", "intermediate_cand0_step2.sv"),
    ]
    assert report["summary"]["rtr_step_count"] == 2


def test_compute_sea_keeps_internal_steps_when_replan_artifacts_exist(
    tmp_path: Path,
    monkeypatch,
) -> None:
    task_dir = tmp_path / "artifacts" / "task_replan_with_internal_steps"
    (task_dir / "live").mkdir(parents=True)
    revisions = {
        "intermediate_cand0_step0.sv": (
            "module TopModule(input clk, output reg q); "
            "always @(posedge clk) q <= 1'b0; endmodule\n"
        ),
        "intermediate_cand0_step1.sv": (
            "module TopModule(input clk, input d, output reg q); "
            "always @(posedge clk) q <= 1'b0; endmodule\n"
        ),
        "rtl_cand0.sv": (
            "module TopModule(input clk, input d, output reg q); "
            "always @(posedge clk) q <= 1'b0; endmodule\n"
        ),
        "intermediate_cand0_replan1_step0.sv": (
            "module TopModule(input clk, input d, output reg q); "
            "always @(posedge clk) q <= ~d; endmodule\n"
        ),
        "intermediate_cand0_replan1_step1.sv": (
            "module TopModule(input clk, input d, output reg q); "
            "always @(posedge clk) q <= d; endmodule\n"
        ),
        "rtl_cand0_replan1.sv": (
            "module TopModule(input clk, input d, output reg q); "
            "always @(posedge clk) q <= d; endmodule\n"
        ),
    }
    for name, rtl in revisions.items():
        (task_dir / name).write_text(rtl, encoding="utf-8")
    (task_dir / "live" / "events.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "sim_done", "candidate": 0, "passed": False}),
            json.dumps({"event": "rtl_recorded", "candidate": 0, "step": 1}),
        ]) + "\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_replan_with_internal_steps",
        "oracle_isolated": True,
        "golden_tb_feedback_enabled": False,
        "pass_at_k": {"1": False},
        "candidates": [{
            "original_candidate_index": 0,
            "selected": True,
            "rtl_artifact": str((task_dir / "rtl_cand0.sv").resolve()),
            "reward": {"sim": 0.0},
            "trace_summary": {"tool_calls": {"verilator": 6}},
            "candidate_feedback": "replan_retry",
            "failure_signature": "generic_sim_failure",
        }],
    }), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    report = compute_sea_report(Path("artifacts"))

    steps = report["tasks"][0]["revision_steps"]
    assert [(step["from"], step["to"]) for step in steps] == [
        ("intermediate_cand0_step0.sv", "intermediate_cand0_step1.sv"),
        ("intermediate_cand0_step1.sv", "intermediate_cand0_replan1_step0.sv"),
        (
            "intermediate_cand0_replan1_step0.sv",
            "intermediate_cand0_replan1_step1.sv",
        ),
    ]
    assert report["summary"]["rtr_step_count"] == 3


def test_compute_sea_counts_replan_after_failed_official_feedback(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "run_b" / "task_replan"
    task_dir.mkdir(parents=True)
    trace = task_dir / "trace_report_cand0.json"
    trace.write_text(json.dumps({
        "passed": False,
        "pass_rate": 0.0,
        "failed_tests": ["valid ready handshake mismatch at cycle 7"],
        "first_mismatch_time": 7,
    }), encoding="utf-8")
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input valid, output ready); assign ready = 1'b0; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0_replan1.sv").write_text(
        "module top(input valid, output ready); assign ready = valid; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_replan",
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "failure_signature": "protocol_handshake",
            "official_verdict": {
                "passed": False,
                "pass_rate": 0.0,
                "trace_report_path": str(trace),
            },
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    steps = report["tasks"][0]["revision_steps"]
    assert [(s["from"], s["to"]) for s in steps] == [("rtl_cand0.sv", "rtl_cand0_replan1.sv")]
    assert steps[0]["observed_source"] == "official_feedback"
    assert report["summary"]["rtr_step_count"] == 1
    assert report["summary"]["rtr_avg"] > 0.0


def test_compute_sea_never_derives_observed_risk_from_reference_delta(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "run_c" / "task_derived"
    task_dir.mkdir(parents=True)
    (task_dir / "spec.json").write_text(json.dumps({
        "description": "Implement a counter with reset and 8-bit output."
    }), encoding="utf-8")
    (task_dir / "reference.sv").write_text(
        "module RefModule(input clk, input rst, output reg [7:0] y); "
        "always @(posedge clk) if (rst) y <= 8'd0; else y <= y + 8'd1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "intermediate_cand0_step0.sv").write_text(
        "module top(input clk, output reg [3:0] y); always @(posedge clk) y <= y + 4'd1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input clk, input rst, output reg [7:0] y); "
        "always @(posedge clk) if (rst) y <= 8'd0; else y <= y + 8'd1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_derived",
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "official_verdict": {"passed": False, "pass_rate": 0.0},
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    step = report["tasks"][0]["revision_steps"][0]
    assert step["observed_source"] == "derived_public_spec_context"
    assert step["observed_risk"]["width"] > 0.0
    assert step["observed_risk"]["reset"] > 0.0
    assert step["rtr"] > 0.0


def test_compute_sea_labels_spec_context_without_reference_as_spec_derived(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "run_c" / "task_spec_only"
    task_dir.mkdir(parents=True)
    (task_dir / "spec.json").write_text(json.dumps({
        "description": "Implement an 8-bit counter with synchronous reset."
    }), encoding="utf-8")
    (task_dir / "intermediate_cand0_step0.sv").write_text(
        "module top(input clk, output reg [3:0] y); always @(posedge clk) y <= y + 1'b1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "rtl_cand0.sv").write_text(
        "module top(input clk, input rst, output reg [7:0] y); "
        "always @(posedge clk) if (rst) y <= 8'd0; else y <= y + 8'd1; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "live").mkdir()
    (task_dir / "live" / "events.jsonl").write_text(
        json.dumps({"event": "sim_done", "candidate": 0, "passed": False}) + "\n"
        + json.dumps({"event": "rtl_recorded", "candidate": 0, "step": 1}) + "\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_spec_only",
        "oracle_isolated": True,
        "golden_tb_feedback_enabled": False,
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "official_verdict": {"passed": False, "pass_rate": 0.0},
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    step = report["tasks"][0]["revision_steps"][0]
    assert step["observed_source"] == "derived_public_spec_context"
    assert step["observed_risk"]["width"] > 0.0
    assert step["observed_risk"]["reset"] > 0.0


def test_compute_sea_marks_rdr_n2_undefined_for_single_repair_and_reports_n1(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task_single_repair"
    task_dir.mkdir(parents=True)
    (task_dir / "repair_delta_cand0_repair0.json").write_text(json.dumps({
        "reference_delta_diagnosis": {
            "candidate_only_semantics": ["extra ack hold behavior"],
        },
        "accepted": False,
        "acceptance_reason": "no_official_improvement",
    }), encoding="utf-8")
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task_single_repair",
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "failure_signature": "protocol_handshake",
            "official_verdict": {"passed": False, "pass_rate": 0.0},
        }],
    }), encoding="utf-8")

    report = compute_sea_report(tmp_path / "artifacts")

    task = report["tasks"][0]
    assert task["rdr"] is None
    assert task["rdr_n2"] is None
    assert task["rdr_n1"] == 1.0
    assert report["summary"]["rdr_avg"] is None
    assert report["summary"]["rdr_task_count"] == 0
    assert report["summary"]["rdr_n1_avg"] == 1.0
    assert report["summary"]["rdr_n1_task_count"] == 1


def test_process_evidence_uses_single_agent_manifest_not_collected_final_verdict(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "single_agent" / "bench" / "task0"
    source.mkdir(parents=True)
    (source / "single_agent_manifest.json").write_text(json.dumps({
        "steps": [
            {
                "step": 0,
                "action": "generate",
                "passed": False,
                "feedback": "reset mismatch at cycle 2",
            },
            {
                "step": 1,
                "action": "refine",
                "passed": True,
                "feedback": "pass_rate=1.0",
            },
        ]
    }), encoding="utf-8")
    collected = branch / "artifacts" / "single_agent" / "bench" / "task0"
    collected.mkdir(parents=True)
    (collected / "official_verdict_cand0.json").write_text(json.dumps({
        "passed": True,
        "failed_tests": ["this final-only record must not become another event"],
    }), encoding="utf-8")

    events = extract_process_evidence(
        method="single_agent",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert len(events) == 2
    assert {event["modality"] for event in events} == {"official_simulation"}
    assert all(event["source"] == "single_agent_manifest" for event in events)
    assert [event["failed"] for event in events] == [True, False]
    assert events[0]["risk_vector"]["reset"] > 0.0


def test_process_evidence_labels_autoverifix_manifest_with_its_own_method(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "autoverifix" / "bench" / "task0"
    source.mkdir(parents=True)
    (source / "single_agent_manifest.json").write_text(json.dumps({
        "method": "autoverifix",
        "steps": [{
            "step": 0,
            "action": "generate",
            "passed": False,
            "feedback": "output mismatch",
        }],
    }), encoding="utf-8")

    events = extract_process_evidence(
        method="autoverifix",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert len(events) == 1
    assert events[0]["source"] == "autoverifix.manifest"
    assert events[0]["dup_key"][1].startswith("autoverifix.manifest:")


def test_process_evidence_reads_mage_native_syntax_and_aux_simulation(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "mage" / "bench" / "task0"
    source.mkdir(parents=True)
    log_dir = branch / "native" / "mage" / "bench_logs" / "task0" / "native_task0"
    log_dir.mkdir(parents=True)
    (log_dir / "mage.sim_reviewer.log").write_text(
        "[2026-07-12 13:00:00,000 - mage.sim_reviewer - INFO] "
        "Syntax check is_pass: False, output: width error\n"
        "[2026-07-12 13:00:01,000 - mage.sim_reviewer - INFO] "
        "Syntax check is_pass: True, output: {}\n"
        "[2026-07-12 13:00:02,000 - mage.sim_reviewer - INFO] "
        "Simulation is_pass: False, mismatch_cnt: 3 output: reset mismatch at cycle 4\n",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="mage",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert [event["modality"] for event in events] == ["syntax", "syntax", "aux_simulation"]
    assert [event["failed"] for event in events] == [True, False, True]
    assert all(event["source"] == "mage.sim_reviewer.log" for event in events)


def test_mage_process_evidence_drops_testbench_failures_but_keeps_rtl_failures(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "mage" / "bench" / "task0"
    source.mkdir(parents=True)
    log_dir = branch / "native" / "mage" / "bench_logs" / "task0" / "native_task0"
    log_dir.mkdir(parents=True)
    (log_dir / "mage.sim_reviewer.log").write_text(
        "[2026-07-12 13:00:00,000 - mage.sim_reviewer - INFO] "
        "Simulation is_pass: False, mismatch_cnt: 0 output: "
        "/tmp/tb.sv:10: sorry: break statements not supported.\n"
        "[2026-07-12 13:00:01,000 - mage.sim_reviewer - INFO] "
        "Syntax check is_pass: False, output: "
        "/tmp/rtl.sv:10: sorry: break statements not supported.\n",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="mage",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert len(events) == 1
    assert events[0]["modality"] == "syntax"
    assert "/tmp/rtl.sv" in events[0]["text_preview"]


def test_mage_process_evidence_binds_failed_feedback_to_exact_rtl(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "mage" / "bench" / "task0"
    source.mkdir(parents=True)
    before = "module top(input a, output y); always_ff @(*) y = a; endmodule\n"
    after = "module top(input a, output reg y); always @(*) y = a; endmodule\n"
    before_path = source / "intermediate_cand0_step0.sv"
    after_path = source / "rtl_cand0.sv"
    before_path.write_text(before, encoding="utf-8")
    after_path.write_text(after, encoding="utf-8")
    log_dir = branch / "native" / "mage" / "bench_logs" / "task0" / "native_task0"
    log_dir.mkdir(parents=True)
    outputs = [
        ("2026-07-12 13:27:35,320", before),
        ("2026-07-12 13:28:27,904", after),
    ]
    generator_log = []
    for timestamp, rtl in outputs:
        generator_log.extend([
            f"[{timestamp} - mage.rtl_generator - INFO] Token count: in 10 tokens, out 10 tokens",
            f"[{timestamp} - mage.rtl_generator - INFO] ```json",
            json.dumps({"reasoning": "repair", "module": rtl}),
            "```",
        ])
    (log_dir / "mage.rtl_generator.log").write_text(
        "\n".join(generator_log), encoding="utf-8"
    )
    (log_dir / "mage.sim_reviewer.log").write_text(
        "\n".join([
            "[2026-07-12 13:27:35,327 - mage.sim_reviewer - INFO] "
            "Syntax check is_pass: False, output: syntax error near always_ff",
            "[2026-07-12 13:28:27,913 - mage.sim_reviewer - INFO] "
            "Syntax check is_pass: True, output: {}",
        ]),
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="mage",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert events[0]["failed"] is True
    assert events[0]["rtl_path"] == str(before_path)
    assert events[0]["next_rtl_path"] == str(after_path)
    assert events[1]["failed"] is False
    assert events[1]["rtl_path"] == str(after_path)


def test_mage_process_evidence_tracks_multiple_editor_revisions(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "mage" / "bench" / "task0"
    source.mkdir(parents=True)
    revisions = [
        "module top(input a, output y); assign y = 1'b0; endmodule\n",
        "module top(input a, output y); assign y = a; endmodule\n",
        "module top(input a, output reg y); always @(*) y = a; endmodule\n",
    ]
    paths = [
        source / "intermediate_cand0_step0.sv",
        source / "intermediate_cand0_step1.sv",
        source / "rtl_cand0.sv",
    ]
    for path, rtl in zip(paths, revisions):
        path.write_text(rtl, encoding="utf-8")
    log_dir = branch / "native" / "mage" / "bench_logs" / "task0" / "native_task0"
    log_dir.mkdir(parents=True)
    (log_dir / "mage.rtl_generator.log").write_text(
        "\n".join([
            "[2026-07-12 13:00:00,000 - mage.rtl_generator - INFO] "
            "Token count: in 10 tokens, out 10 tokens",
            "[2026-07-12 13:00:00,000 - mage.rtl_generator - INFO] ```json",
            json.dumps({"reasoning": "initial", "module": revisions[0]}),
            "```",
        ]),
        encoding="utf-8",
    )
    (log_dir / "mage.rtl_editor.log").write_text(
        "\n".join([
            "[2026-07-12 13:00:01,100 - mage.rtl_editor - INFO] Old File Content:",
            "[2026-07-12 13:00:01,100 - mage.rtl_editor - INFO] " + revisions[0].strip(),
            "[2026-07-12 13:00:01,200 - mage.rtl_editor - INFO] "
            "Action output: {'is_action_executed': True}",
            "[2026-07-12 13:00:02,100 - mage.rtl_editor - INFO] Old File Content:",
            "[2026-07-12 13:00:02,100 - mage.rtl_editor - INFO] " + revisions[1].strip(),
            "[2026-07-12 13:00:02,200 - mage.rtl_editor - INFO] "
            "Action output: {'is_action_executed': True}",
        ]),
        encoding="utf-8",
    )
    (log_dir / "mage.sim_reviewer.log").write_text(
        "\n".join([
            "[2026-07-12 13:00:01,000 - mage.sim_reviewer - INFO] "
            "Simulation is_pass: False, mismatch_cnt: 4",
            "[2026-07-12 13:00:02,000 - mage.sim_reviewer - INFO] "
            "Simulation is_pass: False, mismatch_cnt: 2",
            "[2026-07-12 13:00:03,000 - mage.sim_reviewer - INFO] "
            "Simulation is_pass: True, mismatch_cnt: 0",
        ]),
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="mage",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert [event.get("rtl_path") for event in events] == [str(path) for path in paths]
    assert [event.get("next_rtl_path") for event in events[:2]] == [
        str(paths[1]), str(paths[2])
    ]


def test_verisure_process_evidence_binds_regen_feedback_to_revisions(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "verisure" / "bench" / "task0"
    source.mkdir(parents=True)
    before = "module top(input [3:0] a, output reg [3:0] y); always @(*) y = 0; endmodule\n"
    after = "module top(input [3:0] a, output reg [3:0] y); always @(*) y = a; endmodule\n"
    before_path = source / "intermediate_cand0_step0.sv"
    after_path = source / "rtl_cand0.sv"
    before_path.write_text(before, encoding="utf-8")
    after_path.write_text(after, encoding="utf-8")
    run_dir = branch / "native" / "verisure" / "bench" / "task0" / "run_0"
    revisions = run_dir / "rtl_revisions"
    revisions.mkdir(parents=True)
    (run_dir / "verifier_raw_output.txt").write_text("check output width", encoding="utf-8")
    (revisions / "rtl_revision_0000.sv").write_text(before, encoding="utf-8")
    (revisions / "rtl_revision_0001.sv").write_text(after, encoding="utf-8")
    (run_dir / "coder_prompt_regen_after_mismatch.txt").write_text(
        "<failed_sim_log>Mismatches: 4 in 10 samples; output y wrong</failed_sim_log>\n"
        f"<previous_code>{before}</previous_code>",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="verisure",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    repair = next(event for event in events if event["source"] == "verisure.regen_feedback")
    assert repair["failed"] is True
    assert repair["rtl_path"] == str(before_path)
    assert repair["next_rtl_path"] == str(after_path)


def test_verisure_process_evidence_recovers_root_rtl_regen_files_without_double_counting(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "verisure" / "bench" / "task0"
    source.mkdir(parents=True)
    before = "module top(input [3:0] a, output [3:0] y); assign y = 4'b0; endmodule\n"
    after = "module top(input [3:0] a, output [3:0] y); assign y = a; endmodule\n"
    run_dir = branch / "native" / "verisure" / "bench" / "task0" / "run_0"
    run_dir.mkdir(parents=True)
    before_path = run_dir / "rtl.sv"
    after_path = run_dir / "rtl_regen_after_mismatch.sv"
    before_path.write_text(before, encoding="utf-8")
    after_path.write_text(after, encoding="utf-8")
    (run_dir / "verifier_raw_output.txt").write_text("check output", encoding="utf-8")
    feedback = "Mismatches: 4 in 10 samples; output y wrong"
    (run_dir / "sim_failed_log_0.json").write_text(feedback, encoding="utf-8")
    (run_dir / "coder_prompt_regen_after_mismatch.txt").write_text(
        f"<failed_sim_log>{feedback}</failed_sim_log>",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="verisure",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    repair = next(event for event in events if event["source"] == "verisure.regen_feedback")
    original = next(event for event in events if event["source"] == "verisure.sim_failed_log")
    assert repair["rtl_path"] == str(before_path)
    assert repair["next_rtl_path"] == str(after_path)
    assert repair["dup_key"] == original["dup_key"]


def test_verisure_process_evidence_keeps_parser_regen_as_syntax_evidence(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "verisure" / "bench" / "task0"
    source.mkdir(parents=True)
    run_dir = branch / "native" / "verisure" / "bench" / "task0" / "run_0"
    run_dir.mkdir(parents=True)
    (run_dir / "verifier_raw_output.txt").write_text("check output", encoding="utf-8")
    (run_dir / "coder_prompt_regen_parse.txt").write_text(
        "Your previous response could not be parsed by the program. "
        "Parser error: Missing <module>...</module> block",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="verisure",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    parser_event = next(
        event for event in events if event["source"] == "verisure.regen_parser_feedback"
    )
    assert parser_event["modality"] == "syntax"
    assert parser_event["failed"] is True


def test_autochip_process_evidence_binds_feedback_and_drops_harness_infra(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "autochip" / "bench" / "task0"
    source.mkdir(parents=True)
    native = branch / "native" / "autochip" / "bench" / "task0"
    before_dir = native / "iter0" / "response0"
    after_dir = native / "iter1" / "response0"
    before_dir.mkdir(parents=True)
    after_dir.mkdir(parents=True)
    before = "module top(input a, output y); assign y = ; endmodule\n"
    after = "module top(input a, output y); assign y = a; endmodule\n"
    before_path = before_dir / "TopModule.sv"
    after_path = after_dir / "TopModule.sv"
    before_path.write_text(before, encoding="utf-8")
    after_path.write_text(after, encoding="utf-8")
    (before_dir / "log.txt").write_text("Iteration rank: -1\n", encoding="utf-8")
    (after_dir / "log.txt").write_text(
        "{'role': 'user', 'content': 'The design failed to compile. Please fix the module. "
        "The output of iverilog is as follows:\\nTopModule.sv:1: syntax error'}\n"
        "Iteration rank: 1\n",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="autochip",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    failed = [event for event in events if event["failed"] is True]
    assert len(failed) == 1
    assert failed[0]["modality"] == "syntax"
    assert failed[0]["rtl_path"] == str(before_path)
    assert failed[0]["next_rtl_path"] == str(after_path)

    (after_dir / "log.txt").write_text(
        "{'role': 'user', 'content': 'The design failed to compile. "
        "Unknown module type: RefModule; RefModule referenced 1 times.'}\n",
        encoding="utf-8",
    )
    infra_events = extract_process_evidence(
        method="autochip",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )
    assert not [event for event in infra_events if event["failed"] is True]


def test_autochip_process_evidence_matches_logged_rtl_to_source_revisions(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "autochip" / "bench" / "task0"
    source.mkdir(parents=True)
    before = "module top(input a, output y); assign y = 1'b0; endmodule\n"
    after = "module top(input a, output y); assign y = a; endmodule\n"
    before_path = source / "intermediate_cand0_step0.sv"
    after_path = source / "rtl_cand0.sv"
    before_path.write_text(before, encoding="utf-8")
    after_path.write_text(after, encoding="utf-8")
    native = branch / "native" / "autochip" / "bench" / "task0"
    first = native / "iter0" / "response0"
    second = native / "iter1" / "response0"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "log.txt").write_text(
        "{role: 'assistant', content: '```verilog\n" + before + "```'}\n"
        "Iteration rank: -2\n",
        encoding="utf-8",
    )
    (second / "log.txt").write_text(
        "{role: 'user', content: 'No modules found in response'}\n"
        "{role: 'assistant', content: '```verilog\n" + after + "```'}\n"
        "Iteration rank: -2\n",
        encoding="utf-8",
    )

    events = extract_process_evidence(
        method="autochip",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    failed = [event for event in events if event["failed"] is True]
    assert len(failed) == 1
    assert failed[0]["modality"] == "syntax"
    assert failed[0]["rtl_path"] == str(before_path)
    assert failed[0]["next_rtl_path"] == str(after_path)


def test_autochip_cvdp_evidence_uses_actual_official_verdict(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "autochip" / "cvdp-cid003" / "task0"
    source.mkdir(parents=True)
    native = branch / "native" / "autochip" / "cvdp-cid003" / "task0"
    response_dirs = [native / f"iter{i}" / "response0" for i in range(2)]
    rtls = [
        "module top(input a, output y); assign y = 1'b0; endmodule\n",
        "module top(input a, output y); assign y = a; endmodule\n",
    ]
    rtl_paths = []
    for index, (response_dir, rtl) in enumerate(zip(response_dirs, rtls)):
        rtl_path = response_dir / "cvdp_official" / "cvdp_harness" / "rtl" / "top.sv"
        rtl_path.parent.mkdir(parents=True)
        rtl_path.write_text(rtl, encoding="utf-8")
        rtl_paths.append(rtl_path)
        (response_dir / "log.txt").write_text("response\n", encoding="utf-8")
        (response_dir / "cvdp_official_verdict.json").write_text(json.dumps({
            "passed": index == 1,
            "failed_tests": [] if index == 1 else ["output y mismatch"],
        }), encoding="utf-8")

    events = extract_process_evidence(
        method="autochip",
        branch_root=branch,
        benchmark="cvdp-cid003",
        task_id="task0",
        source_task_dir=source,
    )

    assert [event["failed"] for event in events] == [True, False]
    assert events[0]["source"] == "autochip.cvdp_official_verdict"
    assert events[0]["rtl_path"] == str(rtl_paths[0])
    assert events[0]["next_rtl_path"] == str(rtl_paths[1])


def test_process_evidence_does_not_fall_back_to_final_only_result(tmp_path: Path) -> None:
    branch = tmp_path / "branch"
    source = branch / "sources" / "unknown" / "bench" / "task0"
    source.mkdir(parents=True)
    (source / "result.json").write_text(json.dumps({
        "official_verdict": {"passed": True},
    }), encoding="utf-8")

    events = extract_process_evidence(
        method="unknown",
        branch_root=branch,
        benchmark="bench",
        task_id="task0",
        source_task_dir=source,
    )

    assert events == []


def test_rtlstrategist_process_evidence_reads_evalrunner_artifacts(tmp_path: Path) -> None:
    task_dir = tmp_path / "artifacts" / "task0"
    task_dir.mkdir(parents=True)
    rtl = task_dir / "rtl_cand0.sv"
    rtl.write_text("module top(input a, output y); assign y = a; endmodule\n", encoding="utf-8")
    verdict = task_dir / "official_verdict_cand0.json"
    verdict.write_text(json.dumps({
        "passed": False,
        "pass_rate": 0.0,
        "failed_tests": ["output y mismatch"],
    }), encoding="utf-8")
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "task0",
        "pass_at_k": {"1": False},
        "candidates": [{
            "rtl_artifact": str(rtl),
            "official_verdict": str(verdict),
            "rtl_gate": {"ok": True},
        }],
    }), encoding="utf-8")

    events = extract_process_evidence(
        method="rtlstrategist",
        branch_root=tmp_path,
        benchmark="rtllm-v2.0",
        task_id="task0",
        source_task_dir=task_dir,
    )

    assert len(events) == 1
    assert events[0]["source"] == "rtlstrategist.official_verdict"


def test_oracle_isolated_rtlstrategist_uses_only_auxiliary_process_evidence(
    tmp_path: Path,
) -> None:
    task_dir = tmp_path / "artifacts" / "clean_task"
    task_dir.mkdir(parents=True)
    (task_dir / "intermediate_cand0_step0.sv").write_text(
        "module TopModule(input clk, output reg q); always @(posedge clk) q <= 1'b0; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "intermediate_cand0_step1.sv").write_text(
        "module TopModule(input clk, output reg q); always @(posedge clk) q <= ~q; endmodule\n",
        encoding="utf-8",
    )
    rtl = task_dir / "rtl_cand0.sv"
    rtl.write_text(
        "module TopModule(input clk, output reg q); always @(posedge clk) q <= ~q; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "sealed_official_verdict.json").write_text(
        json.dumps({"passed": False}), encoding="utf-8"
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "clean_task",
        "oracle_isolated": True,
        "sealed_official_verdict": {"passed": False},
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "trace_summary": {
                "tool_calls": {"iverilog": 2, "yosys": 1, "localizer": 1},
            },
            "failure_signature": "cycle timing mismatch after auxiliary simulation",
            "failure_signature_history": ["cycle timing mismatch after auxiliary simulation"],
            "rtl_artifact": str(task_dir / "rtl_cand0.sv"),
            "selected": True,
            "sealed_official_verdict": {"passed": False},
        }],
    }), encoding="utf-8")

    events = extract_process_evidence(
        method="rtlstrategist",
        branch_root=tmp_path,
        benchmark="verilogeval-v2-ext",
        task_id="clean_task",
        source_task_dir=task_dir,
    )
    report = compute_sea_report(tmp_path / "artifacts")

    assert {event["modality"] for event in events} == {
        "aux_simulation",
        "synthesis",
        "llm_hint",
    }
    assert all("official" not in str(event["source"]) for event in events)
    assert report["summary"]["rtr_step_count"] == 1
    assert report["tasks"][0]["revision_steps"][0]["rtr"] > 0.0
    assert events[0]["failed"] is True
    assert events[0]["rtl_path"] == str(rtl)


def test_reference_isolated_rtlstrategist_keeps_golden_process_evidence(
    tmp_path: Path,
) -> None:
    task_dir = tmp_path / "artifacts" / "reference_isolated_task"
    task_dir.mkdir(parents=True)
    rtl = task_dir / "rtl_cand0.sv"
    rtl.write_text(
        "module TopModule(input a, output y); assign y = ~a; endmodule\n",
        encoding="utf-8",
    )
    (task_dir / "result.json").write_text(json.dumps({
        "task_id": "reference_isolated_task",
        "oracle_isolated": True,
        "reference_isolated": True,
        "golden_tb_feedback_enabled": True,
        "pass_at_k": {"1": False},
        "candidates": [{
            "reward": {"sim": 0.0},
            "official_verdict": {
                "passed": False,
                "pass_rate": 0.0,
                "failed_tests": ["output y mismatch"],
            },
            "rtl_artifact": str(rtl),
            "selected": True,
        }],
    }), encoding="utf-8")

    events = extract_process_evidence(
        method="rtlstrategist",
        branch_root=tmp_path,
        benchmark="verilogeval-v2-ext",
        task_id="reference_isolated_task",
        source_task_dir=task_dir,
    )

    assert len(events) == 1
    assert events[0]["modality"] == "official_simulation"
    assert events[0]["source"] == "rtlstrategist.official_verdict"


def test_task_cost_usd_uses_per_task_model_usage() -> None:
    task = {
        "candidates": [{
            "token_usage": {
                "by_model": {
                    "gemini-3.1-pro-preview": {
                        "prompt": 1_000_000,
                        "completion": 1_000_000,
                        "calls": 2,
                    }
                }
            }
        }]
    }

    cost = task_cost_usd(task)

    assert cost == 14.0


def test_single_agent_budget_anchor_equalizes_benchmarks_before_tier_median() -> None:
    records = [
        {"benchmark": "a", "difficulty": "SIMPLE", "cost_usd": 1.0},
        {"benchmark": "a", "difficulty": "SIMPLE", "cost_usd": 100.0},
        {"benchmark": "b", "difficulty": "SIMPLE", "cost_usd": 2.0},
        {"benchmark": "c", "difficulty": "SIMPLE", "cost_usd": 3.0},
        {"benchmark": "a", "difficulty": "COMPLEX", "cost_usd": 8.0},
        {"benchmark": "b", "difficulty": "COMPLEX", "cost_usd": 10.0},
    ]

    anchor = single_agent_budget_anchor(records)

    assert anchor["budgets_usd"]["SIMPLE"] == 3.0
    assert anchor["budgets_usd"]["COMPLEX"] == 9.0
    assert anchor["by_benchmark"]["SIMPLE"] == {"a": 50.5, "b": 2.0, "c": 3.0}
