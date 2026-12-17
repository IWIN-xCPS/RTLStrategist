"""Unit tests for EvalRunner and BaselineRunner (fully mocked pipeline)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from unittest.mock import MagicMock, patch

import pytest

from src.types import RTLSpec, ToolCall, WorkflowResult


def _spec(tid: str = "t1") -> RTLSpec:
    return {
        "task_id": tid, "description": "d", "module_signature": "",
        "testbench": "tb", "reference_rtl": None, "metadata": {},
    }


def _make_runtime(tmp_path: Path):
    with patch("src.workers.designer.OpenAI"), \
         patch("src.workers.sva_writer.OpenAI"), \
         patch("src.workers.waveform_localizer.OpenAI"), \
         patch("src.workers.planner.OpenAI"):
        from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime
        return WorkflowRuntime(
            LLMConfig(backend="vllm-local", model="dummy"),
            workdir=tmp_path,
        )


def _make_meta():
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    return meta


def _gen_workflow(content: str):
    from src.meta_agent.workflow_types import GeneratedWorkflow
    return GeneratedWorkflow(reasoning="", workflow_code=content, metadata={})


def test_trace_summary_reports_eda_call_success_rate() -> None:
    from src.eval.runner import _trace_summary

    trace = [
        ToolCall("yosys", {}, "", "", 0, 1.0),
        ToolCall("iverilog", {}, "", "", 1, 2.0),
    ]
    summary = _trace_summary(trace)
    assert summary["total_calls"] == 2
    assert summary["successful_calls"] == 1
    assert summary["failed_calls"] == 1
    assert summary["success_rate"] == 0.5
    assert _trace_summary([])["success_rate"] is None


def test_merge_token_usage_derives_calls_from_by_model() -> None:
    from src.eval.runner import _merge_token_usage

    merged = _merge_token_usage({}, {
        "prompt": 10,
        "completion": 5,
        "calls": 0,
        "by_model": {"worker": {"prompt": 10, "completion": 5, "calls": 1}},
    })
    assert merged["calls"] == 1
    assert merged["by_model"]["worker"]["calls"] == 1


def test_candidate_operation_binding_tags_roles_and_sorts(tmp_path: Path, monkeypatch) -> None:
    from src.eval.runner import _candidate_operation_binding

    path = tmp_path / "worker.operations.jsonl"
    rows = [
        {"operation_id": "z-worker", "seq": 1, "model": "worker", "status": "succeeded"},
        {"operation_id": "a-realizer", "seq": 2, "model": "realizer", "status": "succeeded"},
        {"operation_id": "b-planner", "seq": 3, "model": "planner-3b", "status": "succeeded"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_MODEL", "worker")
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_MODEL", "realizer")
    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_PLANNER_MODEL", "planner-3b")
    binding = _candidate_operation_binding(str(path))
    assert [row["operation_id"] for row in binding["operations"]] == ["a-realizer", "b-planner", "z-worker"]
    assert [row["role"] for row in binding["operations"]] == ["realizer", "planner", "worker"]


def test_eval_runner_aggregates_pass_at_k(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()

    code_pass = "def run(spec, runtime):\n    runtime.record_rtl('x')\n    return 'module m; endmodule'\n"
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(code_pass)])

    runner = EvalRunner(meta, rt, config=EvalConfig(pass_k=(1,)))
    # patch reward to deterministic positive
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0,
    })

    report = runner.run([_spec("a"), _spec("b")])
    assert report["n_specs"] == 2
    assert report["pass_at_k"]["1"] == 1.0


def test_eval_runner_writes_output_file(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return ''\n"
    )])
    runner = EvalRunner(meta, rt, config=EvalConfig(pass_k=(1,)))

    out = tmp_path / "report.json"
    runner.run([_spec()], output_path=out)
    assert out.exists()
    import json
    data = json.loads(out.read_text())
    assert "pass_at_k" in data and "per_spec" in data




def test_eval_runner_writes_live_events_and_rtl_gate_steps(tmp_path: Path) -> None:
    import json

    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n"
        "    rtl = 'module TopModule(input a, output y); assign y = a; endmodule'\n"
        "    runtime.record_rtl(rtl)\n"
        "    runtime.simulator.run(rtl, spec['testbench'], timeout_sec=1)\n"
        "    return rtl\n"
    )])

    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            use_official_aux_verifier=False,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 0.0, "synth": 0.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 1.0,
    })
    spec = {
        "task_id": "live-task",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": "module tb; initial $finish; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    task_dir = tmp_path / "artifacts" / "live-task"
    live_path = task_dir / "live" / "events.jsonl"
    assert live_path.exists()
    events = [json.loads(line) for line in live_path.read_text().splitlines()]
    names = [e["event"] for e in events]
    assert "candidate_start" in names
    assert "rtl_recorded" in names
    assert "sim_done" in names
    assert "rtl_gate" in names
    assert (task_dir / "cand0" / "step00_intermediate.sv").exists()
    gate = json.loads((task_dir / "cand0" / "final.gate.json").read_text())
    assert gate["ok"] is True
    assert sr.candidates[0]["rtl_gate"]["ok"] is True


def test_eval_runner_uses_cvdp_harness_without_verilog_testbench(tmp_path: Path) -> None:
    import json

    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n"
        "    rtl = 'module fifo_core; endmodule'\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )])

    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 0.0, "synth": 0.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 1.0,
    })
    spec = {
        "task_id": "cvdp/cid003/fifo",
        "description": "Design fifo_core",
        "module_signature": "module fifo_core();",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {
            "benchmark": "cvdp",
            "subset": "cid003",
            "cvdp_target_files": ["rtl/fifo_core.sv"],
            "cvdp_harness": {"files": {
                "src/.env": "VERILOG_SOURCES = /code/rtl/fifo_core.sv\nTOPLEVEL = fifo_core\n",
                "src/test_runner.py": (
                    "from pathlib import Path\n"
                    "def test_candidate_rtl_written():\n"
                    "    assert 'module fifo_core' in Path('../rtl/fifo_core.sv').read_text()\n"
                ),
            }},
        },
    }

    report = runner.run([spec])

    assert report["pass_at_k"]["1"] == 1.0
    task_dir = tmp_path / "artifacts" / "cvdp_cid003_fifo"
    verdict = json.loads((task_dir / "official_verdict_cand0.json").read_text())
    assert verdict["passed"] is True
    assert verdict["simulator"] == "cvdp-pytest"
    assert (task_dir / "cvdp_harness" / "rtl" / "fifo_core.sv").exists()


def test_eval_runner_rolls_back_to_best_intermediate_official_rtl(tmp_path: Path, monkeypatch) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="module TopModule(input a, output y); assign y = 1'b0; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[
            "module TopModule(input a, output y); assign y = a; endmodule",
        ],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    ))

    def fake_run(self, rtl, tb, timeout_sec=60):
        if "assign y = a" in rtl:
            return SimResult(pass_rate=1.0, failed_tests=[], error_msg=None, waveform_vcd=None, log="Mismatches: 0 in 1 samples")
        return SimResult(pass_rate=0.0, failed_tests=["bad"], error_msg=None, waveform_vcd=None, log="Mismatches: 1 in 1 samples")

    monkeypatch.setattr("src.workers.simulator.SimulatorAgent.run", fake_run)

    spec = {
        "task_id": "best-intermediate",
        "description": "I would like you to implement a module named TopModule with the following interface.\n- input a\n- output y",
        "module_signature": "",
        "testbench": "module tb; TopModule top_module1(.a(a), .y(y)); initial $finish; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1, use_official_aux_verifier=True),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    selected = sr.candidates[0]
    assert selected["selected"] is True
    assert selected["best_so_far_rollback"] is True
    assert "assign y = a" in Path(selected["rtl_artifact"]).read_text()


def test_eval_runner_official_pass_inside_workflow_stops_later_llm_calls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n"
        "    rtl = 'module TopModule(input a, output y); assign y = a; endmodule'\n"
        "    runtime.record_rtl(rtl)\n"
        "    runtime.designer.generate('this expensive call should not run')\n"
        "    return 'module TopModule(input a, output y); assign y = 1\\'b0; endmodule'\n"
    )])

    later_generate = MagicMock(return_value="module TopModule(input a, output y); assign y = 1'b0; endmodule")
    rt.designer.generate = later_generate
    rt._worker_bundles["default"]["designer"].generate = later_generate

    def fake_run(self, rtl, tb, timeout_sec=60):
        return SimResult(
            pass_rate=1.0 if "assign y = a" in rtl else 0.0,
            failed_tests=[] if "assign y = a" in rtl else ["bad"],
            error_msg=None,
            waveform_vcd=None,
            log="Mismatches: 0 in 1 samples" if "assign y = a" in rtl else "Mismatches: 1 in 1 samples",
        )

    monkeypatch.setattr("src.workers.simulator.SimulatorAgent.run", fake_run)

    spec = {
        "task_id": "early-official-pass",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": "module tb; TopModule top_module1(.a(a), .y(y)); initial $finish; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1, use_official_aux_verifier=True),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    assert later_generate.call_count == 0
    cand = sr.candidates[0]
    assert cand["official_verdict"]["passed"] is True
    assert cand["early_official_pass"] is True
    assert "assign y = a" in Path(cand["rtl_artifact"]).read_text()


def test_eval_runner_early_probe_gate_skip_does_not_crash_on_gate_reason(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import json

    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n"
        "    runtime.record_rtl('module Helper(input a, output y); assign y = a; endmodule')\n"
        "    return 'module TopModule(input a, output y); assign y = a; endmodule'\n"
    )])

    def fake_run(self, rtl, tb, timeout_sec=60):
        return SimResult(
            pass_rate=1.0,
            failed_tests=[],
            error_msg=None,
            waveform_vcd=None,
            log="Mismatches: 0 in 1 samples",
        )

    monkeypatch.setattr("src.workers.simulator.SimulatorAgent.run", fake_run)

    spec = {
        "task_id": "early-probe-gate-skip",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": "module tb; TopModule top_module1(.a(a), .y(y)); initial $finish; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1, use_official_aux_verifier=True),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    cand = sr.candidates[0]
    assert "multiple values for keyword argument 'reason'" not in str(cand.get("error"))
    assert cand["official_verdict"]["passed"] is True
    live_path = tmp_path / "artifacts" / "early-probe-gate-skip" / "live" / "events.jsonl"
    events = [json.loads(line) for line in live_path.read_text().splitlines()]
    skipped = [e for e in events if e["event"] == "official_early_probe_skipped"]
    assert skipped
    assert skipped[0]["skip_reason"] == "rtl_gate_failed"
    assert skipped[0]["rtl_gate"]["reason"] == "topmodule_missing"


def test_eval_runner_official_iverilog_retries_verilator_for_sv_reference(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="module TopModule(input a, output y); assign y = a; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    ))

    calls = []

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, tb, timeout_sec=60):
            calls.append(self.simulator)
            if self.simulator == "iverilog":
                return SimResult(
                    pass_rate=0.0,
                    failed_tests=[],
                    error_msg="iverilog compile failed",
                    waveform_vcd=None,
                    log="design.v:3: syntax error near always_comb",
                )
            return SimResult(
                pass_rate=1.0,
                failed_tests=[],
                error_msg=None,
                waveform_vcd=None,
                log="Mismatches: 0 in 1 samples",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)

    spec = {
        "task_id": "sv-reference-fallback",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": (
            "module tb; logic a; wire y; wire yr; "
            "TopModule top_module1(.a(a), .y(y)); "
            "RefModule good1(.a(a), .y(yr)); "
            "initial begin $display(\"Mismatches: 0 in 1 samples\"); $finish; end endmodule"
        ),
        "reference_rtl": (
            "module RefModule(input logic a, output logic y); "
            "always_comb y = a; endmodule"
        ),
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    assert calls[-2:] == ["iverilog", "verilator"]
    assert calls.count("verilator") == 2
    assert sr.pass_at_k[1] is True
    verdict = sr.candidates[0]["official_verdict"]
    assert verdict["simulator"] == "verilator"
    assert verdict["fallback_from"] == "iverilog"
    assert verdict["fallback_reason"] == "iverilog_sv_reference_compile_failed"


def test_replan_state_infers_runtime_task_rules_from_generic_evidence() -> None:
    from types import SimpleNamespace

    from src.eval.runner import _build_replan_state
    from src.types import ToolCall, WorkflowResult

    trace = [
        ToolCall(
            tool="verilator",
            inputs={"rtl_step": 0},
            stdout="",
            stderr="",
            return_code=0,
            duration_sec=0.1,
            artifacts={
                "pass_rate": 0.25,
                "failed_tests": [
                    "done has mismatches; first mismatch at cycle 14",
                    "output changed while start was pulsed during busy operation",
                ],
                "vcd_divergence": {
                    "summary": "first divergence after reset release; input changes during busy window"
                },
            },
        )
    ]
    wf_res = WorkflowResult(
        rtl="module TopModule; endmodule",
        success=False,
        trace=trace,
        intermediate_rtls=["module TopModule; endmodule"],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )

    state = _build_replan_state(SimpleNamespace(workflow_code="def run(): pass"), wf_res)

    assert state["task_rules"]
    assert any("completion" in rule.lower() or "done" in rule.lower() for rule in state["task_rules"])
    assert any("input" in rule.lower() and "operation" in rule.lower() for rule in state["task_rules"])
    joined = " ".join(state["task_rules"]).lower()
    assert "prob192" not in joined
    assert "cordic" not in joined


def test_official_repair_uses_sv_reference_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    bad_rtl = "module TopModule(input a, output y); assign y = ~a; endmodule"
    fixed_rtl = "module TopModule(input a, output y); assign y = a; endmodule"

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl=bad_rtl,
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    ))
    rt.designer.refine = MagicMock(return_value=fixed_rtl)

    calls = []

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, tb, timeout_sec=60):
            calls.append(self.simulator)
            if "module aux_tb" in tb:
                return SimResult(
                    pass_rate=1.0,
                    failed_tests=[],
                    error_msg=None,
                    waveform_vcd=None,
                    log="AUX_PASS\n",
                )
            if self.simulator == "iverilog":
                return SimResult(
                    pass_rate=0.0,
                    failed_tests=[],
                    error_msg="iverilog compile failed",
                    waveform_vcd=None,
                    log="design.v:3: syntax error near always_comb",
                )
            if "assign y = a" in rtl:
                return SimResult(
                    pass_rate=1.0,
                    failed_tests=[],
                    error_msg=None,
                    waveform_vcd=None,
                    log="Mismatches: 0 in 2 samples",
                )
            return SimResult(
                pass_rate=0.5,
                failed_tests=["Hint: Output 'y' has 1 mismatches."],
                error_msg=None,
                waveform_vcd=None,
                log="Mismatches: 1 in 2 samples",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)

    spec = {
        "task_id": "repair-sv-reference-fallback",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": (
            "module tb; logic a; wire y; wire yr; "
            "TopModule top_module1(.a(a), .y(y)); "
            "RefModule good1(.a(a), .y(yr)); "
            "initial begin $display(\"Mismatches: 1 in 2 samples\"); $finish; end endmodule"
        ),
        "reference_rtl": (
            "module RefModule(input logic a, output logic y); "
            "always_comb y = a; endmodule"
        ),
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    assert sr.eval_status == "pass"
    assert sr.candidates[0]["from_official_repair"] is True
    verdict = sr.candidates[0]["official_verdict"]
    assert verdict["passed"] is True
    assert verdict["simulator"] == "verilator"
    assert verdict["fallback_from"] == "iverilog"
    assert verdict["fallback_reason"] == "iverilog_sv_reference_compile_failed"
    assert calls.count("verilator") >= 2


def test_best_so_far_rollback_skips_invalid_interface_intermediates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="module TopModule(input a, output y); assign y = 1'b0; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[
            "module helper(input a, output y); assign y = a; endmodule",
        ],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    ))

    def fake_run(self, rtl, tb, timeout_sec=60):
        if "module helper" in rtl:
            return SimResult(
                pass_rate=1.0,
                failed_tests=[],
                error_msg=None,
                waveform_vcd=None,
                log="Mismatches: 0 in 1 samples",
            )
        return SimResult(
            pass_rate=0.0,
            failed_tests=["bad"],
            error_msg=None,
            waveform_vcd=None,
            log="Mismatches: 1 in 1 samples",
        )

    monkeypatch.setattr("src.workers.simulator.SimulatorAgent.run", fake_run)

    spec = {
        "task_id": "rollback-skip-invalid",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": "module tb; TopModule top_module1(.a(a), .y(y)); initial $finish; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1, use_official_aux_verifier=True),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is False
    selected = sr.candidates[0]
    assert selected["best_so_far_rollback"] is False
    assert "module TopModule" in Path(selected["rtl_artifact"]).read_text()


def test_best_so_far_rollback_uses_valid_intermediate_when_final_is_fragment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    valid_intermediate = "module TopModule(input a, output y); assign y = a; endmodule"
    helper_fragment = "module Helper(input a, output y); assign y = a; endmodule"
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl=helper_fragment,
        success=True,
        trace=[],
        intermediate_rtls=[valid_intermediate],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    ))

    def fake_run(self, rtl, tb, timeout_sec=60):
        if "module TopModule" in rtl:
            return SimResult(
                pass_rate=1.0,
                failed_tests=[],
                error_msg=None,
                waveform_vcd=None,
                log="Mismatches: 0 in 1 samples",
            )
        return SimResult(
            pass_rate=0.0,
            failed_tests=["bad"],
            error_msg="verilator compile failed",
            waveform_vcd=None,
            log="Cannot find module TopModule",
        )

    monkeypatch.setattr("src.workers.simulator.SimulatorAgent.run", fake_run)

    spec = {
        "task_id": "rollback-final-fragment",
        "description": "wire through",
        "module_signature": "module TopModule(input a, output y); endmodule",
        "testbench": (
            "module tb; reg a; wire y; "
            "TopModule top_module1(.a(a), .y(y)); "
            "initial begin $display(\"Mismatches: 0 in 1 samples\"); $finish; end endmodule"
        ),
        "reference_rtl": None,
        "metadata": {},
    }
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1, use_official_aux_verifier=True),
        artifacts_dir=tmp_path / "artifacts",
    )

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    selected = sr.candidates[0]
    assert selected["selected"] is True
    assert selected["best_so_far_rollback"] is True
    selected_rtl = Path(selected["rtl_artifact"]).read_text()
    assert "module TopModule" in selected_rtl
    assert "module Helper" not in selected_rtl


def test_rtl_gate_rejects_fragment_and_wrong_top() -> None:
    from src.eval.rtl_gate import gate_rtl_interface

    sig = "module TopModule(input a, output y); endmodule"
    assert gate_rtl_interface("assign y = a;", sig).reason == "fragment_output"
    wrong = gate_rtl_interface("module helper(input a, output y); assign y=a; endmodule", sig)
    assert wrong.reason == "topmodule_missing"
    assert wrong.module_names == ["helper"]


def test_official_verilator_crash_marks_incomplete_infra(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="module TopModule(input clk, output done); assign done = clk; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    ))

    class CrashSim:
        def __init__(self, simulator="verilator", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, tb, timeout_sec=60):
            return SimResult(
                pass_rate=0.0,
                failed_tests=[
                    "RTL caused simulator crash (signal 11, likely SIGABRT/SEGV)."
                ],
                error_msg="verilator sim returncode=-11",
                waveform_vcd=None,
                log="",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", CrashSim)

    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            use_official_aux_verifier=True,
            official_simulator="verilator",
            online_replan=True,
            replan_max_rounds=1,
            official_repair_top_k=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0,
        "sim": 0.0,
        "synth": 1.0,
        "formal": 0.0,
        "cost_penalty": 0.0,
        "complexity_bonus": 0.0,
        "total": 2.0,
    })
    spec = {
        "task_id": "verilator-crash",
        "description": "clocked output",
        "module_signature": "module TopModule(input clk, output done); endmodule",
        "testbench": (
            "module tb; reg clk; wire done; "
            "TopModule top_module1(.clk(clk), .done(done)); "
            "initial begin $display(\"Mismatches: 0 in 1 samples\"); $finish; end endmodule"
        ),
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    cand = sr.candidates[0]
    assert sr.pass_at_k[1] is False
    assert sr.eval_status == "incomplete_infra"
    assert cand["failure_class"] == "infra_verilator_crash"
    assert cand["official_verdict"]["infra_failure"] is True
    assert cand["official_verdict"]["infra_failure_reason"] == "verilator_crash"
    assert cand["replanned"] is False
    assert cand["replan_trigger"]["reason"] == "official_infra_failure_no_replan"
    assert meta.generate_workflow.call_count == 1
    assert not any(c.get("from_official_repair") for c in sr.candidates)


def test_worker_provider_503_marks_retryable_infra_without_replan(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "0")
    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'unused'\n"
    )])
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="",
        success=False,
        trace=[],
        intermediate_rtls=[],
        error=(
            "InternalServerError: Error code: 503 - "
            "{'error': {'type': 'upstream_provider_error', "
            "'code': '503 SERVICE_UNAVAILABLE'}}"
        ),
        wall_time_sec=1172.9,
        token_usage={},
    ))
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            online_replan=True,
            replan_max_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 0.0,
        "sim": 0.0,
        "synth": 0.0,
        "formal": 0.0,
        "cost_penalty": 0.0,
        "complexity_bonus": 0.0,
        "total": 0.0,
    })

    sr = runner.run_one(_spec("provider-503"))

    cand = sr.candidates[0]
    assert sr.eval_status == "incomplete_infra"
    assert cand["failure_class"] == "infra_provider_503"
    assert cand["infra_unresolved"] is True
    assert cand["infra_retryable"] is True
    assert cand["replanned"] is False
    assert cand["replan_trigger"]["reason"] == "provider_infra_failure_no_replan"
    assert meta.generate_workflow.call_count == 1


def test_replan_worker_provider_503_marks_candidate_infra(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "0")
    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(side_effect=[
        [_gen_workflow("def run(spec, runtime):\n    return 'bad'\n")],
        [_gen_workflow("def run(spec, runtime):\n    return 'retry'\n")],
    ])
    rt.execute_workflow = MagicMock(side_effect=[
        WorkflowResult(
            rtl="module top(output y); assign y = 1'b0; endmodule",
            success=True,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        ),
        WorkflowResult(
            rtl="",
            success=False,
            trace=[],
            intermediate_rtls=[],
            error=(
                "InternalServerError: Error code: 503 - "
                "{'error': {'type': 'upstream_provider_error', "
                "'code': '503 SERVICE_UNAVAILABLE'}}"
            ),
            wall_time_sec=1172.9,
            token_usage={},
        ),
    ])
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            online_replan=True,
            replan_max_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0,
        "sim": 0.0,
        "synth": 0.0,
        "formal": 0.0,
        "cost_penalty": 0.0,
        "complexity_bonus": 0.0,
        "total": 1.0,
    })

    sr = runner.run_one(_spec("replan-provider-503"))

    cand = sr.candidates[0]
    assert sr.eval_status == "incomplete_infra"
    assert cand["failure_class"] == "infra_provider_503"
    assert cand["infra_retryable"] is True
    assert cand["replanned"] is True
    assert cand["replan_rounds"] == 1
    assert cand["replan_trigger"]["reason"] == "provider_infra_failure_no_replan"
    attempt = cand["replan_artifacts"][0]
    assert attempt["error"].startswith("InternalServerError")
    assert attempt["rtl"] is None
    assert not (tmp_path / "artifacts" / "replan-provider-503" / "rtl_cand0_replan1.sv").exists()


def test_rtl_gate_enforces_exact_port_signature() -> None:
    from src.eval.rtl_gate import gate_rtl_interface

    sig = "module TopModule(input a, output y); endmodule"
    ok = gate_rtl_interface("module TopModule(input a, output y); assign y = a; endmodule", sig)
    assert ok.ok is True
    assert ok.reason == "ok"

    missing = gate_rtl_interface("module TopModule(input a); assign y = a; endmodule", sig)
    assert missing.ok is False
    assert missing.reason.startswith("interface_missing_ports")

    extra = gate_rtl_interface(
        "module TopModule(input a, output y, input z); assign y = a; endmodule",
        sig,
    )
    assert extra.ok is False
    assert extra.reason.startswith("interface_extra_ports")

    directional = gate_rtl_interface(
        "module TopModule(output a, output y); assign y = a; endmodule",
        sig,
    )
    assert directional.ok is False
    assert directional.reason.startswith("interface_direction_mismatch")

    width = gate_rtl_interface(
        "module TopModule(input [3:0] a, output y); assign y = a[0]; endmodule",
        sig,
    )
    assert width.ok is False
    assert width.reason.startswith("interface_width_mismatch")


def test_rtl_gate_checks_expected_top_when_helper_module_comes_first() -> None:
    from src.eval.rtl_gate import gate_rtl_interface

    sig = "module TopModule(input [3:0] x, input [3:0] y, output [4:0] sum); endmodule"
    rtl = """
module FullAdder(input a, input b, input cin, output sum, output cout);
  assign {cout, sum} = a + b + cin;
endmodule
module TopModule(input [3:0] x, input [3:0] y, output [4:0] sum);
  assign sum = x + y;
endmodule
"""

    gate = gate_rtl_interface(rtl, sig)

    assert gate.ok is True
    assert gate.reason == "ok"


def test_candidate_success_key_tracks_official_sim_not_workflow_exec(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    meta = MagicMock()
    meta.experience_memory = MagicMock()
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    code = "def run(spec, runtime):\n    return 'module TopModule(input a); output y; endmodule'\n"
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(code)])

    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl="module TopModule(input a); output y; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )

    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(pass_k=(1,), n_candidates=1, n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1}),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.0,
    })

    sr = runner.run_one(
        {
            "task_id": "sim-pass-mismatch",
            "description": "d",
            "module_signature": "module TopModule(input a); output y; endmodule",
            "testbench": "module tb; initial #1 $finish; endmodule",
            "reference_rtl": None,
            "metadata": {},
        }
    )

    assert sr.candidates[0]["success"] is False
    assert sr.candidates[0]["reward"]["sim"] == 0.0
    assert meta.experience_memory.update_quality.call_count == 1
    assert meta.experience_memory.update_quality.call_args.kwargs["success"] is False
    assert not meta.experience_memory.store.called


def test_eval_runner_internal_search_any_verified_candidate_counts_as_pass1(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(return_value=[
        _gen_workflow(code), _gen_workflow(code), _gen_workflow(code),
    ])

    runner = EvalRunner(meta, rt, config=EvalConfig(pass_k=(1, 3), n_candidates=3))
    # alternate: first fail, second pass, third fail
    rewards = iter([
        {"total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0, "cost_penalty": 0, "complexity_bonus": 0},
        {"total": 4.0, "syntax": 1, "sim": 1, "synth": 1, "formal": 0, "cost_penalty": 0, "complexity_bonus": 0},
        {"total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0, "cost_penalty": 0, "complexity_bonus": 0},
    ])
    runner.reward.compute = MagicMock(side_effect=lambda *a, **k: next(rewards))

    sr = runner.run_one(_spec())
    assert sr.pass_at_k[1] is True
    assert sr.pass_at_k[3] is True
    assert sr.candidates[0]["reward"]["sim"] == 1.0
    assert sr.candidates[0]["selected"] is True
    assert sr.candidates[0]["failure_class"] == "pass"
    assert sr.candidates[0]["original_candidate_index"] == 1


def test_eval_runner_official_tb_overrides_workflow_reward(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'module top_module(input a, output y); assign y = a; endmodule'\n"
    )])

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(
                    pass_rate=1.0,
                    failed_tests=[],
                    error_msg=None,
                    log="AUX_PASS: auxiliary diagnostics passed\n",
                )
            return SimpleNamespace(
                pass_rate=0.5,
                failed_tests=["Mismatches: 1 in 2 samples"],
                error_msg=None,
                log=(
                    "Hint: Output 'y' has 1 mismatches. "
                    "First mismatch occurred at time 10.\n"
                    "Mismatches: 1 in 2 samples\n"
                ),
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0,
    })
    spec = {
        "task_id": "official-overrides",
        "description": "simple combinational mux",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 1 in 2 samples\"); endmodule\n",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is False
    assert sr.eval_status == "rtl_fail"
    assert sr.candidates[0]["reward"]["sim"] == 0.5
    assert sr.candidates[0]["official_verdict"]["pass_rate"] == 0.5
    assert sr.candidates[0]["aux_verdict"]["pass_rate"] == 0.5
    task_dir = tmp_path / "artifacts" / "official-overrides"
    assert (task_dir / "official_tb.original.sv").exists()
    assert (task_dir / "contract.json").exists()
    assert (task_dir / "aux_tb.sv").exists()
    aux_tb_text = (task_dir / "aux_tb.sv").read_text(encoding="utf-8")
    assert "module aux_tb" not in aux_tb_text
    assert "Mismatches: 1 in 2 samples" in aux_tb_text
    assert (task_dir / "official_verdict_cand0.json").exists()
    assert (task_dir / "trace_report_cand0.json").exists()
    assert (task_dir / "training_artifacts_manifest.json").exists()
    assert (task_dir / "final_selected_rtl.sv").exists()
    manifest = __import__("json").loads((task_dir / "training_artifacts_manifest.json").read_text())
    assert manifest["candidate_artifacts"][0]["official_verdict"] == str(task_dir / "official_verdict_cand0.json")
    assert manifest["candidate_artifacts"][0]["trace_report"] == str(task_dir / "trace_report_cand0.json")


def test_eval_runner_official_aux_prepends_reference_for_refmodule_tb(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[
        _gen_workflow(
            "def run(spec, runtime):\n"
            "    return 'module TopModule(input clk, input x, output z); assign z = x; endmodule'\n"
        )
    ])
    sim_calls = []

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            sim_calls.append((self.simulator, rtl, testbench))
            if "module RefModule" not in rtl:
                return SimpleNamespace(
                    pass_rate=0.0,
                    failed_tests=[],
                    error_msg="verilator compile failed",
                    log="Cannot find file containing module: 'RefModule'",
                )
            return SimpleNamespace(
                pass_rate=1.0,
                failed_tests=[],
                error_msg=None,
                log="Mismatches: 0 in 2 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(pass_k=(1,), n_candidates=1),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.0,
    })
    spec = {
        "task_id": "needs-refmodule",
        "description": "fsm with official reference module",
        "module_signature": "module TopModule(input clk, input x, output z); endmodule",
        "testbench": (
            "module tb; wire clk,x,z_ref,z_dut; "
            "RefModule good1(.clk(clk),.x(x),.z(z_ref)); "
            "TopModule top_module1(.clk(clk),.x(x),.z(z_dut)); "
            "initial begin $display(\"Mismatches: 0 in 2 samples\"); $finish; end "
            "endmodule\n"
        ),
        "reference_rtl": "module RefModule(input clk, input x, output z); assign z = x; endmodule\n",
        "metadata": {},
    }

    sr = runner.run_one(spec)

    assert sim_calls
    assert all("module RefModule" in rtl for _, rtl, _ in sim_calls)
    assert any(sim == "iverilog" for sim, _, _ in sim_calls)
    assert any(sim == "verilator" for sim, _, _ in sim_calls)
    assert sr.pass_at_k[1] is True
    assert sr.candidates[0]["aux_verdict"]["passed"] is True
    assert sr.candidates[0]["official_verdict"]["passed"] is True


def test_eval_runner_external_official_repair_can_rescue_top_candidate(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    bad_rtl = "module top_module(input a, output y); assign y = ~a; endmodule"
    fixed_rtl = "module top_module(input a, output y); assign y = a; endmodule"

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            if "assign y = a" in rtl:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="Mismatches: 0 in 2 samples\n")
            return SimpleNamespace(
                pass_rate=0.5,
                failed_tests=["Hint: Output 'y' has 1 mismatches. First mismatch occurred at time 10."],
                error_msg=None,
                log="Hint: Output 'y' has 1 mismatches. First mismatch occurred at time 10.\nMismatches: 1 in 2 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)

    meta = MagicMock()
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(
            reasoning="",
            workflow_code="def run(spec, runtime):\n    return 'module top_module(input a, output y); assign y = ~a; endmodule'\n",
            metadata={},
        )
    ]
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl=bad_rtl,
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    runtime.designer.refine.return_value = fixed_rtl

    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    spec = {
        "task_id": "repair-rescue",
        "description": "simple combinational output",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    assert sr.eval_status == "pass"
    assert sr.candidates[0]["from_official_repair"] is True
    assert sr.candidates[0]["official_verdict"]["passed"] is True
    runtime.designer.refine.assert_called_once()
    task_dir = tmp_path / "artifacts" / "repair-rescue"
    assert (task_dir / "repair_delta_cand0_repair0.json").exists()
    assert (task_dir / "final_selected_rtl.sv").read_text(encoding="utf-8") == fixed_rtl


def test_reference_delta_diagnosis_flags_candidate_only_rounding() -> None:
    from src.eval.reference_delta import build_reference_delta_diagnosis

    candidate = """
module TopModule(input [15:0] a, input [15:0] b, output [15:0] result);
  wire guard = a[0];
  wire sticky = |b[3:0];
  wire round_up = guard & (sticky | result[0]);
endmodule
"""
    reference = """
module RefModule(input [15:0] a, input [15:0] b, output logic [15:0] result);
  always_comb begin
    if (a[14:10] == 5'b00000 || b[14:10] == 5'b00000)
      result = 16'b0;
    else
      result = {a[15]^b[15], 5'd1, 10'd0};
  end
endmodule
"""
    trace = {
        "failed_tests": ["Mismatches: 94 in 121 samples"],
        "suspect_signals": ["result"],
        "suspect_blocks": [{"code_snippet": "assign result = out;"}],
    }

    diag = build_reference_delta_diagnosis(candidate, reference, trace)

    assert diag["failure_signature"] == "result:mismatch_count=94"
    assert any("round" in item.lower() for item in diag["candidate_only_semantics"])
    assert any("zero" in item.lower() for item in diag["reference_semantics"])
    assert "result" in diag["edit_targets"]
    assert any("do not add" in item.lower() for item in diag["must_not_change"])


def test_official_repair_prompt_uses_reference_delta_and_minimal_patch(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    bad_rtl = """
module top_module(input [15:0] a, input [15:0] b, output [15:0] result);
  wire guard = a[0];
  wire sticky = |b[3:0];
  wire round_up = guard & sticky;
  assign result = {a[15]^b[15], 5'd1, {9'd0, round_up}};
endmodule
"""
    fixed_rtl = "module top_module(input [15:0] a, input [15:0] b, output [15:0] result); assign result = 16'b0; endmodule"

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            if "assign result = 16'b0" in rtl:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="Mismatches: 0 in 2 samples\n")
            return SimpleNamespace(
                pass_rate=0.25,
                failed_tests=["Hint: Output 'result' has 3 mismatches. First mismatch occurred at time 10."],
                error_msg=None,
                log="Hint: Output 'result' has 3 mismatches. First mismatch occurred at time 10.\nMismatches: 3 in 4 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    meta = MagicMock()
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(
            reasoning="",
            workflow_code="def run(spec, runtime):\n    return ''\n",
            metadata={},
        )
    ]
    meta.experience_memory = None
    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl=bad_rtl,
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    runtime.designer.refine.return_value = fixed_rtl

    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    spec = {
        "task_id": "repair-reference-delta",
        "description": "FP16 simplified multiplier",
        "module_signature": "module top_module(input [15:0] a, input [15:0] b, output [15:0] result); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); $finish; endmodule\n",
        "reference_rtl": "module RefModule(input [15:0] a, input [15:0] b, output [15:0] result); assign result = 16'b0; endmodule",
        "metadata": {},
    }

    runner.run_one(spec)

    feedback = runtime.designer.refine.call_args.args[1]
    assert "<reference_delta_diagnosis_json>" in feedback
    assert "candidate_only_semantics" in feedback
    assert "reference_semantics" in feedback
    assert "minimal patch" in feedback.lower()
    assert "do not rewrite unrelated" in feedback.lower()
    assert "Runtime task-specific rules" in feedback
    assert "first failing cycle" in feedback


def test_official_repair_rolls_back_when_patch_does_not_improve(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    bad_rtl = "module top_module(input a, output y); assign y = ~a; endmodule"
    worse_rtl = "module top_module(input a, output y); assign y = 1'b0; endmodule"

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            pass_rate = 0.25 if "1'b0" in rtl else 0.5
            return SimpleNamespace(
                pass_rate=pass_rate,
                failed_tests=["Hint: Output 'y' has mismatches."],
                error_msg=None,
                log=f"Mismatches: {4 if pass_rate == 0.5 else 6} in 8 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    meta = MagicMock()
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return ''\n", metadata={})
    ]
    meta.experience_memory = None
    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl=bad_rtl,
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    runtime.designer.refine.return_value = worse_rtl

    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    spec = {
        "task_id": "repair-rollback",
        "description": "simple output",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); $finish; endmodule\n",
        "reference_rtl": "module RefModule(input a, output y); assign y = a; endmodule",
        "metadata": {},
    }

    sr = runner.run_one(spec)

    assert not any(c.get("from_official_repair") for c in sr.candidates)
    task_dir = tmp_path / "artifacts" / "repair-rollback"
    delta = __import__("json").loads((task_dir / "repair_delta_cand0_repair0.json").read_text())
    assert delta["accepted"] is False
    assert delta["acceptance_reason"] == "no_official_improvement"


def test_official_repair_records_gate_failed_candidates(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    bad_rtl = "module top_module(input a, output y); assign y = ~a; endmodule"

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            if "assign y = a;" in rtl:
                return SimpleNamespace(
                    pass_rate=1.0,
                    failed_tests=["Mismatches: 0 in 2 samples"],
                    error_msg=None,
                    log="Mismatches: 0 in 2 samples\n",
                )
            return SimpleNamespace(
                pass_rate=0.5,
                failed_tests=["Hint: Output 'y' has 1 mismatches. First mismatch occurred at time 10."],
                error_msg=None,
                log="Hint: Output 'y' has 1 mismatches. First mismatch occurred at time 10.\nMismatches: 1 in 2 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)

    meta = MagicMock()
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(
            reasoning="",
            workflow_code="def run(spec, runtime):\n    return 'module top_module(input a, output y); assign y = ~a; endmodule' \n",
            metadata={},
        )
    ]
    meta.experience_memory = None
    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl=bad_rtl,
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    runtime.designer.refine.return_value = "assign y = a; // fragment"

    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    spec = {
        "task_id": "repair-gate-failed",
        "description": "simple combinational output",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
        "reference_rtl": "module top_module(input a, output y); assign y = a; endmodule",
        "metadata": {},
    }

    sr = runner.run_one(spec)

    repaired = [c for c in sr.candidates if c.get("from_official_repair")]
    assert repaired
    assert len(repaired) == 1
    assert repaired[0]["failure_class"] == "official_repair_gate_failed"
    task_dir = tmp_path / "artifacts" / "repair-gate-failed"
    assert (task_dir / "repair_delta_cand0_repair0.json").exists()
    delta = __import__("json").loads((task_dir / "repair_delta_cand0_repair0.json").read_text())
    assert delta["accepted"] is False
    assert delta["acceptance_reason"] == "rtl_gate_failed"


def test_official_repair_timeout_does_not_block_run(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            if "assign y = a" in rtl:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="Mismatches: 0 in 2 samples\n")
            return SimpleNamespace(
                pass_rate=0.0,
                failed_tests=["Hint: Output 'y' has mismatches."],
                error_msg=None,
                log="Mismatches: 1 in 2 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)

    class _SlowDesigner:
        def refine(self, rtl, feedback):
            time.sleep(0.2)
            return "module top_module(input a, output y); assign y = a; endmodule"

    meta = MagicMock()
    meta.generate_workflow = MagicMock(side_effect=[
        [
            GeneratedWorkflow(
                reasoning="",
                workflow_code="def run(spec, runtime):\n    return 'module top_module(input a, output y); assign y = ~a; endmodule'\n",
                metadata={},
            ),
        ],
        [
            GeneratedWorkflow(
                reasoning="",
                workflow_code="def run(spec, runtime):\n    return 'module top_module(input a, output y); assign y = a; endmodule'\n",
                metadata={},
            ),
        ],
    ])
    meta.experience_memory = None
    runtime = MagicMock()
    runtime.execute_workflow = MagicMock(side_effect=[
        WorkflowResult(
            rtl="module top_module(input a, output y); assign y = ~a; endmodule",
            success=True,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        ),
        WorkflowResult(
            rtl="module top_module(input a, output y); assign y = a; endmodule",
            success=True,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        ),
    ])
    runtime.designer = _SlowDesigner()
    monkeypatch.setenv("RTLSTRATEGIST_OFFICIAL_REPAIR_TIMEOUT_SEC", "0.05")

    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            official_simulator="iverilog",
            aux_simulator="iverilog",
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )

    start = time.monotonic()
    report = runner.run([
        {
            "task_id": "repair-timeout",
            "description": "simple output",
            "module_signature": "module top_module(input a, output y); endmodule",
            "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
            "reference_rtl": None,
            "metadata": {},
        },
        {
            "task_id": "repair-pass",
            "description": "simple output",
            "module_signature": "module top_module(input a, output y); endmodule",
            "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
            "reference_rtl": "module top_module(input a, output y); assign y = a; endmodule",
            "metadata": {},
        },
    ])
    elapsed = time.monotonic() - start

    assert elapsed < 1.5
    assert report["pass_at_k"]["1"] == 0.5
    assert report["per_spec"][0]["eval_status"] == "rtl_fail"
    assert report["per_spec"][1]["eval_status"] == "pass"
    first = report["per_spec"][0]["candidates"]
    assert any(
        c.get("from_official_repair") and c.get("failure_class") == "official_repair_exception"
        for c in first
    )


def test_eval_runner_runs_aux_sva_formal_as_private_diagnostic(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'module top_module(input clk, input reset, input a, output y); assign y = a; endmodule'\n"
    )])

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            return SimpleNamespace(
                pass_rate=1.0,
                failed_tests=[],
                error_msg=None,
                log="AUX_PASS\n" if "module aux_tb" in testbench else "Mismatches: 0 in 2 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    rt.formal.bmc = MagicMock(return_value=SimpleNamespace(
        proven=True,
        timed_out=[],
        counterexamples=[],
        log="formal proven",
        error_msg=None,
    ))
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            run_aux_formal=True,
            aux_formal_depth=7,
            aux_formal_timeout_sec=33,
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0,
    })
    spec = {
        "task_id": "aux-formal",
        "description": "clocked reset unknown output diagnostic",
        "module_signature": "module top_module(input clk, input reset, input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    assert sr.candidates[0]["official_verdict"]["passed"] is True
    assert sr.candidates[0]["aux_formal_verdict"]["proven"] is True
    assert sr.candidates[0]["formal_proven"] is True
    rt.formal.bmc.assert_called_once()
    assert rt.formal.bmc.call_args.kwargs["depth"] == 7
    assert rt.formal.bmc.call_args.kwargs["timeout_sec"] == 33
    task_dir = tmp_path / "artifacts" / "aux-formal"
    assert (task_dir / "aux_sva.sv").exists()
    assert (task_dir / "aux_formal_verdict_cand0.json").exists()
    manifest = __import__("json").loads((task_dir / "training_artifacts_manifest.json").read_text())
    assert manifest["aux_sva"] == str(task_dir / "aux_sva.sv")


def test_eval_runner_preserves_aux_formal_error_msg(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'module top_module(input clk, output y); assign y = clk; endmodule'\n"
    )])

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            return SimpleNamespace(
                pass_rate=1.0,
                failed_tests=[],
                error_msg=None,
                log="AUX_PASS\n" if "module aux_tb" in testbench else "Mismatches: 0 in 1 samples\n",
            )

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    rt.formal.bmc = MagicMock(return_value=SimpleNamespace(
        proven=False,
        timed_out=[],
        counterexamples=[],
        log="Traceback: sby python mismatch",
        error_msg="sby failed with rc=1: TypeError",
    ))
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            run_aux_formal=True,
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0,
    })
    spec = {
        "task_id": "aux-formal-error",
        "description": "clocked diagnostic",
        "module_signature": "module top_module(input clk, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 1 samples\"); endmodule\n",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    verdict = sr.candidates[0]["aux_formal_verdict"]
    assert verdict["proven"] is False
    assert verdict["error_msg"] == "sby failed with rc=1: TypeError"
    task_dir = tmp_path / "artifacts" / "aux-formal-error"
    data = __import__("json").loads((task_dir / "aux_formal_verdict_cand0.json").read_text())
    assert data["error_msg"] == "sby failed with rc=1: TypeError"


def test_eval_runner_skips_markerless_nonterminating_official_tb(tmp_path: Path, monkeypatch) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow

    class ExplodingSim:
        def __init__(self, simulator="verilator", *, trace=True):
            pass

        def run(self, rtl, testbench, timeout_sec=60):
            raise AssertionError("markerless TB should not invoke official simulator")

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", ExplodingSim)

    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(
            reasoning="",
            workflow_code="def run(spec, runtime):\n    return 'module foo(); endmodule'\n",
            metadata={},
        )
    ]
    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl="module foo(); endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    reward = MagicMock()
    reward.compute.return_value = {
        "total": 4.0, "sim": 1.0, "syntax": 1.0, "synth": 1.0,
        "formal": 0.0, "cost_penalty": 0.0, "complexity_bonus": 0.0,
    }
    runner = EvalRunner(
        workflow_generator=meta,
        runtime=runtime,
        reward_computer=reward,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    spec = {
        "task_id": "markerless",
        "description": "unit mock",
        "module_signature": "module foo(); endmodule",
        "testbench": "module tb(); endmodule",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    assert sr.pass_at_k[1] is True
    assert sr.candidates[0]["official_verdict"] is None


def test_online_replan_updates_selected_rtl_artifact(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow

    bad_rtl = "module top_module(input a, output y); assign y = ~a; endmodule"
    replan_draft = "module top_module(input a, output y); assign y = 1'b0; endmodule"
    good_rtl = "module top_module(input a, output y); assign y = a; endmodule"

    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.side_effect = [
        [GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return 'bad'\n", metadata={})],
        [GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return 'good'\n", metadata={})],
    ]
    runtime = MagicMock()
    runtime.execute_workflow.side_effect = [
        WorkflowResult(
            rtl=bad_rtl,
            success=True,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        ),
        WorkflowResult(
            rtl=good_rtl,
            success=True,
            trace=[],
            intermediate_rtls=[replan_draft, good_rtl],
            error=None,
            wall_time_sec=0.2,
            token_usage={},
        ),
    ]
    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            online_replan=True,
            replan_max_rounds=1,
            use_official_aux_verifier=False,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.0},
        {"syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0},
    ])
    spec = {
        "task_id": "replan-artifact",
        "description": "simple replan artifact",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "tb",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)

    selected = sr.candidates[0]
    task_dir = tmp_path / "artifacts" / "replan-artifact"
    assert sr.pass_at_k[1] is True
    assert selected["replanned"] is True
    assert Path(selected["rtl_artifact"]).read_text(encoding="utf-8") == good_rtl
    assert (task_dir / "final_selected_rtl.sv").read_text(encoding="utf-8") == good_rtl
    manifest = __import__("json").loads((task_dir / "training_artifacts_manifest.json").read_text())
    selected_artifact = next(c for c in manifest["candidate_artifacts"] if c["selected"])
    assert selected_artifact["workflow"] == str(task_dir / "workflow_cand0_replan1.py")
    assert Path(selected_artifact["workflow"]).read_text(encoding="utf-8") == (
        "def run(spec, runtime):\n    return 'good'\n"
    )
    assert len(selected_artifact["replan_attempts"]) == 1
    replan_attempt = selected_artifact["replan_attempts"][0]
    assert replan_attempt["accepted"] is True
    assert replan_attempt["reward_before"] == 2.0
    assert replan_attempt["reward_after"] == 4.0
    replan_intermediates = replan_attempt["intermediate_rtls"]
    assert replan_intermediates == [
        str(task_dir / "intermediate_cand0_replan1_step0.sv"),
        str(task_dir / "intermediate_cand0_replan1_step1.sv"),
    ]
    assert Path(replan_intermediates[0]).read_text(encoding="utf-8") == replan_draft
    assert Path(replan_intermediates[1]).read_text(encoding="utf-8") == good_rtl
    task_result = __import__("json").loads((task_dir / "result.json").read_text())
    assert task_result["replanned"] is True
    assert task_result["replan_rounds"] == 1


def test_online_replan_marks_unchanged_workflow_as_not_a_family_switch(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow

    workflow = "def run(spec, runtime):\n    return 'same workflow'\n"
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.side_effect = [
        [GeneratedWorkflow(reasoning="", workflow_code=workflow, metadata={"workflow_family": "datapath_arithmetic"})],
        [GeneratedWorkflow(reasoning="", workflow_code=workflow, metadata={"workflow_family": "datapath_arithmetic"})],
    ]
    runtime = MagicMock()
    runtime.execute_workflow.side_effect = [
        WorkflowResult(
            rtl="module top_module(output [3:0] y); assign y = 4'd0; endmodule",
            success=True,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        ),
        WorkflowResult(
            rtl="module top_module(output [3:0] y); assign y = 4'd1; endmodule",
            success=True,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.2,
            token_usage={},
        ),
    ]
    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            online_replan=True,
            replan_max_rounds=1,
            use_official_aux_verifier=False,
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 1.0},
        {"syntax": 1.0, "sim": 0.5, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.0},
    ])

    sr = runner.run_one(_spec("same-workflow-replan"))

    assert sr.candidates[0]["replanned"] is True
    assert sr.candidates[0]["replan_workflow_changed"] is False
    assert sr.candidates[0]["replan_family_switch"] is False


def test_online_replan_writes_distinct_official_verdict_artifact(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow

    bad_rtl = "module top_module(input a, output y); assign y = ~a; endmodule"
    good_rtl = "module top_module(input a, output y); assign y = a; endmodule"

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            if "assign y = a" in rtl:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="Mismatches: 0 in 2 samples\n")
            return SimpleNamespace(pass_rate=0.5, failed_tests=["mismatch"], error_msg=None, log="Mismatches: 1 in 2 samples\n")

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.side_effect = [
        [GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return 'bad'\n", metadata={})],
        [GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return 'good'\n", metadata={})],
    ]
    runtime = MagicMock()
    runtime.execute_workflow.side_effect = [
        WorkflowResult(bad_rtl, True, [], [], None, 0.1, {}),
        WorkflowResult(good_rtl, True, [], [], None, 0.2, {}),
    ]
    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            online_replan=True,
            replan_max_rounds=1,
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.5, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.0},
        {"syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0},
    ])
    spec = {
        "task_id": "replan-official-artifact",
        "description": "simple replan official artifact",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
        "reference_rtl": None,
        "metadata": {},
    }

    sr = runner.run_one(spec)
    task_dir = tmp_path / "artifacts" / "replan-official-artifact"

    assert sr.pass_at_k[1] is True
    assert (task_dir / "official_verdict_cand0.json").exists()
    assert (task_dir / "official_verdict_cand0_replan1.json").exists()
    assert sr.candidates[0]["official_verdict"]["verdict_path"] == str(
        task_dir / "official_verdict_cand0_replan1.json"
    )


def test_tier_escalation_records_artifacts_and_official_verdict(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow

    bad_rtl = "module top_module(input a, output y); assign y = ~a; endmodule"
    good_rtl = "module top_module(input a, output y); assign y = a; endmodule"

    class FakeSim:
        def __init__(self, simulator="iverilog", *, trace=True):
            self.simulator = simulator

        def run(self, rtl, testbench, timeout_sec=60):
            if "module aux_tb" in testbench:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="AUX_PASS\n")
            if "assign y = a" in rtl:
                return SimpleNamespace(pass_rate=1.0, failed_tests=[], error_msg=None, log="Mismatches: 0 in 2 samples\n")
            return SimpleNamespace(pass_rate=0.0, failed_tests=["mismatch"], error_msg=None, log="Mismatches: 1 in 2 samples\n")

    monkeypatch.setattr("src.eval.runner.SimulatorAgent", FakeSim)
    meta = MagicMock()
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return 'x'\n", metadata={})
    ]
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    runtime = MagicMock()

    def exec_workflow(code, spec, timeout_sec=0, max_calls=None, tier=None):
        rtl = good_rtl if tier == "STANDARD" else bad_rtl
        return WorkflowResult(rtl, True, [], [], None, 0.1, {})

    runtime.execute_workflow.side_effect = exec_workflow
    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            tier_escalate=True,
            tier_escalate_max_steps=1,
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 0.1},
        {"syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
         "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 4.0},
    ])
    spec = {
        "task_id": "escalation-official-artifact",
        "description": "simple escalation official artifact",
        "module_signature": "module top_module(input a, output y); endmodule",
        "testbench": "module tb; initial $display(\"Mismatches: 0 in 2 samples\"); endmodule\n",
        "reference_rtl": None,
        "metadata": {"difficulty": "Easy"},
    }

    sr = runner.run_one(spec)
    task_dir = tmp_path / "artifacts" / "escalation-official-artifact"
    esc = next(c for c in sr.candidates if c.get("from_escalation"))

    assert sr.pass_at_k[1] is True
    assert Path(esc["rtl_artifact"]).read_text(encoding="utf-8") == good_rtl
    assert Path(esc["workflow_artifact"]).exists()
    assert esc["official_verdict"]["verdict_path"] == str(
        task_dir / "official_verdict_cand1_escalation1.json"
    )
    assert (task_dir / "official_verdict_cand1_escalation1.json").exists()


def test_stagnation_can_block_mechanical_replan_without_new_family(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from src.eval.runner import _should_trigger_replan

    wf = SimpleNamespace(
        error="random mismatch for unknown path",
        trace=[],
    )
    should, trigger = _should_trigger_replan(
        {"total": 2.0, "sim": 0.0},
        wf,
        strategy_sketch={"workflow_family": "protocol_handshake", "strategy": {"max_refine_rounds": 2}},
        failure_signature_history=[
            "generic_sim_failure",
            "generic_sim_failure",
            "generic_sim_failure",
        ],
        blocked_families=["boolean_truth_table", "cycle_timing_sequential", "datapath_arithmetic"],
    )
    assert should is False
    assert trigger["reason"] == "replan_exhausted_no_new_family"

    should2, trigger2 = _should_trigger_replan(
        {"total": 2.0, "sim": 0.0},
        wf,
        strategy_sketch={"workflow_family": "protocol_handshake", "strategy": {"max_refine_rounds": 2}},
        failure_signature_history=[
            "generic_sim_failure",
            "generic_sim_failure",
            "generic_sim_failure",
        ],
        blocked_families=["boolean_truth_table", "datapath_arithmetic"],
    )
    assert should2 is True
    assert trigger2["reason"].startswith("family_retry_candidate_available,re")


def test_eval_runner_stops_replan_loop_when_no_family_diversity(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from types import SimpleNamespace

    bad_code = "def run(spec, runtime):\n    return 'module x(); endmodule'\n"
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    # Initial generation + 2 re-plan generations. Replan loop should stop on the 3rd attempt
    # due repeated signature with no new family alternatives.
    meta.generate_workflow.side_effect = [
        [GeneratedWorkflow(reasoning="", workflow_code=bad_code, metadata={})],
        [GeneratedWorkflow(reasoning="", workflow_code=bad_code, metadata={})],
        [GeneratedWorkflow(reasoning="", workflow_code=bad_code, metadata={})],
    ]
    runtime = MagicMock()
    runtime.execute_workflow.return_value = WorkflowResult(
        rtl="module x(); endmodule",
        success=True,
        trace=[SimpleNamespace(tool="verilator", artifacts={"error_msg": "random mismatch"})],
        intermediate_rtls=[],
        error="random mismatch",
        wall_time_sec=0.1,
        token_usage={},
    )
    reward = MagicMock()
    reward.compute.return_value = {
        "total": 2.0,
        "sim": 0.0,
        "syntax": 1.0,
        "synth": 1.0,
        "formal": 0.0,
        "cost_penalty": 0.0,
        "complexity_bonus": 0.0,
    }
    runner = EvalRunner(
        meta,
        runtime,
        reward_computer=reward,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            online_replan=True,
            replan_max_rounds=5,
            strategy_fields="full",
        ),
        artifacts_dir=tmp_path / "artifacts",
    )
    sr = runner.run_one(_spec("stagnation-stop"))

    assert sr.pass_at_k[1] is False
    assert sr.candidates[0]["replan_rounds"] == 2
    assert meta.generate_workflow.call_count == 3


def test_rerank_prefers_formal_proven_among_sim_passing_candidates() -> None:
    from src.eval.runner import _rerank_candidates_for_submission

    candidates = [
        {
            "reward": {"total": 4.1, "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0},
            "formal_proven": False,
            "tokens": {"prompt": 10, "completion": 10},
        },
        {
            "reward": {"total": 4.0, "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 1.0},
            "formal_proven": True,
            "tokens": {"prompt": 20, "completion": 20},
        },
    ]

    ranked = _rerank_candidates_for_submission(candidates)
    assert ranked[0]["formal_proven"] is True
    assert ranked[0]["selected"] is True
    assert ranked[0]["original_candidate_index"] == 1


def test_timeout_candidate_slot_retries_until_real_rtl_result(monkeypatch) -> None:
    import time

    from src.eval.runner import EvalConfig, EvalRunner

    monkeypatch.delenv("RTLSTRATEGIST_CAND_PARALLEL", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "0.2")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "2")

    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow.return_value = [_gen_workflow(code)]

    runtime = MagicMock()
    calls = {"n": 0}

    def _execute(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(2)
        wf = MagicMock()
        wf.success = True
        wf.rtl = "module ok; endmodule"
        wf.trace = []
        wf.intermediate_rtls = []
        wf.error = None
        wf.wall_time_sec = 0.1
        wf.token_usage = {}
        return wf

    runtime.execute_workflow.side_effect = _execute
    reward = MagicMock()
    reward.compute.return_value = {
        "total": 4.0, "syntax": 1.0, "sim": 1.0, "synth": 1.0,
        "formal": 0.0, "cost_penalty": 0.0, "complexity_bonus": 0.0,
    }
    runner = EvalRunner(
        workflow_generator=meta, runtime=runtime, reward_computer=reward,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
        ),
    )

    sr = runner.run_one(_spec("retry-timeout"))

    assert sr.pass_at_k[1] is True
    assert sr.eval_status == "pass"
    assert len(sr.candidates) == 1
    assert sr.candidates[0]["failure_class"] == "pass"
    assert sr.candidates[0]["infra_retries"] == 1
    assert not sr.candidates[0].get("timed_out")
    assert calls["n"] == 2


def test_candidate_total_timeout_is_capped_by_default(monkeypatch) -> None:
    from src.eval.runner import _candidate_timeout_budget

    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "2400")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_SEC", "7200")
    monkeypatch.delenv("RTLSTRATEGIST_ALLOW_LONG_CAND_TIMEOUT", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_MAX_SEC", raising=False)

    cand_timeout, total_timeout = _candidate_timeout_budget(n_candidates=14, n_workers=2)

    assert cand_timeout == 2400
    assert total_timeout == 3600





def test_n_candidates_by_tier_works_without_budget_planner(tmp_path: Path) -> None:
    """Difficulty-adaptive candidate budgets must not require the LLM judge."""
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(
        return_value=[_gen_workflow(code) for _ in range(6)]
    )

    runner = EvalRunner(
        meta, rt,
        config=EvalConfig(
            pass_k=(1, 3, 5),
            n_candidates=2,
            n_candidates_by_tier={"SIMPLE": 2, "STANDARD": 4, "COMPLEX": 6},
        ),
    )
    runner.reward.compute = MagicMock(return_value={
        "total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
        "cost_penalty": 0, "complexity_bonus": 0,
    })
    spec = _spec("hard-task")
    spec["metadata"] = {"difficulty": "Hard"}

    sr = runner.run_one(spec)

    assert meta.generate_workflow.call_args.kwargs["n_candidates"] == 6
    assert sr.tier == "COMPLEX"
    assert sr.complexity == "COMPLEX"
    assert sr.candidate_budget == 6


def test_strategy_planner_controls_candidate_budget_and_is_recorded(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.strategy_sketch import normalize_strategy_sketch

    class DummyPlanner:
        def plan(self, spec):
            return normalize_strategy_sketch({
                "difficulty": {"tier": "COMPLEX", "score": 9, "confidence": 0.9},
                "task_profile": {"design_type": "fsm", "risk_tags": ["state_transition_error"]},
                "strategy": {
                    "workflow_style": "debug_localize_refine",
                    "num_candidates": 12,
                    "max_refine_rounds": 3,
                    "use_simulator": True,
                    "use_localizer": True,
                },
            })

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(
        return_value=[_gen_workflow(code) for _ in range(4)]
    )
    runner = EvalRunner(
        meta, rt,
        config=EvalConfig(
            pass_k=(1, 3),
            n_candidates=1,
            strategy_planner=DummyPlanner(),
        ),
    )
    runner.reward.compute = MagicMock(return_value={
        "total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
        "cost_penalty": 0, "complexity_bonus": 0,
    })

    sr = runner.run_one(_spec("strategy-task"))

    assert sr.candidate_budget == 4
    assert sr.strategy_sketch is not None
    assert sr.strategy_sketch["difficulty"]["tier"] == "COMPLEX"
    assert sr.strategy_sketch["strategy"]["num_candidates"] == 4
    assert sr.strategy_sketch["strategy"]["max_refine_rounds"] == 3
    assert meta.generate_workflow.call_args.kwargs["n_candidates"] == 4
    assert meta.generate_workflow.call_args.kwargs["strategy_sketch"] == sr.strategy_sketch


def test_eval_runner_does_not_swallow_strict_sketch_planner_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    class FailingPlanner:
        usage_total = {"prompt": 0, "completion": 0, "calls": 0}

        def plan(self, spec):
            raise RuntimeError("planner backend failed")

    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "1")
    runner = EvalRunner(
        _make_meta(),
        _make_runtime(tmp_path),
        config=EvalConfig(strategy_planner=FailingPlanner()),
    )

    with pytest.raises(RuntimeError, match="planner backend failed"):
        runner.run_one(_spec("strict-planner-failure"))


def test_candidate_budget_cap_overrides_strategy_execution_budget(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.strategy_sketch import normalize_strategy_sketch

    class DummyPlanner:
        def plan(self, spec):
            return normalize_strategy_sketch({
                "difficulty": {"tier": "COMPLEX", "score": 9, "confidence": 0.9},
                "task_profile": {"design_type": "fsm", "risk_tags": ["state_transition_error"]},
                "strategy": {"num_candidates": 12, "max_refine_rounds": 3},
            })

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(
        return_value=[_gen_workflow("def run(spec, runtime):\n    return ''\n")]
    )
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            candidate_budget_cap=1,
            strategy_planner=DummyPlanner(),
        ),
    )
    runner.reward.compute = MagicMock(return_value={
        "total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
        "cost_penalty": 0, "complexity_bonus": 0,
    })

    sr = runner.run_one(_spec("cfa-fixed-budget"))

    assert sr.candidate_budget == 1
    assert sr.strategy_sketch["strategy"]["num_candidates"] == 4
    assert meta.generate_workflow.call_args.kwargs["n_candidates"] == 1


def test_controlled_cfa_preserves_manifest_resource_values(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.strategy_sketch import normalize_strategy_sketch

    class DummyPlanner:
        def plan(self, spec):
            return normalize_strategy_sketch({
                "difficulty": {"tier": "STANDARD", "score": 6, "confidence": 0.9},
                "strategy": {"num_candidates": 4, "max_refine_rounds": 1},
            })

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(
        return_value=[_gen_workflow("def run(spec, runtime):\n    return ''\n")]
    )
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            candidate_budget_cap=1,
            preserve_strategy_resources=True,
            strategy_planner=DummyPlanner(),
        ),
    )
    runner.reward.compute = MagicMock(return_value={
        "total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
        "cost_penalty": 0, "complexity_bonus": 0,
    })

    sr = runner.run_one(_spec("cfa-preserve-resources"))

    assert sr.strategy_sketch["strategy"]["num_candidates"] == 4
    assert sr.strategy_sketch["strategy"]["max_refine_rounds"] == 1
    assert sr.candidate_budget == 1


def test_complex_high_risk_modifier_raises_budget_without_new_tier(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.strategy_sketch import normalize_strategy_sketch

    class DummyPlanner:
        def plan(self, spec):
            return normalize_strategy_sketch({
                "difficulty": {"tier": "COMPLEX", "score": 9, "confidence": 0.9},
                "task_profile": {
                    "design_type": "arithmetic",
                    "complexity_drivers": ["arithmetic_precision", "multi_module"],
                    "risk_tags": ["width_mismatch", "testbench_strictness"],
                },
                "strategy": {
                    "workflow_style": "decompose_integrate",
                    "num_candidates": 4,
                    "max_refine_rounds": 3,
                    "use_simulator": True,
                },
            })

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(
        return_value=[_gen_workflow(code) for _ in range(6)]
    )
    runner = EvalRunner(
        meta, rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            strategy_planner=DummyPlanner(),
        ),
    )
    runner.reward.compute = MagicMock(return_value={
        "total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
        "cost_penalty": 0, "complexity_bonus": 0,
    })
    spec = _spec("fp-risk")
    spec["description"] = "Implement an FP16 floating point adder with normalization and rounding."

    sr = runner.run_one(spec)

    assert sr.tier == "COMPLEX"
    assert sr.strategy_sketch["difficulty"]["tier"] == "COMPLEX"
    assert sr.candidate_budget == 6
    assert sr.strategy_sketch["strategy"]["num_candidates"] == 6
    assert sr.strategy_sketch["strategy"]["max_refine_rounds"] == 4
    assert meta.generate_workflow.call_args.kwargs["n_candidates"] == 6


def test_strategy_resource_floors_can_boost_eval_budget(monkeypatch) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.meta_agent.strategy_sketch import normalize_strategy_sketch

    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_MIN_CANDIDATES_BY_TIER", "STANDARD=10,COMPLEX=14")
    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_MIN_REFINE_BY_TIER", "STANDARD=3,COMPLEX=5")

    class DummyPlanner:
        def plan(self, spec):
            return normalize_strategy_sketch({
                "difficulty": {"tier": "STANDARD", "score": 6, "confidence": 0.9},
                "strategy": {
                    "workflow_style": "direct_sim_refine",
                    "num_candidates": 4,
                    "max_refine_rounds": 1,
                    "use_simulator": True,
                },
            })

    code = "def run(spec, runtime):\n    return ''\n"
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(reasoning="", workflow_code=code, metadata={})
        for _ in range(10)
    ]

    wf = MagicMock()
    wf.success = False
    wf.rtl = ""
    wf.trace = []
    wf.intermediate_rtls = []
    wf.error = None
    wf.wall_time_sec = 0.0
    wf.token_usage = {}
    runtime = MagicMock()
    runtime.execute_workflow.return_value = wf
    reward = MagicMock()
    reward.compute.return_value = {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                                    "synth": 0.0, "formal": 0.0}

    runner = EvalRunner(
        workflow_generator=meta,
        runtime=runtime,
        reward_computer=reward,
        config=EvalConfig(n_candidates=1, strategy_planner=DummyPlanner()),
    )

    sr = runner.run_one(_spec("boosted"))

    assert sr.candidate_budget == 10
    assert sr.strategy_sketch["strategy"]["num_candidates"] == 10
    assert sr.strategy_sketch["strategy"]["max_refine_rounds"] == 3
    assert meta.generate_workflow.call_args.kwargs["n_candidates"] == 10


def test_strategy_resource_caps_can_reduce_refine_budget(monkeypatch) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.meta_agent.strategy_sketch import normalize_strategy_sketch

    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_MIN_REFINE_BY_TIER", "COMPLEX=3")
    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_MAX_REFINE_BY_TIER", "COMPLEX=1")

    class DummyPlanner:
        def plan(self, spec):
            return normalize_strategy_sketch({
                "difficulty": {"tier": "COMPLEX", "score": 9, "confidence": 0.9},
                "strategy": {
                    "workflow_style": "debug_localize_refine",
                    "num_candidates": 1,
                    "max_refine_rounds": 4,
                    "use_simulator": True,
                },
            })

    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime):\n    return ''\n", metadata={})
    ]

    wf = MagicMock(success=False, rtl="", trace=[], intermediate_rtls=[],
                   error=None, wall_time_sec=0.0, token_usage={})
    runtime = MagicMock()
    runtime.execute_workflow.return_value = wf
    reward = MagicMock()
    reward.compute.return_value = {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                                    "synth": 0.0, "formal": 0.0}

    runner = EvalRunner(
        workflow_generator=meta,
        runtime=runtime,
        reward_computer=reward,
        config=EvalConfig(n_candidates=1, strategy_planner=DummyPlanner()),
    )

    sr = runner.run_one(_spec("capped"))

    assert sr.strategy_sketch["strategy"]["max_refine_rounds"] == 1


def test_summary_records_strategy_planner_usage_and_glm_cost() -> None:
    from src.eval.runner import SpecResult, _build_summary

    s = SpecResult(task_id="p")
    s.intrinsic_difficulty = "Easy"
    s.pass_at_k = {1: True}
    s.candidates = [{
        "reward": {"sim": 1.0},
        "token_usage": {
            "by_model": {
                "gpt-4o-mini": {"prompt": 1_000_000, "completion": 1_000_000, "calls": 2}
            }
        },
    }]
    summary = _build_summary(
        [s],
        {1: 1.0},
        {"gpt-4o-mini": {"prompt": 1_000_000, "completion": 1_000_000, "calls": 2}},
        {"prompt": 0, "completion": 0, "calls": 0},
        {"prompt": 0, "completion": 0, "calls": 0},
        1.0,
        strategy_usage={"prompt": 100, "completion": 20, "calls": 1},
        strategy_model="strategy-sft",
    )

    overall = summary["overall"]
    assert overall["strategy_planner_calls"] == 1
    assert overall["strategy_planner_prompt_tok"] == 100
    assert overall["strategy_planner_completion_tok"] == 20
    assert overall["cost_usd"]["worker"] == 0.75
    assert overall["cost_usd"]["strategy_planner"] == 0
    assert overall["cost_usd"]["total"] == 0.75
    assert summary["by_difficulty"]["Easy"]["cost_usd"]["worker"] == 0.75


def test_strategy_metrics_roll_up_family_and_replan_stats() -> None:
    from src.eval.runner import SpecResult, _build_strategy_metrics

    s = SpecResult(task_id="p")
    s.strategy_sketch = {"workflow_family": "protocol_transaction"}
    s.pass_at_k = {1: True}
    s.replanned = True
    s.replan_rounds = 1
    s.candidates = [{
        "trace_summary": {"total_calls": 3},
        "replan_trigger": {"reason": "family_mismatch_signal"},
        "replan_family_switch": True,
    }]
    m = _build_strategy_metrics([s])
    assert m["overall"]["strategy_sketch_rate"] == 1.0
    assert m["overall"]["replan_rate"] == 1.0
    assert m["overall"]["family_switch_count"] == 1
    fam = m["by_workflow_family"]["protocol_transaction"]
    assert fam["pass_at_1"] == 1.0
    assert fam["avg_tool_calls"] == 3.0


def test_pass_at_k_requires_full_sim(tmp_path: Path) -> None:
    """pass@1 must be sim_pass_rate >= 1.0, not reward.total > 0.

    Regression for bug: early-stop / pass_at_k filling used reward.total > 0,
    so a candidate that compiled + synthesized but failed the testbench
    (e.g. sim=0.5, syntax=1, synth=1, total>0) was counted as pass.
    """
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(code)])

    runner = EvalRunner(meta, rt, config=EvalConfig(pass_k=(1,)))
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 0.5, "synth": 1.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 1.45,
    })
    sr = runner.run_one(_spec())
    assert sr.pass_at_k[1] is False, (
        "candidate with sim_pass_rate=0.5 must not count as pass@1"
    )


def test_early_stop_only_on_full_sim(tmp_path: Path) -> None:
    """early_stop_on_pass must break only on sim>=1.0, not on reward.total>0."""
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(return_value=[
        _gen_workflow(code), _gen_workflow(code), _gen_workflow(code),
    ])

    runner = EvalRunner(
        meta, rt,
        config=EvalConfig(pass_k=(1, 3), n_candidates=3, early_stop_on_pass=True),
    )
    rewards = iter([
        {"total": 1.45, "syntax": 1, "sim": 0.5, "synth": 1, "formal": 0,
         "cost_penalty": 0, "complexity_bonus": 0},
        {"total": 4.0, "syntax": 1, "sim": 1.0, "synth": 1, "formal": 0,
         "cost_penalty": 0, "complexity_bonus": 0},
        {"total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
         "cost_penalty": 0, "complexity_bonus": 0},
    ])
    runner.reward.compute = MagicMock(side_effect=lambda *a, **k: next(rewards))

    sr = runner.run_one(_spec())
    # must NOT have stopped after cand 0 (sim=0.5); should have continued to cand 1 (sim=1.0)
    assert len(sr.candidates) >= 2, (
        f"early_stop should not trigger on sim<1.0; got {len(sr.candidates)} candidates"
    )
    assert sr.pass_at_k[1] is True   # internal search selects the verified second candidate
    assert sr.pass_at_k[3] is True
    assert sr.candidates[0]["reward"]["sim"] == 1.0


def test_candidate_parallelism_preserves_order_and_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RTLSTRATEGIST_CAND_PARALLEL=4: 8 cands run concurrently and all results are kept.

    Verified reranking may move the selected candidate to the front, but each
    candidate keeps its original_candidate_index for artifact joins.
    """
    import threading
    from src.eval.runner import EvalConfig, EvalRunner

    monkeypatch.setenv("RTLSTRATEGIST_CAND_PARALLEL", "4")
    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    n = 8
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(code) for _ in range(n)])

    # Distinct reward per cand keyed by i (use a thread-safe call counter)
    call_count = {"n": 0}
    lock = threading.Lock()
    sim_vals = [0.1 * (i + 1) for i in range(n)]  # 0.1, 0.2, ..., 0.8

    def fake_compute(*args, **kwargs):
        with lock:
            idx = call_count["n"]
            call_count["n"] += 1
        return {
            "syntax": 1.0, "sim": sim_vals[idx], "synth": 1.0, "formal": 0.0,
            "cost_penalty": 0.0, "complexity_bonus": 0.0,
            "total": 1.0 + 2.0 * sim_vals[idx] + 1.0,
        }

    runner = EvalRunner(meta, rt, config=EvalConfig(pass_k=(1,), n_candidates=n))
    runner.reward.compute = MagicMock(side_effect=fake_compute)

    sr = runner.run_one(_spec())
    assert len(sr.candidates) == n
    sims = [c["reward"]["sim"] for c in sr.candidates]
    assert sorted(sims) == sorted(sim_vals)
    assert sorted(c["original_candidate_index"] for c in sr.candidates) == list(range(n))


def test_candidate_parallelism_off_by_default_preserves_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without RTLSTRATEGIST_CAND_PARALLEL set, sequential mode is kept and early_stop
    still triggers on first sim>=1.0."""
    from src.eval.runner import EvalConfig, EvalRunner

    monkeypatch.delenv("RTLSTRATEGIST_CAND_PARALLEL", raising=False)
    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    code = "def run(spec, runtime):\n    return ''\n"
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(code) for _ in range(5)])

    rewards = iter([
        {"total": 1.5, "syntax": 1, "sim": 0.5, "synth": 0, "formal": 0,
         "cost_penalty": 0, "complexity_bonus": 0},
        {"total": 4.0, "syntax": 1, "sim": 1.0, "synth": 1, "formal": 0,
         "cost_penalty": 0, "complexity_bonus": 0},  # early stop here
        {"total": 0.0, "syntax": 0, "sim": 0, "synth": 0, "formal": 0,
         "cost_penalty": 0, "complexity_bonus": 0},
    ])
    runner = EvalRunner(
        meta, rt,
        config=EvalConfig(pass_k=(1,), n_candidates=5, early_stop_on_pass=True),
    )
    runner.reward.compute = MagicMock(side_effect=lambda *a, **k: next(rewards))

    sr = runner.run_one(_spec())
    # Only first two should have been processed (early stop after cand1 sim=1.0)
    assert len(sr.candidates) == 2
    assert sr.pass_at_k[1] is True
    assert sr.candidates[0]["reward"]["sim"] == 1.0


def test_eval_run_cli_exposes_official_aux_verifier_controls(monkeypatch, tmp_path: Path) -> None:
    import importlib.util
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_run.py"
    spec = importlib.util.spec_from_file_location("eval_run_cli", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    captured = {}

    class FakeRuntime:
        def __init__(self, llm_config, **kwargs):
            captured["stub_unused_workers"] = kwargs["stub_unused_workers"]

    class FakeMeta:
        def __init__(self, **kwargs):
            pass

    class FakeRunner:
        def __init__(self, meta, runtime, *, config, trace_logger=None, artifacts_dir=None):
            captured["config"] = config
            captured["artifacts_dir"] = artifacts_dir

        def run(self, specs, output_path=None):
            captured["specs"] = specs
            captured["output_path"] = output_path
            return {"n_specs": len(specs), "pass_at_k": {"1": 0.0}, "wall_time_sec": 0.0}

    monkeypatch.setattr(mod.BenchmarkLoader, "load", lambda *a, **k: [_spec("cli")])
    monkeypatch.setattr(
        mod,
        "patch_openai_usage_capture",
        lambda: captured.__setitem__(
            "usage_capture_calls", captured.get("usage_capture_calls", 0) + 1
        ),
    )
    monkeypatch.setattr(mod, "WorkflowRuntime", FakeRuntime)
    monkeypatch.setattr(mod, "WorkflowRealizer", FakeMeta)
    monkeypatch.setattr(mod, "EvalRunner", FakeRunner)
    monkeypatch.setattr(sys, "argv", [
        "eval_run.py",
        "--policy", "dummy",
        "--benchmark", "cvdp",
        "--output", str(tmp_path / "out.json"),
        "--official-simulator", "iverilog",
        "--aux-simulator", "iverilog",
        "--official-timeout-sec", "321",
        "--aux-timeout-sec", "123",
        "--official-repair-top-k", "2",
        "--official-repair-rounds", "3",
        "--run-aux-formal",
        "--aux-formal-depth", "9",
        "--aux-formal-timeout-sec", "44",
    ])

    mod.main()

    cfg = captured["config"]
    assert cfg.use_official_aux_verifier is True
    assert cfg.official_simulator == "iverilog"
    assert cfg.aux_simulator == "iverilog"
    assert cfg.official_timeout_sec == 321
    assert cfg.aux_timeout_sec == 123
    assert cfg.official_repair_top_k == 2
    assert cfg.official_repair_rounds == 3
    assert cfg.run_aux_formal is True
    assert cfg.aux_formal_depth == 9
    assert cfg.aux_formal_timeout_sec == 44
    assert captured["stub_unused_workers"] is False
    assert captured["usage_capture_calls"] == 1


def test_eval_run_family_intervention_replaces_only_family() -> None:
    import importlib.util
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_run.py"
    spec = importlib.util.spec_from_file_location("eval_run_family_intervention", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    original = heuristic_strategy_sketch(_spec("family"))

    class FakePlanner:
        model = "strategy-sft"
        usage_total = {"prompt": 1, "completion": 2, "calls": 1}

        def plan(self, _spec):
            return original

    wrapped = mod.FamilyInterventionPlanner(
        FakePlanner(),
        {"family": {
            "correct_family": "fsm_state_table",
            "wrong_family": "protocol_transaction",
        }},
        "predeclared_wrong",
    )

    changed = wrapped.plan(_spec("family"))
    expected = original.to_dict()
    expected["workflow_family"] = "protocol_transaction"
    assert changed.to_dict() == expected
    assert wrapped.model == "strategy-sft"
    assert wrapped.usage_total == {"prompt": 1, "completion": 2, "calls": 1}


def test_eval_run_no_planner_mode_reaches_realizer_without_strategy_planner(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import importlib.util
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_run.py"
    spec = importlib.util.spec_from_file_location("eval_run_no_planner", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    captured = {}

    class FakeRuntime:
        def __init__(self, llm_config, **kwargs):
            pass

    class FakeMeta:
        def __init__(self, **kwargs):
            captured["meta_kwargs"] = kwargs

    class FakeRunner:
        def __init__(self, meta, runtime, *, config, trace_logger=None, artifacts_dir=None):
            captured["strategy_planner"] = config.strategy_planner

        def run(self, specs, output_path=None):
            return {"n_specs": len(specs), "pass_at_k": {"1": 0.0}, "wall_time_sec": 0.0}

    monkeypatch.setattr(mod.BenchmarkLoader, "load", lambda *a, **k: [_spec("cli")])
    monkeypatch.setattr(mod, "WorkflowRuntime", FakeRuntime)
    monkeypatch.setattr(mod, "WorkflowRealizer", FakeMeta)
    monkeypatch.setattr(mod, "EvalRunner", FakeRunner)
    monkeypatch.setattr(sys, "argv", [
        "eval_run.py",
        "--policy", "dummy",
        "--benchmark", "cvdp",
        "--output", str(tmp_path / "out.json"),
        "--realization-mode", "no_planner",
        "--strategy-mode", "off",
    ])

    mod.main()

    assert captured["meta_kwargs"]["realization_mode"] == "no_planner"
    assert captured["strategy_planner"] is None




def test_eval_runner_logs_to_trace_logger(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.eval.trace_logger import TraceLogger

    rt = _make_runtime(tmp_path)
    fake_result = WorkflowResult(
        rtl="m", success=True, trace=[], intermediate_rtls=["r1"],
        error=None, wall_time_sec=0.1,
        token_usage={"prompt": 0, "completion": 0},
    )
    rt.execute_workflow = MagicMock(return_value=fake_result)
    meta = _make_meta()
    meta.generate_workflow = MagicMock(return_value=[_gen_workflow(
        "def run(spec, runtime):\n    return 'm'\n"
    )])

    tl = TraceLogger(tmp_path / "tlog")
    runner = EvalRunner(meta, rt, config=EvalConfig(), trace_logger=tl)
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0, "sim": 0.0, "synth": 0.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 1.0,
    })
    runner.run([_spec()])
    assert (tmp_path / "tlog" / "trace.jsonl").exists()


def test_paper_protocol_is_fail_closed_for_programmatic_callers(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    rt = _make_runtime(tmp_path)
    meta = _make_meta()
    meta.model_path = "dummy"
    meta.realization_mode = "typed"
    valid = dict(
        paper_protocol=True,
        pass_k=(1,),
        strategy_planner=object(),
        online_replan=True,
        replan_max_rounds=1,
        replan_feedback_mode="evidence",
        oracle_isolation=True,
        golden_tb_feedback=False,
        use_official_aux_verifier=False,
        official_repair_top_k=0,
        run_aux_formal=False,
        budget_planner=None,
        tier_escalate=False,
        preserve_strategy_resources=True,
        n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
        candidate_budget_cap=None,
        max_workflow_calls=None,
    )
    EvalRunner(meta, rt, config=EvalConfig(**valid))

    invalid = dict(valid)
    invalid["golden_tb_feedback"] = True
    with pytest.raises(ValueError, match="golden-testbench"):
        EvalRunner(meta, rt, config=EvalConfig(**invalid))
    invalid = dict(valid, preserve_strategy_resources=False)
    with pytest.raises(ValueError, match="resources must be preserved"):
        EvalRunner(meta, rt, config=EvalConfig(**invalid))


def test_paper_protocol_never_uses_hidden_sandbox_fallback(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch

    spec = _spec("paper-sandbox")
    spec["testbench"] = None
    spec["metadata"] = {
        "difficulty": "SIMPLE",
        "reporting_family": "Boolean",
        "risk_vector": {
            "width": 1.0,
            "signedness": 0.0,
            "overflow": 0.0,
            "special": 0.0,
            "combinational": 1.0,
            "state": 0.0,
            "timing": 0.0,
            "protocol": 0.0,
            "storage": 0.0,
            "reset": 0.0,
        },
    }
    sketch = heuristic_strategy_sketch(spec)
    sketch.strategy.num_candidates = 1

    planner = MagicMock()
    planner.plan.return_value = sketch
    planner.usage_total = {"prompt": 1, "completion": 1, "calls": 1}
    meta = _make_meta()
    meta.model_path = "dummy"
    meta.realization_mode = "typed"
    meta.generate_workflow.return_value = [_gen_workflow(
        "def run(spec, runtime):\n    return 'module TopModule; endmodule'\n"
    )]
    rt = _make_runtime(tmp_path)
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="module TopModule; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.01,
        token_usage={"prompt": 1, "completion": 1, "calls": 1},
    ))
    runner = EvalRunner(meta, rt, config=EvalConfig(
        paper_protocol=True,
        pass_k=(1,),
        strategy_planner=planner,
        online_replan=True,
        replan_max_rounds=1,
        oracle_isolation=True,
        golden_tb_feedback=False,
        use_official_aux_verifier=False,
        official_repair_top_k=0,
        run_aux_formal=False,
        preserve_strategy_resources=True,
        n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
        max_workflow_calls=None,
    ))
    runner.run_one(spec)
    assert rt.execute_workflow.call_args.kwargs["sandbox_fallback"] is False


def test_rerank_prefers_non_empty_gate_ok_rtl_over_empty_on_zero_reward() -> None:
    from src.eval.runner import _rerank_candidates_for_submission

    empty_zero = {
        "reward": {"sim": 0.0, "syntax": 0.0, "synth": 0.0, "formal": 0.0, "total": 0.0},
        "rtl_gate": {"ok": False},
        "rtl_preview": "",
        "token_usage": {"total": 0},
        "wall_time_sec": 0.0,
        "original_candidate_index": 1,
    }
    valid_zero_total = {
        "reward": {"sim": 0.0, "syntax": 0.0, "synth": 0.0, "formal": 0.0, "total": 0.0},
        "rtl_gate": {"ok": True},
        "rtl_preview": "module TopModule(input a, output y); assign y = a; endmodule",
        "token_usage": {"total": 5000},
        "wall_time_sec": 600.0,
        "original_candidate_index": 0,
    }
    ranked = _rerank_candidates_for_submission([empty_zero, valid_zero_total])
    assert ranked[0]["original_candidate_index"] == 0
    assert ranked[0]["selected"] is True


def test_runner_preserves_partial_sim_and_disables_infra_retry_after_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "100")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "2")

    valid_rtl = "module TopModule(input a, output y); assign y = a; endmodule"
    spec = {
        "task_id": "t_partial",
        "description": "d",
        "module_signature": "module TopModule(input a, output y);",
        "testbench": "module tb; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }

    # Case 1: Late APITimeoutError after compiling RTL + partial sim 0.95 -> keep partial sim & do NOT retry infra
    rt = _make_runtime(tmp_path / "late")
    meta = _make_meta()
    meta.generate_workflow.return_value = [
        _gen_workflow("def run(spec, runtime):\n    return ''\n"),
        _gen_workflow("def run(spec, runtime):\n    return ''\n"),
    ]
    partial_trace = [
        ToolCall(
            "verilator",
            {"rtl_step": 0},
            "",
            "",
            0,
            1.0,
            artifacts={"pass_rate": 0.95},
        )
    ]
    call_count = {"n": 0}

    def fake_exec(*args, **kwargs):
        call_count["n"] += 1
        return WorkflowResult(
            rtl=valid_rtl,
            success=False,
            trace=partial_trace,
            intermediate_rtls=[valid_rtl],
            error="APITimeoutError: Request timed out.",
            wall_time_sec=95.0,
            token_usage={"prompt": 100, "completion": 200, "calls": 1},
        )

    rt.execute_workflow = MagicMock(side_effect=fake_exec)
    runner = EvalRunner(
        meta,
        rt,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=2,
            n_candidates_by_tier={"SIMPLE": 2, "STANDARD": 2, "COMPLEX": 2},
            oracle_isolation=True,
            online_replan=False,
        ),
        artifacts_dir=tmp_path / "late_art",
    )
    sr = runner.run_one(spec)
    assert call_count["n"] == 2  # Both candidates ran once; zero starvation retries
    assert sr.candidates[0]["reward"]["sim"] == pytest.approx(0.95)
    assert sr.candidates[0]["reward"]["syntax"] == pytest.approx(1.0)
    assert sr.candidates[0]["infra_retryable"] is False
    assert (tmp_path / "late_art" / "t_partial" / "final_selected_rtl.sv").read_text(encoding="utf-8") == valid_rtl

    # Case 2: Zero-progress immediate APIConnectionError still sets infra_retryable=True
    rt2 = _make_runtime(tmp_path / "early")
    meta2 = _make_meta()
    meta2.generate_workflow.return_value = [_gen_workflow("def run(spec, runtime):\n    return ''\n")]
    rt2.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="",
        success=False,
        trace=[],
        intermediate_rtls=[],
        error="APIConnectionError: connection refused",
        wall_time_sec=1.0,
        token_usage={},
    ))
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "0")
    runner2 = EvalRunner(
        meta2,
        rt2,
        config=EvalConfig(
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            oracle_isolation=True,
            online_replan=False,
        ),
        artifacts_dir=tmp_path / "early_art",
    )
    sr2 = runner2.run_one(spec)
    assert sr2.candidates[0]["infra_retryable"] is True


def test_custom_profile_allows_remote_planner_credentials_with_local_worker(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    def make_valid_meta():
        meta = _make_meta()
        meta.model_path = "reference-realizer"
        meta.base_url = "https://api.openai.com/v1"
        meta.realization_mode = "typed"
        meta.require_validated_response = True
        return meta

    def make_worker(api_key: str | None = None):
        with patch("src.workers.designer.OpenAI"), \
             patch("src.workers.sva_writer.OpenAI"), \
             patch("src.workers.waveform_localizer.OpenAI"), \
             patch("src.workers.planner.OpenAI"):
            from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime
            return WorkflowRuntime(
                LLMConfig(
                    backend="openai",
                    model="Qwen/Qwen2.5-Coder-14B-Instruct",
                    base_url="http://127.0.0.1:8000/v1",
                    api_key=api_key,
                ),
                workdir=tmp_path,
            )

    def make_cfg(planner):
        return EvalConfig(
            paper_protocol=True,
            paper_model_profile="custom",
            pass_k=(1,),
            strategy_planner=planner,
            online_replan=True,
            replan_max_rounds=1,
            replan_feedback_mode="evidence",
            oracle_isolation=True,
            golden_tb_feedback=False,
            use_official_aux_verifier=False,
            official_repair_top_k=0,
            run_aux_formal=False,
            preserve_strategy_resources=True,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
            max_workflow_calls=None,
        )

    # Case (a): Custom profile supports remote realizer + local loopback worker with remote or local planner
    remote_planner = MagicMock(
        model="reference-realizer",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
    )
    EvalRunner(make_valid_meta(), make_worker(api_key=None), config=make_cfg(remote_planner))

    loopback_planner = MagicMock(
        model="rtlstrategist-planner",
        base_url="http://127.0.0.1:18814/v1",
        api_key="EMPTY",
    )
    EvalRunner(make_valid_meta(), make_worker(api_key=None), config=make_cfg(loopback_planner))

    # Case (b): Custom profile rejects empty worker or planner model
    bad_worker = make_worker(api_key=None)
    bad_worker.llm_config.model = ""
    with pytest.raises(ValueError, match="custom paper model profile requires"):
        EvalRunner(make_valid_meta(), bad_worker, config=make_cfg(remote_planner))

    # Case (c): Same-backbone profile rejects mismatched worker and realizer models
    same_cfg = make_cfg(remote_planner)
    same_cfg.paper_model_profile = "same-backbone"
    with pytest.raises(ValueError, match="same backbone"):
        EvalRunner(make_valid_meta(), make_worker(api_key=None), config=same_cfg)


def test_paper_protocol_reserves_replan_budget_and_preserves_incumbent_without_extra_repairs(
    tmp_path: Path,
) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_spec import workflow_spec_from_sketch

    spec = _spec("paper-replan-budget")
    spec["description"] = "Design a synchronous counter with active-high reset."
    spec["module_signature"] = "module TopModule(input clk, input rst, output reg [3:0] q);"
    spec["metadata"] = {
        "difficulty": "STANDARD",
        "reporting_family": "cycle_timing_sequential",
        "risk_vector": {
            "width": 0.0, "signedness": 0.0, "overflow": 0.0, "special": 0.0,
            "combinational": 0.0, "state": 1.0, "timing": 1.0,
            "protocol": 0.0, "storage": 0.0, "reset": 1.0,
        },
    }
    sketch = heuristic_strategy_sketch(spec)
    sketch.difficulty.tier = "STANDARD"
    sketch.strategy.num_candidates = 2
    sketch.strategy.max_refine_rounds = 3
    sketch.strategy.use_localizer = False
    sketch.strategy.workflow_style = "direct_sim_refine"
    wf_spec = workflow_spec_from_sketch(sketch.to_dict(), typed_evidence=True).to_dict()

    planner = MagicMock()
    planner.plan.return_value = sketch
    planner.revise.return_value = {
        "strategy_delta": {"strategy": {"workflow_style": "debug_localize_refine", "use_localizer": True}}
    }
    planner.usage_total = {"prompt": 10, "completion": 5, "calls": 1}

    meta = _make_meta()
    meta.model_path = "dummy"
    meta.realization_mode = "typed"
    from src.meta_agent.workflow_types import GeneratedWorkflow
    meta.generate_workflow.side_effect = [
        [
            GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime): return 'rtl0'", metadata={"workflow_spec": wf_spec}),
            GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime): return 'rtl1'", metadata={"workflow_spec": wf_spec}),
        ],
        [
            GeneratedWorkflow(reasoning="", workflow_code="def run(spec, runtime): return 'replan'", metadata={"workflow_spec": wf_spec}),
        ],
    ]

    exec_calls = []

    def fake_exec(workflow_code, execution_spec, **kwargs):
        exec_calls.append({
            "cand": kwargs.get("eval_candidate_index"),
            "replan": kwargs.get("eval_replan_round"),
            "incumbent": execution_spec.get("_public_incumbent_rtl"),
            "remaining_repairs": execution_spec.get("_remaining_repairs"),
        })
        if len(exec_calls) == 1:
            return WorkflowResult(
                rtl="cand0_incumbent_rtl",
                success=False,
                trace=[ToolCall("verilator", {"rtl_step": 0}, "", "", 0, 0.1,
                                artifacts={"pass_rate": 0.9, "failed_tests": ["PublicTB public sample=1 time=5"], "error_msg": None})],
                intermediate_rtls=["cand0_incumbent_rtl"],
                error=None,
                wall_time_sec=0.1,
                token_usage={"prompt": 10, "completion": 10, "calls": 3, "refinement_calls": 2},
            )
        if len(exec_calls) == 2:
            return WorkflowResult(
                rtl="cand0_replan_rtl",
                success=False,
                trace=[ToolCall("verilator", {"rtl_step": 0}, "", "", 0, 0.1,
                                artifacts={"pass_rate": 0.95, "failed_tests": ["PublicTB public sample=1 time=5"], "error_msg": None})],
                intermediate_rtls=["cand0_replan_rtl"],
                error=None,
                wall_time_sec=0.1,
                token_usage={"prompt": 10, "completion": 10, "calls": 1, "refinement_calls": 1},
            )
        return WorkflowResult(
            rtl="cand1_rtl",
            success=False,
            trace=[ToolCall("verilator", {"rtl_step": 0}, "", "", 0, 0.1,
                            artifacts={"pass_rate": 0.8, "failed_tests": ["PublicTB public sample=1 time=5"], "error_msg": None})],
            intermediate_rtls=["cand1_rtl"],
            error=None,
            wall_time_sec=0.1,
            token_usage={"prompt": 10, "completion": 10, "calls": 4, "refinement_calls": 3},
        )

    rt = _make_runtime(tmp_path)
    rt.execute_workflow = MagicMock(side_effect=fake_exec)
    runner = EvalRunner(meta, rt, config=EvalConfig(
        paper_protocol=True,
        pass_k=(1,),
        strategy_planner=planner,
        online_replan=True,
        replan_max_rounds=1,
        oracle_isolation=True,
        golden_tb_feedback=False,
        use_official_aux_verifier=False,
        official_repair_top_k=0,
        run_aux_formal=False,
        preserve_strategy_resources=True,
        n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
        max_workflow_calls=None,
    ))
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.9, "synth": 1.0, "formal": 0.0, "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.9},
        {"syntax": 1.0, "sim": 0.95, "synth": 1.0, "formal": 0.0, "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 3.0},
        {"syntax": 1.0, "sim": 0.8, "synth": 1.0, "formal": 0.0, "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 2.6},
    ])
    sr = runner.run_one(spec)

    # Initial cand0 reserves 1 repair round (3 -> 2), so remaining=1 allows outer replan on cand0
    assert exec_calls[0]["remaining_repairs"] == 2
    assert exec_calls[1]["incumbent"] == "cand0_incumbent_rtl"
    assert exec_calls[1]["remaining_repairs"] == 1
    # Once outer replan has started, cand1 gets the full internal budget (no extra reservation)
    assert exec_calls[2]["remaining_repairs"] is None
    assert sr.candidates[0]["replanned"] is True
    assert sr.candidates[0]["replan_rounds"] == 1
    assert sr.candidates[1]["replanned"] is False
    # In paper mode, cycle_timing on cycle_timing_sequential must NOT inject bogus protocol_transaction switch
    rev_state = planner.revise.call_args.args[2]
    assert rev_state["suggested_family_switch"] is None
    assert "cycle_timing_sequential" not in rev_state["do_not_repeat"]


def test_paper_protocol_no_bogus_family_switch_on_arst_srst_or_generic_sim() -> None:
    from types import SimpleNamespace
    from src.eval.runner import _should_trigger_replan

    wf_reset = SimpleNamespace(
        error=None,
        rtl="module TopModule; endmodule",
        intermediate_rtls=["module TopModule; endmodule"],
        trace=[SimpleNamespace(tool="verilator", inputs={"rtl_step": 0}, artifacts={
            "failed_tests": ["PublicTB public sample=1 time=5 port=srst expected=0 actual=1 clk=1 arst=1"],
            "error_msg": None,
        })],
    )
    should, trig = _should_trigger_replan(
        {"sim": 0.995}, wf_reset,
        {"workflow_family": "cycle_timing_sequential", "strategy": {"max_refine_rounds": 2}},
        blocked_families=["cycle_timing_sequential"],
        allow_alt_fallback=False,
    )
    assert should is True
    assert trig["failure_signature"] == "cycle_timing"
    assert trig["suggested_family_switch"] is None
    assert "cycle_timing_sequential" not in trig["do_not_repeat"]

    wf_arith = SimpleNamespace(
        error=None,
        rtl="module TopModule; endmodule",
        intermediate_rtls=["module TopModule; endmodule"],
        trace=[SimpleNamespace(tool="verilator", inputs={"rtl_step": 0}, artifacts={
            "failed_tests": ["PublicTB public sample=5 time=25 port=result expected=6b2e actual=7a1f"],
            "error_msg": None,
        })],
    )
    should2, trig2 = _should_trigger_replan(
        {"sim": 0.30}, wf_arith,
        {"workflow_family": "datapath_arithmetic", "strategy": {"max_refine_rounds": 3}},
        blocked_families=["datapath_arithmetic"],
        allow_alt_fallback=False,
    )
    assert should2 is True
    assert trig2["suggested_family_switch"] is None
    assert "datapath_arithmetic" not in trig2["do_not_repeat"]


def test_same_backbone_allows_remote_teacher_planner_and_published_tb(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner

    meta = _make_meta()
    meta.model_path = "gpt-4o-mini"
    meta.base_url = "https://api.openai.com/v1"
    meta.realization_mode = "typed"
    meta.require_validated_response = True

    with patch("src.workers.designer.OpenAI"),          patch("src.workers.sva_writer.OpenAI"),          patch("src.workers.waveform_localizer.OpenAI"),          patch("src.workers.planner.OpenAI"):
        from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime
        worker = WorkflowRuntime(
            LLMConfig(
                backend="openai",
                model="gpt-4o-mini",
                base_url="https://api.openai.com/v1",
                api_key="sk-test",
            ),
            workdir=tmp_path,
        )

    remote_planner = MagicMock(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
    )
    pub_dir = tmp_path / "published_tb"
    pub_dir.mkdir()
    runner = EvalRunner(
        meta,
        worker,
        config=EvalConfig(
            paper_protocol=True,
            paper_model_profile="same-backbone",
            published_testbench_dir=pub_dir,
            pass_k=(1,),
            strategy_planner=remote_planner,
            online_replan=True,
            replan_max_rounds=1,
            replan_feedback_mode="evidence",
            oracle_isolation=True,
            golden_tb_feedback=False,
            use_official_aux_verifier=False,
            official_repair_top_k=0,
            run_aux_formal=False,
            preserve_strategy_resources=True,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
            max_workflow_calls=None,
        ),
    )
    assert runner.config.paper_model_profile == "same-backbone"
    assert runner.config.published_testbench_dir == pub_dir


def test_eval_run_same_backbone_remote_teacher_planner_preserves_env_key(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import importlib.util
    import os
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_run.py"
    spec = importlib.util.spec_from_file_location("eval_run_same_backbone_ds", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    captured = {}

    class FakeRuntime:
        def __init__(self, llm_config, **kwargs):
            captured["llm_config"] = llm_config

    class FakeMeta:
        def __init__(self, **kwargs):
            captured["meta_kwargs"] = kwargs

    class FakePlanner:
        def __init__(self, **kwargs):
            captured["planner_kwargs"] = kwargs

    class FakeRunner:
        def __init__(self, meta, runtime, *, config, trace_logger=None, artifacts_dir=None):
            captured["runner_config"] = config
            captured["env_key_inside_runner"] = os.environ.get("OPENAI_API_KEY")

        def run(self, specs, output_path=None):
            return {"n_specs": len(specs), "pass_at_k": {"1": 0.0}, "wall_time_sec": 0.0}

    monkeypatch.setattr(mod.BenchmarkLoader, "load", lambda *a, **k: [_spec("cli_ws2")])
    monkeypatch.setattr(mod, "WorkflowRuntime", FakeRuntime)
    monkeypatch.setattr(mod, "WorkflowRealizer", FakeMeta)
    monkeypatch.setattr(mod, "SketchPlanner", FakePlanner)
    monkeypatch.setattr(mod, "EvalRunner", FakeRunner)
    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "")
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test")
    monkeypatch.setattr(sys, "argv", [
        "eval_run.py",
        "--paper-protocol",
        "--paper-model-profile", "same-backbone",
        "--strategy-mode", "teacher",
        "--benchmark", "verilogeval-v2-ext",
        "--output", str(tmp_path / "out.json"),
        "--policy", "gpt-4o-mini",
        "--vllm-base-url", "https://api.openai.com/v1",
        "--workflow-realizer-api-key-env", "OPENAI_API_KEY",
        "--worker-model", "gpt-4o-mini",
        "--worker-base-url", "https://api.openai.com/v1",
        "--worker-api-key-env", "OPENAI_API_KEY",
        "--worker-max-tokens", "10240",
        "--worker-temperature", "0.2",
        "--strategy-model", "gpt-4o-mini",
        "--strategy-base-url", "https://api.openai.com/v1",
        "--strategy-api-key-env", "OPENAI_API_KEY",
    ])

    mod.main()

    assert captured["meta_kwargs"]["api_key"] == "sk-secret-test"
    assert captured["meta_kwargs"]["require_validated_response"] is True
    assert captured["llm_config"].backend == "openai"
    assert captured["llm_config"].model == "gpt-4o-mini"
    assert captured["llm_config"].base_url == "https://api.openai.com/v1"
    assert captured["llm_config"].api_key == "sk-secret-test"
    assert captured["llm_config"].max_tokens == 10240
    assert captured["planner_kwargs"]["mode"] == "teacher"
    assert captured["planner_kwargs"]["model"] == "gpt-4o-mini"
    assert captured["planner_kwargs"]["base_url"] == "https://api.openai.com/v1"
    assert captured["planner_kwargs"]["api_key"] == "sk-secret-test"
    assert captured["env_key_inside_runner"] == "sk-secret-test"
    assert os.environ.get("OPENAI_API_KEY") == "sk-secret-test"


def test_published_tb_run_reports_reference_isolated_not_oracle_isolated(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_spec import workflow_spec_from_sketch
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    ref_rtl = "module RefModule(input a, output y); assign y = ~a; endmodule\n"
    cand_rtl = "module TopModule(input a, output y); assign y = ~a; endmodule\n"
    tb_src = (
        "module tb;\n"
        "  reg a = 0;\n"
        "  wire y_ref, y_dut;\n"
        "  typedef struct packed { int clocks; } stats;\n"
        "  stats stats1;\n"
        "  int n_errors = 0;\n"
        "  RefModule ref1(.a(a), .y(y_ref));\n"
        "  TopModule dut1(.a(a), .y(y_dut));\n"
        "  wire tb_match = y_ref === y_dut;\n"
        "  initial begin\n"
        "    stats1.clocks = 1;\n"
        "    #1;\n"
        "    if (!tb_match) begin n_errors++; end\n"
        "    $display(\"Mismatches: %0d in %0d samples\", n_errors, stats1.clocks);\n"
        "    $finish;\n"
        "  end\n"
        "endmodule\n"
    )
    pub_dir = tmp_path / "pub"
    pub_dir.mkdir()
    (pub_dir / "pub_honest_test.sv").write_text(tb_src, encoding="utf-8")
    (pub_dir / "pub_honest_ref.sv").write_text(ref_rtl, encoding="utf-8")

    spec = {
        "task_id": "pub_honest",
        "description": "Invert a.",
        "module_signature": "module TopModule(input a, output y);",
        "testbench": tb_src,
        "reference_rtl": ref_rtl,
        "metadata": {
            "difficulty": "SIMPLE",
            "reporting_family": "boolean_truth_table",
            "risk_vector": {
                "width": 1.0,
                "signedness": 0.0,
                "overflow": 0.0,
                "special": 0.0,
                "combinational": 1.0,
                "state": 0.0,
                "timing": 0.0,
                "protocol": 0.0,
                "storage": 0.0,
                "reset": 0.0,
            },
        },
    }
    sketch = heuristic_strategy_sketch(spec)
    sketch.strategy.num_candidates = 1
    wf_spec = workflow_spec_from_sketch(sketch.to_dict(), typed_evidence=True).to_dict()

    planner = MagicMock(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        usage_total={"prompt": 10, "completion": 5, "calls": 1},
    )
    planner.plan.return_value = sketch

    meta = _make_meta()
    meta.model_path = "gpt-4o-mini"
    meta.base_url = "https://api.openai.com/v1"
    meta.realization_mode = "typed"
    meta.require_validated_response = False
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(reasoning="", workflow_code="def run(): pass", metadata={"workflow_spec": wf_spec})
    ]

    runtime = MagicMock()
    runtime.llm_config = MagicMock(model="gpt-4o-mini", base_url="https://api.openai.com/v1")
    runtime.token_usage = {
        "prompt": 10,
        "completion": 5,
        "calls": 1,
        "by_model": {"gpt-4o-mini": {"prompt": 10, "completion": 5, "calls": 1}},
    }
    runtime.execute_workflow.return_value = WorkflowResult(
        cand_rtl, True, [], [cand_rtl], None, 0.1, {"prompt": 10, "completion": 5, "calls": 1}
    )

    art_dir = tmp_path / "artifacts"
    out_path = tmp_path / "summary.json"
    runner = EvalRunner(
        meta,
        runtime,
        config=EvalConfig(
            paper_protocol=True,
            paper_model_profile="same-backbone",
            pass_k=(1,),
            n_candidates=1,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
            published_testbench_dir=pub_dir,
            strategy_planner=planner,
            online_replan=True,
            replan_max_rounds=1,
            replan_feedback_mode="evidence",
            preserve_strategy_resources=True,
            oracle_isolation=True,
            golden_tb_feedback=False,
            official_repair_top_k=0,
            use_official_aux_verifier=False,
            run_aux_formal=False,
            official_simulator="iverilog",
            aux_simulator="iverilog",
        ),
        artifacts_dir=art_dir,
    )
    with patch("src.eval.runner.run_sealed_official_judge", return_value={"passed": True}):
        summary = runner.run([spec], output_path=out_path)

    result_json = json.loads((art_dir / "pub_honest" / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((art_dir / "pub_honest" / "training_artifacts_manifest.json").read_text(encoding="utf-8"))
    assert result_json["oracle_isolated"] is False
    assert result_json["reference_isolated"] is True
    assert result_json["public_tb_feedback_enabled"] is True
    assert result_json["golden_tb_feedback_enabled"] is True
    assert result_json["artifact_schema"] == "reference_isolated_public_tb_v1"
    assert manifest["schema"] == "reference_isolated_public_tb_v1"
    assert summary["protocol"]["oracle_isolation"] is False
    assert summary["protocol"]["reference_isolation"] is True
    assert summary["protocol"]["golden_tb_feedback"] is True
    assert summary["protocol"]["public_tb_feedback"] is True
    assert summary["per_spec"][0]["oracle_isolated"] is False
    assert summary["per_spec"][0]["public_tb_feedback_enabled"] is True


def test_min_refine_rounds_and_zero_budget_replan_rounds_controls(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_spec import workflow_spec_from_sketch
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    cand_rtl = "module TopModule(input a, output y); assign y = a; endmodule\n"
    spec = {"task_id": "t_floor", "description": "buffer", "module_signature": "module TopModule(input a, output y);", "testbench": "tb", "reference_rtl": None, "metadata": {}}

    # Case 1: min_refine_rounds=2 upgrades direct/0 before generation and records protocol metadata.
    sketch_zero = heuristic_strategy_sketch(spec)
    sketch_zero.strategy.workflow_style = "direct"
    sketch_zero.strategy.max_refine_rounds = 0
    sketch_zero.strategy.num_candidates = 1
    planner = MagicMock()
    planner.plan.return_value = sketch_zero
    planner.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta = _make_meta()
    seen_sketches = []

    def _gen(_spec, **kw):
        seen_sketches.append(kw["strategy_sketch"])
        wf = workflow_spec_from_sketch(kw["strategy_sketch"], typed_evidence=True).to_dict()
        return [GeneratedWorkflow(reasoning="", workflow_code="def run(): pass", metadata={"workflow_spec": wf})]

    meta.generate_workflow.side_effect = _gen
    rt = MagicMock()
    rt.token_usage = {"prompt": 10, "completion": 5, "calls": 1, "by_model": {"dummy": {"prompt": 10, "completion": 5, "calls": 1}}}
    rt.execute_workflow.return_value = WorkflowResult(cand_rtl, True, [], [cand_rtl], None, 0.1, {"prompt": 10, "completion": 5, "calls": 1})
    runner_b = EvalRunner(
        meta, rt,
        config=EvalConfig(
            pass_k=(1,), n_candidates=1, strategy_planner=planner,
            preserve_strategy_resources=True, min_refine_rounds=2,
            use_official_aux_verifier=False, official_simulator="iverilog", aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "b_art",
    )
    rep_b = runner_b.run([spec], output_path=tmp_path / "b_rep.json")
    assert seen_sketches[0]["strategy"]["max_refine_rounds"] == 2
    assert seen_sketches[0]["strategy"]["workflow_style"] == "direct_sim_refine"
    assert rep_b["protocol"]["min_refine_rounds"] == 2
    assert json.loads((tmp_path / "b_art" / "t_floor" / "result.json").read_text(encoding="utf-8"))["min_refine_rounds"] == 2

    # Case 2: zero_budget_replan_rounds=2 preserves initial direct/0, unlocks replan on failure with 2 refines.
    sketch_zero2 = heuristic_strategy_sketch(spec)
    sketch_zero2.strategy.workflow_style = "direct"
    sketch_zero2.strategy.max_refine_rounds = 0
    sketch_zero2.strategy.num_candidates = 1
    planner2 = MagicMock()
    planner2.plan.return_value = sketch_zero2
    planner2.revise.return_value = {"strategy_delta": {"strategy": {"use_localizer": True}}}
    planner2.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta2 = _make_meta()
    replan_sketches = []

    def _gen2(_spec, **kw):
        replan_sketches.append((bool((kw.get("replan_state") or {}).get("strategy_revision")), kw["strategy_sketch"]))
        wf = workflow_spec_from_sketch(kw["strategy_sketch"], typed_evidence=True).to_dict()
        return [GeneratedWorkflow(reasoning="", workflow_code="def run(): pass", metadata={"workflow_spec": wf})]

    meta2.generate_workflow.side_effect = _gen2
    rt2 = MagicMock()
    rt2.token_usage = {"prompt": 10, "completion": 5, "calls": 1, "by_model": {"dummy": {"prompt": 10, "completion": 5, "calls": 1}}}
    rt2.execute_workflow.side_effect = [
        WorkflowResult(cand_rtl, False, [], [cand_rtl], None, 0.1, {"prompt": 10, "completion": 5, "calls": 1}),
        WorkflowResult(cand_rtl, True, [], [cand_rtl], None, 0.1, {"prompt": 10, "completion": 5, "calls": 1}),
        WorkflowResult(cand_rtl, True, [], [cand_rtl], None, 0.1, {"prompt": 10, "completion": 5, "calls": 1}),
    ]
    runner_a = EvalRunner(
        meta2, rt2,
        config=EvalConfig(
            pass_k=(1,), n_candidates=1, strategy_planner=planner2,
            preserve_strategy_resources=True, online_replan=True, replan_max_rounds=1,
            zero_budget_replan_rounds=2, use_official_aux_verifier=False,
            official_simulator="iverilog", aux_simulator="iverilog",
        ),
        artifacts_dir=tmp_path / "a_art",
    )
    rep_a = runner_a.run([spec], output_path=tmp_path / "a_rep.json")
    init_sketches = [sk for is_rep, sk in replan_sketches if not is_rep]
    rep_sketches = [sk for is_rep, sk in replan_sketches if is_rep]
    assert init_sketches and init_sketches[0]["strategy"]["max_refine_rounds"] == 0
    assert init_sketches[0]["strategy"]["workflow_style"] == "direct"
    assert planner2.revise.call_count == 1
    revise_state = planner2.revise.call_args.args[2]
    assert revise_state["remaining_budget"]["max_refine_rounds"] == 2
    assert len(rep_sketches) == 1
    assert rep_sketches[0]["strategy"]["max_refine_rounds"] == 2
    assert rep_sketches[0]["strategy"]["workflow_style"] == "direct_sim_refine"
    assert rep_a["protocol"]["zero_budget_replan_rounds"] == 2
    assert rep_a["per_spec"][0]["replanned"] is True


def test_paper_protocol_derives_risk_profile_when_annotations_absent(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.eval.sea import RASE_REPORTING_FAMILIES, SEMANTIC_RISKS
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_spec import workflow_spec_from_sketch
    from src.meta_agent.workflow_types import GeneratedWorkflow

    spec = _spec("fresh-import-no-risk")
    spec["description"] = "Design a 4-bit synchronous counter with active-high reset."
    spec["module_signature"] = "module TopModule(input clk, input rst, output reg [3:0] q);"
    spec["metadata"] = {"benchmark": "verilogeval-v2", "variant": "spec-to-rtl"}

    sketch = heuristic_strategy_sketch(spec)
    sketch.strategy.num_candidates = 1
    wf_spec = workflow_spec_from_sketch(sketch.to_dict(), typed_evidence=True).to_dict()

    planner = MagicMock()
    planner.plan.return_value = sketch
    planner.usage_total = {"prompt": 1, "completion": 1, "calls": 1}
    meta = _make_meta()
    meta.model_path = "dummy"
    meta.realization_mode = "typed"
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(
            reasoning="",
            workflow_code="def run(spec, runtime): return 'module TopModule; endmodule'",
            metadata={"workflow_spec": wf_spec},
        )
    ]
    rt = _make_runtime(tmp_path)
    rt.execute_workflow = MagicMock(return_value=WorkflowResult(
        rtl="module TopModule; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=["module TopModule; endmodule"],
        error=None,
        wall_time_sec=0.01,
        token_usage={"prompt": 1, "completion": 1, "calls": 1},
    ))
    runner = EvalRunner(meta, rt, config=EvalConfig(
        paper_protocol=True,
        pass_k=(1,),
        strategy_planner=planner,
        online_replan=True,
        replan_max_rounds=1,
        oracle_isolation=True,
        golden_tb_feedback=False,
        use_official_aux_verifier=False,
        official_repair_top_k=0,
        run_aux_formal=False,
        preserve_strategy_resources=True,
        n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
        max_workflow_calls=None,
    ))
    with patch("src.eval.runner.run_sealed_official_judge", return_value={"passed": True}):
        res = runner.run_one(spec)
    assert res.reporting_family in RASE_REPORTING_FAMILIES
    assert set(res.task_risk_profile["risk_vector"]) == set(SEMANTIC_RISKS)
    assert res.task_risk_profile["source"] == "public_spec_metadata_interface"

    bad_family_spec = dict(spec, metadata={"reporting_family": "not_a_real_family"})
    with pytest.raises(ValueError, match="invalid frozen RASE reporting_family"):
        runner.run_one(bad_family_spec)

    bad_risk_spec = dict(spec, metadata={"reporting_family": "boolean_truth_table", "risk_vector": {"width": 0.5}})
    with pytest.raises(ValueError, match="ten-dimensional risk_vector"):
        runner.run_one(bad_risk_spec)


def test_import_verilogeval_v2_integrates_with_published_testbench(tmp_path: Path) -> None:
    import importlib.util
    from src.eval.loader import BenchmarkLoader
    from src.eval.public_testbench import PublishedTestbench

    v2_dir = tmp_path / "dataset_spec-to-rtl"
    v2_dir.mkdir()
    prompt_txt = "Implement an inverter.\n\nmodule TopModule (\n  input a,\n  output y\n);\n"
    ref_sv = "module RefModule(input a, output y);\n  assign y = ~a;\nendmodule\n"
    tb_sv = (
        "module tb;\n"
        "  reg a = 0;\n"
        "  wire y_ref, y_dut;\n"
        "  typedef struct packed { int clocks; } stats;\n"
        "  stats stats1;\n"
        "  int n_errors = 0;\n"
        "  RefModule ref1(.a(a), .y(y_ref));\n"
        "  TopModule dut1(.a(a), .y(y_dut));\n"
        "  wire tb_match = y_ref === y_dut;\n"
        "  initial begin\n"
        "    stats1.clocks = 1;\n"
        "    #1;\n"
        "    if (!tb_match) begin n_errors++; end\n"
        "    $display(\"Mismatches: %0d in %0d samples\", n_errors, stats1.clocks);\n"
        "    $finish;\n"
        "  end\n"
        "endmodule\n"
    )
    (v2_dir / "Prob001_zero_prompt.txt").write_bytes(prompt_txt.replace("\n", "\r\n").encode("utf-8"))
    (v2_dir / "Prob001_zero_ref.sv").write_bytes(ref_sv.replace("\n", "\r\n").encode("utf-8"))
    (v2_dir / "Prob001_zero_test.sv").write_bytes(tb_sv.replace("\n", "\r\n").encode("utf-8"))

    script = Path(__file__).resolve().parent.parent / "scripts" / "import_verilogeval.py"
    mod_spec = importlib.util.spec_from_file_location("import_verilogeval_v2_test", script)
    mod = importlib.util.module_from_spec(mod_spec)
    assert mod_spec and mod_spec.loader
    mod_spec.loader.exec_module(mod)

    out_jsonl = tmp_path / "verilogeval_v2" / "test.jsonl"
    assert mod.import_v2(mod._detect_v2_dir(tmp_path), out_jsonl) == 1
    specs = BenchmarkLoader.load("verilogeval-v2", "test", source_path=out_jsonl)
    assert len(specs) == 1
    pub = PublishedTestbench(specs[0], v2_dir)
    assert pub.contract.module_name == "TopModule"


def test_eval_run_cli_accepts_public_testbench_dir_with_verilogeval_v2(
    monkeypatch, tmp_path: Path,
) -> None:
    import importlib.util
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_run.py"
    mod_spec = importlib.util.spec_from_file_location("eval_run_v2_pubtb_test", script)
    mod = importlib.util.module_from_spec(mod_spec)
    assert mod_spec and mod_spec.loader
    mod_spec.loader.exec_module(mod)

    pub_dir = tmp_path / "dataset_spec-to-rtl"
    pub_dir.mkdir()
    captured = {}

    class FakeRuntime:
        def __init__(self, llm_config, **kwargs):
            pass

    class FakeMeta:
        def __init__(self, **kwargs):
            pass

    class FakePlanner:
        def __init__(self, **kwargs):
            pass

    class FakeRunner:
        def __init__(self, meta, runtime, *, config, trace_logger=None, artifacts_dir=None):
            captured["published_testbench_dir"] = config.published_testbench_dir

        def run(self, specs, output_path=None):
            return {"n_specs": len(specs), "pass_at_k": {"1": 0.0}, "wall_time_sec": 0.0}

    monkeypatch.setattr(mod.BenchmarkLoader, "load", lambda *a, **k: [_spec("cli_v2_pubtb")])
    monkeypatch.setattr(mod, "WorkflowRuntime", FakeRuntime)
    monkeypatch.setattr(mod, "WorkflowRealizer", FakeMeta)
    monkeypatch.setattr(mod, "SketchPlanner", FakePlanner)
    monkeypatch.setattr(mod, "EvalRunner", FakeRunner)
    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "")
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test")
    monkeypatch.setattr(sys, "argv", [
        "eval_run.py",
        "--paper-protocol",
        "--paper-model-profile", "same-backbone",
        "--strategy-mode", "teacher",
        "--benchmark", "verilogeval-v2",
        "--public-testbench-dir", str(pub_dir),
        "--output", str(tmp_path / "out.json"),
        "--policy", "gpt-4o-mini",
        "--vllm-base-url", "https://api.openai.com/v1",
        "--workflow-realizer-api-key-env", "OPENAI_API_KEY",
        "--worker-model", "gpt-4o-mini",
        "--worker-base-url", "https://api.openai.com/v1",
        "--worker-api-key-env", "OPENAI_API_KEY",
        "--strategy-model", "gpt-4o-mini",
        "--strategy-base-url", "https://api.openai.com/v1",
        "--strategy-api-key-env", "OPENAI_API_KEY",
    ])
    mod.main()
    assert captured["published_testbench_dir"] == pub_dir


def test_eval_run_cli_reuses_realizer_key_when_worker_shares_base_url(
    monkeypatch, tmp_path: Path,
) -> None:
    import importlib.util
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_run.py"
    mod_spec = importlib.util.spec_from_file_location("eval_run_shared_url_key_test", script)
    mod = importlib.util.module_from_spec(mod_spec)
    assert mod_spec and mod_spec.loader
    mod_spec.loader.exec_module(mod)

    captured = {}

    class FakeRuntime:
        def __init__(self, llm_config, **kwargs):
            captured["worker_key"] = llm_config.api_key

    class FakeMeta:
        def __init__(self, **kwargs):
            pass

    class FakePlanner:
        def __init__(self, **kwargs):
            pass

    class FakeRunner:
        def __init__(self, meta, runtime, *, config, trace_logger=None, artifacts_dir=None):
            pass

        def run(self, specs, output_path=None):
            return {"n_specs": len(specs), "pass_at_k": {"1": 0.0}, "wall_time_sec": 0.0}

    monkeypatch.setattr(mod.BenchmarkLoader, "load", lambda *a, **k: [_spec("cli_shared_key")])
    monkeypatch.setattr(mod, "WorkflowRuntime", FakeRuntime)
    monkeypatch.setattr(mod, "WorkflowRealizer", FakeMeta)
    monkeypatch.setattr(mod, "SketchPlanner", FakePlanner)
    monkeypatch.setattr(mod, "EvalRunner", FakeRunner)
    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "")
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-shared-key")
    monkeypatch.setattr(sys, "argv", [
        "eval_run.py",
        "--paper-protocol",
        "--paper-model-profile", "same-backbone",
        "--strategy-mode", "teacher",
        "--benchmark", "rtllm-v2.0",
        "--output", str(tmp_path / "out.json"),
        "--policy", "gpt-4o-mini",
        "--vllm-base-url", "https://api.openai.com/v1/",
        "--workflow-realizer-api-key-env", "OPENAI_API_KEY",
        "--worker-model", "gpt-4o-mini",
        "--worker-base-url", "https://api.openai.com/v1",
        "--strategy-model", "gpt-4o-mini",
        "--strategy-base-url", "https://api.openai.com/v1",
        "--strategy-api-key-env", "OPENAI_API_KEY",
    ])
    mod.main()
    assert captured["worker_key"] == "sk-shared-key"


def test_rtllm_contract_parsing_and_aux_tb_fallback() -> None:
    from src.eval.official_aux import AuxTBGenerator, parse_module_contract
    from src.workers.simulator import _scan_pass_fail

    comma_contract = parse_module_contract(
        module_signature="module adder_8bit (input [7:0] a, b, input cin, output [7:0] sum, output cout);",
        description="",
    )
    assert [(p.name, p.direction, p.width) for p in comma_contract.ports] == [
        ("a", "input", 8),
        ("b", "input", 8),
        ("cin", "input", 1),
        ("sum", "output", 8),
        ("cout", "output", 1),
    ]

    commented_contract = parse_module_contract(
        module_signature=(
            "module adder_bcd ( input [3:0] A, // First BCD number (0-9) "
            "input [3:0] B, // Second BCD number (0-9) output [3:0] Sum, // BCD sum (0-9) output Cout // carry );"
        ),
        description="",
    )
    assert [(p.name, p.direction, p.width) for p in commented_contract.ports] == [
        ("A", "input", 4),
        ("B", "input", 4),
        ("Sum", "output", 4),
        ("Cout", "output", 1),
    ]

    non_ansi = parse_module_contract(module_signature="module LFSR(out, clk, rst);", description="")
    aux_tb = AuxTBGenerator().generate(non_ansi)
    assert "aux_no_outputs_to_check" not in aux_tb
    assert "AUX_PASS:" in aux_tb

    pr_fail, _ = _scan_pass_fail("=========== Failed ===========\n", 0)
    assert pr_fail == 0.0
    pr_comp, msgs = _scan_pass_fail("=========== Test completed with 15 / 100 failures ===========", 0)
    assert abs(pr_comp - 0.85) < 1e-6
    assert "15 of 100 failures" in msgs[0]


def test_paper_protocol_auto_enables_public_tb_for_rtllm_and_cvdp(tmp_path: Path) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_spec import workflow_spec_from_sketch
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    def _run_case(spec: dict, *, judge_patch: str, judge_ret: dict, subdir: str):
        sketch = heuristic_strategy_sketch(spec)
        sketch.strategy.num_candidates = 1
        wf_spec = workflow_spec_from_sketch(sketch.to_dict(), typed_evidence=True).to_dict()
        planner = MagicMock(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
            usage_total={"prompt": 10, "completion": 5, "calls": 1},
        )
        planner.plan.return_value = sketch
        meta = _make_meta()
        meta.model_path = "gpt-4o-mini"
        meta.base_url = "https://api.openai.com/v1"
        meta.realization_mode = "typed"
        meta.require_validated_response = False
        meta.generate_workflow.return_value = [
            GeneratedWorkflow(reasoning="", workflow_code="def run(): pass", metadata={"workflow_spec": wf_spec})
        ]
        captured = {}

        def _exec(workflow_code, execution_spec, **kwargs):
            captured["sig"] = execution_spec["module_signature"]
            captured["public_tb_obj"] = kwargs.get("published_testbench")
            return WorkflowResult(
                "module asyn_fifo #(parameter DEPTH = 16) (input wclk, output reg rempty); endmodule",
                True,
                [],
                ["module asyn_fifo #(parameter DEPTH = 16) (input wclk, output reg rempty); endmodule"],
                None,
                0.1,
                {"prompt": 10, "completion": 5, "calls": 1},
            )

        runtime = MagicMock()
        runtime.llm_config = MagicMock(model="gpt-4o-mini", base_url="https://api.openai.com/v1")
        runtime.token_usage = {"prompt": 10, "completion": 5, "calls": 1, "by_model": {"gpt-4o-mini": {"prompt": 10, "completion": 5, "calls": 1}}}
        runtime.execute_workflow.side_effect = _exec

        art_dir = tmp_path / subdir / "artifacts"
        runner = EvalRunner(
            meta,
            runtime,
            config=EvalConfig(
                paper_protocol=True,
                paper_model_profile="same-backbone",
                pass_k=(1,),
                n_candidates=1,
                n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4},
                strategy_planner=planner,
                online_replan=True,
                replan_max_rounds=1,
                replan_feedback_mode="evidence",
                preserve_strategy_resources=True,
                oracle_isolation=True,
                golden_tb_feedback=False,
                official_repair_top_k=0,
                use_official_aux_verifier=False,
                run_aux_formal=False,
                official_simulator="iverilog",
                aux_simulator="iverilog",
            ),
            artifacts_dir=art_dir,
        )
        with patch(judge_patch, return_value=judge_ret) as judge_mock:
            summary = runner.run([spec], output_path=tmp_path / subdir / "summary.json")
        return summary, captured, judge_mock

    rtllm_sig = "module asyn_fifo #(parameter DEPTH = 16) (input wclk, output reg rempty);"
    rtllm_spec = {
        "task_id": "asyn_fifo",
        "description": "Asynchronous FIFO.",
        "module_signature": rtllm_sig,
        "testbench": "module tb; initial begin $display(\"PASS: rtllm\"); $finish; end endmodule",
        "reference_rtl": "module asyn_fifo #(parameter DEPTH = 16) (input wclk, output reg rempty); endmodule",
        "metadata": {"benchmark": "rtllm-v2.0", "difficulty": "Medium"},
    }
    rt_summary, rt_cap, rt_judge = _run_case(
        rtllm_spec,
        judge_patch="src.eval.runner.run_sealed_official_judge",
        judge_ret={"passed": True},
        subdir="rtllm",
    )
    assert rt_cap["sig"] == rtllm_sig
    assert rt_cap["public_tb_obj"] is not None
    assert rt_summary["protocol"]["oracle_isolation"] is False
    assert rt_summary["protocol"]["public_tb_feedback"] is True
    assert rt_judge.call_count == 1

    cvdp_spec = {
        "task_id": "cvdp_test",
        "description": "Implement FIFO.",
        "module_signature": "module cvdp_fifo();",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {
            "benchmark": "cvdp",
            "difficulty": "medium",
            "cvdp_top_module": "cvdp_fifo",
            "cvdp_target_files": ["rtl/cvdp_fifo.sv"],
            "cvdp_harness": {"files": {"src/test_runner.py": "def test_ok(): pass\n"}},
        },
    }
    cv_summary, cv_cap, cv_judge = _run_case(
        cvdp_spec,
        judge_patch="src.eval.runner.run_sealed_cvdp_judge",
        judge_ret={"passed": True},
        subdir="cvdp",
    )
    assert cv_cap["public_tb_obj"] is not None
    assert cv_summary["protocol"]["oracle_isolation"] is False
    assert cv_summary["protocol"]["public_tb_feedback"] is True
    assert cv_judge.call_count == 1
