from __future__ import annotations

import json
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.eval.runner import EvalConfig, EvalRunner, _build_oracle_free_method_spec
from src.meta_agent.workflow_types import GeneratedWorkflow
from src.types import RTLSpec, WorkflowResult
from src.workers.simulator import SimResult
from src.workflow_runtime.runtime import WorkflowRuntime


REFERENCE_MARKER = "SECRET_REFERENCE_RTL_7e6f"
OFFICIAL_TB_MARKER = "SECRET_OFFICIAL_TB_94aa"
WORKFLOW = "def run(spec, runtime):\n    return 'module TopModule(output zero); assign zero = 1\'b0; endmodule'\n"


def _spec() -> RTLSpec:
    return {
        "task_id": "oracle_isolation_probe",
        "description": (
            "Implement a module named TopModule with the following interface.\n"
            " - output zero\n"
            "The output must always be zero."
        ),
        "module_signature": "",
        "testbench": (
            "module tb; wire zero; TopModule dut(.zero(zero)); "
            "RefModule ref_dut(.zero()); "
            f'initial begin $display("{OFFICIAL_TB_MARKER}"); '
            '$display("Mismatches: 0 in 1 samples"); $finish; end endmodule'
        ),
        "reference_rtl": (
            f"// {REFERENCE_MARKER}\n"
            "module RefModule(output zero); assign zero = 1'b0; endmodule"
        ),
        "metadata": {
            "benchmark": "verilogeval-v2-ext",
            "difficulty": "Easy",
            "nested": {
                "official_tb": OFFICIAL_TB_MARKER,
                "reference_rtl": REFERENCE_MARKER,
            },
        },
    }


def _runtime(results: list[WorkflowResult]) -> MagicMock:
    runtime = MagicMock()
    runtime._live_event_local = threading.local()
    runtime.experience_memory = None
    runtime.execute_workflow = MagicMock(side_effect=results)
    return runtime


def _meta(n: int = 1) -> MagicMock:
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    meta.generate_workflow.return_value = [
        GeneratedWorkflow(reasoning="", workflow_code=WORKFLOW, metadata={})
        for _ in range(n)
    ]
    return meta


def _oracle_isolated_config(**kwargs) -> EvalConfig:
    cfg = EvalConfig(**kwargs)
    setattr(cfg, "oracle_isolation", True)
    setattr(cfg, "golden_tb_feedback", False)
    return cfg


def _reference_isolated_config(**kwargs) -> EvalConfig:
    cfg = EvalConfig(**kwargs)
    setattr(cfg, "oracle_isolation", True)
    setattr(cfg, "golden_tb_feedback", True)
    return cfg


def _serialized(value) -> str:
    return json.dumps(value, default=str, sort_keys=True)


def test_reference_isolation_preserves_public_cfa_execution_identity() -> None:
    spec = _spec()
    spec["metadata"].update({
        "grpo_cfa_original_task_id": "matched-origin",
        "grpo_cfa_repeat_index": 2,
        "grpo_cfa_variant": "strategy.use_formal",
    })

    visible, _, _ = _build_oracle_free_method_spec(
        spec,
        golden_tb_feedback=True,
    )

    assert visible["metadata"] == {
        "benchmark": "verilogeval-v2-ext",
        "difficulty": "Easy",
        "grpo_cfa_original_task_id": "matched-origin",
        "grpo_cfa_repeat_index": 2,
        "grpo_cfa_variant": "strategy.use_formal",
    }
    payload = _serialized(visible)
    assert REFERENCE_MARKER not in payload
    assert "SECRET_OFFICIAL_TB_94aa" in payload


def test_oracle_isolation_hides_golden_tb_and_reference_from_every_method_stage(
    tmp_path: Path,
) -> None:
    result = WorkflowResult(
        rtl="module TopModule(output zero); assign zero = 1'b0; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    meta = _meta()
    runtime = _runtime([])
    private_reference_seen: list[str] = []

    def _execute(workflow_code, visible_spec, **kwargs):
        private_reference_seen.append(
            str(getattr(runtime._live_event_local, "trusted_reference_rtl", ""))
        )
        assert visible_spec.get("reference_rtl") is None
        assert OFFICIAL_TB_MARKER not in str(visible_spec.get("testbench") or "")
        assert "module aux_tb" in str(visible_spec.get("testbench") or "")
        return result

    runtime.execute_workflow.side_effect = _execute
    planner = MagicMock()
    planner.plan.side_effect = RuntimeError("stop after input capture")
    runner = EvalRunner(
        meta,
        runtime,
        config=_oracle_isolated_config(
            pass_k=(1,),
            strategy_planner=planner,
            use_official_aux_verifier=True,
        ),
        artifacts_dir=tmp_path,
    )

    with patch("src.eval.runner._official_sim_with_sv_fallback") as official_sim, patch(
        "src.eval.runner.run_sealed_official_judge",
        return_value={"passed": True},
    ) as sealed_judge:
        result_row = runner.run_one(_spec())

    planner_spec = planner.plan.call_args.args[0]
    realizer_spec = meta.generate_workflow.call_args.args[0]
    runtime_spec = runtime.execute_workflow.call_args.args[1]
    for visible_spec in (planner_spec, realizer_spec, runtime_spec):
        payload = _serialized(visible_spec)
        assert REFERENCE_MARKER not in payload
        assert OFFICIAL_TB_MARKER not in payload
        assert visible_spec.get("reference_rtl") is None
        assert "RefModule" not in str(visible_spec.get("testbench") or "")
        assert "module aux_tb" in str(visible_spec.get("testbench") or "")

    assert private_reference_seen == [""]
    official_sim.assert_not_called()
    sealed_judge.assert_called_once()
    assert OFFICIAL_TB_MARKER in sealed_judge.call_args.kwargs["testbench"]
    assert REFERENCE_MARKER in sealed_judge.call_args.kwargs["reference_rtl"]
    assert sealed_judge.call_args.kwargs["receipt_path"].name == "sealed_official_receipt.json"
    assert result_row.candidates[0]["official_verdict"] is None
    assert result_row.pass_at_k[1] is True
    artifact_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in tmp_path.rglob("*")
        if p.is_file()
    )
    assert REFERENCE_MARKER not in artifact_text
    assert OFFICIAL_TB_MARKER not in artifact_text
    assert not list(tmp_path.rglob("reference.sv"))
    assert not list(tmp_path.rglob("official_tb.*.sv"))
    task_dir = tmp_path / "oracle_isolation_probe"
    assert (task_dir / "final_selected_rtl.sv").exists()
    assert sealed_judge.call_args.kwargs["output_path"] == task_dir / "sealed_official_verdict.json"
    assert sealed_judge.call_args.kwargs["receipt_path"] == task_dir / "sealed_official_receipt.json"
    persisted = json.loads(
        (task_dir / "result.json").read_text(encoding="utf-8")
    )
    assert persisted["reference_isolated"] is True
    assert persisted["golden_tb_feedback_enabled"] is False
    assert persisted["artifact_schema"] == "oracle_isolated_sealed_judge_v1"


def test_oracle_runner_marks_unknown_sealed_receipt_as_incomplete_infra(
    tmp_path: Path,
) -> None:
    result = WorkflowResult(
        rtl="module TopModule(output zero); assign zero = 1'b0; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    runner = EvalRunner(
        _meta(),
        _runtime([result]),
        config=_oracle_isolated_config(pass_k=(1,)),
        artifacts_dir=tmp_path,
    )

    def _unknown_judge(rtl: str, **kwargs) -> dict:
        receipt_path = kwargs["receipt_path"]
        receipt_path.write_text(
            json.dumps({"schema_version": "rtlstrategist.sealed_judge_receipt.v1", "status": "unknown"}),
            encoding="utf-8",
        )
        return {"passed": False}

    with patch("src.eval.runner.run_sealed_official_judge", side_effect=_unknown_judge):
        result_row = runner.run_one(_spec())

    assert result_row.eval_status == "incomplete_infra"
    persisted = json.loads(
        (tmp_path / "oracle_isolation_probe" / "result.json").read_text(encoding="utf-8")
    )
    assert persisted["eval_status"] == "incomplete_infra"


def test_oracle_isolated_cvdp_uses_sealed_python_harness_not_verilog_tb_judge(
    tmp_path: Path,
) -> None:
    spec = _spec()
    spec["task_id"] = "cvdp_oracle_probe"
    spec["testbench"] = ""
    spec["reference_rtl"] = ""
    spec["metadata"] = {
        "benchmark": "cvdp",
        "cvdp_top_module": "TopModule",
        "cvdp_target_files": ["rtl/TopModule.sv"],
        "cvdp_harness": {"files": {"src/test_runner.py": "def test_probe(): pass\n"}},
    }
    runtime = _runtime([WorkflowResult(
        rtl="module TopModule(output zero); assign zero = 1'b0; endmodule",
        success=True,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )])
    runner = EvalRunner(
        _meta(),
        runtime,
        config=_oracle_isolated_config(pass_k=(1,)),
        artifacts_dir=tmp_path,
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0,
        "sim": 0.0,
        "synth": 0.0,
        "formal": 0.0,
        "total": 1.0,
    })

    with patch(
        "src.eval.runner.run_sealed_official_judge",
        return_value={"passed": False},
    ) as verilog_judge, patch(
        "src.eval.runner.run_sealed_cvdp_judge",
        create=True,
        return_value={"passed": True},
    ) as cvdp_judge:
        result = runner.run_one(spec)

    verilog_judge.assert_not_called()
    cvdp_judge.assert_called_once()
    assert cvdp_judge.call_args.kwargs["metadata"]["benchmark"] == "cvdp"
    assert set(result.sealed_official_verdict or {}) == {"passed"}
    assert result.sealed_judge_type == "cvdp_python_harness"
    assert result.pass_at_k[1] is True


def test_reference_isolation_uses_official_feedback_for_candidate_selection(
    tmp_path: Path,
) -> None:
    bad = WorkflowResult(
        rtl="module TopModule(output zero); assign zero = 1'b1; endmodule",
        success=False,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    good = WorkflowResult(
        rtl="module TopModule(output zero); assign zero = 1'b0; endmodule",
        success=False,
        trace=[],
        intermediate_rtls=[],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    meta = _meta(n=2)
    runtime = _runtime([bad, good])
    runner = EvalRunner(
        meta,
        runtime,
        config=_reference_isolated_config(
            pass_k=(1,),
            n_candidates=2,
            n_candidates_by_tier={"SIMPLE": 2, "STANDARD": 2, "COMPLEX": 2},
            use_official_aux_verifier=True,
            official_repair_top_k=1,
        ),
        artifacts_dir=tmp_path,
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0, "total": 0.2},
        {"syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0, "total": 1.2},
    ])

    def _official_sim(rtl, testbench, reference_rtl, configured_simulator, timeout_sec):
        candidate = rtl.rsplit("module TopModule", 1)[-1]
        passed = "assign zero = 1'b0" in candidate
        mismatches = 0 if passed else 1
        return (
            SimResult(
                pass_rate=1.0 if passed else 0.0,
                failed_tests=[] if passed else ["Mismatches: 1 in 1 samples"],
                log=f"Mismatches: {mismatches} in 1 samples\n",
            ),
            {"simulator": configured_simulator},
        )

    with patch("src.eval.runner._official_sim_with_sv_fallback", side_effect=_official_sim), patch(
        "src.eval.runner.run_sealed_official_judge", create=True
    ) as judge:
        def _judge_after_freeze(rtl: str, **kwargs) -> dict:
            frozen = tmp_path / "oracle_isolation_probe" / "final_selected_rtl.sv"
            digest = tmp_path / "oracle_isolation_probe" / "final_selected_rtl.sha256"
            assert frozen.read_text(encoding="utf-8") == rtl
            assert digest.read_text(encoding="utf-8").strip() == hashlib.sha256(
                rtl.encode("utf-8")
            ).hexdigest()
            return {"passed": True}

        judge.side_effect = _judge_after_freeze
        result = runner.run_one(_spec())

    assert judge.call_count == 1
    assert "assign zero = 1'b0" in judge.call_args.args[0]
    assert result.pass_at_k[1] is True
    assert result.eval_status == "pass"
    assert sum(bool(c.get("selected")) for c in result.candidates) == 1
    assert all(c.get("official_verdict") is not None for c in result.candidates)
    selected = next(c for c in result.candidates if c.get("selected"))
    assert selected["official_verdict"]["passed"] is True
    assert all(not c.get("from_official_repair") for c in result.candidates)
    assert set(result.sealed_official_verdict or {}) == {"passed"}


def test_workflow_runtime_keeps_private_reference_out_of_workflow_spec() -> None:
    captured_rtl: list[str] = []

    class CaptureSimulator:
        simulator = "iverilog"

        def run(self, rtl, testbench, timeout_sec=60):
            captured_rtl.append(rtl)
            return SimResult(pass_rate=1.0, log="Mismatches: 0 in 1 samples\n")

    runtime = MagicMock()
    runtime._live_event_local = threading.local()
    runtime._live_event_local.trusted_reference_rtl = str(_spec()["reference_rtl"])
    runtime.experience_memory = None
    runtime.simulator = CaptureSimulator()
    runtime.synthesizer = MagicMock()
    runtime.formal = MagicMock()
    runtime._select_workers.return_value = {
        "designer": MagicMock(),
        "sva_writer": MagicMock(),
        "localizer": MagicMock(),
        "decomposer": MagicMock(),
    }
    visible_spec = dict(_spec())
    visible_spec["reference_rtl"] = None
    workflow = (
        "def run(spec, runtime):\n"
        "    if spec['reference_rtl'] is not None:\n"
        "        return 'REFERENCE_LEAKED'\n"
        "    rtl = \"module TopModule(output zero); assign zero = 1'b0; endmodule\"\n"
        "    runtime.simulator.run(rtl, spec['testbench'], timeout_sec=1)\n"
        "    return rtl\n"
    )

    result = WorkflowRuntime.execute_workflow(
        runtime,
        workflow,
        visible_spec,
        timeout_sec=5,
        max_calls=2,
    )

    assert result.rtl != "REFERENCE_LEAKED"
    assert captured_rtl and REFERENCE_MARKER in captured_rtl[0]


def test_reference_isolated_official_repair_uses_trace_without_source(
    tmp_path: Path,
) -> None:
    bad_rtl = "module TopModule(output zero); assign zero = 1'b1; endmodule"
    good_rtl = "module TopModule(output zero); assign zero = 1'b0; endmodule"
    runtime = _runtime([
        WorkflowResult(
            rtl=bad_rtl,
            success=False,
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        )
    ])
    runtime.designer.refine.return_value = good_rtl
    runner = EvalRunner(
        _meta(),
        runtime,
        config=_reference_isolated_config(
            pass_k=(1,),
            use_official_aux_verifier=True,
            official_repair_top_k=1,
            official_repair_rounds=1,
        ),
        artifacts_dir=tmp_path,
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0, "total": 0.2},
        {"syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0, "total": 1.2},
    ])

    def _official_sim(rtl, testbench, reference_rtl, configured_simulator, timeout_sec):
        candidate = rtl.rsplit("module TopModule", 1)[-1]
        passed = "assign zero = 1'b0" in candidate
        mismatches = 0 if passed else 1
        return (
            SimResult(
                pass_rate=1.0 if passed else 0.0,
                failed_tests=[] if passed else ["Mismatches: 1 in 1 samples"],
                log=f"Mismatches: {mismatches} in 1 samples\n",
            ),
            {"simulator": configured_simulator},
        )

    with patch("src.eval.runner._official_sim_with_sv_fallback", side_effect=_official_sim), patch(
        "src.eval.runner.run_sealed_official_judge",
        return_value={"passed": True},
    ):
        result = runner.run_one(_spec())

    assert runtime.designer.refine.call_count == 1
    feedback = runtime.designer.refine.call_args.args[1]
    assert REFERENCE_MARKER not in feedback
    assert "<reference_rtl>" not in feedback
    assert "<official_trace_report_json>" in feedback
    repaired = [c for c in result.candidates if c.get("from_official_repair")]
    assert repaired and repaired[0]["official_verdict"]["passed"] is True


def test_reference_isolation_replans_from_golden_failure_without_source(
    tmp_path: Path,
) -> None:
    bad_rtl = "module TopModule(output zero); assign zero = 1'b1; endmodule"
    good_rtl = "module TopModule(output zero); assign zero = 1'b0; endmodule"
    runtime = _runtime([
        WorkflowResult(bad_rtl, False, [], [], None, 0.1, {}),
        WorkflowResult(good_rtl, True, [], [], None, 0.1, {}),
    ])
    meta = _meta()
    runner = EvalRunner(
        meta,
        runtime,
        config=_reference_isolated_config(
            pass_k=(1,),
            use_official_aux_verifier=True,
            online_replan=True,
            replan_max_rounds=1,
        ),
        artifacts_dir=tmp_path,
    )
    runner.reward.compute = MagicMock(side_effect=[
        {"syntax": 1.0, "sim": 0.0, "synth": 1.0, "formal": 0.0, "total": 0.2},
        {"syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0, "total": 1.2},
    ])

    def _official_sim(rtl, testbench, reference_rtl, configured_simulator, timeout_sec):
        candidate = rtl.rsplit("module TopModule", 1)[-1]
        passed = "assign zero = 1'b0" in candidate
        return (
            SimResult(
                pass_rate=1.0 if passed else 0.0,
                failed_tests=[] if passed else ["Mismatches: 1 in 1 samples"],
                log=f"Mismatches: {0 if passed else 1} in 1 samples\n",
            ),
            {"simulator": configured_simulator},
        )

    with patch("src.eval.runner._official_sim_with_sv_fallback", side_effect=_official_sim), patch(
        "src.eval.runner.run_sealed_official_judge",
        return_value={"passed": True},
    ):
        result = runner.run_one(_spec())

    replan_calls = [
        call for call in meta.generate_workflow.call_args_list
        if call.kwargs.get("replan_state") is not None
    ]
    assert replan_calls
    replan_call = replan_calls[-1]
    assert replan_call.kwargs["replan_state"] is not None
    assert REFERENCE_MARKER not in _serialized(replan_call.kwargs["replan_state"])
    assert OFFICIAL_TB_MARKER in _serialized(replan_call.args[0])
    assert result.replanned is True
    assert result.candidates[0]["official_verdict"]["passed"] is True


def test_reference_isolation_rolls_back_to_best_golden_scored_rtl(
    tmp_path: Path,
) -> None:
    bad_rtl = "module TopModule(output zero); assign zero = 1'b1; endmodule"
    good_rtl = "module TopModule(output zero); assign zero = 1'b0; endmodule"
    runtime = _runtime([
        WorkflowResult(bad_rtl, False, [], [good_rtl], None, 0.1, {})
    ])
    runner = EvalRunner(
        _meta(),
        runtime,
        config=_reference_isolated_config(
            pass_k=(1,),
            use_official_aux_verifier=True,
        ),
        artifacts_dir=tmp_path,
    )
    runner.reward.compute = MagicMock(return_value={
        "syntax": 1.0,
        "sim": 1.0,
        "synth": 1.0,
        "formal": 0.0,
        "total": 1.2,
    })

    def _official_sim(rtl, testbench, reference_rtl, configured_simulator, timeout_sec):
        candidate = rtl.rsplit("module TopModule", 1)[-1]
        passed = "assign zero = 1'b0" in candidate
        return (
            SimResult(
                pass_rate=1.0 if passed else 0.0,
                log=f"Mismatches: {0 if passed else 1} in 1 samples\n",
            ),
            {"simulator": configured_simulator},
        )

    with patch("src.eval.runner._official_sim_with_sv_fallback", side_effect=_official_sim), patch(
        "src.eval.runner.run_sealed_official_judge",
        return_value={"passed": True},
    ):
        result = runner.run_one(_spec())

    selected = next(c for c in result.candidates if c.get("selected"))
    assert selected["best_so_far_rollback"] is True
    assert selected["official_verdict"]["passed"] is True
    assert "assign zero = 1'b0" in (
        tmp_path / "oracle_isolation_probe" / "final_selected_rtl.sv"
    ).read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_sealed_judge_exposes_only_boolean_pass_fail(tmp_path: Path) -> None:
    from src.eval.sealed_judge import run_sealed_official_judge

    verdict = run_sealed_official_judge(
        "module TopModule(output zero); assign zero = 1'b0; endmodule",
        testbench=(
            "module tb; wire zero; TopModule dut(.zero(zero)); "
            "RefModule ref_dut(.zero()); initial begin #1; "
            "if (zero !== 1'b0) $display(\"Mismatches: 1 in 1 samples\"); "
            "else $display(\"Mismatches: 0 in 1 samples\"); $finish; end endmodule"
        ),
        reference_rtl="module RefModule(output zero); assign zero = 1'b0; endmodule",
        simulator="iverilog",
        output_path=tmp_path / "verdict.json",
        receipt_path=tmp_path / "verdict.receipt.json",
    )

    assert verdict == {"passed": True}
    assert json.loads((tmp_path / "verdict.json").read_text(encoding="utf-8")) == {
        "passed": True
    }
    receipt = json.loads((tmp_path / "verdict.receipt.json").read_text(encoding="utf-8"))
    assert len(receipt.get("simulator_code_sha256", "")) == 64
    assert len(receipt.get("quality_tb_code_sha256", "")) == 64


def test_eval_cli_exposes_explicit_reference_isolation_flag() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/eval_run.py", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    assert completed.returncode == 0
    assert "--reference-isolated" in completed.stdout
    assert "--oracle-isolated" not in completed.stdout
    assert "--public-testbench-dir" in completed.stdout
    assert "--dataset-jsonl" in completed.stdout


def test_eval_resume_keeps_the_original_shard_partition(tmp_path) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_run.py"
    spec = importlib.util.spec_from_file_location("eval_run_resume_partition", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "_partition_then_resume")

    specs = [{"task_id": f"task{i}"} for i in range(6)]
    done = tmp_path / "task1"
    done.mkdir()
    (done / "result.json").write_text("{}", encoding="utf-8")

    remaining, shard_size, skipped = module._partition_then_resume(
        specs,
        shard_id=1,
        num_shards=2,
        artifacts_dir=tmp_path,
        resume=True,
    )

    assert shard_size == 3
    assert skipped == 0  # An empty JSON object is not a completed evaluation.
    assert [row["task_id"] for row in remaining] == ["task1", "task3", "task5"]

def test_isolated_rollback_keeps_latest_valid_version(tmp_path):
    old = "module TopModule(output zero); assign zero = 1'b1; endmodule"
    new = "module TopModule(output zero); assign zero = 1'b0; endmodule"
    for label, final in (("valid", new), ("fragment", "module Helper; endmodule"), ("empty", "")):
        root = tmp_path / label
        wf = WorkflowResult(final, bool(final), [], [old, new], None, 0.1, {})
        runner = EvalRunner(_meta(), _runtime([wf]), config=_oracle_isolated_config(), artifacts_dir=root)
        with patch("src.eval.runner.run_sealed_official_judge", return_value={"passed": True}) as judge:
            runner.run_one(_spec())
        judge.assert_called_once()
        assert judge.call_args.args[0] == new
        assert (root / "oracle_isolation_probe/final_selected_rtl.sv").read_text() == new


def test_public_simulation_belongs_to_exact_rtl():
    from types import SimpleNamespace
    from src.eval.runner import _build_replan_state, _extras_from_workflow_result
    from src.eval.sea import public_execution_receipt
    from src.workflow_runtime.runtime import _RecordingSimulator, _RecordingState

    state = _RecordingState()
    old, new, tb = "module a; endmodule", "module b; endmodule", "module tb; endmodule"
    inner = MagicMock(simulator="verilator")
    inner.run.side_effect = [SimResult(pass_rate=1.0), SimResult(pass_rate=0.0, failed_tests=["new failed"])]
    events = []
    state.event_callback = lambda name, **fields: events.append((name, fields))
    sim = _RecordingSimulator(inner, state)
    state.record_rtl(old)
    sim.run(old, tb)
    sim.run(new, tb)  # Workflow used a version it did not register as a step.
    wf = WorkflowResult(old, True, state.trace, [old], None, 0.0, {})
    receipt = public_execution_receipt([wf])
    obs = receipt["events"]
    assert receipt["unregistered_rtls"][obs[1]["rtl_sha256"]] == new
    for i, rtl in enumerate((old, new)):
        digest = hashlib.sha256(rtl.encode()).hexdigest()
        assert obs[i]["rtl_sha256"] == digest
        assert obs[i]["testbench_sha256"] == hashlib.sha256(tb.encode()).hexdigest()
        assert [e for k, e in events if k == "sim_done"][i]["rtl_sha256"] == digest
    assert obs[1]["rtl_step"] is None
    assert _extras_from_workflow_result(new, state.trace)["sim_pass_rate"] == 0.0
    assert _extras_from_workflow_result(old, state.trace)["sim_pass_rate"] == 1.0
    replan = _build_replan_state(SimpleNamespace(workflow_code=""), wf)
    assert replan["prev_sim_pass_rate"] == 1.0
    assert not replan["prev_failed_tests"]
    assert not state.sim_failed_for(old)
    assert state.sim_failed_for(new)
