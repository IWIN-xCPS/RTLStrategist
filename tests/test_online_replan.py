"""Unit tests for online re-planning (per-candidate in-place upgrade).

When online_replan is enabled and a candidate yields sim < 1.0, the runner passes execution
state (replan_state) back to the workflow generator to produce a revised workflow and retries.
Better results upgrade the candidate slot in-place without appending or reordering candidates,
preserving standard pass@k run-level semantics.
"""
from __future__ import annotations

import hashlib
from dataclasses import fields
from pathlib import Path
from unittest.mock import MagicMock, patch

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
        return WorkflowRuntime(LLMConfig(backend="vllm-local", model="dummy"),
                               workdir=tmp_path)


def _make_meta():
    meta = MagicMock()
    meta.experience_memory = None
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    return meta


def _gen(content: str, metadata: dict | None = None):
    from src.meta_agent.workflow_types import GeneratedWorkflow
    return GeneratedWorkflow(reasoning="", workflow_code=content, metadata=metadata or {})


_OK_CODE = "def run(spec, runtime):\n    runtime.record_rtl('x')\n    return 'module m; endmodule'\n"


def _wf(rtl: str, pass_rate: float, failed=None, err=None):
    rtl_sha = hashlib.sha256(rtl.encode("utf-8")).hexdigest()
    tc = ToolCall(tool="verilator", inputs={"rtl_step": 0}, stdout="", stderr="",
                  return_code=0, duration_sec=0.1,
                  artifacts={"pass_rate": pass_rate,
                             "rtl_sha256": rtl_sha,
                             "failed_tests": failed or [], "error_msg": err})
    return WorkflowResult(rtl=rtl, success=(pass_rate >= 1.0), trace=[tc],
                          intermediate_rtls=[rtl], error=err, wall_time_sec=0.1,
                          token_usage={})


def _rw(sim: float):
    syn, synth = 1.0, (1.0 if sim >= 1.0 else 0.0)
    total = 3.0 * sim + (0.5 * syn + 0.5 * synth) * sim + 0.1 * syn * (1 - sim)
    return {"syntax": syn, "sim": sim, "synth": synth, "formal": 0.0,
            "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": total}


def _runner(tmp_path, meta, rt, **cfg_kw):
    from src.eval.runner import EvalConfig, EvalRunner
    cfg_kw.setdefault("n_candidates_by_tier", {"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1})
    return EvalRunner(meta, rt, config=EvalConfig(pass_k=(1,), **cfg_kw))


def test_replan_invoked_with_populated_state(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[[_gen(_OK_CODE)], [_gen(_OK_CODE)]])
    rt.execute_workflow = MagicMock(side_effect=[
        _wf("bad", 0.5, failed=["tc3"], err="mismatch"), _wf("good", 1.0)])
    runner = _runner(tmp_path, meta, rt, online_replan=True, replan_max_rounds=1)
    runner.reward.compute = MagicMock(side_effect=[_rw(0.5), _rw(1.0)])
    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        sr = runner.run_one(_spec())
    assert meta.generate_workflow.call_count == 2
    rs = meta.generate_workflow.call_args_list[1].kwargs.get("replan_state")
    assert isinstance(rs, dict)
    assert rs.get("prev_workflow_code") == _OK_CODE
    assert rs.get("prev_sim_pass_rate") == 0.5
    assert rs.get("failure_signature") is not None
    assert "do_not_repeat" in rs
    assert "tc3" in (rs.get("prev_failed_tests") or [])
    # In-place upgrade: candidate 0 sim becomes 1.0 -> pass@1 True
    assert sr.candidates[0]["reward"]["sim"] == 1.0
    assert sr.pass_at_k[1] is True
    assert sr.replanned is True
    assert sr.replan_rounds == 1
    assert sr.candidates[0]["replan_trigger"]["reason"]


def test_blind_retry_uses_same_gate_without_failure_state(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[[_gen(_OK_CODE)], [_gen(_OK_CODE)]])
    rt.execute_workflow = MagicMock(side_effect=[
        _wf("bad", 0.5, failed=["tc3"], err="mismatch"),
        _wf("good", 1.0),
    ])
    runner = _runner(
        tmp_path,
        meta,
        rt,
        online_replan=True,
        replan_max_rounds=1,
        replan_feedback_mode="blind",
    )
    runner.reward.compute = MagicMock(side_effect=[_rw(0.5), _rw(1.0)])

    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        sr = runner.run_one(_spec())

    retry_call = meta.generate_workflow.call_args_list[1]
    assert retry_call.kwargs["replan_state"] is None
    assert retry_call.kwargs["strategy_sketch"] == sr.strategy_sketch
    assert sr.pass_at_k[1] is True
    assert sr.replanned is True
    assert sr.replan_rounds == 1


def test_workflow_call_cap_applies_to_initial_and_retry(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[[_gen(_OK_CODE)], [_gen(_OK_CODE)]])
    rt.execute_workflow = MagicMock(side_effect=[
        _wf("bad", 0.5, failed=["tc3"], err="mismatch"),
        _wf("good", 1.0),
    ])
    runner = _runner(
        tmp_path,
        meta,
        rt,
        max_workflow_calls=4,
        online_replan=True,
        replan_max_rounds=1,
    )
    runner.reward.compute = MagicMock(side_effect=[_rw(0.5), _rw(1.0)])

    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        runner.run_one(_spec())

    assert [call.kwargs["max_calls"] for call in rt.execute_workflow.call_args_list] == [4, 4]


def test_default_runner_does_not_cap_existing_workflows(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(return_value=[_gen(_OK_CODE)])
    rt.execute_workflow = MagicMock(return_value=_wf("good", 1.0))
    runner = _runner(tmp_path, meta, rt)
    runner.reward.compute = MagicMock(return_value=_rw(1.0))

    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        runner.run_one(_spec())

    assert rt.execute_workflow.call_args.kwargs["max_calls"] is None
    assert runner.config.replan_feedback_mode == "evidence"


def test_ablation_controls_are_appended_to_eval_config_signature() -> None:
    from src.eval.runner import EvalConfig

    names = [field.name for field in fields(EvalConfig)]

    assert names[:5] == [
        "pass_k",
        "n_candidates",
        "timeout_sec",
        "reasoning_budget",
        "budget_planner",
    ]
    assert names[-2:] == ["max_workflow_calls", "replan_feedback_mode"]


def test_no_replan_when_first_passes(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[[_gen(_OK_CODE)]])
    rt.execute_workflow = MagicMock(side_effect=[_wf("good", 1.0)])
    runner = _runner(tmp_path, meta, rt, online_replan=True, replan_max_rounds=2)
    runner.reward.compute = MagicMock(side_effect=[_rw(1.0)])
    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        sr = runner.run_one(_spec())
    assert meta.generate_workflow.call_count == 1  # passed on first try, no replan
    assert sr.pass_at_k[1] is True
    assert sr.replanned is False


def test_replan_disabled_by_default(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[[_gen(_OK_CODE)]])
    rt.execute_workflow = MagicMock(side_effect=[_wf("bad", 0.5, failed=["x"])])
    runner = _runner(tmp_path, meta, rt)  # online_replan defaults to False
    runner.reward.compute = MagicMock(side_effect=[_rw(0.5)])
    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        sr = runner.run_one(_spec())
    assert meta.generate_workflow.call_count == 1  # no replan
    assert sr.pass_at_k[1] is False
    assert sr.replanned is False


def test_replan_respects_max_rounds(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[
        [_gen(_OK_CODE)], [_gen(_OK_CODE)], [_gen(_OK_CODE)]])
    rt.execute_workflow = MagicMock(side_effect=[
        _wf("a", 0.3), _wf("b", 0.4), _wf("c", 0.5)])  # never passes
    runner = _runner(tmp_path, meta, rt, online_replan=True, replan_max_rounds=2)
    runner.reward.compute = MagicMock(side_effect=[_rw(0.3), _rw(0.4), _rw(0.5)])
    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        sr = runner.run_one(_spec())
    assert meta.generate_workflow.call_count == 3  # 1 initial + 2 replans
    assert sr.replan_rounds == 2
    assert sr.pass_at_k[1] is False
    # Keep best in-place (the sim=0.5 attempt)
    assert sr.candidates[0]["reward"]["sim"] == 0.5


def test_replan_state_suggests_family_switch_from_handshake_failure(tmp_path: Path) -> None:
    meta, rt = _make_meta(), _make_runtime(tmp_path)
    switched_code = _OK_CODE + "# protocol_transaction retry\n"
    meta.generate_workflow = MagicMock(side_effect=[
        [_gen(_OK_CODE, {"workflow_family": "protocol_handshake"})],
        [_gen(switched_code, {"workflow_family": "protocol_transaction"})],
    ])
    rt.execute_workflow = MagicMock(side_effect=[
        _wf("bad", 0.5, failed=["valid dropped while ready was low"], err="handshake mismatch"),
        _wf("good", 1.0),
    ])
    runner = _runner(tmp_path, meta, rt, online_replan=True, replan_max_rounds=1)
    runner.reward.compute = MagicMock(side_effect=[_rw(0.5), _rw(1.0)])
    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        sr = runner.run_one(_spec())
    rs = meta.generate_workflow.call_args_list[1].kwargs.get("replan_state")
    assert rs["failure_signature"] == "protocol_handshake"
    assert rs["suggested_family_switch"] == "protocol_transaction"
    assert sr.candidates[0]["replan_family_switch"] is True


def test_outer_replan_applies_planner_delta_before_fixed_realizer(tmp_path: Path) -> None:
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch

    meta, rt = _make_meta(), _make_runtime(tmp_path)
    meta.generate_workflow = MagicMock(side_effect=[
        [_gen(_OK_CODE, {"workflow_spec": {"family": "boolean_truth_table"}})],
        [_gen(_OK_CODE + "# revised\n", {"workflow_spec": {"family": "protocol_transaction"}})],
    ])
    rt.execute_workflow = MagicMock(side_effect=[
        _wf("bad", 0.2, failed=["valid ready handshake mismatch"], err="handshake mismatch"),
        _wf("good", 1.0),
    ])
    planner = MagicMock()
    planner.usage_total = {"prompt": 0, "completion": 0, "calls": 0}
    planner.plan.return_value = heuristic_strategy_sketch(_spec())
    planner.revise.return_value = {
        "strategy_delta": {"workflow_family": "protocol_transaction"},
        "rationale": "protocol residual",
    }
    runner = _runner(
        tmp_path, meta, rt, online_replan=True, replan_max_rounds=1,
        strategy_planner=planner, candidate_budget_cap=1,
    )
    runner.reward.compute = MagicMock(side_effect=[_rw(0.2), _rw(1.0)])

    with patch("src.eval.runner.dry_run_with_mock", return_value=None):
        result = runner.run_one(_spec())

    revised = meta.generate_workflow.call_args_list[1].kwargs["strategy_sketch"]
    assert revised["workflow_family"] == "protocol_transaction"
    assert result.candidates[0]["strategy_revisions"][0]["strategy_delta"] == {
        "workflow_family": "protocol_transaction"
    }
