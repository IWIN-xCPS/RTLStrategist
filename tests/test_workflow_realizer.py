from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.meta_agent.workflow_realizer import WorkflowRealizer
from src.utils.operation_ledger import OperationLedger
from src.workflow_runtime.sandbox import dry_run_with_mock, static_check


def _spec():
    return {
        "task_id": "p",
        "description": "APB slave with valid ready handshake",
        "module_signature": "module top(input clk, input rst, output ready);",
        "testbench": "module tb; endmodule",
        "reference_rtl": None,
        "metadata": {"difficulty": "Hard"},
    }


def _resp(content: str):
    r = MagicMock()
    r.choices = [MagicMock(message=MagicMock(content=content), finish_reason="stop")]
    return r


def _workflow_spec_json(family: str = "protocol_transaction") -> str:
    return (
        '{"family":"' + family + '","agent_roles":["designer","simulator"],'
        '"tool_schedule":["interface_contract","design","simulation","waveform_localize_refine"],'
        '"evidence_schema":["handshake invariant"],'
        '"repair_policy":{"max_refine_rounds":2,"target":"repair hold rule"},'
        '"stop_condition":"simulation_pass","fallback":{"online_replan":true}}'
    )


def test_workflow_realizer_renders_model_workflow_spec() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(
        '{"family":"protocol_transaction","agent_roles":["designer","simulator"],'
        '"tool_schedule":["interface_contract","design","simulation","waveform_localize_refine"],'
        '"evidence_schema":["handshake invariant"],'
        '"repair_policy":{"max_refine_rounds":2,"target":"repair hold rule"},'
        '"stop_condition":"simulation_pass","fallback":{"online_replan":true}}'
    ))
    out = gen.generate_workflow(_spec(), n_candidates=1)
    assert len(out) == 1
    assert out[0].metadata["workflow_ir"] is True
    assert out[0].metadata["workflow_spec"]["family"] == "protocol_transaction"
    static_check(out[0].workflow_code)
    assert dry_run_with_mock(out[0].workflow_code) is None


def test_workflow_realizer_falls_back_to_sketch_spec_on_bad_json() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(return_value=_resp("not json"))
    out = gen.generate_workflow(_spec(), n_candidates=1)
    assert out[0].metadata["workflow_spec"]["family"] == "protocol_transaction"
    assert "def run(spec, runtime)" in out[0].workflow_code


def test_workflow_realizer_tops_up_single_choice_gateway_response() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(side_effect=[
        _resp(_workflow_spec_json()),
        _resp(_workflow_spec_json("fsm_state_table")),
        _resp(_workflow_spec_json("cycle_timing_sequential")),
    ])

    out = gen.generate_workflow(_spec(), n_candidates=3)

    assert len(out) == 3
    assert gen.client.chat.completions.create.call_count == 3
    assert gen.client.chat.completions.create.call_args_list[0].kwargs["n"] == 3
    assert [c.kwargs["n"] for c in gen.client.chat.completions.create.call_args_list[1:]] == [1, 1]
    assert out[1].metadata["fallback_singleton"] is True
    assert out[2].metadata["fallback_singleton"] is True


def test_workflow_realizer_threads_replan_task_rules_into_prompt_and_workflow() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(_workflow_spec_json()))

    out = gen.generate_workflow(
        _spec(),
        n_candidates=1,
        replan_state={
            "task_rules": [
                "Sample external inputs only at transaction start.",
                "Completion signal is a single-cycle pulse.",
            ],
            "task_rule_sources": ["official_trace", "reference_delta"],
        },
    )

    prompt = gen.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "Runtime task-specific rules" in prompt
    assert "Sample external inputs only at transaction start." in prompt
    wf_spec = out[0].metadata["workflow_spec"]
    assert "task_rules" in wf_spec["repair_policy"]
    assert "Completion signal is a single-cycle pulse." in out[0].workflow_code


def test_workflow_realizer_does_not_apply_unapproved_evidence_family_switch() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(
        _workflow_spec_json("fsm_state_table")
    ))
    original = {
        "workflow_family": "protocol_transaction",
        "difficulty": {"tier": "COMPLEX"},
        "task_profile": {"design_type": "protocol"},
    }

    out = gen.generate_workflow(
        _spec(),
        n_candidates=1,
        strategy_sketch=original,
        replan_state={
            "current_family": "protocol_transaction",
            "suggested_family_switch": "fsm_state_table",
            "failure_signature": "state_transition_error",
        },
    )

    prompt = gen.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "RTL workflow family: protocol_transaction" in prompt
    assert out[0].metadata["workflow_spec"]["family"] == "protocol_transaction"
    assert out[0].metadata["family_switch_from"] is None
    assert out[0].metadata["family_switch_to"] is None
    assert original["workflow_family"] == "protocol_transaction"


def test_no_planner_realization_does_not_invoke_heuristic() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy", realization_mode="no_planner")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(
        _workflow_spec_json("protocol_transaction")
    ))

    with patch(
        "src.meta_agent.workflow_realizer.heuristic_strategy_sketch",
        side_effect=AssertionError("no-planner mode leaked heuristic planning"),
    ):
        out = gen.generate_workflow(_spec(), n_candidates=1, strategy_sketch=None)

    prompt = gen.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "StrategySketch" not in prompt
    assert out[0].metadata["realization_mode"] == "no_planner"
    assert out[0].metadata["workflow_spec"]["family"] == "protocol_transaction"
    static_check(out[0].workflow_code)


def test_direct_untyped_realization_returns_raw_python_without_renderer() -> None:
    raw_workflow = (
        "```python\n"
        "def run(spec, runtime):\n"
        "    return runtime.designer.generate(spec.get('description') or '')\n"
        "```"
    )
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy", realization_mode="direct_untyped")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(raw_workflow))

    out = gen.generate_workflow(
        _spec(),
        n_candidates=1,
        strategy_sketch={"workflow_family": "protocol_transaction"},
    )

    assert out[0].workflow_code == (
        "def run(spec, runtime):\n"
        "    return runtime.designer.generate(spec.get('description') or '')"
    )
    assert out[0].metadata["workflow_ir"] is False
    assert out[0].metadata["realization_mode"] == "direct_untyped"
    assert "workflow_spec" not in out[0].metadata

    prompt = gen.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    compact_prompt = " ".join(prompt.split())
    assert "spec is a mapping" in compact_prompt
    assert 'spec.get("description")' in compact_prompt
    assert "designer.generate(spec_text, plan=None, constraints=None, in_context_rtls=None)" in compact_prompt
    assert "simulator.run(rtl, testbench, timeout_sec=60) -> SimResult" in compact_prompt
    assert "SimResult.pass_rate" in compact_prompt
    assert "There is no SimResult.passed field" in compact_prompt


def test_workflow_realizer_records_remote_fallback_error(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", raising=False)
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen._create = MagicMock(side_effect=RuntimeError("gateway unavailable"))

    out = gen.generate_workflow(_spec(), n_candidates=1)

    assert out[0].metadata["fallback"] is True
    assert out[0].metadata["fallback_error"] == "RuntimeError: gateway unavailable"


def test_workflow_realizer_formal_mode_rejects_silent_remote_fallback(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", "1")
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen._create = MagicMock(side_effect=RuntimeError("gateway unavailable"))

    with pytest.raises(RuntimeError, match="workflow realizer remote call failed"):
        gen.generate_workflow(_spec(), n_candidates=1)


def test_workflow_realizer_none_sampling_uses_default_parameters() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy", sampling=None)
    gen.client.chat.completions.create = MagicMock(return_value=_resp(_workflow_spec_json()))

    gen.generate_workflow(_spec(), n_candidates=1)

    kwargs = gen.client.chat.completions.create.call_args.kwargs
    assert kwargs["temperature"] == 0.2
    assert kwargs["top_p"] == 0.95


def test_workflow_realizer_records_operation_provenance() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer(
            "gpt-4o-mini",
            base_url="https://api.openai.com/v1",
        )
    response = _resp(_workflow_spec_json())
    response.usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    gen.client.chat.completions.create = MagicMock(return_value=response)
    ledger = OperationLedger()

    with ledger.scope():
        out = gen.generate_workflow(_spec(), n_candidates=1)

    row = next(iter(ledger.records().values()))
    assert row["status"] == "succeeded"
    assert row["cost_status"] == "estimated_published_rate"
    assert row["quota_preflight"] == "provider_usage_receipt"
    assert row["price_source"] == "published_api_rates"
    assert out[0].metadata["operation_receipts"][0]["operation_id"] == row["operation_id"]


def test_workflow_realizer_uses_matched_seed_for_cfa_pair_and_repeat() -> None:
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(_workflow_spec_json()))

    baseline = _spec()
    baseline["task_id"] = "task__cfa__baseline"
    baseline["metadata"].update({
        "grpo_cfa_original_task_id": "task",
        "grpo_cfa_repeat_index": 0,
    })
    intervention = _spec()
    intervention["task_id"] = "task__cfa__candidate"
    intervention["metadata"].update({
        "grpo_cfa_original_task_id": "task",
        "grpo_cfa_repeat_index": 0,
    })
    next_repeat = _spec()
    next_repeat["task_id"] = "task__cfa__repeat1"
    next_repeat["metadata"].update({
        "grpo_cfa_original_task_id": "task",
        "grpo_cfa_repeat_index": 1,
    })

    gen.generate_workflow(baseline, n_candidates=1)
    gen.generate_workflow(intervention, n_candidates=1)
    gen.generate_workflow(next_repeat, n_candidates=1)

    seeds = [call.kwargs["seed"] for call in gen.client.chat.completions.create.call_args_list]
    assert seeds[0] == seeds[1]
    assert seeds[2] != seeds[0]


def test_workflow_realizer_uses_stable_eval_seed_per_task(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_EVAL_SEED", "42")
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("dummy")
    gen.client.chat.completions.create = MagicMock(
        return_value=_resp(_workflow_spec_json())
    )

    first = _spec()
    first["task_id"] = "eval-task-a"
    second = _spec()
    second["task_id"] = "eval-task-b"
    gen.generate_workflow(first, n_candidates=1)
    gen.generate_workflow(first, n_candidates=1)
    gen.generate_workflow(second, n_candidates=1)

    seeds = [call.kwargs["seed"] for call in gen.client.chat.completions.create.call_args_list]
    assert seeds[0] == seeds[1]
    assert seeds[2] != seeds[0]
