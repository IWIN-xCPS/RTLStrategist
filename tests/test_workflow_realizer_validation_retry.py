from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.meta_agent.sketch_planner import heuristic_strategy_sketch
from src.meta_agent.workflow_realizer import WorkflowRealizer
from src.meta_agent.workflow_spec import workflow_spec_from_sketch
from src.utils.operation_ledger import OperationLedger


def _spec() -> dict:
    return {
        "task_id": "verimm:retry:1",
        "description": "Design a 2-to-1 mux.",
        "module_signature": "module top_module(input a, b, sel, output y);",
        "metadata": {},
    }


def _resp(text: str, *, tokens: int = 50):
    msg = SimpleNamespace(content=text)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(
        choices=[choice],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=tokens, total_tokens=100 + tokens),
        model_dump=lambda: {"text": text},
    )


def _valid_and_invalid_json(sketch: dict) -> tuple[str, str]:
    valid = workflow_spec_from_sketch(sketch, typed_evidence=True).to_dict()
    invalid = copy.deepcopy(valid)
    invalid["evidence_schema"][0]["consumers"] = ["design"]
    return (
        json.dumps(valid, ensure_ascii=False),
        json.dumps(invalid, ensure_ascii=False),
    )


def test_realizer_validation_retry_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_WORKFLOW_REALIZER_VALIDATION_RETRIES", raising=False)
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    _, invalid_json = _valid_and_invalid_json(sketch)
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("gpt-4o-mini", paper_contract=True, realization_mode="typed")
    gen.client.chat.completions.create = MagicMock(return_value=_resp(invalid_json))
    out = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)
    assert gen.client.chat.completions.create.call_count == 1
    assert out[0].metadata["fallback"] is True


def test_realizer_validation_retry_recovers_and_records_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_VALIDATION_RETRIES", "2")
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    valid_json, invalid_json = _valid_and_invalid_json(sketch)
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("gpt-4o-mini", paper_contract=True, realization_mode="typed")
    gen.client.chat.completions.create = MagicMock(
        side_effect=[_resp(invalid_json, tokens=40), _resp(valid_json, tokens=60)]
    )
    ledger = OperationLedger()
    with ledger.scope():
        out = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)

    assert gen.client.chat.completions.create.call_count == 2
    second_call = gen.client.chat.completions.create.call_args_list[1].kwargs
    second_messages = second_call["messages"]
    assert "incorrect evidence consumers for interface" in second_messages[-1]["content"]
    expected_schema_json = json.dumps(
        json.loads(valid_json)["evidence_schema"], ensure_ascii=False, separators=(",", ":")
    )
    assert expected_schema_json in second_messages[-1]["content"]
    assert "Previous evidence_schema was:" in second_messages[-1]["content"]
    assert "Copy this exact evidence_schema verbatim" in second_messages[-1]["content"]
    assert second_call["temperature"] == 0.0
    assert out[0].metadata["fallback"] is False
    assert out[0].metadata["workflow_spec_validation_error"] is None
    assert len(out[0].metadata["operation_receipts"]) == 2


def test_realizer_validation_retry_escalates_temperature_and_propagates_remote_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_VALIDATION_RETRIES", "2")
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", "1")
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    valid_json, invalid_json = _valid_and_invalid_json(sketch)
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("gpt-4o-mini", paper_contract=True, realization_mode="typed")
    gen.client.chat.completions.create = MagicMock(
        side_effect=[_resp(invalid_json), _resp(invalid_json), _resp(valid_json)]
    )
    out = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)
    assert gen.client.chat.completions.create.call_count == 3
    assert gen.client.chat.completions.create.call_args_list[1].kwargs["temperature"] == 0.0
    assert gen.client.chat.completions.create.call_args_list[2].kwargs["temperature"] == 0.2
    assert out[0].metadata["fallback"] is False

    gen.client.chat.completions.create = MagicMock(
        side_effect=[_resp(invalid_json), ConnectionError("transient drop")]
    )
    with pytest.raises(RuntimeError, match="workflow realizer remote call failed: ConnectionError"):
        gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)


def test_realizer_validation_retry_stays_fail_closed_if_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_VALIDATION_RETRIES", "2")
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    _, invalid_json = _valid_and_invalid_json(sketch)
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("gpt-4o-mini", paper_contract=True, realization_mode="typed")
    gen.client.chat.completions.create = MagicMock(
        side_effect=[_resp(invalid_json), _resp(invalid_json), _resp(invalid_json)]
    )
    out = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)
    assert gen.client.chat.completions.create.call_count == 3
    assert out[0].metadata["fallback"] is True
    assert out[0].metadata["workflow_spec_validation_error"] is not None


def test_validated_panel_retries_unknown_truth_table_evidence_kind_with_allowed_enum() -> None:
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    valid_json, _ = _valid_and_invalid_json(sketch)
    bad_obj = json.loads(valid_json)
    bad_obj["evidence_schema"] = [
        {
            "kind": "truth_table",
            "producer": "interface_contract",
            "consumers": ["design", "repair"],
            "detail": "kmap rows",
        },
        *bad_obj["evidence_schema"][1:],
    ]
    bad_resp = _resp(json.dumps(bad_obj), tokens=30)
    ok_resp = _resp(valid_json, tokens=45)

    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer(
            "gpt-4o-mini",
            paper_contract=True,
            realization_mode="typed",
            require_validated_response=True,
        )
    gen.client.chat.completions.create = MagicMock(side_effect=[bad_resp, ok_resp])
    ledger = OperationLedger()
    with ledger.scope():
        out = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)

    assert gen.client.chat.completions.create.call_count == 2
    first_sys = gen.client.chat.completions.create.call_args_list[0].kwargs["messages"][0]["content"]
    first_user = gen.client.chat.completions.create.call_args_list[0].kwargs["messages"][1]["content"]
    assert "closed set" in first_sys
    assert "truth_table" not in first_sys
    assert "simulation_verdict" in first_sys
    assert 'consumers MUST be exactly' in first_sys
    assert '["design"]' in first_sys
    assert _spec()["task_id"] not in first_user
    second_user = gen.client.chat.completions.create.call_args_list[1].kwargs["messages"][1]["content"]
    assert "unknown or repeated evidence kind: 'truth_table'" in second_user
    assert "Allowed evidence_schema kinds" in second_user
    assert "'interface', 'candidate_rtl', 'simulation_verdict'" in second_user
    assert 'consumers MUST be exactly ["design"]' in second_user
    assert out[0].metadata["fallback"] is False
    assert out[0].metadata["workflow_spec_validation_error"] is None
    assert len(out[0].metadata["operation_receipts"]) == 2


def test_validated_panel_retries_permission_mismatch_with_exact_roles_and_schedule() -> None:
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    sketch["strategy"]["use_planner"] = False
    valid_json, _ = _valid_and_invalid_json(sketch)
    bad_obj = json.loads(valid_json)
    bad_obj["agent_roles"] = sorted(set(bad_obj["agent_roles"]) | {"decomposer"})
    bad_obj["tool_schedule"] = ["decomposition", *bad_obj["tool_schedule"]]
    bad_obj["evidence_schema"] = [
        {"kind": "module_plan", "producer": "decomposition", "consumers": ["design"], "detail": "submodules"},
        *bad_obj["evidence_schema"],
    ]
    bad_resp = _resp(json.dumps(bad_obj), tokens=30)
    ok_resp = _resp(valid_json, tokens=45)

    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer(
            "gpt-4o-mini",
            paper_contract=True,
            realization_mode="typed",
            require_validated_response=True,
        )
    gen.client.chat.completions.create = MagicMock(side_effect=[bad_resp, ok_resp])
    ledger = OperationLedger()
    with ledger.scope():
        out = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)

    assert gen.client.chat.completions.create.call_count == 2
    second_user = gen.client.chat.completions.create.call_args_list[1].kwargs["messages"][1]["content"]
    assert "tool permission mismatch for decomposition" in second_user
    assert "use_planner=False" in second_user
    assert "agent_roles=" in second_user
    assert "tool_schedule=" in second_user
    assert out[0].metadata["fallback"] is False


def test_paper_fallback_retains_all_invalid_provider_receipts():
    sketch = heuristic_strategy_sketch(_spec()).to_dict()
    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        gen = WorkflowRealizer("test", paper_contract=True, realization_mode="typed",
                               require_validated_response=True)
    gen.client.chat.completions.create = MagicMock(side_effect=[
        _resp(json.dumps({"invalid": i}), tokens=20) for i in range(3)
    ])
    with OperationLedger().scope():
        item, = gen.generate_workflow(_spec(), strategy_sketch=sketch, n_candidates=1)
    assert item.metadata["fallback"] is True
    assert item.metadata["fallback_source"] == "validated_sketch"
    assert len(item.metadata["operation_receipts"]) == 3
    assert all(not r["validated"] for r in item.metadata["operation_receipts"])
    assert item.workflow_code.startswith("def run")
