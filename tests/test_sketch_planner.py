import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.meta_agent.sketch_planner import SketchPlanner, _SYSTEM_PROMPT
from src.train.strategy_sft import STRATEGY_SYSTEM_PROMPT


def _spec() -> dict:
    return {
        "task_id": "planner_smoke",
        "description": "Design a synchronous 8-bit counter with active-high reset.",
        "module_signature": (
            "module planner_smoke(input logic clk, input logic rst, "
            "output logic [7:0] count);"
        ),
    }


def _completion(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
    )


def test_learned_planner_uses_the_sft_system_prompt() -> None:
    planner = SketchPlanner(
        mode="learned",
        model="strategy-sft",
        base_url="http://127.0.0.1:1/v1",
    )
    planner.client = MagicMock()
    planner.client.chat.completions.create.return_value = _completion(json.dumps({
        "workflow_family": "cycle_timing_sequential",
        "difficulty": {"tier": "SIMPLE", "score": 2, "confidence": 0.9},
        "task_profile": {
            "design_type": "counter",
            "statefulness": "register",
            "interface_type": "clocked",
            "complexity_drivers": ["stateful"],
            "risk_tags": ["reset_value", "off_by_one_cycle"],
        },
        "verification_utility": {
            "simulation": 0.9,
            "synthesis": 0.2,
            "formal": 0.1,
            "localization": 0.3,
            "decomposition": 0.0,
        },
        "strategy": {
            "workflow_style": "direct_sim_refine",
            "num_candidates": 2,
            "max_refine_rounds": 1,
            "required_checks": ["simulation", "reset"],
            "optional_checks": [],
            "stop_condition": "simulation_pass",
            "use_planner": False,
            "use_simulator": True,
            "use_synthesis": False,
            "use_formal": False,
            "use_localizer": False,
        },
        "constraints": {
            "must_preserve_ports": True,
            "must_check_reset": True,
            "must_check_width": False,
            "avoid_extra_modules": True,
        },
        "rationale": "Counter with reset and cycle-boundary risk.",
    }))

    planner.plan(_spec())

    messages = planner.client.chat.completions.create.call_args.kwargs["messages"]
    assert _SYSTEM_PROMPT == STRATEGY_SYSTEM_PROMPT
    assert messages[0] == {"role": "system", "content": STRATEGY_SYSTEM_PROMPT}


def test_learned_planner_uses_stable_eval_seed_per_task(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_EVAL_SEED", "42")
    planner = SketchPlanner(mode="learned", model="strategy-sft")
    planner.client = MagicMock()
    planner.client.chat.completions.create.return_value = _completion("{}")

    planner.plan(_spec())
    planner.plan(_spec())
    other = _spec()
    other["task_id"] = "other-task"
    planner.plan(other)

    seeds = [
        call.kwargs["seed"]
        for call in planner.client.chat.completions.create.call_args_list
    ]
    assert seeds[0] == seeds[1]
    assert seeds[2] != seeds[0]


def test_learned_planner_can_fail_closed_for_formal_evaluation(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "1")
    planner = SketchPlanner(
        mode="learned",
        model="strategy-grpo",
        base_url="http://127.0.0.1:1/v1",
    )
    planner.client = MagicMock()
    planner.client.chat.completions.create.side_effect = ValueError("invalid JSON")

    with pytest.raises(RuntimeError, match="SketchPlanner remote inference failed"):
        planner.plan(_spec())


def test_remote_planner_preserves_long_spec_tail_and_interface() -> None:
    planner = SketchPlanner(mode="learned", model="strategy-sft")
    planner.client = MagicMock()
    planner.client.chat.completions.create.return_value = _completion("{}")
    spec = _spec()
    spec["description"] = "public requirement " * 200 + "TAIL_RESET_REQUIREMENT"
    planner.plan(spec)
    prompt = planner.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "TAIL_RESET_REQUIREMENT" in prompt
    assert spec["module_signature"] in prompt


def test_remote_revision_preserves_long_spec_tail_and_interface() -> None:
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    planner = SketchPlanner(mode="learned", model="strategy-sft")
    planner.client = MagicMock()
    planner.client.chat.completions.create.return_value = _completion(json.dumps({"strategy_delta": {"strategy": {"use_localizer": True}}}))
    spec = _spec()
    spec["description"] = "public requirement " * 200 + "TAIL_REVISION_REQUIREMENT"
    incumbent = heuristic_strategy_sketch(spec)
    incumbent.strategy.use_localizer = False
    planner.revise(spec, incumbent, {"failure_signature": "cycle_timing"})
    prompt = planner.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "TAIL_REVISION_REQUIREMENT" in prompt
    assert spec["module_signature"] in prompt


def test_training_prompts_preserve_full_public_specification() -> None:
    pytest.importorskip("datasets")
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.train.strategy_sft import _record_to_messages
    from src.train.strategy_grpo import _build_dataset
    from src.train.strategy_data import normalize_training_record
    spec = _spec()
    spec["description"] = "public requirement " * 200 + "TAIL_TRAINING_REQUIREMENT"
    row = normalize_training_record({"task_id": spec["task_id"], "spec": spec,
        "strategy_sketch": heuristic_strategy_sketch(spec).to_dict()})
    messages = _record_to_messages(row)
    assert "TAIL_TRAINING_REQUIREMENT" in messages[1]["content"]
    assert spec["module_signature"] in messages[1]["content"]
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]
    prompt = _build_dataset([row], Tokenizer())[0]["prompt"]
    assert "TAIL_TRAINING_REQUIREMENT" in prompt
    assert spec["module_signature"] in prompt


def test_structured_json_options_gates_on_env_and_non_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.meta_agent.sketch_planner import structured_json_options

    model = "gpt-4o-mini"
    monkeypatch.delenv("RTLSTRATEGIST_JSON_OBJECT_MODE", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_JSON_DISABLE_THINKING", raising=False)
    assert structured_json_options(model, "https://api.openai.com/v1") == {}

    monkeypatch.setenv("RTLSTRATEGIST_JSON_OBJECT_MODE", "1")
    assert structured_json_options(model, "https://api.openai.com/v1") == {
        "response_format": {"type": "json_object"},
    }
    assert structured_json_options(model, "http://127.0.0.1:18746/v1") == {}

    monkeypatch.delenv("RTLSTRATEGIST_JSON_OBJECT_MODE", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_JSON_DISABLE_THINKING", "1")
    assert structured_json_options(model, "https://api.openai.com/v1") == {
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    assert structured_json_options(model, "http://127.0.0.1:18746/v1") == {}

    monkeypatch.setenv("RTLSTRATEGIST_JSON_OBJECT_MODE", "1")
    assert structured_json_options(model, "https://api.openai.com/v1") == {
        "response_format": {"type": "json_object"},
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    assert structured_json_options(model, "http://127.0.0.1:18746/v1") == {}


def test_teacher_planner_adds_strict_key_instruction() -> None:
    planner = SketchPlanner(
        mode="teacher",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
    )
    planner.client = MagicMock()
    planner.client.chat.completions.create.return_value = _completion("{}")
    planner.plan(_spec())
    sys_msg = planner.client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    assert "never add extra keys" in sys_msg


def test_teacher_planner_plan_and_revise_retry_once_on_schema_error(monkeypatch) -> None:
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch

    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "1")
    planner = SketchPlanner(
        mode="teacher",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
    )
    planner.client = MagicMock()

    valid_sketch = heuristic_strategy_sketch(_spec()).to_dict()
    invalid_sketch = json.loads(json.dumps(valid_sketch))
    invalid_sketch["strategy"]["required_checks"] = ["simulation", "width"]
    invalid_sketch["strategy"]["optional_checks"] = ["width"]  # disjoint violation

    planner.client.chat.completions.create.side_effect = [
        _completion(json.dumps(invalid_sketch)),
        _completion(json.dumps(valid_sketch)),
        _completion(json.dumps({"workflow_family": "cycle_timing_sequential"})),  # missing strategy_delta
        _completion(json.dumps({"strategy_delta": {"strategy": {"use_localizer": True, "max_refine_rounds": 3}}})),
    ]

    sketch = planner.plan(_spec())
    assert sketch.strategy.required_checks == valid_sketch["strategy"]["required_checks"]
    assert planner.usage_total == {"prompt": 20, "completion": 40, "calls": 2}

    decision = planner.revise(_spec(), sketch, {"failure_signature": "cycle_timing"})
    assert decision == {"strategy_delta": {"strategy": {"use_localizer": True, "max_refine_rounds": 3}}}
    assert planner.usage_total == {"prompt": 40, "completion": 80, "calls": 4}
    rev_sys = planner.client.chat.completions.create.call_args_list[2].kwargs["messages"][0]["content"]
    assert '"strategy_delta"' in rev_sys
    rev_retry_user = planner.client.chat.completions.create.call_args_list[3].kwargs["messages"][-1]["content"]
    assert "Schema validation error:" in rev_retry_user


def test_adaptation_prompt_and_heuristic_preserve_matching_family(monkeypatch) -> None:
    from src.meta_agent.sketch_planner import (
        ADAPTATION_SYSTEM_PROMPT,
        SketchPlanner,
        heuristic_strategy_sketch,
    )

    assert "avoid previously failed workflow families" not in ADAPTATION_SYSTEM_PROMPT.lower()
    assert "preserve the incumbent" in ADAPTATION_SYSTEM_PROMPT.lower()

    arith_spec = {
        "task_id": "fp16_mul_test",
        "description": "Design a 16-bit floating point multiplier.",
        "module_signature": "module TopModule(input [15:0] a, b, output [15:0] result);",
    }
    arith_sketch = heuristic_strategy_sketch(arith_spec)
    assert arith_sketch.workflow_family == "datapath_arithmetic"

    arith_sketch.strategy.use_localizer = False
    arith_sketch.strategy.workflow_style = "direct_sim_refine"
    planner_h = SketchPlanner(mode="heuristic")
    decision_h = planner_h.revise(
        arith_spec,
        arith_sketch,
        {
            "replan_reason": "local_refine_budget_available_or_exhausted",
            "failure_signature": "generic_sim_failure",
            "suggested_family_switch": "boolean_truth_table",
        },
    )
    assert "workflow_family" not in decision_h["strategy_delta"]
    assert decision_h["strategy_delta"]["strategy"]["use_localizer"] is True

    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "1")
    planner_t = SketchPlanner(
        mode="teacher",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
    )
    planner_t.client = MagicMock()
    planner_t.client.chat.completions.create.return_value = _completion(
        json.dumps({"strategy_delta": {"strategy": {"use_localizer": True, "workflow_style": "debug_localize_refine"}}})
    )
    decision_t = planner_t.revise(arith_spec, arith_sketch, {"failure_signature": "generic_sim_failure"})
    assert "workflow_family" not in decision_t["strategy_delta"]
    rev_sys = planner_t.client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    assert "never switch sequential/fsm/arithmetic" in rev_sys.lower()
    assert "omit \"workflow_family\"" in rev_sys.lower()


def test_sketch_planner_records_ledger_cost_status_for_local_and_remote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.meta_agent.sketch_planner import SketchPlanner, heuristic_strategy_sketch
    from src.utils.operation_ledger import OperationLedger

    spec = {
        "task_id": "ledger_probe",
        "description": "4-bit synchronous counter",
        "module_signature": "module TopModule(input clk, output [3:0] q);",
    }
    valid_plan = json.dumps(heuristic_strategy_sketch(spec).to_dict())

    # Remote planner mode logs estimated_published_rate into active OperationLedger
    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "1")
    remote_planner = SketchPlanner(
        mode="teacher",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
    )
    remote_planner.client = MagicMock()
    remote_planner.client.chat.completions.create.return_value = _completion(valid_plan)
    remote_ledger = OperationLedger()
    with remote_ledger.scope():
        remote_planner.plan(spec)
    remote_records = remote_ledger.records()
    assert len(remote_records) == 1
    assert next(iter(remote_records.values()))["cost_status"] == "estimated_published_rate"

    # Local loopback planner mode logs not_applicable_local into active OperationLedger
    monkeypatch.setenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "0")
    local_planner = SketchPlanner(
        mode="learned",
        model="rtlstrategist-cfa-80",
        base_url="http://127.0.0.1:18814/v1",
    )
    local_planner.client = MagicMock()
    local_planner.client.chat.completions.create.return_value = _completion(valid_plan)
    local_ledger = OperationLedger()
    with local_ledger.scope():
        local_planner.plan(spec)
    local_records = local_ledger.records()
    assert len(local_records) == 1
    assert next(iter(local_records.values()))["cost_status"] == "not_applicable_local"


def test_json_loaders_strip_thinking_prefix() -> None:
    from src.meta_agent.sketch_planner import _load_json_object
    from src.meta_agent.workflow_realizer import _parse_json_object

    raw = '<think>internal reasoning step</think>\n```json\n{"ok": true}\n```'
    assert _load_json_object(raw) == {"ok": True}
    assert _parse_json_object(raw) == {"ok": True}


def test_validate_strategy_sketch_reports_invalid_items_and_allowed_values() -> None:
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.strategy_sketch import COMPLEXITY_DRIVERS, validate_strategy_sketch

    data = heuristic_strategy_sketch(_spec()).to_dict()
    data["task_profile"]["complexity_drivers"] = ["stateful", "reset_polarity"]
    with pytest.raises(ValueError) as exc:
        validate_strategy_sketch(data)
    msg = str(exc.value)
    assert "invalid StrategySketch list task_profile.complexity_drivers" in msg
    assert "reset_polarity" in msg
    assert str(list(COMPLEXITY_DRIVERS)) in msg
