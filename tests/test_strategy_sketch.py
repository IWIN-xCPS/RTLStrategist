from __future__ import annotations

import json
import pytest

from src.meta_agent.strategy_sketch import (
    sketch_from_json,
    normalize_strategy_sketch,
    render_strategy_sketch_for_prompt,
    strategy_sketch_json_schema,
    validate_strategy_sketch,
)
from src.meta_agent.sketch_planner import _load_json_object, heuristic_strategy_sketch


def _spec(desc: str, difficulty: str | None = None) -> dict:
    md = {"difficulty": difficulty} if difficulty else {}
    return {
        "task_id": "x",
        "description": desc,
        "module_signature": "module top(input clk, input rst, output [7:0] out);",
        "testbench": None,
        "reference_rtl": None,
        "metadata": md,
    }


def test_strategy_sketch_normalizes_enums_and_ranges() -> None:
    c = normalize_strategy_sketch({
        "workflow_family": "protocol_transaction",
        "difficulty": {"tier": "BAD", "score": 99, "confidence": 2.0},
        "task_profile": {
            "design_type": "fsm",
            "statefulness": "fsm",
            "interface_type": "valid_ready",
            "complexity_drivers": ["wide_signal", "nope"],
            "risk_tags": ["width_mismatch", "bad"],
        },
        "verification_utility": {"simulation": 2.0, "formal": -1.0},
        "strategy": {
            "workflow_style": "direct",
            "num_candidates": 99,
            "required_checks": ["simulation", "bad"],
            "optional_checks": ["formal"],
            "stop_condition": "all_required_checks_pass",
        },
    })
    assert c.difficulty.tier == "STANDARD"
    assert c.workflow_family == "protocol_transaction"
    assert c.difficulty.score == 10
    assert c.difficulty.confidence == 1.0
    assert c.task_profile.complexity_drivers == ["wide_signal"]
    assert c.task_profile.statefulness == "fsm"
    assert c.task_profile.interface_type == "valid_ready"
    assert c.verification_utility.simulation == 1.0
    assert c.verification_utility.formal == 0.0
    assert c.strategy.num_candidates == 16
    assert c.strategy.required_checks == ["simulation"]
    assert c.strategy.optional_checks == ["formal"]
    assert c.strategy.stop_condition == "all_required_checks_pass"


def test_sketch_from_json_falls_back_on_invalid_json() -> None:
    c = sketch_from_json("{not json")
    assert c.difficulty.tier == "STANDARD"


def test_render_strategy_sketch_for_prompt_contains_json() -> None:
    text = render_strategy_sketch_for_prompt(normalize_strategy_sketch({}))
    assert "StrategySketch JSON" in text
    assert "```json" in text
    data = text.split("```json\n", 1)[1].split("\n```", 1)[0]
    assert json.loads(data)["schema_version"] == "1.0"
    assert json.loads(data)["workflow_family"] == "boolean_truth_table"


def test_strict_validator_rejects_unknown_fields_before_normalization() -> None:
    raw = normalize_strategy_sketch({}).to_dict()
    raw["oracle_hint"] = "private"
    with pytest.raises(ValueError, match="unknown StrategySketch fields"):
        validate_strategy_sketch(raw)


def test_strategy_sketch_json_schema_is_closed_and_bounded() -> None:
    schema = strategy_sketch_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["properties"]["task_profile"]["additionalProperties"] is False
    assert schema["properties"]["task_profile"]["properties"]["risk_tags"]["maxItems"] == 8
    assert schema["properties"]["strategy"]["properties"]["num_candidates"] == {
        "type": "integer", "minimum": 1, "maximum": 16,
    }
    assert schema["properties"]["constraints"]["required"] == [
        "must_preserve_ports", "must_check_reset", "must_check_width",
        "avoid_extra_modules",
    ]


def test_json_object_parser_accepts_one_fenced_json_object() -> None:
    assert _load_json_object('```json\n{"ok": true}\n```') == {"ok": True}
    assert _load_json_object('```\n{"ok": true}\n```') == {"ok": True}


def test_json_object_parser_still_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _load_json_object('{"ok": true, "ok": false}')


def test_heuristic_strategy_sketch_for_fsm_is_complex_and_uses_more_tools() -> None:
    c = heuristic_strategy_sketch(_spec(
        "Design a finite state machine with reset, several state transitions, "
        "and cycle-accurate output timing.",
        difficulty="Hard",
    ))
    assert c.difficulty.tier == "COMPLEX"
    assert c.workflow_family == "fsm_state_table"
    assert c.task_profile.design_type == "fsm"
    assert c.task_profile.statefulness == "fsm"
    assert c.task_profile.interface_type == "clocked"
    assert c.strategy.num_candidates == 4
    assert c.strategy.max_refine_rounds >= 4
    assert "simulation" in c.strategy.required_checks
    assert "formal" in c.strategy.optional_checks
    assert c.strategy.stop_condition == "all_required_checks_pass"
    assert c.strategy.use_localizer is True
    assert c.verification_utility.formal > 0.5
    assert c.verification_utility.localization > 0.5
    assert c.constraints.must_check_reset is True


def test_heuristic_strategy_sketch_maps_protocol_to_transaction_family() -> None:
    c = heuristic_strategy_sketch(_spec(
        "Design an APB slave with valid ready style handshake, request grant "
        "hold rules, and backpressure behavior.",
        difficulty="Hard",
    ))
    assert c.task_profile.design_type == "protocol"
    assert c.workflow_family == "protocol_transaction"
    assert c.strategy.use_formal is True


def test_heuristic_strategy_sketch_maps_memory_to_storage_family() -> None:
    c = heuristic_strategy_sketch(_spec(
        "Design a synchronous FIFO memory with read and write pointers, full "
        "and empty behavior, and read-during-write data hold semantics.",
        difficulty="Hard",
    ))
    assert c.task_profile.design_type == "memory"
    assert c.workflow_family == "storage_pointer"
    assert "memory_access" in c.task_profile.complexity_drivers


def test_heuristic_strategy_sketch_maps_lfsr_to_recurrence_family() -> None:
    c = heuristic_strategy_sketch(_spec(
        "Design a 32-bit LFSR with tap positions and parallel next-state "
        "recurrence updated every clock cycle.",
        difficulty="Hard",
    ))
    assert c.workflow_family == "cycle_timing_sequential"
    assert c.task_profile.design_type == "shift_register"
