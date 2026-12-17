from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_strategy_grpo_data import (
    _has_strategy_payload,
    _load_counterfactuals,
    _row,
    _validate_counterfactual_task_coverage,
)
from src.train.strategy_grpo import (
    StrategyGRPOConfig,
    _build_dataset,
    _validate_causal_attributions,
)
from src.meta_agent.sketch_planner import heuristic_strategy_sketch


def _record() -> dict:
    spec = {
        "task_id": "task-1",
        "description": "Design a synchronous counter.",
        "module_signature": "module top(input clk, input rst, output [3:0] q);",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {},
    }
    return {
        "task_id": "task-1",
        "source": "clean_train",
        "spec": spec,
        "strategy_sketch": heuristic_strategy_sketch(spec).to_dict(),
    }


def _attr() -> dict:
    return {
        "field": "strategy.use_localizer",
        "baseline_value": False,
        "candidate_value": True,
        "baseline_outcome": {"passed": False, "progress": 0.25},
        "candidate_outcome": {"passed": True, "progress": 1.0},
        "execution_provenance": {
            "baseline_artifact": "runs/a/task-1/result.json",
            "candidate_artifact": "runs/b/task-1/result.json",
        },
    }


def test_grpo_cfa_row_requires_execution_counterfactuals() -> None:
    with pytest.raises(ValueError, match="no counterfactual"):
        _row(_record(), {}, require_counterfactual=True)

    row = _row(_record(), {}, [_attr()], require_counterfactual=True)
    assert row["grpo_metadata"]["dataset_kind"] == "planner_level_grpo_cfa"
    assert row["counterfactual_field_attribution"][0]["field_effect"] > 1.5


def test_grpo_cfa_row_rejects_incomplete_atomic_fields_when_strict() -> None:
    with pytest.raises(ValueError, match="missing counterfactual fields"):
        _row(
            _record(),
            {},
            [_attr()],
            require_counterfactual=True,
            require_complete_counterfactual=True,
        )


def test_grpo_cfa_row_accepts_all_six_paper_interventions_when_strict() -> None:
    fields_and_values = [
        ("workflow_family", "cycle_timing_sequential", "fsm_state_table"),
        ("task_profile.risk_tags", [], ["off_by_one_cycle"]),
        ("strategy.use_planner", False, True),
        ("strategy.use_synthesis", False, True),
        ("strategy.use_formal", False, True),
        ("strategy.max_refine_rounds", 1, 2),
    ]
    attrs = []
    for field, baseline, candidate in fields_and_values:
        attr = _attr()
        attr.update({"field": field, "baseline_value": baseline, "candidate_value": candidate})
        attrs.append(attr)
    row = _row(
        _record(),
        {},
        attrs,
        require_counterfactual=True,
        require_complete_counterfactual=True,
    )
    assert len(row["counterfactual_field_attribution"]) == 6


def test_external_counterfactual_file_groups_by_source_and_task(tmp_path: Path) -> None:
    path = tmp_path / "counterfactuals.jsonl"
    path.write_text(json.dumps({
        "source": "clean_train",
        "task_id": "task-1",
        **_attr(),
    }) + "\n")
    grouped = _load_counterfactuals(str(path))
    assert list(grouped) == ["clean_train::task-1"]
    assert grouped["clean_train::task-1"][0]["field"] == "strategy.use_localizer"


def test_external_counterfactuals_can_replace_stale_embedded_attributions() -> None:
    record = _record()
    stale = _attr()
    stale["field_effect"] = -0.4
    fresh = _attr()
    fresh["field_effect"] = 0.25
    fresh["execution_provenance"]["repeat_index"] = 2
    record["counterfactual_field_attribution"] = [stale]

    row = _row(
        record,
        {},
        [fresh],
        require_counterfactual=True,
        replace_counterfactual=True,
    )

    attrs = row["counterfactual_field_attribution"]
    assert len(attrs) == 1
    assert attrs[0]["execution_provenance"]["repeat_index"] == 2
    assert attrs[0]["field_effect"] > 0


def test_required_external_counterfactual_tasks_must_exist_in_source_records() -> None:
    with pytest.raises(ValueError, match="counterfactual tasks absent from input"):
        _validate_counterfactual_task_coverage(
            {"train::task_a"},
            {"valid::task_b": [{"field": "workflow_family"}]},
            required=True,
        )

    _validate_counterfactual_task_coverage(
        {"train::task_a", "valid::task_b"},
        {"valid::task_b": [{"field": "workflow_family"}]},
        required=True,
    )


def test_grpo_cfa_row_supports_adaptive_targets() -> None:
    base = _record()
    adaptive = {
        "task_id": "task-1",
        "source": "clean_train",
        "example_type": "adaptive",
        "spec": base["spec"],
        "execution_state": {
            "strategy_sketch": base["strategy_sketch"],
            "failure_signature": "cycle_timing",
        },
        "adaptation_decision": {
            "strategy_delta": {"workflow_family": "fsm_state_table"},
        },
    }
    attr = {
        **_attr(),
        "field": "workflow_family",
        "baseline_value": base["strategy_sketch"]["workflow_family"],
        "candidate_value": "fsm_state_table",
    }
    row = _row(adaptive, {}, [attr], require_counterfactual=True)
    assert _has_strategy_payload(adaptive)
    assert row["example_type"] == "adaptive"
    assert row["adaptation_decision"]["strategy_delta"]["workflow_family"] == "fsm_state_table"
    assert "strategy_sketch" not in row


def test_grpo_cfa_prompt_exposes_choices_without_execution_rewards() -> None:
    pytest.importorskip("datasets")
    row = _row(_record(), {}, [_attr()], require_counterfactual=True)
    row["grpo_metadata"]["balanced_sampling"] = {
        "group": "verification_action",
        "atomic_field": "strategy.use_localizer",
    }

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "\n".join(message["content"] for message in messages)

    dataset = _build_dataset([row], Tokenizer())
    prompt = dataset[0]["prompt"]
    assert "Valid matched exploration choices" in prompt
    assert "strategy.use_localizer" in prompt
    assert "field_effect" not in prompt
    assert "candidate_outcome" not in prompt
    assert dataset[0]["sampling_group"] == "verification_action"
    assert dataset[0]["atomic_field"] == "strategy.use_localizer"


def test_grpo_training_gate_requires_repeat_ready_causal_audit() -> None:
    unaudited = _row(_record(), {}, [_attr()], require_counterfactual=True)
    cfg = StrategyGRPOConfig(
        require_causal_audit=True,
        minimum_causal_repeats=3,
        required_causal_fields=("strategy.use_localizer",),
    )
    with pytest.raises(ValueError, match="causal audit"):
        _validate_causal_attributions([unaudited], cfg)

    audited_attr = _attr()
    audited_attr["causal_audit"] = {
        "infra_clean": True,
        "treatment_compliant": True,
        "repeat_requirement_met": True,
        "matched_repeat_count": 3,
    }
    audited = _row(_record(), {}, [audited_attr], require_counterfactual=True)
    _validate_causal_attributions([audited], cfg)
    assert audited["counterfactual_field_attribution"][0]["causal_audit"][
        "matched_repeat_count"
    ] == 3


def test_grpo_training_gate_requires_complete_atomic_field_coverage() -> None:
    fields_and_values = [
        ("workflow_family", "boolean_truth_table", "datapath_arithmetic"),
        ("task_profile.risk_tags", [], ["width_mismatch"]),
        ("strategy.use_planner", False, True),
        ("strategy.use_synthesis", False, True),
        ("strategy.use_formal", False, True),
        ("strategy.max_refine_rounds", 1, 2),
    ]
    records = []
    for field, baseline, candidate in fields_and_values:
        attr = _attr()
        attr.update({
            "field": field,
            "baseline_value": baseline,
            "candidate_value": candidate,
            "causal_audit": {
                "infra_clean": True,
                "treatment_compliant": True,
                "repeat_requirement_met": True,
                "matched_repeat_count": 3,
                "directional_support_rate": 1.0,
            },
        })
        records.append(_row(_record(), {}, [attr], require_counterfactual=True))

    cfg = StrategyGRPOConfig(require_causal_audit=True, minimum_causal_repeats=3)
    _validate_causal_attributions(records, cfg)
    with pytest.raises(ValueError, match="required causal fields"):
        _validate_causal_attributions(records[:-1], cfg)
