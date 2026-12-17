from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from src.meta_agent.sketch_planner import heuristic_strategy_sketch
from src.train.strategy_grpo import (
    StrategyGRPOConfig,
    _append_completion_sample,
    _append_reward_metrics,
    _counterfactual_score_detailed,
    _find_json_value_span,
    _gather_reward_payload,
    _install_field_credit_hooks,
    _load_policy_and_reference,
    _normalize_field_rewards,
    _strategy_choice_novelty,
    score_strategy_sketch,
    score_strategy_sketch_detailed,
)


def _spec(desc: str = "Design a 2-to-1 mux.") -> dict:
    return {
        "task_id": "s1",
        "description": desc,
        "module_signature": "module top(input a,b,sel, output y);",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {"difficulty": "Easy"},
    }


def _target() -> dict:
    return heuristic_strategy_sketch(_spec()).to_dict()


def test_strategy_grpo_reward_has_continuous_contrast() -> None:
    cfg = StrategyGRPOConfig()
    target = _target()
    near = json.loads(json.dumps(target))
    near["strategy"]["num_candidates"] += 1
    near["verification_utility"]["synthesis"] = max(
        0.0,
        near["verification_utility"]["synthesis"] - 0.07,
    )
    bad = json.loads(json.dumps(target))
    bad["difficulty"]["tier"] = "COMPLEX"
    bad["difficulty"]["score"] = 9
    bad["strategy"]["num_candidates"] = 1
    bad["strategy"]["use_formal"] = True
    bad["verification_utility"]["formal"] = 0.05

    perfect_score = score_strategy_sketch(json.dumps(target), target, cfg)
    near_score = score_strategy_sketch(json.dumps(near), target, cfg)
    bad_score = score_strategy_sketch(json.dumps(bad), target, cfg)

    assert perfect_score > near_score > bad_score
    assert len({round(perfect_score, 6), round(near_score, 6), round(bad_score, 6)}) == 3


def test_strategy_grpo_reward_penalizes_missing_schema() -> None:
    cfg = StrategyGRPOConfig()
    detail = score_strategy_sketch_detailed(
        json.dumps({"difficulty": {"tier": "SIMPLE"}}),
        _target(),
        cfg,
    )
    assert detail["reward"] <= cfg.invalid_penalty
    assert detail["invalid_reason"] == "missing_major_schema"
    assert detail["schema_score"] < 0.5


def test_strategy_grpo_invalid_reasons_are_stratified() -> None:
    cfg = StrategyGRPOConfig()
    no_json = score_strategy_sketch_detailed("system", _target(), cfg)
    bad_json = score_strategy_sketch_detailed("{", _target(), cfg)
    assert no_json["invalid_reason"] == "no_json_object"
    assert bad_json["invalid_reason"] == "no_json_object"
    assert no_json["reward"] == cfg.invalid_penalty


def test_strategy_grpo_logs_completion_samples(tmp_path: Path,
                                               monkeypatch) -> None:
    out = tmp_path / "completions.jsonl"
    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_GRPO_COMPLETION_LOG", str(out))
    monkeypatch.setenv("RANK", "0")

    _append_completion_sample(
        [json.dumps(_target()), "system"],
        [0.7, -0.9],
        [{"raw_score": 0.9, "schema_score": 1.0}, {"invalid_reason": "no_json_object"}],
    )

    row = json.loads(out.read_text().strip())
    assert row["count"] == 2
    assert row["samples"][0]["reward"] == 0.7
    assert row["samples"][1]["invalid_reason"] == "no_json_object"


def test_strategy_grpo_reward_metrics_include_spread(tmp_path: Path,
                                                     monkeypatch) -> None:
    out = tmp_path / "reward.jsonl"
    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_GRPO_REWARD_LOG", str(out))
    monkeypatch.setenv("RANK", "0")
    cfg = StrategyGRPOConfig()

    _append_reward_metrics(
        [0.1, 0.2, 0.2, -0.9],
        cfg,
        [{"invalid_reason": ""}, {"invalid_reason": ""}, {}, {"invalid_reason": "no_json_object"}],
    )

    row = json.loads(out.read_text().strip())
    assert row["reward_spread"] == 1.1
    assert row["reward_unique"] == 3
    assert row["reward_std"] > 0
    assert row["invalid_reasons"] == {"no_json_object": 1}
    assert row["schema_reward_mean"] == 0.0
    assert row["cfa_reward_mean"] == 0.0
    assert row["cfa_reward_abs_mean"] == 0.0


def test_strategy_grpo_reward_metrics_separate_schema_and_cfa(tmp_path: Path,
                                                              monkeypatch) -> None:
    out = tmp_path / "reward.jsonl"
    monkeypatch.setenv("RTLSTRATEGIST_STRATEGY_GRPO_REWARD_LOG", str(out))
    monkeypatch.setenv("RANK", "0")
    cfg = StrategyGRPOConfig(schema_reward=0.03)

    _append_reward_metrics(
        [0.13, -0.07],
        cfg,
        [
            {
                "schema_score": 1.0,
                "field_rewards": {"workflow_family": 0.1},
                "cfa_field_choices": {"workflow_family": "candidate"},
                "task_id": "task-1",
                "cfa_preferred_rate": 1.0,
                "cfa_normalized_utility": 1.0,
                "sampling_group": "verification_action",
                "atomic_field": "strategy.use_synthesis",
            },
            {
                "schema_score": 1.0,
                "field_rewards": {"workflow_family": -0.1},
                "cfa_field_choices": {"workflow_family": "baseline"},
                "task_id": "task-1",
                "cfa_preferred_rate": 0.0,
                "cfa_normalized_utility": -1.0,
                "sampling_group": "verification_action",
                "atomic_field": "strategy.use_synthesis",
            },
        ],
    )

    row = json.loads(out.read_text().strip())
    assert row["schema_reward_mean"] == pytest.approx(0.03)
    assert row["cfa_reward_mean"] == pytest.approx(0.0)
    assert row["cfa_reward_abs_mean"] == pytest.approx(0.1)
    assert row["cfa_signal_share"] == pytest.approx(0.1 / 0.13)
    assert row["task_id"] == "task-1"
    assert row["cfa_preferred_rate"] == pytest.approx(0.5)
    assert row["cfa_normalized_utility"] == pytest.approx(0.0)
    assert row["sampling_group"] == "verification_action"
    assert row["atomic_field"] == "strategy.use_synthesis"
    assert row["cfa_candidate_choice_count"] == 1
    assert row["cfa_baseline_choice_count"] == 1
    assert row["cfa_dual_action"] is True


def test_strategy_grpo_gathers_complete_distributed_reward_group() -> None:
    remote = {
        "completions": ["c2", "c3"],
        "rewards": [0.3, 0.4],
        "diagnostics": [{"rank": 1}, {"rank": 1}],
    }

    completions, rewards, diagnostics = _gather_reward_payload(
        ["c0", "c1"],
        [0.1, 0.2],
        [{"rank": 0}, {"rank": 0}],
        gather_fn=lambda local: [local[0], remote],
    )

    assert completions == ["c0", "c1", "c2", "c3"]
    assert rewards == [0.1, 0.2, 0.3, 0.4]
    assert [row["rank"] for row in diagnostics] == [0, 0, 1, 1]


def test_strategy_grpo_config_is_copied_to_checkpoint_dirs(tmp_path: Path) -> None:
    from src.train.strategy_grpo import _write_config_and_copy_to_checkpoints

    out = tmp_path / "grpo"
    (out / "checkpoint-50").mkdir(parents=True)
    cfg = StrategyGRPOConfig(output_dir=str(out))

    _write_config_and_copy_to_checkpoints(out, "strategy_grpo_config.json", cfg)

    assert (out / "strategy_grpo_config.json").exists()
    assert (out / "checkpoint-50" / "strategy_grpo_config.json").exists()


def test_grpo_cfa_uses_execution_effect_instead_of_target_similarity() -> None:
    cfg = StrategyGRPOConfig(field_effect_clip=3.0)
    target = _target()
    attrs = [{
        "field": "strategy.use_formal",
        "baseline_value": False,
        "candidate_value": True,
        "field_effect": 2.1,
    }]
    enabled = json.loads(json.dumps(target))
    enabled["strategy"]["use_formal"] = True
    enabled["verification_utility"]["formal"] = 0.9

    chosen = _counterfactual_score_detailed(json.dumps(enabled), "initial", attrs, cfg)
    baseline = _counterfactual_score_detailed(json.dumps(target), "initial", attrs, cfg)
    assert chosen["reward"] - baseline["reward"] == 4.2
    assert chosen["field_rewards"] == {"strategy.use_formal": 2.1}
    assert baseline["field_rewards"] == {"strategy.use_formal": -2.1}


def test_grpo_cfa_reports_prompt_normalized_preferred_field_utility() -> None:
    cfg = StrategyGRPOConfig(field_effect_clip=1.0)
    target = _target()
    attrs = [
        {
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 0.4,
        },
        {
            "field": "strategy.use_synthesis",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": -0.2,
        },
    ]
    preferred = json.loads(json.dumps(target))
    preferred["strategy"]["use_formal"] = True
    preferred["strategy"]["use_synthesis"] = False
    worse = json.loads(json.dumps(target))
    worse["strategy"]["use_formal"] = False
    worse["strategy"]["use_synthesis"] = True

    preferred_detail = _counterfactual_score_detailed(
        json.dumps(preferred), "initial", attrs, cfg,
    )
    worse_detail = _counterfactual_score_detailed(
        json.dumps(worse), "initial", attrs, cfg,
    )

    assert preferred_detail["cfa_preferred_rate"] == pytest.approx(1.0)
    assert preferred_detail["cfa_normalized_utility"] == pytest.approx(1.0)
    assert worse_detail["cfa_preferred_rate"] == pytest.approx(0.0)
    assert worse_detail["cfa_normalized_utility"] == pytest.approx(-1.0)


def test_grpo_cfa_prompt_normalized_objective_is_effect_scale_invariant() -> None:
    cfg = StrategyGRPOConfig(
        field_effect_clip=4.0,
        prompt_normalize_cfa_reward=True,
        schema_reward=0.0,
    )
    output = _target()
    output["strategy"]["use_formal"] = True

    weak = _counterfactual_score_detailed(
        json.dumps(output),
        "initial",
        [{
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 0.2,
        }],
        cfg,
    )
    strong = _counterfactual_score_detailed(
        json.dumps(output),
        "initial",
        [{
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 2.0,
        }],
        cfg,
    )

    assert weak["reward"] == pytest.approx(0.2)
    assert strong["reward"] == pytest.approx(2.0)
    assert weak["cfa_objective_reward"] == pytest.approx(0.2)
    assert strong["cfa_objective_reward"] == pytest.approx(2.0)


def test_grpo_cfa_field_balanced_objective_preserves_effect_magnitude() -> None:
    cfg = StrategyGRPOConfig(
        field_effect_clip=4.0,
        field_balanced_cfa_reward=True,
        balanced_effect_scale=0.25,
        schema_reward=0.0,
    )
    output = _target()
    output["strategy"]["use_formal"] = True

    weak = _counterfactual_score_detailed(
        json.dumps(output),
        "initial",
        [{
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 0.05,
        }],
        cfg,
    )
    strong = _counterfactual_score_detailed(
        json.dumps(output),
        "initial",
        [{
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 0.50,
        }],
        cfg,
    )

    assert weak["cfa_balanced_utility"] == pytest.approx(0.40)
    assert weak["reward"] == pytest.approx(0.05)
    assert strong["cfa_balanced_utility"] == pytest.approx(1.0)
    assert strong["reward"] == pytest.approx(0.50)


def test_grpo_cfa_field_balanced_objective_averages_informative_fields() -> None:
    cfg = StrategyGRPOConfig(
        field_balanced_cfa_reward=True,
        balanced_effect_scale=0.25,
        schema_reward=0.0,
    )
    output = _target()
    output["strategy"]["use_formal"] = True
    output["strategy"]["use_synthesis"] = False
    attrs = [
        {
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 0.25,
        },
        {
            "field": "strategy.use_synthesis",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": 0.125,
        },
    ]

    detail = _counterfactual_score_detailed(
        json.dumps(output), "initial", attrs, cfg,
    )

    assert detail["cfa_balanced_utility"] == pytest.approx(0.0)
    assert detail["reward"] == pytest.approx(0.0625)


def test_grpo_cfa_full_schema_reward_is_a_gate_not_dense_shaping() -> None:
    cfg = StrategyGRPOConfig(
        schema_reward=0.02,
        full_schema_reward_only=True,
    )
    partial = _target()
    del partial["strategy"]["required_checks"]

    partial_detail = _counterfactual_score_detailed(
        json.dumps(partial), "initial", [], cfg,
    )
    full_detail = _counterfactual_score_detailed(
        json.dumps(_target()), "initial", [], cfg,
    )

    assert partial_detail["schema_score"] < 1.0
    assert partial_detail["reward"] == pytest.approx(cfg.invalid_penalty)
    assert full_detail["reward"] == pytest.approx(0.02)


def test_grpo_cfa_choice_novelty_rewards_minority_without_changing_base_reward() -> None:
    diagnostics = [
        {"cfa_field_choices": {"strategy.use_formal": choice}}
        for choice in ("candidate", "candidate", "candidate", "baseline")
    ]

    adjusted, bonuses = _strategy_choice_novelty(
        [0.2, 0.2, 0.2, -0.2],
        diagnostics,
        group_size=4,
        weight=0.04,
    )

    assert bonuses[:3] == pytest.approx([0.01, 0.01, 0.01])
    assert bonuses[3] == pytest.approx(0.03)
    assert adjusted == pytest.approx([0.21, 0.21, 0.21, -0.17])


def test_grpo_cfa_choice_novelty_is_zero_for_collapsed_or_unmatched_group() -> None:
    diagnostics = [
        {"cfa_field_choices": {"strategy.use_formal": "candidate"}},
        {"cfa_field_choices": {"strategy.use_formal": "candidate"}},
        {"cfa_field_choices": {}},
        {},
    ]

    adjusted, bonuses = _strategy_choice_novelty(
        [0.2, 0.2, 0.0, 0.0],
        diagnostics,
        group_size=4,
        weight=0.04,
    )

    assert bonuses == [0.0, 0.0, 0.0, 0.0]
    assert adjusted == [0.2, 0.2, 0.0, 0.0]


def test_grpo_cfa_averages_repeated_execution_effects_per_field() -> None:
    cfg = StrategyGRPOConfig(field_effect_clip=4.0)
    target = _target()
    attrs = [
        {
            "field": "strategy.use_formal",
            "baseline_value": False,
            "candidate_value": True,
            "field_effect": effect,
        }
        for effect in (1.0, 3.0)
    ]
    enabled = json.loads(json.dumps(target))
    enabled["strategy"]["use_formal"] = True
    detail = _counterfactual_score_detailed(json.dumps(enabled), "initial", attrs, cfg)
    assert detail["field_rewards"] == {"strategy.use_formal": 2.0}
    assert detail["matched_counterfactual_fields"] == 1


def test_grpo_cfa_scores_adaptive_revision_on_resolved_field() -> None:
    cfg = StrategyGRPOConfig(field_effect_clip=2.0)
    attrs = [{
        "field": "workflow_family",
        "baseline_value": "cycle_timing_sequential",
        "candidate_value": "fsm_state_table",
        "field_effect": 1.7,
    }]
    replan = {
        "strategy_delta": {"workflow_family": "fsm_state_table"},
    }
    incumbent = _target()
    incumbent["workflow_family"] = "cycle_timing_sequential"
    detail = _counterfactual_score_detailed(
        json.dumps(replan), "adaptive", attrs, cfg, previous_sketch=incumbent,
    )
    assert detail["reward"] == cfg.schema_reward + 1.7
    assert detail["matched_counterfactual_fields"] == 1


def test_grpo_cfa_field_span_covers_only_json_value() -> None:
    text = '{"strategy_delta":{"workflow_family":"fsm_state_table"}}'
    start, end = _find_json_value_span(text, "strategy_delta") or (-1, -1)
    assert json.loads(text[start:end]) == {"workflow_family": "fsm_state_table"}


def test_grpo_cfa_uses_fixed_zero_counterfactual_baseline() -> None:
    rows = _normalize_field_rewards([
        {"strategy.use_formal": 0.0},
        {"strategy.use_formal": 2.0},
        {"strategy.use_formal": 0.0},
        {"strategy.use_formal": 2.0},
    ], group_size=4)
    vals = [row["strategy.use_formal"] for row in rows]
    assert vals == pytest.approx([-1.0, 1.0, -1.0, 1.0])


def test_grpo_cfa_does_not_treat_unmatched_value_as_baseline() -> None:
    rows = _normalize_field_rewards([
        {"strategy.use_formal": -1.0},
        {"strategy.use_formal": 1.0},
        {},
        {},
    ], group_size=4)

    assert rows[0]["strategy.use_formal"] < 0
    assert rows[1]["strategy.use_formal"] > 0
    assert "strategy.use_formal" not in rows[2]
    assert "strategy.use_formal" not in rows[3]


def test_grpo_cfa_keeps_signal_when_only_matched_rows_choose_same_action() -> None:
    rows = _normalize_field_rewards([
        {"strategy.use_formal": 0.25},
        {"strategy.use_formal": 0.25},
        {},
        {},
    ], group_size=4, effect_scale=0.25)

    assert rows[0]["strategy.use_formal"] == pytest.approx(0.0)
    assert rows[1]["strategy.use_formal"] == pytest.approx(0.0)
    assert "strategy.use_formal" not in rows[2]
    assert "strategy.use_formal" not in rows[3]


def test_grpo_cfa_preserves_known_direction_when_entire_group_collapses() -> None:
    rows = _normalize_field_rewards(
        [{"strategy.use_formal": 0.1}] * 4,
        group_size=4,
        effect_scale=0.2,
    )

    assert [row["strategy.use_formal"] for row in rows] == pytest.approx([0.0] * 4)


def test_grpo_cfa_fixed_scale_does_not_amplify_tiny_effects() -> None:
    rows = _normalize_field_rewards([
        {"workflow_family": -0.01},
        {"workflow_family": 0.01},
    ], group_size=2, effect_scale=0.25)

    assert rows[0]["workflow_family"] == pytest.approx(-1.0)
    assert rows[1]["workflow_family"] == pytest.approx(1.0)


def test_grpo_cfa_loss_logs_nonzero_field_credit_without_scope_error() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")

    class Accelerator:
        process_index = 0

        @staticmethod
        def gather_for_metrics(value):
            return value

    class Trainer:
        beta = 0.03
        accelerator = Accelerator()
        _metrics = defaultdict(list)

        @staticmethod
        def _prepare_inputs(inputs):
            return inputs

        @staticmethod
        def _get_per_token_logps(model, input_ids, attention_mask, completion_length):
            return torch.zeros((input_ids.shape[0], completion_length))

    class Reward:
        last_field_rewards = []
        last_texts = []

    trainer = Trainer()
    _install_field_credit_hooks(
        trainer,
        Reward(),
        tokenizer=object(),
        cfg=StrategyGRPOConfig(num_generations=2),
    )
    inputs = {
        "prompt_ids": torch.ones((2, 1), dtype=torch.long),
        "prompt_mask": torch.ones((2, 1)),
        "completion_ids": torch.ones((2, 2), dtype=torch.long),
        "completion_mask": torch.ones((2, 2)),
        "ref_per_token_logps": torch.zeros((2, 2)),
        "advantages": torch.tensor([1.0, -1.0]),
        "field_advantages": torch.tensor([[0.5, 0.0], [0.0, 0.0]]),
        "field_credit_mask": torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
    }

    loss = trainer.compute_loss(model=None, inputs=inputs)

    assert torch.isfinite(loss)
    assert trainer._metrics["cfa_nonzero_token_coverage"] == [pytest.approx(0.25)]


def test_grpo_cfa_field_loss_uses_valid_completion_token_mean() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")

    class Accelerator:
        process_index = 0

        @staticmethod
        def gather_for_metrics(value):
            return value

    class Trainer:
        beta = 0.0
        accelerator = Accelerator()
        _metrics = defaultdict(list)

        @staticmethod
        def _prepare_inputs(inputs):
            return inputs

        @staticmethod
        def _get_per_token_logps(model, input_ids, attention_mask, completion_length):
            return torch.zeros((input_ids.shape[0], completion_length))

    class Reward:
        last_field_rewards = []
        last_texts = []

    trainer = Trainer()
    _install_field_credit_hooks(
        trainer,
        Reward(),
        tokenizer=object(),
        cfg=StrategyGRPOConfig(num_generations=2, global_credit_weight=0.0),
    )

    def loss_for_width(width: int, valid_width: int | None = None):
        field_advantages = torch.zeros((2, width))
        field_advantages[0, 0] = 0.5
        field_mask = torch.zeros((2, width))
        field_mask[0, 0] = 1.0
        completion_mask = torch.ones((2, width))
        if valid_width is not None:
            completion_mask[:, valid_width:] = 0
        return trainer.compute_loss(model=None, inputs={
            "prompt_ids": torch.ones((2, 1), dtype=torch.long),
            "prompt_mask": torch.ones((2, 1)),
            "completion_ids": torch.ones((2, width), dtype=torch.long),
            "completion_mask": completion_mask,
            "ref_per_token_logps": torch.zeros((2, width)),
            "advantages": torch.zeros(2),
            "field_advantages": field_advantages,
            "field_credit_mask": field_mask,
        })

    # Paper Eq. token-advantage with eta=0: a single credited 0.5 token,
    # averaged over valid completion tokens and the two-row batch.
    assert loss_for_width(2).item() == pytest.approx(-0.5 / (2 * 2))
    assert loss_for_width(128).item() == pytest.approx(-0.5 / (128 * 2))
    # Padding must not attenuate field credit; additional valid tokens do.
    assert loss_for_width(128, valid_width=2).item() == pytest.approx(loss_for_width(2).item())


def test_grpo_cfa_ignores_noise_floor_and_clips_outliers() -> None:
    cfg = StrategyGRPOConfig(field_effect_min_abs=0.02, field_effect_clip=0.5)
    target = _target()
    weak = [{
        "field": "strategy.use_formal",
        "baseline_value": False,
        "candidate_value": True,
        "field_effect": 0.01,
    }]
    strong = [{**weak[0], "field_effect": 2.5}]
    candidate = json.loads(json.dumps(target))
    candidate["strategy"]["use_formal"] = True

    weak_detail = _counterfactual_score_detailed(json.dumps(candidate), "initial", weak, cfg)
    strong_detail = _counterfactual_score_detailed(json.dumps(candidate), "initial", strong, cfg)

    assert weak_detail["field_rewards"] == {}
    assert strong_detail["field_rewards"] == {"strategy.use_formal": 0.5}


def test_grpo_cfa_rejects_normalizable_but_schema_incomplete_output() -> None:
    cfg = StrategyGRPOConfig()
    partial = _target()
    del partial["strategy"]["required_checks"]
    del partial["strategy"]["optional_checks"]
    del partial["strategy"]["stop_condition"]

    detail = _counterfactual_score_detailed(json.dumps(partial), "initial", [], cfg)

    assert detail["invalid_reason"] == "schema_validation_error"
    assert 0.0 < detail["schema_score"] < 1.0
    assert detail["reward"] == pytest.approx(cfg.invalid_penalty)
    assert set(detail["missing_paths"]) == {
        "strategy.required_checks",
        "strategy.optional_checks",
        "strategy.stop_condition",
    }


def test_grpo_reference_is_an_independent_frozen_sft_policy() -> None:
    class FakeBase:
        calls: list[tuple[str, dict]] = []

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            model = object()
            cls.calls.append((str(path), kwargs))
            return model

    class FakePeft:
        calls: list[tuple[object, str, dict]] = []

        @classmethod
        def from_pretrained(cls, model, path, **kwargs):
            wrapped = {"base": model, "path": str(path), **kwargs}
            cls.calls.append((model, str(path), kwargs))
            return wrapped

    cfg = StrategyGRPOConfig(
        base_model="base-model",
        sft_lora_path="sft-adapter",
    )
    policy, reference, lora_cfg = _load_policy_and_reference(
        cfg,
        dtype="bf16",
        auto_model_cls=FakeBase,
        peft_model_cls=FakePeft,
        lora_config_cls=lambda **kwargs: kwargs,
    )

    assert len(FakeBase.calls) == 2
    assert policy is not reference
    assert policy["path"] == reference["path"] == "sft-adapter"
    assert policy["is_trainable"] is True
    assert reference["is_trainable"] is False
    assert lora_cfg is None
