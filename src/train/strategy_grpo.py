"""Planner-level GRPO with Controlled Field Attribution (GRPO-CFA).

Matched counterfactual executions assign credit to individual StrategySketch
or adaptation-decision fields. The target-sketch reward serves as a baseline.
"""
from __future__ import annotations

import json
import importlib
import os
import platform
import statistics
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.meta_agent.strategy_sketch import normalize_strategy_sketch, validate_strategy_sketch
from src.meta_agent.sketch_planner import _USER_PROMPT, _spec_text, bounded_execution_state
from src.train.strategy_sft import (
    ADAPTATION_SYSTEM_PROMPT,
    ADAPTATION_USER_PROMPT,
    STRATEGY_SYSTEM_PROMPT,
    _file_sha256,
    _package_version,
    _write_config_and_copy_to_checkpoints,
    load_strategy_records,
)
from src.train.strategy_data import (
    apply_strategy_delta,
    canonical_value,
    get_field_value,
    normalize_adaptation_decision,
    record_example_type,
    training_target,
)


@dataclass
class StrategyGRPOConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    sft_lora_path: Optional[str] = None
    output_dir: str = "checkpoints/strategy-planner-grpo"

    num_generations: int = 16
    max_steps: int = 500
    max_prompt_length: int = 2048
    max_completion_length: int = 768
    temperature: float = 0.8
    top_p: float = 0.95
    beta: float = 0.03
    epsilon: float = 0.20

    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    lr: float = 5e-7
    num_epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0

    logging_steps: int = 1
    save_steps: int = 50
    save_total_limit: int = 3

    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
    report_to: str = "none"
    local_files_only: bool = True
    extra_args: dict = field(default_factory=dict)

    reward_mode: str = "counterfactual_field_attribution"
    require_counterfactual: bool = True
    require_causal_audit: bool = True
    minimum_causal_repeats: int = 3
    minimum_matched_workers: int = 1
    minimum_directional_support: int = 0
    required_worker_ids: tuple[str, ...] = ()
    required_causal_groups: tuple[str, ...] = ()
    required_causal_fields: tuple[str, ...] = (
        "workflow_family",
        "task_profile.risk_tags",
        "strategy.use_planner",
        "strategy.use_synthesis",
        "strategy.use_formal",
        "strategy.max_refine_rounds",
    )
    field_token_credit: bool = True
    global_credit_weight: float = 0.15
    field_effect_min_abs: float = 0.0
    field_effect_clip: float = 0.50
    field_advantage_scale: float = 0.25
    max_field_advantage: Optional[float] = None
    require_online_execution: bool = False
    execution_utility_scale: float = 1.0
    online_executor_factory: Optional[str] = None
    prompt_normalize_cfa_reward: bool = False
    field_balanced_cfa_reward: bool = False
    balanced_effect_scale: float = 0.25
    novelty_bonus_weight: float = 0.0
    novelty_bonus_anneal_steps: int = 0
    required_example_types: tuple[str, ...] = ()
    require_executed_selection: bool = False
    expected_records: int = 0
    expected_counterfactual_attributions: int = 0
    expected_world_size: int = 0

    schema_reward: float = 0.25
    full_schema_reward_only: bool = False
    tier_reward: float = 0.30
    trait_reward: float = 0.18
    utility_reward: float = 0.12
    strategy_reward: float = 0.15
    trace_utility_reward: float = 0.18
    invalid_penalty: float = -1.20
    reward_center: float = 0.62
    reward_scale: float = 2.5
    reward_min: float = -2.0


def _extract_json(text: str) -> dict:
    text = str(text or "").strip()
    if not text.startswith("{") or not text.endswith("}"):
        raise ValueError("completion must contain exactly one bare JSON object")

    def no_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out

    value = json.loads(text, object_pairs_hook=no_duplicates)
    if not isinstance(value, dict):
        raise ValueError("completion JSON must be an object")
    return value


_REQUIRED_SCHEMA_PATHS: tuple[tuple[str, ...], ...] = (
    ("workflow_family",),
    ("difficulty", "tier"),
    ("difficulty", "score"),
    ("difficulty", "confidence"),
    ("task_profile", "design_type"),
    ("task_profile", "statefulness"),
    ("task_profile", "interface_type"),
    ("task_profile", "complexity_drivers"),
    ("task_profile", "risk_tags"),
    ("verification_utility", "simulation"),
    ("verification_utility", "synthesis"),
    ("verification_utility", "formal"),
    ("verification_utility", "localization"),
    ("verification_utility", "decomposition"),
    ("strategy", "workflow_style"),
    ("strategy", "num_candidates"),
    ("strategy", "max_refine_rounds"),
    ("strategy", "required_checks"),
    ("strategy", "optional_checks"),
    ("strategy", "stop_condition"),
    ("strategy", "use_planner"),
    ("strategy", "use_simulator"),
    ("strategy", "use_synthesis"),
    ("strategy", "use_formal"),
    ("strategy", "use_localizer"),
    ("constraints", "must_preserve_ports"),
    ("constraints", "must_check_reset"),
    ("constraints", "must_check_width"),
    ("constraints", "avoid_extra_modules"),
)


def _has_path(data: dict, path: tuple[str, ...]) -> bool:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return False
        cur = cur[key]
    return True


def _schema_presence_score(raw: dict) -> tuple[float, list[str]]:
    missing = [".".join(p) for p in _REQUIRED_SCHEMA_PATHS if not _has_path(raw, p)]
    present = len(_REQUIRED_SCHEMA_PATHS) - len(missing)
    return present / len(_REQUIRED_SCHEMA_PATHS), missing


def _completion_to_text(comp) -> str:
    if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
        return str(comp[-1].get("content", ""))
    return str(comp)


def _parse_planner_output(
    text: str,
    example_type: str,
    previous_sketch: dict | None = None,
) -> dict:
    raw = _extract_json(text)
    if example_type == "adaptive":
        revision = normalize_adaptation_decision(raw, strict=True)
        if not isinstance(previous_sketch, dict):
            raise ValueError("adaptive GRPO output requires incumbent StrategySketch")
        return apply_strategy_delta(previous_sketch, revision["strategy_delta"])
    validate_strategy_sketch(raw)
    return normalize_strategy_sketch(raw).to_dict()


def _counterfactual_score_detailed(
    text: str,
    example_type: str,
    attributions: list[dict],
    cfg: StrategyGRPOConfig,
    previous_sketch: dict | None = None,
    online_execution_outcome: dict | None = None,
) -> dict:
    try:
        raw = _extract_json(text)
    except json.JSONDecodeError:
        return {**_invalid_score("json_parse_error", cfg), "field_rewards": {}}
    except Exception:
        return {**_invalid_score("no_json_object", cfg), "field_rewards": {}}

    if example_type == "adaptive":
        schema_score, missing_paths = (1.0, []) if isinstance(raw.get("strategy_delta"), dict) else (0.0, ["strategy_delta"])
        if missing_paths:
            return {**_invalid_score("schema_validation_error", cfg), "field_rewards": {}}
    else:
        schema_score, missing_paths = _schema_presence_score(raw)
        if missing_paths:
            invalid = _invalid_score("schema_validation_error", cfg)
            invalid.update({"schema_score": schema_score, "missing_paths": missing_paths[:12]})
            return {**invalid, "field_rewards": {}}
    try:
        output = _parse_planner_output(text, example_type, previous_sketch)
    except Exception:
        return {**_invalid_score("normalize_error", cfg), "field_rewards": {}}

    raw_matched: dict[str, list[float]] = {}
    raw_informative: dict[str, list[float]] = {}
    field_choices: dict[str, str] = {}
    matched_fields: set[str] = set()
    for attr in attributions or []:
        field = str(attr.get("field") or "")
        try:
            value = get_field_value(output, field)
        except KeyError:
            continue
        actual = canonical_value(value)
        candidate = canonical_value(attr.get("candidate_value"))
        baseline = canonical_value(attr.get("baseline_value"))
        effect = float(attr.get("field_effect", 0.0) or 0.0)
        matched = actual == candidate or actual == baseline
        if matched:
            matched_fields.add(field)
        raw_informative.setdefault(field, []).append(effect)
        if not matched:
            continue
        if actual == candidate:
            field_choices[field] = "candidate"
            raw_matched.setdefault(field, []).append(effect)
        else:
            field_choices[field] = "baseline"
            raw_matched.setdefault(field, []).append(-effect)

    min_abs = float(cfg.field_effect_min_abs)
    clip = float(cfg.field_effect_clip)
    informative_effects: dict[str, float] = {}
    for field, effects in raw_informative.items():
        mean_effect = sum(effects) / len(effects)
        if abs(mean_effect) < min_abs:
            continue
        informative_effects[field] = max(-clip, min(clip, mean_effect))

    field_rewards: dict[str, float] = {}
    for field, effects in raw_matched.items():
        if field not in informative_effects:
            continue
        mean_matched = sum(effects) / len(effects)
        field_rewards[field] = max(-clip, min(clip, mean_matched))

    optimal_utility = sum(abs(val) for val in informative_effects.values())
    cfa_utility = sum(field_rewards.values())
    normalized_utility = (
        max(-1.0, min(1.0, cfa_utility / optimal_utility))
        if optimal_utility else 0.0
    )
    informative_count = len(informative_effects)
    balanced_scale = max(float(cfg.balanced_effect_scale), 1e-8)
    balanced_utility = (
        sum(
            max(-1.0, min(1.0, 2.0 * field_rewards.get(field, 0.0) / balanced_scale))
            for field in informative_effects
        ) / informative_count
        if informative_count else 0.0
    )
    preferred_count = sum(value > 0 for value in field_rewards.values())
    suboptimal_count = sum(value < 0 for value in field_rewards.values())

    schema_bonus = float(cfg.schema_reward)
    # The sampled execution determines global utility. Matched alternatives
    # supply the field-level values used for credit assignment.
    if online_execution_outcome is not None:
        from src.train.strategy_data import execution_utility
        global_execution_utility = execution_utility(online_execution_outcome, scale=cfg.execution_utility_scale)
    elif cfg.require_online_execution:
        return {**_invalid_score("missing_online_execution", cfg), "field_rewards": {}}
    else:
        # Offline diagnostics use the mean reward over informative fields.
        global_execution_utility = (
            sum(field_rewards.values()) / len(informative_effects)
            if informative_effects else 0.0
        )
    cfa_objective_reward = float(global_execution_utility)
    reward = schema_bonus + global_execution_utility
    return {
        "reward": float(max(cfg.reward_min, reward)),
        "raw_score": float(reward),
        "invalid_reason": "",
        "schema_score": float(schema_score),
        "missing_paths": missing_paths[:12],
        "matched_counterfactual_fields": len(matched_fields),
        "field_rewards": field_rewards,
        "cfa_field_choices": field_choices,
        "cfa_informative_fields": informative_count,
        "cfa_preferred_fields": preferred_count,
        "cfa_suboptimal_fields": suboptimal_count,
        "cfa_preferred_rate": preferred_count / informative_count if informative_count else 0.0,
        "cfa_utility": cfa_utility,
        "cfa_optimal_utility": optimal_utility,
        "cfa_normalized_utility": normalized_utility,
        "cfa_balanced_utility": balanced_utility,
        "cfa_objective_reward": cfa_objective_reward,
        "online_execution_utility": float(global_execution_utility),
        "parsed_output": output,
    }


def _json_value_spans(text: str) -> dict[tuple[str, ...], tuple[int, int]]:
    """Locate JSON values at their actual object paths (A.4, Eq. 3)."""
    decoder = json.JSONDecoder()
    spans = {}

    def skip(position):
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        return position

    def visit(position, path):
        start = skip(position)
        if start >= len(text):
            raise ValueError("missing JSON value")
        if text[start] != "{":
            _, end = decoder.raw_decode(text, start)
        else:
            end = skip(start + 1)
            while end < len(text) and text[end] != "}":
                name, end = decoder.raw_decode(text, end)
                end = skip(end)
                if not isinstance(name, str) or text[end:end + 1] != ":":
                    raise ValueError("invalid JSON object member")
                end = skip(visit(end + 1, (*path, name)))
                if text[end:end + 1] == "}":
                    break
                if text[end:end + 1] != ",":
                    raise ValueError("invalid JSON object separator")
                end = skip(end + 1)
                if text[end:end + 1] == "}":
                    raise ValueError("trailing comma")
            if text[end:end + 1] != "}":
                raise ValueError("unclosed JSON object")
            end += 1
        if path in spans:
            raise ValueError("duplicate JSON member")
        if path:
            spans[path] = (start, end)
        return end

    start = skip(0)
    if text[start:start + 1] != "{" or skip(visit(start, ())) != len(text):
        raise ValueError("expected one JSON object")
    return spans


def _strategy_field_span(spans, field):
    path = tuple(field.split("."))
    return spans.get(path) or spans.get(("strategy_delta", *path))


def _find_json_value_span(text: str, field: str) -> tuple[int, int] | None:
    try:
        return _strategy_field_span(_json_value_spans(text), field)
    except ValueError:
        return None


_GRPO_NORMALIZATION_DELTA = 1e-8


def _normalize_field_rewards(
    field_rewards: list[dict[str, float]],
    group_size: int,
    *,
    effect_scale: float = 0.25,
    max_advantage: float | None = 1.0,
) -> list[dict[str, float]]:
    if group_size <= 0 or len(field_rewards) % group_size:
        raise ValueError("field rewards must contain complete GRPO groups")
    clip = None if max_advantage is None else float(max_advantage)
    out: list[dict[str, float]] = [dict() for _ in field_rewards]
    for start in range(0, len(field_rewards), group_size):
        group = field_rewards[start:start + group_size]
        fields = sorted({field for row in group for field in row})
        for field in fields:
            members = [(idx, float(row[field])) for idx, row in enumerate(group) if field in row]
            values = [value for _, value in members]
            mean = sum(values) / len(values)
            std = statistics.pstdev(values) if len(values) > 1 else 0.0
            for idx, value in members:
                advantage = (value - mean) / (std + _GRPO_NORMALIZATION_DELTA) if std > 0.0 else 0.0
                out[start + idx][field] = (
                    advantage if clip is None else max(-clip, min(clip, advantage))
                )
    return out


def _load_policy_and_reference(
    cfg: StrategyGRPOConfig,
    dtype,
    *,
    auto_model_cls,
    peft_model_cls,
    lora_config_cls,
):
    model_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": False,
        "local_files_only": cfg.local_files_only,
    }
    policy_base = auto_model_cls.from_pretrained(cfg.base_model, **model_kwargs)
    if cfg.sft_lora_path:
        policy = peft_model_cls.from_pretrained(
            policy_base,
            cfg.sft_lora_path,
            is_trainable=True,
            local_files_only=cfg.local_files_only,
        )
        reference_base = auto_model_cls.from_pretrained(cfg.base_model, **model_kwargs)
        reference = peft_model_cls.from_pretrained(
            reference_base,
            cfg.sft_lora_path,
            is_trainable=False,
            local_files_only=cfg.local_files_only,
        )
        if hasattr(reference, "parameters"):
            for parameter in reference.parameters():
                parameter.requires_grad_(False)
        if hasattr(reference, "eval"):
            reference.eval()
        return policy, reference, None

    lora_cfg = lora_config_cls(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return policy_base, None, lora_cfg


def _score_list_overlap(pred: list[str], target: list[str]) -> float:
    p = set(pred or [])
    t = set(target or [])
    if not t:
        return 1.0 if not p else max(0.0, 0.55 - 0.10 * len(p))
    if not p:
        return 0.0
    precision = len(p & t) / max(1, len(p))
    recall = len(p & t) / max(1, len(t))
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _score_float_close(pred: float, target: float, tolerance: float = 0.22) -> float:
    return max(0.0, 1.0 - abs(float(pred) - float(target)) / max(tolerance, 1e-6))


def _score_int_close(pred: int, target: int, tolerance: int) -> float:
    return max(0.0, 1.0 - abs(int(pred) - int(target)) / max(tolerance, 1))


def _score_bool_match(pred: bool, target: bool) -> float:
    return 1.0 if bool(pred) == bool(target) else 0.0


def _trace_utility_from_context(reward_context: dict | None) -> dict:
    if not isinstance(reward_context, dict):
        return {}
    prior = reward_context.get("trace_prior")
    if not isinstance(prior, dict):
        return {}
    utility = prior.get("utility")
    return utility if isinstance(utility, dict) else {}


def _trace_support_from_context(reward_context: dict | None) -> dict:
    if not isinstance(reward_context, dict):
        return {}
    prior = reward_context.get("trace_prior")
    if not isinstance(prior, dict):
        return {}
    support = prior.get("support")
    return support if isinstance(support, dict) else {}


def _bool_action_alignment(enabled: bool, utility: float) -> float:
    if utility >= 0.62:
        return 1.0 if enabled else 0.0
    if utility <= 0.38:
        return 1.0 if not enabled else 0.0
    return 0.7


def score_strategy_sketch(
    text: str,
    target_sketch: dict,
    cfg: StrategyGRPOConfig,
    reward_context: dict | None = None,
) -> float:
    return score_strategy_sketch_detailed(text, target_sketch, cfg, reward_context)["reward"]


def score_strategy_sketch_detailed(
    text: str,
    target_sketch: dict,
    cfg: StrategyGRPOConfig,
    reward_context: dict | None = None,
) -> dict:
    try:
        raw = _extract_json(text)
    except json.JSONDecodeError:
        return _invalid_score("json_parse_error", cfg)
    except Exception:
        return _invalid_score("no_json_object", cfg)

    schema_score, missing_paths = _schema_presence_score(raw)
    missing_major = [p for p in missing_paths if p.count(".") == 1]
    if missing_major:
        shaped = (cfg.schema_reward * 0.25 * schema_score - cfg.reward_center) * cfg.reward_scale
        return {
            "reward": float(max(cfg.reward_min, min(float(cfg.invalid_penalty), shaped))),
            "raw_score": cfg.schema_reward * 0.25 * schema_score,
            "invalid_reason": "missing_major_schema",
            "schema_score": schema_score,
            "missing_paths": missing_paths[:12],
        }

    try:
        pred = normalize_strategy_sketch(raw)
    except Exception:
        return _invalid_score("normalize_error", cfg)

    target = normalize_strategy_sketch(target_sketch)
    score = float(cfg.schema_reward) * schema_score

    tier_match = 1.0 if pred.difficulty.tier == target.difficulty.tier else 0.0
    difficulty_score = (
        0.62 * tier_match
        + 0.28 * _score_int_close(pred.difficulty.score, target.difficulty.score, tolerance=3)
        + 0.10 * _score_float_close(pred.difficulty.confidence, target.difficulty.confidence, 0.35)
    )
    score += cfg.tier_reward * difficulty_score

    trait_parts = [
        pred.task_profile.design_type == target.task_profile.design_type,
        pred.task_profile.statefulness == target.task_profile.statefulness,
        pred.task_profile.interface_type == target.task_profile.interface_type,
    ]
    trait_score = sum(1.0 for x in trait_parts if x) / len(trait_parts)
    trait_score = 0.65 * trait_score + 0.35 * (
        0.5 * _score_list_overlap(
            pred.task_profile.complexity_drivers,
            target.task_profile.complexity_drivers,
        )
        + 0.5 * _score_list_overlap(
            pred.task_profile.risk_tags,
            target.task_profile.risk_tags,
        )
    )
    score += cfg.trait_reward * trait_score

    util_score = (
        _score_float_close(pred.verification_utility.simulation, target.verification_utility.simulation, 0.18)
        + _score_float_close(pred.verification_utility.synthesis, target.verification_utility.synthesis, 0.18)
        + _score_float_close(pred.verification_utility.formal, target.verification_utility.formal, 0.18)
        + _score_float_close(pred.verification_utility.localization, target.verification_utility.localization, 0.18)
        + _score_float_close(pred.verification_utility.decomposition, target.verification_utility.decomposition, 0.18)
    ) / 5.0
    score += cfg.utility_reward * util_score

    trace_util = _trace_utility_from_context(reward_context)
    trace_support = _trace_support_from_context(reward_context)
    if trace_util:
        items = [
            ("simulation", pred.verification_utility.simulation, True),
            ("synthesis", pred.verification_utility.synthesis, pred.strategy.use_synthesis),
            ("formal", pred.verification_utility.formal, pred.strategy.use_formal),
            ("localization", pred.verification_utility.localization, pred.strategy.use_localizer),
            ("decomposition", pred.verification_utility.decomposition, pred.strategy.use_planner),
        ]
        trace_parts = []
        action_parts = []
        for name, pred_u, enabled in items:
            support = int(trace_support.get(name, 0) or 0)
            if support < 20:
                continue
            target_u = trace_util.get(name, 0.5)
            trace_parts.append(_score_float_close(pred_u, target_u, 0.20))
            action_parts.append(_bool_action_alignment(enabled, target_u))
        if trace_parts:
            trace_score = sum(trace_parts) / len(trace_parts)
            action_score = sum(action_parts) / len(action_parts)
            score += cfg.trace_utility_reward * (0.65 * trace_score + 0.35 * action_score)

    action_score = (
        _score_bool_match(pred.strategy.use_planner, target.strategy.use_planner)
        + _score_bool_match(pred.strategy.use_simulator, target.strategy.use_simulator)
        + _score_bool_match(pred.strategy.use_synthesis, target.strategy.use_synthesis)
        + _score_bool_match(pred.strategy.use_formal, target.strategy.use_formal)
        + _score_bool_match(pred.strategy.use_localizer, target.strategy.use_localizer)
    ) / 5.0
    strategy_score = 0.0
    strategy_score += 0.18 if pred.strategy.workflow_style == target.strategy.workflow_style else 0.0
    strategy_score += 0.16 * _score_int_close(
        pred.strategy.num_candidates,
        target.strategy.num_candidates,
        tolerance=2,
    )
    strategy_score += 0.14 * _score_int_close(
        pred.strategy.max_refine_rounds,
        target.strategy.max_refine_rounds,
        tolerance=1,
    )
    strategy_score += 0.17 * _score_list_overlap(
        pred.strategy.required_checks,
        target.strategy.required_checks,
    )
    strategy_score += 0.13 * _score_list_overlap(
        pred.strategy.optional_checks,
        target.strategy.optional_checks,
    )
    strategy_score += 0.12 if pred.strategy.stop_condition == target.strategy.stop_condition else 0.0
    strategy_score += 0.10 * action_score
    score += cfg.strategy_reward * strategy_score

    if pred.difficulty.tier == "SIMPLE" and (
        pred.strategy.num_candidates > 8
        or pred.strategy.max_refine_rounds > 3
        or pred.strategy.use_formal
    ):
        score -= 0.25
    if pred.difficulty.tier == "COMPLEX" and (
        pred.strategy.num_candidates < 6
        or pred.strategy.max_refine_rounds < 2
    ):
        score -= 0.25
    if pred.strategy.use_formal and pred.verification_utility.formal < 0.4:
        score -= 0.18
    if pred.strategy.use_synthesis and pred.verification_utility.synthesis < 0.35:
        score -= 0.12

    shaped = (score - cfg.reward_center) * cfg.reward_scale
    return {
        "reward": float(max(cfg.reward_min, shaped)),
        "raw_score": float(score),
        "invalid_reason": "",
        "schema_score": schema_score,
        "difficulty_score": float(difficulty_score),
        "trait_score": float(trait_score),
        "utility_score": float(util_score),
        "strategy_score": float(strategy_score),
        "missing_paths": missing_paths[:12],
    }


def _invalid_score(reason: str, cfg: StrategyGRPOConfig) -> dict:
    reward = float(cfg.invalid_penalty)
    return {
        "reward": float(reward),
        "raw_score": 0.0,
        "invalid_reason": reason,
        "schema_score": 0.0,
        "missing_paths": [],
    }


def _build_dataset(records: list[dict], tokenizer, *, include_counterfactual_choices=True):
    from datasets import Dataset

    rows = []
    for rec in records:
        spec = rec["spec"]
        kind = record_example_type(rec)
        if kind == "adaptive":
            incumbent = normalize_strategy_sketch(
                rec["execution_state"]["strategy_sketch"]
            ).to_dict()
            messages = [
                {"role": "system", "content": ADAPTATION_SYSTEM_PROMPT},
                {"role": "user", "content": ADAPTATION_USER_PROMPT.format(
                    spec_text=_spec_text(spec),
                    strategy_sketch=json.dumps(
                        incumbent, ensure_ascii=False, indent=2,
                    )[:3500],
                    execution_state=json.dumps(
                        bounded_execution_state(rec["execution_state"]),
                        ensure_ascii=False, indent=2, default=str,
                    )[:5000],
                )},
            ]
        else:
            messages = [
                {"role": "system", "content": STRATEGY_SYSTEM_PROMPT},
                {"role": "user", "content": _USER_PROMPT.format(spec_text=_spec_text(spec))},
            ]
        attrs = rec.get("counterfactual_field_attribution") or []
        if attrs and include_counterfactual_choices:
            alternatives = [
                {
                    "field": item["field"],
                    "baseline_value": item.get("baseline_value"),
                    "alternative_value": item.get("candidate_value"),
                }
                for item in attrs
            ]
            messages[-1]["content"] += (
                "\n\nValid matched exploration choices are listed below. They are "
                "alternatives, not labels; emit one coherent output and change only fields "
                "supported by the RTL spec or execution evidence.\n"
                + json.dumps(alternatives, ensure_ascii=False, indent=2)
            )
        sampling_metadata = (
            (rec.get("grpo_metadata") or {}).get("balanced_sampling") or {}
        )
        rows.append({
            "prompt": tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            ),
            "task_id": spec.get("task_id") or rec.get("task_id"),
            "sampling_group": str(sampling_metadata.get("group", "")),
            "atomic_field": str(sampling_metadata.get("atomic_field", "")),
            "example_type": kind,
            "target_output": json.dumps(training_target(rec), ensure_ascii=False),
            "target_sketch": json.dumps(rec.get("strategy_sketch") or {}, ensure_ascii=False),
            "reward_context": json.dumps(rec.get("reward_context") or {}, ensure_ascii=False),
            "counterfactual_field_attribution": json.dumps(
                rec.get("counterfactual_field_attribution") or [], ensure_ascii=False,
            ),
            "incumbent_sketch": json.dumps(
                (rec.get("execution_state") or {}).get("strategy_sketch") or {},
                ensure_ascii=False,
            ),
            "spec_json": json.dumps(spec, ensure_ascii=False, default=str),
            "execution_state_json": json.dumps(
                rec.get("execution_state") or {},
                ensure_ascii=False, default=str,
            ),
        })
    return Dataset.from_list(rows)


def _load_online_executor(cfg: StrategyGRPOConfig):
    """Load the paper's completion -> realized execution callback.

    The factory path uses ``module:callable`` and receives the immutable GRPO
    config.  Keeping execution behind this explicit boundary lets deployments
    bind their local workers/EDA sandbox without allowing a static annotation
    to masquerade as the online global reward.
    """
    path = str(cfg.online_executor_factory or "").strip()
    if not path:
        if cfg.require_online_execution:
            raise ValueError(
                "paper GRPO-CFA requires online_executor_factory; every valid "
                "completion must be resolved, realized, and executed"
            )
        return None
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError("online_executor_factory must use module:callable syntax")
    factory = getattr(importlib.import_module(module_name), attr)
    executor = factory(cfg)
    if not callable(executor):
        raise TypeError("online executor factory must return a callable")
    return executor


def _make_legacy_reward_fn(cfg: StrategyGRPOConfig):
    def reward_fn(prompts, completions, **kwargs) -> list[float]:
        target_sketches = kwargs.get("target_sketch") or []
        reward_contexts = kwargs.get("reward_context") or []
        rewards: list[float] = []
        diagnostics: list[dict] = []
        for i, comp in enumerate(completions):
            target = {}
            context = {}
            if i < len(target_sketches):
                try:
                    target = json.loads(target_sketches[i])
                except Exception:
                    target = {}
            if i < len(reward_contexts):
                try:
                    context = json.loads(reward_contexts[i])
                except Exception:
                    context = {}
            detail = score_strategy_sketch_detailed(
                _completion_to_text(comp),
                target,
                cfg,
                context,
            )
            diagnostics.append(detail)
            rewards.append(float(detail["reward"]))
        all_completions, all_rewards, all_diagnostics = _gather_reward_payload(
            completions, rewards, diagnostics,
        )
        _append_completion_sample(all_completions, all_rewards, all_diagnostics)
        _append_reward_metrics(all_rewards, cfg, all_diagnostics)
        return rewards

    return reward_fn


class _CounterfactualFieldReward:
    __name__ = "counterfactual_field_attribution"

    def __init__(self, cfg: StrategyGRPOConfig) -> None:
        self.cfg = cfg
        self.last_field_rewards: list[dict[str, float]] = []
        self.last_texts: list[str] = []
        self.last_rewards: list[float] = []
        self.call_count = 0
        self.online_executor = _load_online_executor(cfg)

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        self.call_count += 1
        example_types = kwargs.get("example_type") or []
        task_ids = kwargs.get("task_id") or []
        sampling_groups = kwargs.get("sampling_group") or []
        atomic_fields = kwargs.get("atomic_field") or []
        serialized = kwargs.get("counterfactual_field_attribution") or []
        incumbents = kwargs.get("incumbent_sketch") or []
        specs = kwargs.get("spec_json") or []
        execution_states = kwargs.get("execution_state_json") or []
        prepared_items: list[tuple[str, list, str, Optional[dict], bool]] = []
        valid_jobs: list[tuple[int, dict]] = []
        for i, comp in enumerate(completions):
            kind = str(example_types[i] if i < len(example_types) else "initial")
            try:
                attrs = json.loads(serialized[i]) if i < len(serialized) else []
            except Exception:
                attrs = []
            text = _completion_to_text(comp)
            try:
                incumbent = json.loads(incumbents[i]) if i < len(incumbents) else None
            except Exception:
                incumbent = None
            valid = False
            if self.online_executor is not None:
                try:
                    _parse_planner_output(text, kind, incumbent)
                    valid = (
                        kind == "adaptive"
                        or not _schema_presence_score(_extract_json(text))[1]
                    )
                except (TypeError, ValueError):
                    pass
            if valid:
                spec = json.loads(specs[i]) if i < len(specs) else {}
                state = (
                    json.loads(execution_states[i])
                    if i < len(execution_states) else {}
                )
                task_id = str(task_ids[i]) if i < len(task_ids) else ""
                safe_task_id = "".join(
                    char if char.isalnum() or char in "._-" else "_"
                    for char in task_id
                )[:80]
                exec_args = {
                    "planner_output": text,
                    "example_type": kind,
                    "spec": spec,
                    "previous_sketch": incumbent,
                    "execution_state": state,
                    "task_id": task_id,
                    "artifact_id": (
                        f"grpo-r{_distributed_rank()}-c{self.call_count}-i{i}-"
                        f"{safe_task_id}-{uuid.uuid4().hex[:12]}"
                    ),
                }
                valid_jobs.append((i, exec_args))
            prepared_items.append((kind, attrs, text, incumbent, valid))

        outcomes: dict[int, Any] = {}
        concurrency = max(1, int(os.environ.get("RTLSTRATEGIST_GRPO_ONLINE_CONCURRENCY", "1") or "1"))
        if self.online_executor is not None and valid_jobs:
            if concurrency > 1 and len(valid_jobs) > 1:
                with ThreadPoolExecutor(max_workers=min(concurrency, len(valid_jobs))) as pool:
                    futures = [
                        (idx, pool.submit(self.online_executor, **exec_args))
                        for idx, exec_args in valid_jobs
                    ]
                    for idx, fut in futures:
                        outcomes[idx] = fut.result()
            else:
                for idx, exec_args in valid_jobs:
                    outcomes[idx] = self.online_executor(**exec_args)

        rewards: list[float] = []
        diagnostics: list[dict] = []
        self.last_field_rewards = []
        self.last_texts = []
        for i, (kind, attrs, text, incumbent, _valid) in enumerate(prepared_items):
            outcome = outcomes.get(i)
            detail = _counterfactual_score_detailed(
                text, kind, attrs, self.cfg, previous_sketch=incumbent,
                online_execution_outcome=outcome,
            )
            for key in (
                "execution_receipt",
                "execution_receipt_sha256",
                "operation_ledger",
                "operation_ledger_sha256",
                "operation_count",
            ):
                if isinstance(outcome, dict) and key in outcome:
                    detail[key] = outcome[key]
            detail["task_id"] = str(task_ids[i]) if i < len(task_ids) else ""
            detail["sampling_group"] = (
                str(sampling_groups[i]) if i < len(sampling_groups) else ""
            )
            detail["atomic_field"] = (
                str(atomic_fields[i]) if i < len(atomic_fields) else ""
            )
            rewards.append(float(detail["reward"]))
            diagnostics.append(detail)
            self.last_field_rewards.append(dict(detail.get("field_rewards") or {}))
            self.last_texts.append(text)
        all_completions, all_rewards, all_diagnostics = _gather_reward_payload(
            completions, rewards, diagnostics,
        )
        novelty_weight = _annealed_novelty_weight(self.cfg, self.call_count)
        adjusted_rewards, bonuses = _strategy_choice_novelty(
            all_rewards,
            all_diagnostics,
            group_size=int(self.cfg.num_generations),
            weight=novelty_weight,
        )
        for detail, bonus in zip(all_diagnostics, bonuses):
            detail["novelty_bonus"] = float(bonus)
        local_count = len(rewards)
        local_start = _distributed_rank() * local_count
        local_rewards = adjusted_rewards[local_start:local_start + local_count]
        if len(local_rewards) != local_count:
            raise RuntimeError("distributed reward slice does not match local completion count")
        _append_completion_sample(all_completions, adjusted_rewards, all_diagnostics)
        _append_reward_metrics(adjusted_rewards, self.cfg, all_diagnostics)
        self.last_rewards = local_rewards
        return local_rewards


def _make_reward_fn(cfg: StrategyGRPOConfig):
    if cfg.reward_mode == "counterfactual_field_attribution":
        return _CounterfactualFieldReward(cfg)
    if cfg.reward_mode == "legacy_target_prior":
        return _make_legacy_reward_fn(cfg)
    raise ValueError(f"unsupported reward_mode: {cfg.reward_mode}")


def _validate_causal_attributions(
    records: list[dict], cfg: StrategyGRPOConfig,
) -> None:
    if not cfg.require_causal_audit:
        return
    failures: list[str] = []
    minimum = int(cfg.minimum_causal_repeats)
    if minimum <= 0:
        raise ValueError("minimum_causal_repeats must be positive")
    if int(cfg.minimum_matched_workers) <= 0:
        raise ValueError("minimum_matched_workers must be positive")
    for rec in records:
        task_id = str(rec.get("task_id") or (rec.get("spec") or {}).get("task_id") or "?")
        for attr in rec.get("counterfactual_field_attribution") or []:
            audit = attr.get("causal_audit")
            baseline_pass = bool((attr.get("baseline_outcome") or {}).get("passed"))
            candidate_pass = bool((attr.get("candidate_outcome") or {}).get("passed"))
            transition_support = baseline_pass != candidate_pass
            support_count = int((audit or {}).get("directional_support_count", 0) or 0)
            sign_support = (
                isinstance(audit, dict)
                and (
                    support_count >= int(cfg.minimum_directional_support)
                    if cfg.minimum_directional_support
                    else float(audit.get("directional_support_rate", 0.0) or 0.0) > 0.5
                )
            )
            stable_transition = bool((audit or {}).get("stable_failure_to_pass"))
            observed_workers = {
                str(item.get("worker_id") or "")
                for item in (attr.get("execution_provenance") or {}).get("matched_repeats", [])
            }
            worker_ids_valid = (
                not cfg.required_worker_ids
                or observed_workers == set(cfg.required_worker_ids)
            )
            valid = (
                isinstance(audit, dict)
                and bool(audit.get("infra_clean"))
                and bool(audit.get("treatment_compliant"))
                and bool(audit.get("repeat_requirement_met"))
                and int(audit.get("matched_repeat_count", 0) or 0) >= minimum
                and int(audit.get("matched_worker_count", 1) or 0)
                >= int(cfg.minimum_matched_workers)
                and (
                    int(cfg.minimum_matched_workers) <= 1
                    or bool(audit.get("worker_seed_panel_matched"))
                )
                and worker_ids_valid
                and (
                    stable_transition
                    or sign_support
                    or (not cfg.minimum_directional_support and transition_support)
                )
            )
            if not valid:
                failures.append(f"{task_id}:{attr.get('field') or '?'}")
    if failures:
        raise ValueError(
            "GRPO-CFA causal audit gate rejected "
            f"{len(failures)} attributions, e.g. {failures[:3]}"
        )
    observed_fields = {
        str(attr.get("field") or "")
        for rec in records
        for attr in rec.get("counterfactual_field_attribution") or []
    }
    missing_fields = sorted(set(cfg.required_causal_fields) - observed_fields)
    if missing_fields:
        raise ValueError(
            f"GRPO-CFA missing required causal fields: {missing_fields}"
        )
    observed_groups = {
        attr.get("intervention_group")
        for rec in records
        for attr in rec.get("counterfactual_field_attribution") or []
    }
    missing_groups = sorted(set(cfg.required_causal_groups) - observed_groups)
    if missing_groups:
        raise ValueError(f"GRPO-CFA missing required causal field groups: {missing_groups}")


def _gather_reward_payload(completions, rewards, diagnostics, *, gather_fn=None):
    if gather_fn is None:
        from accelerate.utils import gather_object
        gather_fn = gather_object
    payloads = gather_fn([{
        "completions": list(completions),
        "rewards": [float(value) for value in rewards],
        "diagnostics": list(diagnostics),
    }])
    all_completions: list = []
    all_rewards: list[float] = []
    all_diagnostics: list[dict] = []
    for payload in payloads:
        all_completions.extend(payload["completions"])
        all_rewards.extend(payload["rewards"])
        all_diagnostics.extend(payload["diagnostics"])
    return all_completions, all_rewards, all_diagnostics


def _distributed_rank() -> int:
    try:
        import torch
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return int(os.environ.get("RANK", "0"))


def _annealed_novelty_weight(cfg: StrategyGRPOConfig, call_count: int) -> float:
    weight = max(0.0, float(cfg.novelty_bonus_weight))
    steps = int(cfg.novelty_bonus_anneal_steps)
    if not weight or steps <= 0:
        return weight
    if steps == 1:
        return weight if call_count <= 1 else 0.0
    progress = max(0.0, min(1.0, (call_count - 1) / (steps - 1)))
    return weight * (1.0 - progress)


def _strategy_choice_novelty(
    rewards: list[float],
    diagnostics: list[dict],
    *,
    group_size: int,
    weight: float,
) -> tuple[list[float], list[float]]:
    adjusted = [float(value) for value in rewards]
    bonuses = [0.0] * len(adjusted)
    if weight <= 0.0 or group_size <= 1:
        return adjusted, bonuses
    for start in range(0, len(adjusted), group_size):
        stop = min(start + group_size, len(adjusted))
        group = diagnostics[start:stop]
        field_counts: dict[str, dict[str, int]] = {}
        for detail in group:
            for field, choice in (detail.get("cfa_field_choices") or {}).items():
                if choice not in {"candidate", "baseline"}:
                    continue
                counts = field_counts.setdefault(str(field), {"candidate": 0, "baseline": 0})
                counts[str(choice)] += 1
        diverse_fields = {
            field: counts for field, counts in field_counts.items()
            if counts["candidate"] > 0 and counts["baseline"] > 0
        }
        for offset, detail in enumerate(group):
            rarity: list[float] = []
            for field, choice in (detail.get("cfa_field_choices") or {}).items():
                counts = diverse_fields.get(str(field))
                if counts is None or choice not in counts:
                    continue
                matched = counts["candidate"] + counts["baseline"]
                rarity.append(1.0 - counts[str(choice)] / matched)
            if rarity:
                bonus = float(weight) * sum(rarity) / len(rarity)
                bonuses[start + offset] = bonus
                adjusted[start + offset] += bonus
    return adjusted, bonuses


def _generated_token_offsets(tokenizer, text, ids):
    """Use the sampled token boundaries even when decode→encode changes the BPE split."""
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        encoded_ids = list(encoded["input_ids"])
        if encoded_ids == ids[:len(encoded_ids)]:
            tail = ids[len(encoded_ids):]
            if not tail or all(token in tokenizer.all_special_ids for token in tail):
                return list(encoded["offset_mapping"])
    except (AttributeError, KeyError, NotImplementedError, TypeError, ValueError):
        pass

    def decode(values):
        return tokenizer.decode(values, skip_special_tokens=True)

    if decode(ids) != text:
        raise ValueError("sampled tokens do not decode to the rewarded completion")
    offsets = []
    left = 0
    for end in range(1, len(ids) + 1):
        prefix = decode(ids[:end])
        right = left
        for a, b in zip(prefix[left:], text[left:]):
            if a != b:
                break
            right += 1
        offsets.append((left, right))
        left = right
    return offsets


def _field_token_rows(tokenizer, texts: list[str], field_rewards: list[dict[str, float]],
                      completion_ids, group_size: int, *, already_normalized: bool = False,
                      effect_scale: float = 0.25, max_advantage: float = 1.0):
    import torch

    normalized = (
        field_rewards
        if already_normalized
        else _normalize_field_rewards(
            field_rewards,
            group_size,
            effect_scale=effect_scale,
            max_advantage=max_advantage,
        )
    )
    width = int(completion_ids.size(1))
    advantages = torch.zeros((len(texts), width), dtype=torch.float32, device=completion_ids.device)
    mask = torch.zeros_like(advantages)
    for i, (text, row) in enumerate(zip(texts, normalized)):
        if not row:
            continue
        spans = _json_value_spans(text)
        ids = completion_ids[i].detach().cpu().tolist()
        offsets = _generated_token_offsets(tokenizer, text, ids)
        for field, advantage in row.items():
            span = _strategy_field_span(spans, field)
            if span is None:
                continue
            start, end = span
            for j, (left, right) in enumerate(offsets[:width]):
                if right > left and right > start and left < end:
                    advantages[i, j] = float(advantage)
                    mask[i, j] = 1.0
    return advantages, mask


def _install_field_credit_hooks(trainer, reward_fn: _CounterfactualFieldReward,
                                tokenizer, cfg: StrategyGRPOConfig) -> None:
    import torch
    from accelerate.utils import gather_object

    orig_prepare_inputs = trainer._prepare_inputs

    def _prepare_inputs_with_field_credit(inputs):
        prepared = orig_prepare_inputs(inputs)
        all_field_rewards = gather_object(reward_fn.last_field_rewards)
        all_rewards = gather_object(reward_fn.last_rewards)
        if not cfg.field_token_credit:
            all_field_rewards = [{} for _ in all_field_rewards]
        normalized = _normalize_field_rewards(
            all_field_rewards,
            cfg.num_generations,
            effect_scale=cfg.field_advantage_scale,
            max_advantage=cfg.max_field_advantage,
        )
        local_count = len(reward_fn.last_field_rewards)
        begin = trainer.accelerator.process_index * local_count
        if cfg.require_online_execution:
            grouped = torch.as_tensor(
                all_rewards, device=prepared["advantages"].device, dtype=torch.float32,
            ).view(-1, cfg.num_generations)
            centered = grouped - grouped.mean(dim=1, keepdim=True)
            denominator = grouped.std(dim=1, correction=0, keepdim=True) + _GRPO_NORMALIZATION_DELTA
            prepared["advantages"] = (centered / denominator).flatten()[begin:begin + local_count]
        local_normalized = normalized[begin:begin + local_count]
        field_advantages, field_mask = _field_token_rows(
            tokenizer,
            reward_fn.last_texts,
            local_normalized,
            prepared["completion_ids"],
            cfg.num_generations,
            already_normalized=True,
        )
        prepared["field_advantages"] = field_advantages
        prepared["field_credit_mask"] = field_mask
        return prepared

    trainer._prepare_inputs = _prepare_inputs_with_field_credit

    def _compute_loss_with_field_credit(model, inputs, return_outputs=False,
                                        num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPO trainer does not support returning outputs")
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        per_token_logps = trainer._get_per_token_logps(
            model, input_ids, attention_mask, completion_ids.size(1),
        )
        ref_logps = inputs.get("ref_per_token_logps")
        beta = float(getattr(trainer, "beta", 0.0) or 0.0)
        if ref_logps is not None and beta != 0.0:
            per_token_kl = torch.exp(ref_logps - per_token_logps) - (ref_logps - per_token_logps) - 1
        else:
            per_token_kl = torch.zeros_like(per_token_logps)
        global_advantage = inputs["advantages"].unsqueeze(1)
        field_mask = inputs["field_credit_mask"] * completion_mask
        eta = float(cfg.global_credit_weight) if cfg.field_token_credit else 1.0
        mixed_advantage = torch.where(
            field_mask > 0,
            (1.0 - eta) * inputs["field_advantages"] + eta * global_advantage,
            eta * global_advantage,
        )
        old_logps = inputs.get("old_per_token_logps")
        if old_logps is None:
            old_logps = per_token_logps.detach()
        ratio = torch.exp(per_token_logps - old_logps)
        epsilon = float(getattr(trainer, "epsilon", 0.2))
        unclipped = ratio * mixed_advantage
        clipped = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * mixed_advantage
        policy_loss = -torch.minimum(unclipped, clipped)
        completion_denom = completion_mask.sum(dim=1).clamp_min(1)
        kl_loss = trainer.beta * (
            per_token_kl * completion_mask
        ).sum(dim=1) / completion_denom
        loss = (
            (policy_loss * completion_mask).sum(dim=1) / completion_denom
            + kl_loss
        ).mean()

        completion_length = trainer.accelerator.gather_for_metrics(
            completion_mask.sum(1)
        ).float().mean().item()
        trainer._metrics["completion_length"].append(completion_length)
        mean_kl = (
            (per_token_kl * completion_mask).sum(dim=1) / completion_denom
        ).mean()
        trainer._metrics["kl"].append(
            trainer.accelerator.gather_for_metrics(mean_kl).mean().item()
        )
        credited = (field_mask * completion_mask).sum() / completion_mask.sum().clamp_min(1)
        trainer._metrics["cfa_token_coverage"].append(float(credited.detach().cpu()))
        nonzero_credit = (
            (inputs["field_advantages"].abs() > 1e-8).to(field_mask.dtype)
            * field_mask
            * completion_mask
        ).sum() / completion_mask.sum().clamp_min(1)
        trainer._metrics["cfa_nonzero_token_coverage"].append(
            float(nonzero_credit.detach().cpu())
        )
        return loss

    trainer.compute_loss = _compute_loss_with_field_credit


def _append_reward_metrics(
    rewards: list[float],
    cfg: StrategyGRPOConfig,
    diagnostics: Optional[list[dict]] = None,
) -> None:
    if not _is_rank_zero():
        return
    path = os.environ.get("RTLSTRATEGIST_STRATEGY_GRPO_REWARD_LOG")
    if not path or not rewards:
        return
    try:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        invalid = sum(1 for x in rewards if float(x) <= float(cfg.invalid_penalty))
        invalid_reasons: dict[str, int] = {}
        for detail in diagnostics or []:
            reason = str(detail.get("invalid_reason") or "")
            if reason:
                invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
        vals = [float(x) for x in rewards]
        details = list(diagnostics or [])
        schema_components = [
            float(cfg.schema_reward) * (
                float(
                    float((details[i] if i < len(details) else {}).get(
                        "schema_score", 0.0,
                    ) or 0.0) >= 1.0
                )
                if cfg.full_schema_reward_only else float(
                    (details[i] if i < len(details) else {}).get("schema_score", 0.0) or 0.0
                )
            )
            for i in range(len(vals))
        ]
        cfa_components = [
            float((details[i] if i < len(details) else {}).get(
                "cfa_objective_reward",
                sum(
                    float(value)
                    for value in (
                        (details[i] if i < len(details) else {}).get("field_rewards") or {}
                    ).values()
                ),
            ))
            for i in range(len(vals))
        ]
        schema_reward_mean = sum(schema_components) / len(vals)
        cfa_reward_mean = sum(cfa_components) / len(vals)
        cfa_reward_abs_mean = sum(abs(value) for value in cfa_components) / len(vals)
        novelty_bonus_mean = sum(
            float(detail.get("novelty_bonus", 0.0) or 0.0) for detail in details
        ) / len(vals)
        signal_total = abs(schema_reward_mean) + cfa_reward_abs_mean
        task_ids = sorted({
            str(detail.get("task_id"))
            for detail in details
            if detail.get("task_id") not in (None, "")
        })
        sampling_groups = sorted({
            str(detail.get("sampling_group"))
            for detail in details
            if detail.get("sampling_group") not in (None, "")
        })
        atomic_fields = sorted({
            str(detail.get("atomic_field"))
            for detail in details
            if detail.get("atomic_field") not in (None, "")
        })
        preferred_total = sum(
            int(detail.get("cfa_preferred_fields", 0) or 0) for detail in details
        )
        informative_total = sum(
            int(detail.get("cfa_informative_fields", 0) or 0) for detail in details
        )
        if informative_total:
            cfa_preferred_rate = preferred_total / informative_total
        else:
            rates = [
                float(detail["cfa_preferred_rate"])
                for detail in details if "cfa_preferred_rate" in detail
            ]
            cfa_preferred_rate = sum(rates) / len(rates) if rates else 0.0
        optimal_total = sum(
            float(detail.get("cfa_optimal_utility", 0.0) or 0.0) for detail in details
        )
        if optimal_total:
            normalized_utility = sum(
                float(detail.get("cfa_utility", 0.0) or 0.0) for detail in details
            ) / optimal_total
        else:
            utilities = [
                float(detail["cfa_normalized_utility"])
                for detail in details if "cfa_normalized_utility" in detail
            ]
            normalized_utility = sum(utilities) / len(utilities) if utilities else 0.0
        candidate_choice_count = sum(
            1
            for detail in details
            for choice in (detail.get("cfa_field_choices") or {}).values()
            if choice == "candidate"
        )
        baseline_choice_count = sum(
            1
            for detail in details
            for choice in (detail.get("cfa_field_choices") or {}).values()
            if choice == "baseline"
        )
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "batch": len(rewards),
            "reward_mean": sum(vals) / len(vals),
            "reward_min": min(vals),
            "reward_max": max(vals),
            "reward_std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "reward_spread": max(vals) - min(vals),
            "reward_unique": len({round(x, 6) for x in vals}),
            "reward_invalid_rate": invalid / len(rewards),
            "schema_reward_mean": schema_reward_mean,
            "cfa_reward_mean": cfa_reward_mean,
            "cfa_reward_abs_mean": cfa_reward_abs_mean,
            "novelty_bonus_mean": novelty_bonus_mean,
            "cfa_signal_share": cfa_reward_abs_mean / signal_total if signal_total else 0.0,
            "task_id": task_ids[0] if len(task_ids) == 1 else None,
            "task_ids": task_ids,
            "sampling_group": sampling_groups[0] if len(sampling_groups) == 1 else None,
            "sampling_groups": sampling_groups,
            "atomic_field": atomic_fields[0] if len(atomic_fields) == 1 else None,
            "atomic_fields": atomic_fields,
            "cfa_preferred_rate": cfa_preferred_rate,
            "cfa_normalized_utility": max(-1.0, min(1.0, normalized_utility)),
            "cfa_candidate_choice_count": candidate_choice_count,
            "cfa_baseline_choice_count": baseline_choice_count,
            "cfa_dual_action": bool(candidate_choice_count and baseline_choice_count),
            "schema_valid_rate": sum(
                1 for detail in diagnostics or []
                if float(detail.get("schema_score", 0.0) or 0.0) >= 1.0
            ) / len(rewards),
            "field_credited_rate": sum(
                1 for detail in diagnostics or [] if detail.get("field_rewards")
            ) / len(rewards),
            "matched_fields_mean": sum(
                int(detail.get("matched_counterfactual_fields", 0) or 0)
                for detail in diagnostics or []
            ) / len(rewards),
            "invalid_reasons": invalid_reasons,
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        return


def _append_completion_sample(
    completions,
    rewards: Optional[list[float]] = None,
    diagnostics: Optional[list[dict]] = None,
) -> None:
    if not _is_rank_zero():
        return
    path = os.environ.get("RTLSTRATEGIST_STRATEGY_GRPO_COMPLETION_LOG")
    if not path or not completions:
        return
    try:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        samples = []
        for i, comp in enumerate(list(completions)[:4]):
            text = _completion_to_text(comp)
            detail = (diagnostics or [{}])[i] if i < len(diagnostics or []) else {}
            samples.append({
                "index": i,
                "type": type(comp).__name__,
                "reward": rewards[i] if rewards and i < len(rewards) else None,
                "invalid_reason": detail.get("invalid_reason", ""),
                "raw_score": detail.get("raw_score"),
                "schema_score": detail.get("schema_score"),
                "sample": text[:1600],
            })
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "count": len(completions),
            "samples": samples,
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        return


def _is_rank_zero() -> bool:
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK")
    return rank in (None, "", "0")


def _write_grpo_training_receipt(
    *,
    out_dir: Path,
    cfg: StrategyGRPOConfig,
    data_path: Path,
    records: list[dict],
    torch_module,
    transformers_module,
    trl_module,
    peft_module,
) -> None:
    artifact_names = (
        "adapter_model.safetensors",
        "adapter_model.bin",
        "adapter_config.json",
        "tokenizer_config.json",
        "trainer_state.json",
        "strategy_grpo_config.json",
    )
    cuda = getattr(torch_module, "cuda", None)
    gpu_names = []
    if cuda is not None and cuda.is_available():
        gpu_names = [cuda.get_device_name(index) for index in range(cuda.device_count())]
    sft_lora = None
    if cfg.sft_lora_path:
        sft_dir = Path(cfg.sft_lora_path)
        sft_lora = {
            "path": str(sft_dir),
            "artifacts": {
                name: {"path": str(sft_dir / name), "sha256": _file_sha256(sft_dir / name)}
                for name in ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json")
                if (sft_dir / name).is_file()
            },
        }
    receipt = {
        "schema": "rtlstrategist.strategy_grpo_receipt.v1",
        "status": "succeeded",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "config": asdict(cfg),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": getattr(torch_module, "__version__", None),
            "torch_cuda": getattr(getattr(torch_module, "version", None), "cuda", None),
            "transformers": getattr(transformers_module, "__version__", None),
            "trl": getattr(trl_module, "__version__", None),
            "peft": getattr(peft_module, "__version__", None),
            "accelerate": _package_version("accelerate"),
            "datasets": _package_version("datasets"),
            "gpus": gpu_names,
            "world_size": int(os.environ.get("WORLD_SIZE", "1") or 1),
            "rank": int(os.environ.get("RANK", "0") or 0),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0") or 0),
        },
        "base_model": {
            "path": cfg.base_model,
            "config_sha256": (
                _file_sha256(base_cfg)
                if (base_cfg := Path(cfg.base_model) / "config.json").is_file()
                else None
            ),
        },
        "sft_lora": sft_lora,
        "train": {
            "path": str(data_path),
            "sha256": _file_sha256(data_path),
            "records": len(records),
            "example_counts": {
                kind: sum(record_example_type(record) == kind for record in records)
                for kind in ("initial", "adaptive")
            },
            "counterfactual_field_attributions": sum(
                len(record.get("counterfactual_field_attribution") or []) for record in records
            ),
            "executed_selection_records": sum(
                isinstance(record.get("selection_audit"), dict) for record in records
            ),
        },
        "checkpoints": sorted(path.name for path in out_dir.glob("checkpoint-*") if path.is_dir()),
        "artifacts": {
            name: {"path": str(out_dir / name), "sha256": _file_sha256(out_dir / name)}
            for name in artifact_names
            if (out_dir / name).is_file()
        },
    }
    (out_dir / "training_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


class StrategyGRPOTrainer:
    def __init__(self, config: StrategyGRPOConfig) -> None:
        self.config = config

    def train(self, data_path: Path, resume_from_checkpoint: Optional[str] = None,
              *, stop_after_step: Optional[int] = None) -> Path:
        cfg = self.config
        if stop_after_step is not None and not 1 <= stop_after_step <= cfg.max_steps:
            raise ValueError("stop_after_step must be between 1 and max_steps")
        records = load_strategy_records(data_path)
        if not records:
            raise ValueError(f"no usable strategy records in {data_path}")
        if cfg.expected_records and len(records) != int(cfg.expected_records):
            raise ValueError(
                f"paper GRPO record count mismatch: expected {cfg.expected_records}, "
                f"found {len(records)}"
            )
        world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
        if cfg.expected_world_size and world_size != int(cfg.expected_world_size):
            raise ValueError(
                "paper GRPO world-size mismatch: expected "
                f"{cfg.expected_world_size}, found {world_size}"
            )
        attribution_count = sum(
            len(rec.get("counterfactual_field_attribution") or []) for rec in records
        )
        if (
            cfg.expected_counterfactual_attributions
            and attribution_count != int(cfg.expected_counterfactual_attributions)
        ):
            raise ValueError(
                "paper GRPO attribution count mismatch: expected "
                f"{cfg.expected_counterfactual_attributions}, found {attribution_count}"
            )
        present_types = {record_example_type(rec) for rec in records}
        missing_types = set(cfg.required_example_types) - present_types
        if missing_types:
            raise ValueError(
                f"GRPO-CFA data missing required example types: {sorted(missing_types)}"
            )
        if cfg.reward_mode == "counterfactual_field_attribution" and cfg.require_counterfactual:
            missing = [
                str(rec.get("task_id") or (rec.get("spec") or {}).get("task_id") or "?")
                for rec in records
                if not rec.get("counterfactual_field_attribution")
            ]
            if missing:
                raise ValueError(
                    "GRPO-CFA requires execution-derived counterfactual field attribution; "
                    f"missing for {len(missing)} records, e.g. {missing[:3]}"
                )
        if cfg.reward_mode == "counterfactual_field_attribution":
            _validate_causal_attributions(records, cfg)
        if cfg.require_executed_selection:
            missing_selection = [
                str(rec.get("task_id") or (rec.get("spec") or {}).get("task_id") or "?")
                for rec in records
                if not isinstance(rec.get("selection_audit"), dict)
            ]
            if missing_selection:
                raise ValueError(
                    "paper GRPO requires executed target-selection provenance; "
                    f"missing for {len(missing_selection)} records"
                )

        import torch
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from trl import GRPOConfig as TrlGRPOConfig
        from trl import GRPOTrainer as TrlGRPOTrainer

        if getattr(TrlGRPOTrainer, "__module__", "").startswith("trl"):
            global_batch = world_size * int(cfg.per_device_batch_size)
            if int(cfg.num_generations) <= 0 or global_batch % int(cfg.num_generations) != 0:
                raise ValueError(
                    f"world_size * per_device_batch_size ({global_batch}) must be "
                    f"divisible by num_generations ({cfg.num_generations})"
                )

        tok = AutoTokenizer.from_pretrained(
            cfg.base_model,
            trust_remote_code=False,
            local_files_only=cfg.local_files_only,
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        dtype = torch.bfloat16 if cfg.bf16 else torch.float16
        model, reference_model, lora_cfg = _load_policy_and_reference(
            cfg,
            dtype,
            auto_model_cls=AutoModelForCausalLM,
            peft_model_cls=PeftModel,
            lora_config_cls=LoraConfig,
        )

        ds = _build_dataset(records, tok, include_counterfactual_choices=not cfg.require_online_execution)
        trl_args = TrlGRPOConfig(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            max_steps=cfg.max_steps,
            per_device_train_batch_size=cfg.per_device_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.lr,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            num_generations=cfg.num_generations,
            max_prompt_length=cfg.max_prompt_length,
            max_completion_length=cfg.max_completion_length,
            temperature=cfg.temperature,
            beta=cfg.beta,
            logging_steps=cfg.logging_steps,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            bf16=cfg.bf16,
            gradient_checkpointing=cfg.gradient_checkpointing,
            seed=cfg.seed,
            report_to=cfg.report_to,
            **cfg.extra_args,
        )

        def _ensure_trl_model_compat(target_model) -> None:
            # TRL 0.15.2 sets model.warnings_issued["estimate_tokens"] = True
            # during GRPOTrainer.__init__, but transformers 5.2.0 removed warnings_issued.
            if not hasattr(target_model, "warnings_issued"):
                target_model.warnings_issued = {}

        _ensure_trl_model_compat(model)
        reward_fn = _make_reward_fn(cfg)
        trainer = TrlGRPOTrainer(
            model=model,
            args=trl_args,
            train_dataset=ds,
            processing_class=tok,
            reward_funcs=[reward_fn],
            peft_config=lora_cfg,
        )
        # TRL 0.15.2 has no epsilon field; PPO-style clipping is implemented
        # by the CFA loss hook below.
        trainer.epsilon = float(cfg.epsilon)
        if reference_model is not None:
            if trainer.ref_model is not None:
                raise RuntimeError("TRL unexpectedly created a second GRPO reference model")
            trainer.ref_model = trainer.accelerator.prepare_model(
                reference_model,
                evaluation_mode=True,
            )
        orig_get_train_sampler = trainer._get_train_sampler

        def _get_train_sampler_compat(*_args, **_kwargs):
            return orig_get_train_sampler()

        trainer._get_train_sampler = _get_train_sampler_compat
        orig_prepare_inputs = trainer._prepare_inputs

        def _prepare_inputs_eval_generation(inputs):
            model_for_state = getattr(trainer, "model", model)
            was_training = bool(getattr(model_for_state, "training", False))
            model_for_state.eval()
            try:
                prepared = orig_prepare_inputs(inputs)
                # Snapshot the rollout policy likelihood before the optimizer
                # step. TRL 0.15.2 does not retain pi_theta_old itself.
                with torch.no_grad():
                    prompt_ids = prepared["prompt_ids"]
                    completion_ids = prepared["completion_ids"]
                    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
                    attention_mask = torch.cat([
                        prepared["prompt_mask"], prepared["completion_mask"],
                    ], dim=1)
                    prepared["old_per_token_logps"] = trainer._get_per_token_logps(
                        model_for_state,
                        input_ids,
                        attention_mask,
                        completion_ids.size(1),
                    ).detach()
                return prepared
            finally:
                if was_training:
                    model_for_state.train()

        trainer._prepare_inputs = _prepare_inputs_eval_generation
        if (
            cfg.reward_mode == "counterfactual_field_attribution"
            and isinstance(reward_fn, _CounterfactualFieldReward)
        ):
            _install_field_credit_hooks(trainer, reward_fn, tok, cfg)
        trainer.generation_config = GenerationConfig(
            max_new_tokens=cfg.max_completion_length,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if cfg.gradient_checkpointing:
            tm = getattr(trainer, "model", model)
            if hasattr(tm, "enable_input_require_grads"):
                tm.enable_input_require_grads()
        if stop_after_step is not None:
            from transformers import TrainerCallback

            class StopAfterStep(TrainerCallback):
                def on_train_begin(self, args, state, control, **kwargs):
                    if state.global_step >= stop_after_step:
                        raise ValueError("resume checkpoint already reached stop_after_step")

                def on_step_end(self, args, state, control, **kwargs):
                    if state.global_step >= stop_after_step:
                        control.should_save = True
                        control.should_training_stop = True
                    return control

            trainer.add_callback(StopAfterStep())
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        out_dir = Path(cfg.output_dir)
        trainer.save_model(str(out_dir))
        if _is_rank_zero():
            tok.save_pretrained(str(out_dir))
            _write_config_and_copy_to_checkpoints(out_dir, "strategy_grpo_config.json", cfg)
            import peft as peft_module
            import trl as trl_module
            import transformers as transformers_module

            _write_grpo_training_receipt(
                out_dir=out_dir,
                cfg=cfg,
                data_path=Path(data_path),
                records=records,
                torch_module=torch,
                transformers_module=transformers_module,
                trl_module=trl_module,
                peft_module=peft_module,
            )
        return out_dir
