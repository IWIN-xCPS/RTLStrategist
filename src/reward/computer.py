"""RewardComputer: convert WorkflowResult into a structured RewardBreakdown.

Weighting rules:
  syntax    = 1 if compilation/elaboration succeeds in simulator or synthesizer, else 0
  sim       = pass_rate in [0, 1] (0 if simulation did not run)
  synth     = 1 if synthesis succeeded, else 0
  formal    = 1 if formal proof succeeded, else 0 (included when use_formal=True)
  cost_penalty   = -w_cost * cost_mult(difficulty) * (prompt + completion tokens) / 1000
                   (cost_mult: SIMPLE 3.0 / STANDARD 1.0 / COMPLEX 0.3)
  complexity_bonus = difficulty-aware shaping: penalizes trivial under-verification
                   (SIMPLE < 1 sim call, others < min_trace_len) and over-engineering
                   on passed SIMPLE tasks (> simple_call_cap); otherwise 0.
  total = w_sim * sim
        + (w_syntax * syntax + w_synth * synth [+ w_formal * formal]) * sim
        + compile_floor * syntax * (1 - sim)
        + cost_penalty + complexity_bonus

Gating syntax/synth/formal rewards by `sim` prevents reward hacking on compiling
stub RTL while preserving a small `compile_floor` gradient when sim == 0.
This module does not invoke EDA tools directly; it reads return codes and worker
artifacts recorded in `WorkflowResult.trace` plus optional `extras`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TypedDict

from src.meta_agent.difficulty import resolve as _resolve_difficulty
from src.types import RewardBreakdown, RTLSpec, WorkflowResult


@dataclass
class RewardConfig:
    w_syntax: float = 0.5
    w_sim: float = 3.0
    w_synth: float = 0.5
    w_formal: float = 0.5
    compile_floor: float = 0.1   # small compile-only floor when sim == 0
    w_cost: float = 0.001
    w_complexity_floor: float = 0.5
    use_formal: bool = False
    min_trace_len: int = 2
    # Difficulty-aware shaping scales cost and regularizes complexity_bonus.
    cost_mult_simple: float = 3.0     # higher token cost penalty on SIMPLE tasks
    cost_mult_standard: float = 1.0
    cost_mult_complex: float = 0.3    # low penalty on COMPLEX tasks needing refinement
    simple_call_cap: int = 3          # expected max EDA calls on SIMPLE tasks
    w_overengineer: float = 0.15      # per-call penalty above simple_call_cap
    overengineer_max: float = 0.6     # cap on over-engineering penalty


class RewardExtras(TypedDict, total=False):
    sim_pass_rate: float
    synth_success: bool
    formal_proven: bool
    syntax_ok: bool


def _zero_breakdown() -> RewardBreakdown:
    return {
        "syntax": 0.0, "sim": 0.0, "synth": 0.0, "formal": 0.0,
        "cost_penalty": 0.0, "complexity_bonus": 0.0, "total": 0.0,
    }


def recompute_reward_total_from_breakdown(
    reward: dict,
    config: Optional[RewardConfig] = None,
) -> float:
    cfg = config or RewardConfig()
    sim = float(reward.get("sim", 0.0) or 0.0)
    syntax = float(reward.get("syntax", 0.0) or 0.0)
    synth = float(reward.get("synth", 0.0) or 0.0)
    formal = float(reward.get("formal", 0.0) or 0.0)
    quality = cfg.w_syntax * syntax + cfg.w_synth * synth
    if cfg.use_formal:
        quality += cfg.w_formal * formal
    return (
        cfg.w_sim * sim
        + quality * sim
        + cfg.compile_floor * syntax * (1.0 - sim)
        + float(reward.get("cost_penalty", 0.0) or 0.0)
        + float(reward.get("complexity_bonus", 0.0) or 0.0)
    )


class RewardComputer:
    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config = config or RewardConfig()

    def compute(
        self,
        workflow_result: WorkflowResult,
        spec: RTLSpec,
        reference_rtl: Optional[str] = None,
        extras: Optional[RewardExtras] = None,
    ) -> RewardBreakdown:
        cfg = self.config
        bd = _zero_breakdown()

        if not workflow_result.success:
            # Crashed workflow gets zero reward.
            return bd

        extras = extras or {}

        if "syntax_ok" in extras:
            bd["syntax"] = 1.0 if extras["syntax_ok"] else 0.0
        else:
            bd["syntax"] = 1.0 if any(
                getattr(c, "return_code", 1) == 0 for c in workflow_result.trace
            ) else 0.0

        bd["sim"] = float(extras.get("sim_pass_rate", 0.0))
        bd["synth"] = 1.0 if extras.get("synth_success", False) else 0.0
        bd["formal"] = 1.0 if extras.get("formal_proven", False) else 0.0

        difficulty = _resolve_difficulty(spec)
        cost_mult = {
            "SIMPLE": cfg.cost_mult_simple,
            "STANDARD": cfg.cost_mult_standard,
            "COMPLEX": cfg.cost_mult_complex,
        }.get(difficulty, cfg.cost_mult_standard)

        tokens = (
            int(workflow_result.token_usage.get("prompt", 0))
            + int(workflow_result.token_usage.get("completion", 0))
        )
        bd["cost_penalty"] = -cfg.w_cost * cost_mult * (tokens / 1000.0)

        # Difficulty-aware complexity_bonus:
        #   (a) Degeneracy penalty when verification calls fall below floor_min.
        #   (b) Over-engineering penalty when a passed SIMPLE task exceeds simple_call_cap.
        n_calls = len(workflow_result.trace)
        bonus = 0.0
        floor_min = 1 if difficulty == "SIMPLE" else cfg.min_trace_len
        if n_calls < floor_min:
            bonus -= cfg.w_complexity_floor
        if difficulty == "SIMPLE" and bd["sim"] >= 1.0 and n_calls > cfg.simple_call_cap:
            bonus -= min(cfg.overengineer_max,
                         cfg.w_overengineer * (n_calls - cfg.simple_call_cap))
        bd["complexity_bonus"] = bonus

        bd["total"] = recompute_reward_total_from_breakdown(bd, cfg)
        return bd
