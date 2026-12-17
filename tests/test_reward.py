"""Unit tests for RewardComputer."""
from __future__ import annotations

import pytest

from src.reward.computer import RewardComputer, RewardConfig
from src.types import RTLSpec, ToolCall, WorkflowResult


def _spec(difficulty: str = "Medium") -> RTLSpec:
    # Default Medium -> STANDARD (neutral tier: cost_mult=1.0, floor=2, no over-engineering penalty),
    # preserving baseline assertions under difficulty-aware reward.
    return {
        "task_id": "t", "description": "d", "module_signature": "",
        "testbench": None, "reference_rtl": None,
        "metadata": {"difficulty": difficulty},
    }


def _result(success: bool = True, trace_len: int = 3, tokens: int = 0) -> WorkflowResult:
    trace = [
        ToolCall(tool="yosys", inputs={}, stdout="", stderr="",
                 return_code=0, duration_sec=0.0)
        for _ in range(trace_len)
    ]
    return WorkflowResult(
        rtl="module m; endmodule",
        success=success,
        trace=trace,
        intermediate_rtls=[],
        error=None,
        wall_time_sec=1.0,
        token_usage={"prompt": tokens, "completion": 0},
    )


def test_reward_zero_on_crash() -> None:
    bd = RewardComputer().compute(_result(success=False), _spec())
    assert bd["total"] == 0.0
    assert all(v == 0.0 for v in bd.values())


def test_reward_full_pass() -> None:
    bd = RewardComputer().compute(
        _result(),
        _spec(),
        extras={"sim_pass_rate": 1.0, "synth_success": True, "syntax_ok": True},
    )
    # 1*1 + 2*1 + 1*1 + cost_penalty(0) + complexity_bonus(0) = 4.0
    assert bd["total"] == pytest.approx(4.0)
    assert bd["syntax"] == 1.0
    assert bd["sim"] == 1.0
    assert bd["synth"] == 1.0


def test_reward_partial_sim() -> None:
    bd = RewardComputer().compute(
        _result(),
        _spec(),
        extras={"sim_pass_rate": 0.5, "synth_success": True, "syntax_ok": True},
    )
    # Gated: 3*0.5 + (0.5+0.5)*0.5 + 0.1*1*(1-0.5) = 1.5 + 0.5 + 0.05 = 2.05
    assert bd["total"] == pytest.approx(2.05)


def test_reward_complexity_floor_when_trace_short() -> None:
    bd = RewardComputer().compute(
        _result(trace_len=1),
        _spec(),
        extras={"sim_pass_rate": 1.0, "synth_success": True, "syntax_ok": True},
    )
    assert bd["complexity_bonus"] == pytest.approx(-0.5)
    assert bd["total"] == pytest.approx(3.5)


def test_reward_token_cost_penalty() -> None:
    bd = RewardComputer().compute(
        _result(tokens=10000),
        _spec(),
        extras={"sim_pass_rate": 1.0, "synth_success": True, "syntax_ok": True},
    )
    # cost_penalty = -0.001 * 10 = -0.01
    assert bd["cost_penalty"] == pytest.approx(-0.01)
    assert bd["total"] == pytest.approx(3.99)


def test_reward_formal_off_by_default() -> None:
    bd = RewardComputer().compute(
        _result(),
        _spec(),
        extras={"sim_pass_rate": 1.0, "synth_success": True,
                "formal_proven": True, "syntax_ok": True},
    )
    # use_formal=False → formal record but not in total
    assert bd["formal"] == 1.0
    assert bd["total"] == pytest.approx(4.0)


def test_reward_formal_on_when_enabled() -> None:
    cfg = RewardConfig(use_formal=True)
    bd = RewardComputer(cfg).compute(
        _result(),
        _spec(),
        extras={"sim_pass_rate": 1.0, "synth_success": True,
                "formal_proven": True, "syntax_ok": True},
    )
    # Gated sim=1: 3*1 + (0.5+0.5+0.5)*1 = 3 + 1.5 = 4.5
    assert bd["total"] == pytest.approx(4.5)


def test_reward_syntax_inferred_from_trace() -> None:
    bd = RewardComputer().compute(_result(), _spec(), extras={"sim_pass_rate": 0.0})
    assert bd["syntax"] == 1.0  # trace contains return_code==0


def test_reward_simple_cost_mult_3x() -> None:
    bd = RewardComputer().compute(
        _result(trace_len=3, tokens=10000), _spec("Easy"),
        extras={"sim_pass_rate": 1.0, "synth_success": True, "syntax_ok": True},
    )
    # SIMPLE cost_mult 3.0: -0.001*3*10 = -0.03
    assert bd["cost_penalty"] == pytest.approx(-0.03)


def test_reward_complex_cost_mult_low() -> None:
    bd = RewardComputer().compute(
        _result(trace_len=3, tokens=10000), _spec("Hard"),
        extras={"sim_pass_rate": 1.0, "synth_success": True, "syntax_ok": True},
    )
    # COMPLEX cost_mult 0.3: -0.001*0.3*10 = -0.003
    assert bd["cost_penalty"] == pytest.approx(-0.003)


def test_reward_simple_overengineering_penalty_when_passed() -> None:
    # SIMPLE passes with trace_len=6 > cap(3): -min(0.6, 0.15*3) = -0.45
    bd = RewardComputer().compute(
        _result(trace_len=6), _spec("Easy"),
        extras={"sim_pass_rate": 1.0, "syntax_ok": True},
    )
    assert bd["complexity_bonus"] == pytest.approx(-0.45)


def test_reward_simple_overengineering_capped() -> None:
    bd = RewardComputer().compute(
        _result(trace_len=20), _spec("Easy"),
        extras={"sim_pass_rate": 1.0, "syntax_ok": True},
    )
    assert bd["complexity_bonus"] == pytest.approx(-0.6)


def test_reward_simple_no_overengineering_when_failed() -> None:
    # Failed run -> do not add over-engineering penalty on top of sim=0
    bd = RewardComputer().compute(
        _result(trace_len=6), _spec("Easy"),
        extras={"sim_pass_rate": 0.0, "syntax_ok": True},
    )
    assert bd["complexity_bonus"] == pytest.approx(0.0)


def test_reward_simple_lean_one_call_not_floored() -> None:
    # Lean SIMPLE (1 sim call) should not incur the short-trace floor penalty (floor_min=1)
    bd = RewardComputer().compute(
        _result(trace_len=1), _spec("Easy"),
        extras={"sim_pass_rate": 1.0, "syntax_ok": True},
    )
    assert bd["complexity_bonus"] == pytest.approx(0.0)


def test_reward_complex_short_trace_floored() -> None:
    # COMPLEX trace_len=1 < 2 -> short-trace floor penalty
    bd = RewardComputer().compute(
        _result(trace_len=1), _spec("Hard"),
        extras={"sim_pass_rate": 1.0, "syntax_ok": True},
    )
    assert bd["complexity_bonus"] == pytest.approx(-0.5)


def test_reward_syntax_zero_when_all_failures() -> None:
    res = WorkflowResult(
        rtl="", success=True,
        trace=[ToolCall(tool="yosys", inputs={}, stdout="", stderr="",
                        return_code=1, duration_sec=0.0) for _ in range(3)],
        intermediate_rtls=[], error=None, wall_time_sec=0.1,
        token_usage={"prompt": 0, "completion": 0},
    )
    bd = RewardComputer().compute(res, _spec())
    assert bd["syntax"] == 0.0
