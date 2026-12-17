"""Check that simulation progress gates syntax and synthesis credit.

At zero simulation progress, the reward retains only the compile floor.
"""
from __future__ import annotations

import pytest

from src.reward.computer import RewardComputer
from src.types import RTLSpec, ToolCall, WorkflowResult


def _spec(diff: str = "Medium") -> RTLSpec:
    return {"task_id": "t", "description": "d", "module_signature": "",
            "testbench": None, "reference_rtl": None,
            "metadata": {"difficulty": diff}}


def _res(n_calls: int = 3, rc: int = 0) -> WorkflowResult:
    return WorkflowResult(
        rtl="module m; endmodule", success=True,
        trace=[ToolCall(tool="yosys", inputs={}, stdout="", stderr="",
                        return_code=rc, duration_sec=0.0) for _ in range(n_calls)],
        intermediate_rtls=[], error=None, wall_time_sec=1.0,
        token_usage={"prompt": 0, "completion": 0})


def _r(sim, syntax, synth, n=3, diff="Medium"):
    rc = 0 if syntax else 1
    return RewardComputer().compute(
        _res(n_calls=n, rc=rc), _spec(diff),
        extras={"sim_pass_rate": sim, "synth_success": synth, "syntax_ok": bool(syntax)},
    )["total"]


def test_correct_is_global_max():
    correct = _r(1.0, 1, 1)
    for sim, syn, synth in [(0.0, 1, 1), (0.6, 1, 1), (0.9, 1, 1), (0.0, 1, 0), (0.0, 0, 0)]:
        assert _r(sim, syn, synth) <= correct + 1e-9


def test_hardcode_fail_near_compile_fail_not_half_reward():
    """Synthesizable hardcoded RTL that fails all tests must remain near honest compile fail."""
    correct = _r(1.0, 1, 1)
    hardcode_fail = _r(0.0, 1, 1)       # syntax=1, synth=1, sim=0
    compile_fail = _r(0.0, 0, 0)
    assert hardcode_fail <= 0.25 * correct          # far below passing score
    assert (hardcode_fail - compile_fail) <= 0.5    # near honest failure, no large shortcut


def test_dense_sim_gradient_preserved():
    """Partial pass > full failure; reward increases monotonically with sim rate."""
    assert _r(0.6, 1, 1) > _r(0.0, 0, 0) + 1e-9
    assert _r(0.9, 1, 1) > _r(0.6, 1, 1) + 1e-9
    assert _r(1.0, 1, 1) > _r(0.9, 1, 1) + 1e-9


def test_sim_monotone_full_axis():
    prev = -1.0
    for sim in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        cur = _r(sim, 1, 1)
        assert cur > prev + 1e-9
        prev = cur


def test_early_compile_gradient_small_and_positive():
    """At sim=0, compiling scores slightly above compile failure while keeping advantage small."""
    diff = _r(0.0, 1, 0) - _r(0.0, 0, 0)
    assert 0.0 < diff <= 0.2


def test_synth_only_pays_with_sim_progress():
    """Synthesis yields no bonus when sim=0."""
    assert _r(0.0, 1, 1) == pytest.approx(_r(0.0, 1, 0))


def test_correct_max_unchanged_at_4():
    assert _r(1.0, 1, 1) == pytest.approx(4.0)


def test_anti_hack_holds_across_difficulty():
    for diff in ("Easy", "Medium", "Hard"):
        n = 2 if diff == "Easy" else 3
        assert _r(0.0, 1, 1, n=n, diff=diff) <= 0.25 * _r(1.0, 1, 1, n=n, diff=diff)
