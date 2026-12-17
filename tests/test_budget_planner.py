"""Tests for BudgetPlanner — heuristic path (no LLM dependency)."""
from __future__ import annotations

from src.meta_agent.budget_planner import (
    _BUDGET_TABLE,
    BudgetPlanner,
    ComplexityLevel,
)


def _spec(desc: str, sig: str = "") -> dict:
    return {"task_id": "t", "description": desc, "module_signature": sig,
            "testbench": None, "reference_rtl": None, "metadata": {}}


def _heuristic_only() -> BudgetPlanner:
    p = BudgetPlanner.__new__(BudgetPlanner)
    p.client = None
    p.model = "x"
    p.temperature = 0.0
    return p


def test_simple_short_mux():
    p = _heuristic_only()
    b = p._classify_heuristic("2-to-1 mux that selects between a and b based on sel.")
    assert b.complexity == ComplexityLevel.SIMPLE
    assert b.max_workflow_calls == _BUDGET_TABLE[ComplexityLevel.SIMPLE][0]
    assert b.wall_timeout_sec == _BUDGET_TABLE[ComplexityLevel.SIMPLE][1]


def test_simple_dff():
    p = _heuristic_only()
    b = p._classify_heuristic("D flip-flop with synchronous reset.")
    assert b.complexity == ComplexityLevel.SIMPLE


def test_complex_axi():
    p = _heuristic_only()
    b = p._classify_heuristic("AXI bus controller with arbitration over 4 masters.")
    assert b.complexity == ComplexityLevel.COMPLEX
    assert b.max_workflow_calls == _BUDGET_TABLE[ComplexityLevel.COMPLEX][0]


def test_complex_fsm():
    p = _heuristic_only()
    b = p._classify_heuristic("Finite state machine for traffic light controller "
                              "with 4 states and timer-based transitions.")
    assert b.complexity == ComplexityLevel.COMPLEX


def test_complex_long_spec():
    p = _heuristic_only()
    long = " ".join(["word"] * 200)
    b = p._classify_heuristic(long)
    assert b.complexity == ComplexityLevel.COMPLEX


def test_standard_default():
    p = _heuristic_only()
    b = p._classify_heuristic(
        "Module that takes 8-bit input and produces an 8-bit output where "
        "the output is the input shifted left by 1 with the LSB filled by zero, "
        "the result is registered on the rising edge of the clock signal "
        "with an asynchronous active-high reset that clears the output to zero."
    )
    assert b.complexity == ComplexityLevel.STANDARD


def test_design_type_inference():
    p = _heuristic_only()
    assert p._classify_heuristic("FSM with 3 states").design_type == "FSM"
    assert p._classify_heuristic("counter that counts up to N").design_type == "counter"
    assert p._classify_heuristic("shift register length 8").design_type == "shift_register"
    assert p._classify_heuristic("3-stage pipeline ALU").design_type == "pipeline"


def test_classify_falls_back_when_llm_fails():
    """A failed client request selects the heuristic classifier."""
    class _BrokenClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kw):
                    raise RuntimeError("vllm down")
    p = _heuristic_only()
    p.client = _BrokenClient()
    b = p.classify(_spec("simple AND gate"))
    assert b.complexity in ComplexityLevel
    assert b.reasoning.startswith("heuristic:")


def test_budget_table_monotonic():
    s = _BUDGET_TABLE[ComplexityLevel.SIMPLE]
    m = _BUDGET_TABLE[ComplexityLevel.STANDARD]
    c = _BUDGET_TABLE[ComplexityLevel.COMPLEX]
    assert s[0] < m[0] < c[0]
    assert s[1] < m[1] < c[1]
