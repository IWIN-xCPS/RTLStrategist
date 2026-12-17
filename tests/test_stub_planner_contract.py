"""Regression test locking the _StubPlanner.decompose DesignPlan contract.

Stubs must fulfill the DesignPlan contract (providing a `.submodules` list and
`.integration_strategy`) so generated workflows accessing `plan.submodules` never hit
an AttributeError.
"""
from src.workers.planner import DesignPlan
from src.workflow_runtime.runtime import _StubPlanner


def test_stub_planner_decompose_returns_designplan_shape():
    plan = _StubPlanner().decompose({"description": "a counter"})
    # Must return a DesignPlan-shaped object with `.submodules` (list) and `.integration_strategy`
    assert hasattr(plan, "submodules"), "stub decompose must return an object with .submodules"
    assert isinstance(plan.submodules, list)
    assert hasattr(plan, "integration_strategy")


def test_stub_planner_decompose_degrades_to_single_gen():
    # Empty submodules -> `len(plan.submodules) >= 2` is false -> falls back to direct generation
    plan = _StubPlanner().decompose("any spec")
    assert len(plan.submodules) == 0


def test_stub_planner_decompose_is_designplan_instance():
    plan = _StubPlanner().decompose("x")
    assert isinstance(plan, DesignPlan)
