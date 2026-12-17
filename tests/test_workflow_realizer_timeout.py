from __future__ import annotations

import time
from types import SimpleNamespace

from src.meta_agent.workflow_realizer import WorkflowRealizer


class _HangingCompletions:
    def create(self, **_kwargs):
        time.sleep(5)
        return SimpleNamespace(choices=[], usage=None)


def test_workflow_realizer_hard_timeout_falls_back(monkeypatch):
    monkeypatch.delenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REALIZER_TIMEOUT_SEC", "1")
    realizer = WorkflowRealizer(
        model_path="gpt-4o-mini",
        base_url="http://unused.local/v1",
        api_key="unused",
    )
    realizer.client = SimpleNamespace(
        chat=SimpleNamespace(completions=_HangingCompletions())
    )

    t0 = time.time()
    workflows = realizer.generate_workflow(
        {
            "task_id": "timeout_probe",
            "description": "Create a pass-through wire.",
            "module_signature": "module TopModule(input a, output y);",
            "testbench": "",
        },
        reasoning_budget=128,
        n_candidates=1,
    )

    assert time.time() - t0 < 3
    assert len(workflows) == 1
    assert workflows[0].metadata["fallback"] is True
