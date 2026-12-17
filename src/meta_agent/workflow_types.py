"""Shared workflow generator result types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

from src.types import RTLSpec


@dataclass
class GeneratedWorkflow:
    reasoning: str
    workflow_code: str
    metadata: dict = field(default_factory=dict)


class WorkflowGenerator(Protocol):
    def generate_workflow(
        self,
        spec: RTLSpec,
        reasoning_budget: int = 4096,
        n_candidates: int = 1,
        replan_state: Optional[dict] = None,
        strategy_sketch: Optional[dict] = None,
    ) -> list[GeneratedWorkflow]:
        ...
