from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

from src.meta_agent.workflow_spec import (
    normalize_workflow_spec, render_workflow, workflow_spec_from_sketch,
)
from src.meta_agent.workflow_types import GeneratedWorkflow
from src.types import RTLSpec


@dataclass(frozen=True)
class FixedWorkflowGenerator:
    workflow_code: str
    workflow_sha256: str
    model_path: str = "fixed-workflow"

    @property
    def usage_total(self) -> dict[str, int]:
        return {"prompt": 0, "completion": 0, "calls": 0}

    @classmethod
    def from_path(cls, path: Path | str) -> "FixedWorkflowGenerator":
        source_path = Path(path)
        code = source_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(code, filename=str(source_path))
        except SyntaxError as exc:
            raise ValueError(f"invalid fixed workflow syntax: {exc}") from exc
        run_defs = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "run"
        ]
        if len(run_defs) != 1 or isinstance(run_defs[0], ast.AsyncFunctionDef):
            raise ValueError("fixed workflow must define exactly one synchronous run function")
        run_def = run_defs[0]
        if [arg.arg for arg in run_def.args.args] != ["spec", "runtime"]:
            raise ValueError("fixed workflow run signature must be run(spec, runtime)")
        if any(
            not isinstance(node, ast.FunctionDef) or node is not run_def
            for node in tree.body
        ):
            raise ValueError("fixed workflow may contain only the run function")
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        return cls(workflow_code=code, workflow_sha256=digest)

    def generate_workflow(
        self,
        spec: RTLSpec,
        reasoning_budget: int = 4096,
        n_candidates: int = 1,
        replan_state: dict | None = None,
        strategy_sketch: dict | None = None,
    ) -> list[GeneratedWorkflow]:
        del spec, reasoning_budget, replan_state, strategy_sketch
        schedule = ["interface_contract", "design", "simulation"]
        if "runtime.decomposer." in self.workflow_code or "runtime.planner." in self.workflow_code:
            schedule.append("decomposition")
        if "runtime.localizer." in self.workflow_code:
            schedule.append("waveform_localize_refine")
        if "runtime.synthesizer." in self.workflow_code:
            schedule.append("synthesis_check")
        if "runtime.formal." in self.workflow_code or "runtime.sva_writer." in self.workflow_code:
            schedule.append("formal_check")
        return [
            GeneratedWorkflow(
                reasoning="frozen fixed multi-agent workflow",
                workflow_code=self.workflow_code,
                metadata={
                    "model": self.model_path,
                    "ablation_control": "fixed_workflow",
                    "workflow_sha256": self.workflow_sha256,
                    "workflow_spec": {
                        "tool_schedule": schedule,
                        "limits": {"num_candidates": 1, "max_refine_rounds": 1},
                    },
                },
            )
            for _ in range(max(1, int(n_candidates)))
        ]


@dataclass(frozen=True)
class FixedTypedContractRealizer:
    """A single orchestration template with Sketch-controlled optional stages."""

    model_path: str
    realization_mode: str = "typed"

    @property
    def usage_total(self) -> dict[str, int]:
        return {"prompt": 0, "completion": 0, "calls": 0}

    def generate_workflow(
        self, spec: RTLSpec, reasoning_budget: int = 4096, n_candidates: int = 1,
        replan_state: dict | None = None, strategy_sketch: dict | None = None,
    ) -> list[GeneratedWorkflow]:
        if strategy_sketch is None:
            raise ValueError("fixed typed contract requires the Strategy Planner")
        # Stage order and role graph are genuinely shared across tasks:
        # enable the fixed full multi-stage contract regardless of task flags.
        fixed_sketch = dict(strategy_sketch)
        fixed_strategy = dict(fixed_sketch.get("strategy") or {})
        fixed_strategy.update({
            "use_planner": True,
            "use_simulator": True,
            "use_localizer": True,
            "use_formal": True,
            "use_synthesis": True,
        })
        fixed_sketch["strategy"] = fixed_strategy
        base = workflow_spec_from_sketch(fixed_sketch, typed_evidence=True).to_dict()
        base["agent_roles"] = [
            "designer", "simulator", "reviewer", "decomposer", "waveform_localizer",
            "sva_writer", "formal_verifier", "synthesizer",
        ]
        base["tool_schedule"] = [
            "interface_contract", "decomposition", "design", "simulation",
            "waveform_localize_refine", "formal_check", "synthesis_check",
        ]
        workflow = normalize_workflow_spec(base, fixed_sketch)
        code = render_workflow(workflow, fixed_sketch)
        return [
            GeneratedWorkflow(
                reasoning="fixed typed orchestration contract",
                workflow_code=code,
                metadata={
                    "model": self.model_path, "workflow_ir": True,
                    "workflow_spec": workflow.to_dict(), "ablation_control": "fixed_contract",
                    "replan": replan_state is not None,
                },
            )
            for _ in range(max(1, int(n_candidates)))
        ]
