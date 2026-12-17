from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.eval.ablation_controls import FixedWorkflowGenerator


REPO = Path(__file__).resolve().parents[1]
FIXED_WORKFLOW = REPO / "configs" / "ablations" / "fixed_multi_agent_workflow.py"


def _spec(task_id: str) -> dict:
    return {
        "task_id": task_id,
        "description": "Implement a registered output.",
        "module_signature": "module TopModule(input clk, output reg q);",
        "testbench": "module tb; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }


def test_fixed_workflow_is_identical_across_tasks_and_candidates() -> None:
    generator = FixedWorkflowGenerator.from_path(FIXED_WORKFLOW)

    first = generator.generate_workflow(_spec("a"), n_candidates=2)
    second = generator.generate_workflow(_spec("b"), n_candidates=1)

    assert len(first) == 2
    assert len(second) == 1
    assert first[0].workflow_code == first[1].workflow_code == second[0].workflow_code
    assert first[0].metadata["ablation_control"] == "fixed_workflow"
    assert len(first[0].metadata["workflow_sha256"]) == 64


def test_fixed_workflow_has_no_oracle_or_strategy_dependency() -> None:
    generator = FixedWorkflowGenerator.from_path(FIXED_WORKFLOW)
    code = generator.generate_workflow(_spec("a"))[0].workflow_code

    assert "reference_rtl" not in code
    assert "official" not in code.lower()
    assert "strategy" not in code.lower()
    assert code.count("runtime.designer.refine(") == 1
    assert "runtime.simulator.run(" in code
    assert "runtime.localizer.from_sim_failure(" in code
    assert "runtime.synthesizer.synth(" in code


def test_fixed_workflow_loader_rejects_non_workflow_code(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.py"
    invalid.write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="run"):
        FixedWorkflowGenerator.from_path(invalid)


def test_fixed_workflow_executes_exactly_one_feedback_repair() -> None:
    generator = FixedWorkflowGenerator.from_path(FIXED_WORKFLOW)
    namespace: dict = {}
    exec(generator.workflow_code, namespace)
    first_sim = SimpleNamespace(error_msg="mismatch", pass_rate=0.0)
    second_sim = SimpleNamespace(error_msg=None, pass_rate=1.0)
    runtime = SimpleNamespace(
        designer=SimpleNamespace(
            generate=MagicMock(return_value="initial rtl"),
            refine=MagicMock(return_value="repaired rtl"),
        ),
        simulator=SimpleNamespace(
            run=MagicMock(side_effect=[first_sim, second_sim]),
        ),
        localizer=SimpleNamespace(
            from_sim_failure=MagicMock(
                return_value=SimpleNamespace(natural_language_hint="fix reset")
            ),
        ),
        synthesizer=SimpleNamespace(synth=MagicMock()),
        record_rtl=MagicMock(),
    )

    rtl = namespace["run"](_spec("a"), runtime)

    assert rtl == "repaired rtl"
    runtime.designer.generate.assert_called_once()
    runtime.designer.refine.assert_called_once()
    assert runtime.simulator.run.call_count == 2
    runtime.localizer.from_sim_failure.assert_called_once()
    runtime.synthesizer.synth.assert_called_once_with("repaired rtl")
    assert runtime.record_rtl.call_args_list[0].args == ("initial rtl",)
    assert runtime.record_rtl.call_args_list[1].args == ("repaired rtl",)
