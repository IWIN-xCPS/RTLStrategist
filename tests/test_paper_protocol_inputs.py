from __future__ import annotations

import pytest

from src.eval.sea import RASE_REPORTING_FAMILIES
from src.meta_agent.strategy_sketch import WORKFLOW_FAMILIES


def test_recurrence_reporting_family_does_not_expand_planner_schema() -> None:
    from src.eval.runner import _RASE_REPORTING_FAMILY_ALIASES

    assert RASE_REPORTING_FAMILIES == WORKFLOW_FAMILIES
    assert _RASE_REPORTING_FAMILY_ALIASES["recurrence"] == "cycle_timing_sequential"


def test_paper_models_validation_profiles() -> None:
    from src.eval.paper_models import validate_paper_models

    validate_paper_models(
        "same-backbone",
        realizer="gpt-4o-mini",
        worker="gpt-4o-mini",
        realizer_url="https://api.openai.com/v1",
        worker_url="https://api.openai.com/v1",
        planner_url="https://api.openai.com/v1",
        use_planner=True,
        fixed_realizer=False,
        planner_model="gpt-4o-mini",
    )

    with pytest.raises(ValueError, match="same backbone"):
        validate_paper_models(
            "same-backbone",
            realizer="gpt-4o-mini",
            worker="Qwen/Qwen2.5-Coder-14B-Instruct",
            realizer_url="https://api.openai.com/v1",
            worker_url="https://api.openai.com/v1",
            planner_url="https://api.openai.com/v1",
            use_planner=True,
            fixed_realizer=False,
            planner_model="gpt-4o-mini",
        )

    validate_paper_models(
        "custom",
        realizer="gpt-4o-mini",
        worker="Qwen/Qwen2.5-Coder-14B-Instruct",
        realizer_url="https://api.openai.com/v1",
        worker_url="http://127.0.0.1:8000/v1",
        planner_url="http://127.0.0.1:18080/v1",
        use_planner=True,
        fixed_realizer=False,
        planner_model="rtlstrategist-planner",
    )
