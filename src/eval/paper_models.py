"""Model and endpoint validation for paper-protocol evaluation profiles."""
from __future__ import annotations

PAPER_MODEL_PROFILES = ("same-backbone", "custom")


def validate_paper_models(
    profile: str,
    *,
    realizer: str,
    worker: str,
    realizer_url: str | None = None,
    worker_url: str | None = None,
    planner_url: str | None = None,
    use_planner: bool = True,
    fixed_realizer: bool = False,
    planner_model: str | None = None,
) -> None:
    del planner_url, fixed_realizer
    if profile == "same-backbone":
        if not worker or worker != realizer:
            raise ValueError("Workflow Realizer and worker roles must use the same backbone under same-backbone profile")
        return
    if profile == "custom":
        if not realizer or not worker:
            raise ValueError("custom paper model profile requires both realizer and worker models")
        if use_planner and not planner_model:
            raise ValueError("custom paper model profile requires a planner model when StrategySketch is enabled")
        return
    raise ValueError(f"unknown paper model profile: {profile!r}")
