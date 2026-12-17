"""Tier routing: WorkflowRuntime builds per-tier worker bundles and
_RuntimeFacade selects the right one based on the `tier` argument.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.workflow_runtime.runtime import (
    LLMConfig,
    WorkflowRuntime,
    _RecordingState,
    _RuntimeFacade,
)


def _make_runtime(tier_models=None, tmp=Path("/tmp/test_tiers")):
    tmp.mkdir(parents=True, exist_ok=True)
    with patch("src.workers.designer.OpenAI"), \
         patch("src.workers.sva_writer.OpenAI"), \
         patch("src.workers.waveform_localizer.OpenAI"), \
         patch("src.workers.planner.OpenAI"):
        return WorkflowRuntime(
            LLMConfig(
                backend="vllm-local",
                model="default-model",
                base_url="http://localhost:8000/v1",
                tier_models=tier_models,
                tier_base_url="https://remote/v1" if tier_models else None,
                tier_api_key="k" if tier_models else None,
            ),
            workdir=tmp,
        )


def test_no_tiers_single_bundle() -> None:
    rt = _make_runtime()
    assert set(rt._worker_bundles.keys()) == {"default"}
    assert rt.designer.model == "default-model"


def test_tiers_built_with_distinct_models() -> None:
    rt = _make_runtime({
        "SIMPLE": "gemini-flash-lite",
        "STANDARD": "gemini-flash",
        "COMPLEX": "gemini-pro",
    })
    keys = set(rt._worker_bundles.keys())
    assert keys == {"default", "SIMPLE", "STANDARD", "COMPLEX"}
    assert rt._worker_bundles["SIMPLE"]["designer"].model == "gemini-flash-lite"
    assert rt._worker_bundles["COMPLEX"]["designer"].model == "gemini-pro"
    # default bundle untouched
    assert rt._worker_bundles["default"]["designer"].model == "default-model"


def test_facade_picks_complex_bundle() -> None:
    rt = _make_runtime({
        "SIMPLE": "lite", "STANDARD": "mid", "COMPLEX": "pro",
    })
    state = _RecordingState()
    facade = _RuntimeFacade(rt, state, tier="COMPLEX")
    assert facade.designer._inner.model == "pro"


def test_facade_falls_back_to_default_on_unknown_tier() -> None:
    rt = _make_runtime({"SIMPLE": "lite"})
    state = _RecordingState()
    facade = _RuntimeFacade(rt, state, tier="MEDIUM")  # not in pool
    assert facade.designer._inner.model == "default-model"


def test_facade_default_when_no_tier_arg() -> None:
    rt = _make_runtime({"SIMPLE": "lite"})
    state = _RecordingState()
    facade = _RuntimeFacade(rt, state, tier=None)
    assert facade.designer._inner.model == "default-model"
