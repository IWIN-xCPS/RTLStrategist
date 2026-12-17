from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.pricing import (
    PRICE_PER_M_USD,
    _load_extra_rates,
    cost_breakdown,
    cost_usd,
    price_status,
)


def test_gpt4o_mini_standard_price() -> None:
    prompt_price, completion_price = PRICE_PER_M_USD["gpt-4o-mini"]

    assert prompt_price == pytest.approx(0.15)
    assert completion_price == pytest.approx(0.60)
    assert cost_usd(1_000_000, 1_000_000, "gpt-4o-mini", require_known=True) == pytest.approx(0.75)


def test_gemini31_pro_synchronous_calls_use_standard_price() -> None:
    assert PRICE_PER_M_USD["gemini-3.1-pro-preview"] == (2.0, 12.0)
    assert cost_usd(
        1_000_000,
        1_000_000,
        "gemini-3.1-pro-preview",
        require_known=True,
    ) == pytest.approx(14.0)


def test_local_strategy_models_are_known_zero_api_cost() -> None:
    for model in (
        "local-workflow-realizer",
        "rtlstrategist-planner",
        "strategy-sft",
        "strategy-grpo",
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "Qwen/Qwen2.5-Coder-14B-Instruct",
        "ChipMATE-V-9B",
    ):
        assert PRICE_PER_M_USD[model] == (0.0, 0.0)
        assert cost_usd(1_000_000, 1_000_000, model, require_known=True) == 0.0
        assert price_status(model) == "known"


def test_pricing_json_override_and_breakdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override = tmp_path / "rates.json"
    override.write_text(json.dumps({"custom-model": [1.5, 4.5]}), encoding="utf-8")
    _load_extra_rates.cache_clear()
    monkeypatch.setenv("RTLSTRATEGIST_PRICING_JSON", str(override))
    try:
        assert price_status("custom-model") == "known"
        assert cost_usd(1_000_000, 1_000_000, "custom-model", require_known=True) == pytest.approx(6.0)
        assert cost_breakdown(1_000_000, 0, "custom-model") == {"cost_usd": 1.5, "cost_status": "known"}
    finally:
        _load_extra_rates.cache_clear()


def test_strict_pricing_rejects_unknown_paid_model() -> None:
    assert price_status("unknown-paid-model") == "unknown"
    assert cost_breakdown(100, 50, "unknown-paid-model") == {"cost_usd": None, "cost_status": "unknown"}
    with pytest.raises(KeyError):
        cost_usd(1, 1, "unknown-paid-model", require_known=True)
