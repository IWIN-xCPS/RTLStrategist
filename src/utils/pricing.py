"""Token pricing helpers for API-backed and local RTLStrategist models."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path


PRICE_PER_M_USD: dict[str, tuple[float, float]] = {
    "local": (0.0, 0.0),
    "local-workflow-realizer": (0.0, 0.0),
    "rtlstrategist-planner": (0.0, 0.0),
    "strategy-sft": (0.0, 0.0),
    "strategy-grpo": (0.0, 0.0),
    "Qwen/Qwen2.5-Coder-3B-Instruct": (0.0, 0.0),
    "Qwen/Qwen2.5-Coder-7B-Instruct": (0.0, 0.0),
    "Qwen/Qwen2.5-Coder-14B-Instruct": (0.0, 0.0),
    "ChipMATE-V-9B": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-3-pro": (2.0, 12.0),
    "gemini-3.1-pro-preview": (2.0, 12.0),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
}


@lru_cache(maxsize=4)
def _load_extra_rates(pricing_path: str) -> dict[str, tuple[float, float]]:
    if not pricing_path:
        return {}
    path = Path(pricing_path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    extra: dict[str, tuple[float, float]] = {}
    for model, pair in raw.items():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            extra[str(model)] = (float(pair[0]), float(pair[1]))
    return extra


def _rate_table() -> dict[str, tuple[float, float]]:
    override_path = os.getenv("RTLSTRATEGIST_PRICING_JSON", "").strip()
    if not override_path:
        return PRICE_PER_M_USD
    merged = dict(PRICE_PER_M_USD)
    merged.update(_load_extra_rates(override_path))
    return merged


def price_status(model: str) -> str:
    """Return ``known`` or ``unknown`` without conflating unknown with zero."""
    return "known" if model in _rate_table() else "unknown"


def cost_breakdown(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
) -> dict[str, float | str | None]:
    status = price_status(model)
    if status == "unknown":
        return {"cost_usd": None, "cost_status": "unknown"}
    return {
        "cost_usd": cost_usd(prompt_tokens, completion_tokens, model, require_known=True),
        "cost_status": "known",
    }


def cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
    *,
    require_known: bool = False,
) -> float:
    table = _rate_table()
    if require_known and model not in table:
        raise KeyError(f"missing price for model: {model}")
    prompt_price, completion_price = table.get(model, (0.0, 0.0))
    return (
        int(prompt_tokens) * prompt_price / 1_000_000
        + int(completion_tokens) * completion_price / 1_000_000
    )
