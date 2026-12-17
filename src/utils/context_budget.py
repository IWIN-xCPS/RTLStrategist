"""Deterministic prompt budget checks shared by every LLM worker."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Mapping


class ContextBudgetError(ValueError):
    """Raised before a provider call when the request cannot fit safely."""


@dataclass(frozen=True)
class BudgetDecision:
    prompt_tokens: int
    context_tokens: int
    requested_completion_tokens: int
    completion_tokens: int
    status: str


def estimate_tokens(text: str) -> int:
    # A conservative deterministic estimate.  Provider tokenizers remain useful
    # evidence, but a remote tokenizer is never required to enforce the bound.
    return max(1, (len(text or "") + 3) // 4)


def estimate_messages(messages: Iterable[Mapping[str, str]]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) + 4 for m in messages)


def context_limit(default: int = 32768) -> int:
    try:
        return max(1024, int(os.getenv("RTLSTRATEGIST_CONTEXT_WINDOW_TOKENS", str(default))))
    except ValueError:
        return default


def choose_completion_tokens(
    messages: list[Mapping[str, str]],
    requested: int,
    *,
    context_tokens: int | None = None,
    reserve_tokens: int | None = None,
) -> BudgetDecision:
    limit = context_tokens or context_limit()
    reserve = reserve_tokens
    if reserve is None:
        try:
            reserve = max(0, int(os.getenv("RTLSTRATEGIST_CONTEXT_RESERVE_TOKENS", "256")))
        except ValueError:
            reserve = 256
    prompt = estimate_messages(messages)
    requested = max(1, int(requested))
    available = limit - prompt - reserve
    if available < 1:
        raise ContextBudgetError(
            f"prompt exceeds context budget: prompt_tokens={prompt}, "
            f"context_tokens={limit}, reserve_tokens={reserve}"
        )
    completion = min(requested, available)
    if completion < requested:
        try:
            minimum = max(1, int(os.getenv("RTLSTRATEGIST_MIN_COMPLETION_TOKENS", "256")))
        except ValueError:
            minimum = 256
        if completion < minimum:
            raise ContextBudgetError(
                f"insufficient completion budget: available={completion}, minimum={minimum}"
            )
        status = "clamped"
    else:
        status = "fit"
    return BudgetDecision(prompt, limit, requested, completion, status)

