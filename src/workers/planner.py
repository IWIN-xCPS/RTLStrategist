"""DesignDecomposerAgent: decompose an RTL specification into submodule plans."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from openai import OpenAI

from src.workers.designer import (
    _CANDIDATE_HTTP_DEADLINE,
    _allow_local_ledger_retry,
    _aux_worker_generation_kwargs,
    _is_loopback_base_url,
    _strip_thinking,
    current_generation_seed,
)
from src.utils.operation_ledger import current_operation_ledger, guarded_call


def _decomposer_timeout() -> float:
    """Compute per-request decomposer timeout from env and candidate deadline."""
    read_t = float(os.getenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "360"))
    total_t = float(os.getenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", str(read_t)))
    timeout = max(read_t, total_t)
    deadline = _CANDIDATE_HTTP_DEADLINE.get()
    if deadline is not None:
        timeout = min(timeout, max(0.01, deadline - time.monotonic()))
    return timeout


@dataclass
class SubmoduleSpec:
    name: str
    description: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    estimated_complexity: Literal["simple", "medium", "complex"] = "medium"


@dataclass
class DesignPlan:
    submodules: list[SubmoduleSpec] = field(default_factory=list)
    integration_strategy: str = ""


_SYSTEM_PROMPT = (
    "You are an RTL architect. Decompose the given specification into a small "
    "set of submodules, each with name, description, port lists, and a complexity "
    "label (simple|medium|complex). Then describe how they integrate. "
    "Respond ONLY with a JSON object:\n"
    '{"submodules": [{"name": str, "description": str, "inputs": [str], '
    '"outputs": [str], "estimated_complexity": "simple|medium|complex"}], '
    '"integration_strategy": str}'
)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_COMPLEXITY = {"simple", "medium", "complex"}


_JSON_FENCE_RE = re.compile(r"```(?:json)?[^\n]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _decode_json_object(content: str, preferred_keys: tuple[str, ...]) -> dict | None:
    body, had_think = _strip_thinking(content)
    candidates = [body] if had_think and body.strip() else []
    candidates.append(content)
    decoder = json.JSONDecoder()
    for text in candidates:
        for m in _JSON_FENCE_RE.finditer(text):
            try:
                parsed = json.loads(m.group(1).strip())
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        found: list[dict] = []
        idx = 0
        while True:
            pos = text.find("{", idx)
            if pos == -1:
                break
            try:
                parsed, end = decoder.raw_decode(text, pos)
                if isinstance(parsed, dict):
                    found.append(parsed)
                idx = end
            except json.JSONDecodeError:
                idx = pos + 1
        for d in reversed(found):
            if any(k in d for k in preferred_keys):
                return d
        if found:
            return found[-1]
    return None


def _parse_plan(content: str) -> DesignPlan:
    d = _decode_json_object(content, ("submodules", "integration_strategy"))
    if d is None:
        m = _JSON_RE.search(content)
        if not m:
            body, had_think = _strip_thinking(content)
            text = (body if had_think and body.strip() else content).strip()
            return DesignPlan(integration_strategy=text[-2000:])
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            body, had_think = _strip_thinking(content)
            text = (body if had_think and body.strip() else content).strip()
            return DesignPlan(integration_strategy=text[-2000:])

    subs: list[SubmoduleSpec] = []
    for s in d.get("submodules") or []:
        if not isinstance(s, dict):
            continue
        complexity = s.get("estimated_complexity", "medium")
        if not isinstance(complexity, str) or complexity not in _COMPLEXITY:
            complexity = "medium"
        raw_inputs = s.get("inputs")
        raw_outputs = s.get("outputs")
        subs.append(
            SubmoduleSpec(
                name=str(s.get("name", "")),
                description=str(s.get("description", "")),
                inputs=[str(x) for x in raw_inputs] if isinstance(raw_inputs, list) else [],
                outputs=[str(x) for x in raw_outputs] if isinstance(raw_outputs, list) else [],
                estimated_complexity=complexity,  # type: ignore[arg-type]
            )
        )
    return DesignPlan(
        submodules=subs,
        integration_strategy=str(d.get("integration_strategy") or ""),
    )


class DesignDecomposerAgent:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.3,
        max_tokens: int = 32768,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=360.0, max_retries=0)
        self._usage_local = threading.local()
        self._usage_slot: ContextVar[list | None] = ContextVar("decomposer_usage_slot", default=None)

    @property
    def _last_usage(self) -> dict | None:
        slot = self._usage_slot.get()
        if slot is not None:
            return slot[0]
        return getattr(self._usage_local, "value", None)

    @_last_usage.setter
    def _last_usage(self, value: dict | None) -> None:
        slot = self._usage_slot.get()
        if slot is not None:
            slot[0] = value
        self._usage_local.value = value

    def decompose(self, spec: str, max_submodules: int = 5) -> DesignPlan:
        self._last_usage = None
        user = (
            f"Specification:\n{spec}\n\n"
            f"Use at most {max_submodules} submodules."
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        request = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            **_aux_worker_generation_kwargs(
                self.base_url, self.api_key, self.model, messages, self.max_tokens,
            ),
        )
        seed = current_generation_seed()
        if seed is not None:
            request["seed"] = seed
        timeout = _decomposer_timeout()
        client = (
            self.client.with_options(timeout=timeout)
            if callable(getattr(self.client, "with_options", None))
            else self.client
        )
        is_local = _is_loopback_base_url(self.base_url)
        resp = guarded_call(
            lambda: client.chat.completions.create(**request),
            provider="openai-compatible", model=self.model, request=request,
            ledger=current_operation_ledger(),
            cost_status="not_applicable_local" if is_local else "estimated_published_rate",
            quota_preflight="local_model_no_provider_quota" if is_local else "provider_usage_receipt",
            price_source=None if is_local else "published_api_rates",
            allow_local_retry=_allow_local_ledger_retry(self.base_url),
        )
        u = getattr(resp, "usage", None)
        self._last_usage = {
            "model": self.model,
            "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
        } if u else None
        choices = list(getattr(resp, "choices", None) or ())
        if not choices:
            raise RuntimeError("decomposer model returned empty choices")
        plan = _parse_plan(getattr(getattr(choices[0], "message", None), "content", None) or "")
        plan.submodules = plan.submodules[:max_submodules]
        return plan


# Workflow alias for the design decomposer.
PlannerAgent = DesignDecomposerAgent
