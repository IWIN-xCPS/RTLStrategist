"""SVAWriterAgent: synthesize SystemVerilog Assertions from natural-language specs."""
from __future__ import annotations

import os
import re
import threading
import time
from contextvars import ContextVar

import httpx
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


def _httpx_timeout() -> httpx.Timeout:
    read_t = float(os.getenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "180"))
    total_t = float(os.getenv(
        "RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC",
        os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_TOTAL_TIMEOUT_SEC", str(read_t)),
    ))
    deadline = _CANDIDATE_HTTP_DEADLINE.get()
    if deadline is not None:
        remaining = max(0.01, deadline - time.monotonic())
        read_t = min(read_t, remaining)
        total_t = min(total_t, remaining)
    return httpx.Timeout(
        total_t,
        connect=min(10.0, total_t),
        read=read_t,
        write=min(30.0, total_t),
        pool=min(10.0, total_t),
    )


_SYSTEM_PROMPT = (
    "You are an expert in SystemVerilog Assertions (SVA) for Yosys/SymbiYosys formal verification. "
    "Given a natural-language specification and the module signature, produce formal properties "
    "compatible with open-source Yosys using module-internal immediate assertions inside "
    "`always @(posedge clk)` (for sequential designs) or `always @*` (for combinational designs), "
    "e.g. `always @(posedge clk) if (!rst) assert(...);` (or `assume(...)`/`cover(...)`). "
    "Do NOT emit standalone concurrent `assert property(...)` outside procedural blocks. "
    "Output ONLY a numbered markdown list, one property per item, each item "
    "wrapped in a ```systemverilog code block. No prose."
)

_BLOCK_RE = re.compile(
    r"```(?:systemverilog|sva|sv|verilog)?\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)


def _extract_properties(content: str, n: int) -> list[str]:
    body, had_think = _strip_thinking(content)
    text = body if had_think and body.strip() else content
    blocks = [b.strip() for b in _BLOCK_RE.findall(text) if b.strip()]
    if blocks:
        return blocks[:n]
    # Fallback: split by numbered lines
    items = re.findall(r"^\s*\d+\.\s*(.+)$", text, re.MULTILINE)
    return [i.strip() for i in items[:n]] if items else []


class SVAWriterAgent:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.2,
        max_tokens: int = 32768,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key,
                             timeout=_httpx_timeout(), max_retries=0)
        self._usage_local = threading.local()
        self._usage_slot: ContextVar[list | None] = ContextVar("sva_usage_slot", default=None)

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

    def from_spec(
        self,
        spec: str,
        module_signature: str,
        n_properties: int = 5,
    ) -> list[str]:
        self._last_usage = None
        user = (
            f"Specification:\n{spec}\n\n"
            f"Module signature:\n```verilog\n{module_signature}\n```\n\n"
            f"Produce up to {n_properties} SVA properties."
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
        timeout = _httpx_timeout()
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
            raise RuntimeError("sva_writer model returned empty choices")
        return _extract_properties(getattr(getattr(choices[0], "message", None), "content", None) or "", n_properties)
