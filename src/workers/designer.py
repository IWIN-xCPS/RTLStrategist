"""DesignerAgent: LLM-driven RTL generation and targeted refinement.

Backends: any OpenAI-compatible HTTP endpoint (defaults to http://localhost:8000/v1).
Failure policy: LLM transport errors propagate to the workflow runtime for handling.
"""
from __future__ import annotations

import os
import random
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional
from urllib.parse import urlsplit

import httpx
from openai import OpenAI

from src.utils.context_budget import choose_completion_tokens
from src.utils.operation_ledger import current_operation_ledger, guarded_call


_CANDIDATE_HTTP_DEADLINE: ContextVar[float | None] = ContextVar(
    "candidate_http_deadline", default=None,
)
_GENERATION_SEED: ContextVar[int | None] = ContextVar(
    "designer_generation_seed", default=None,
)
_ADAPTIVE_EFFORT_CTX: ContextVar[dict | None] = ContextVar(
    "designer_adaptive_effort_ctx", default=None,
)
_ADAPTIVE_DECISION: ContextVar[dict | None] = ContextVar(
    "designer_adaptive_decision", default=None,
)


@contextmanager
def candidate_http_deadline(timeout_sec: float):
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    current = _CANDIDATE_HTTP_DEADLINE.get()
    token = _CANDIDATE_HTTP_DEADLINE.set(
        min(current, deadline) if current is not None else deadline
    )
    try:
        yield
    finally:
        _CANDIDATE_HTTP_DEADLINE.reset(token)


@contextmanager
def designer_generation_seed(seed: int | None):
    token = _GENERATION_SEED.set(None if seed is None else int(seed))
    try:
        yield
    finally:
        _GENERATION_SEED.reset(token)


def current_generation_seed() -> int | None:
    return _GENERATION_SEED.get()


@contextmanager
def designer_adaptive_context(
    tier: str | None = None,
    stage: str = "generate",
    refine_round: int = 0,
    is_replan: bool = False,
    candidate_index: int = 0,
):
    token = _ADAPTIVE_EFFORT_CTX.set({
        "tier": tier,
        "stage": stage,
        "refine_round": int(refine_round or 0),
        "is_replan": bool(is_replan),
        "candidate_index": int(candidate_index or 0),
    })
    try:
        yield
    finally:
        _ADAPTIVE_EFFORT_CTX.reset(token)


def resolve_adaptive_reasoning(ctx: dict | None = None) -> tuple[str, int]:
    """Return (reasoning_effort, max_tokens_cap) for the current tier/stage."""
    c = ctx if ctx is not None else (_ADAPTIVE_EFFORT_CTX.get() or {})
    tier_u = str(c.get("tier") or "STANDARD").upper()
    stage = str(c.get("stage") or "generate").lower()
    is_replan = bool(c.get("is_replan", False))
    refine_round = int(c.get("refine_round", 0) or 0)
    if tier_u == "COMPLEX":
        if stage == "generate" and not is_replan:
            default_med = os.getenv("RTLSTRATEGIST_ADAPTIVE_CAP_MEDIUM", "8192")
            return "medium", int(os.getenv("RTLSTRATEGIST_ADAPTIVE_CAP_COMPLEX_GEN", default_med))
        return "high", int(os.getenv("RTLSTRATEGIST_ADAPTIVE_CAP_HIGH", "16384"))
    if is_replan or refine_round >= 2:
        return "high", int(os.getenv("RTLSTRATEGIST_ADAPTIVE_CAP_HIGH", "16384"))
    if tier_u == "SIMPLE":
        return "low", int(os.getenv("RTLSTRATEGIST_ADAPTIVE_CAP_LOW", "4096"))
    return "medium", int(os.getenv("RTLSTRATEGIST_ADAPTIVE_CAP_MEDIUM", "8192"))


def _httpx_timeout() -> httpx.Timeout:
    """A central place to read HTTP timeout config from env.

    `RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC` caps per-socket read stalls, while
    `RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC` limits end-to-end runtime at eval loop level.
    """
    read_t = float(os.getenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "180"))
    total_t = float(os.getenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", str(read_t)))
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


def _httpx_limits() -> httpx.Limits:
    """Disable keep-alive so half-closed connections from remote relays are never reused."""
    return httpx.Limits(max_keepalive_connections=0)

if TYPE_CHECKING:
    from src.workers.formal_verifier import BMCResult


_SYSTEM_PROMPT = (
    "You are an expert Verilog RTL designer. "
    "Output ONLY a single ```verilog fenced code block containing synthesizable Verilog. "
    "No prose, no explanation, no extra blocks."
)

# Evidence-based prompt refinement (env RTLSTRATEGIST_DESIGNER_PROMPT_V2=1), addressing
# common failure modes: truth-table/K-map simplification mistakes, interface/width mismatches,
# blocking/non-blocking misuse, and reset polarity errors.
_SYSTEM_PROMPT_V2 = (
    "You are an expert Verilog RTL designer. Before writing, carefully parse the spec: "
    "match the EXACT module name, port names, directions and bit widths; implement the "
    "precise behavior described. For combinational logic given as a truth table or "
    "Karnaugh map, implement it DIRECTLY and exhaustively (e.g. a case statement over all "
    "input combinations) instead of risky hand-simplified boolean expressions; treat "
    "don't-care entries as such (not as any same-named input). In clocked always blocks "
    "use non-blocking (<=); in combinational always blocks use blocking (=) with complete "
    "sensitivity (always @(*)); honor the stated reset polarity and sync/async behavior. "
    "Output ONLY a single ```verilog fenced code block of synthesizable Verilog. "
    "No prose, no explanation, no extra blocks."
)


def _active_system_prompt() -> str:
    return _SYSTEM_PROMPT_V2 if os.getenv("RTLSTRATEGIST_DESIGNER_PROMPT_V2") == "1" else _SYSTEM_PROMPT

_FENCE_RE = re.compile(
    r"```(?:(?:verilog|systemverilog|sv)\b)?[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_OPEN_FENCE_RE = re.compile(
    r"```(?:(?:verilog|systemverilog|sv)\b)?[ \t]*\r?\n(.*)$",
    re.DOTALL | re.IGNORECASE,
)
_MODULE_DECL_RE = re.compile(
    r"(?m)^(?P<prefix>\s*module\s+)(?P<name>[A-Za-z_]\w*)\b"
)
_MODULE_HEADER_START_RE = re.compile(
    r"(?m)^\s*module\s+(?P<name>[A-Za-z_]\w*)\s*(?:import\b|\(|#|;)"
)
_BARE_MODULE_BLOCK_RE = re.compile(
    r"(?ms)^\s*module\s+(?P<name>[A-Za-z_]\w*)\s*(?:import\b|\(|#|;).*?\bendmodule(?:\s*:\s*[A-Za-z_]\w*)?\b"
)


def _strip_thinking(content: str) -> tuple[str, bool]:
    """Strip any <think>...</think> reasoning prefix before parsing worker output."""
    if "</think>" in content:
        return content.rsplit("</think>", 1)[1], True
    if "<think>" in content:
        return "", True
    return content, False


def _is_loopback_base_url(base_url: str) -> bool:
    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _worker_thinking_extra_body(base_url: str) -> dict | None:
    """Return loopback vLLM thinking kwargs when RTLSTRATEGIST_WORKER_ENABLE_THINKING=1."""
    flag = os.getenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "0").strip().lower()
    if flag not in {"1", "true", "yes", "on"}:
        return None
    if _is_loopback_base_url(base_url):
        return {"chat_template_kwargs": {"enable_thinking": True}}
    return None


def _remote_disable_thinking_extra_body() -> dict | None:
    """Return remote OpenAI-compatible thinking-disable payload when explicitly requested."""
    if os.getenv("RTLSTRATEGIST_JSON_DISABLE_THINKING", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }:
        return {"thinking": {"type": "disabled"}}
    return None


def _allow_local_ledger_retry(base_url: str) -> bool:
    flag = os.getenv("RTLSTRATEGIST_ALLOW_LOCAL_LEDGER_RETRY", "0").strip().lower()
    return flag in {"1", "true", "yes", "on"} and _is_loopback_base_url(base_url)


def _optional_positive_int_env(name: str) -> int | None:
    """Parse an optional positive integer environment variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    val = int(raw)
    return val if val > 0 else None


def _env_disabled(name: str) -> bool:
    """Return True when an optional env flag is explicitly disabled."""
    return os.getenv(name, "").strip().lower() in {"0", "false", "no", "off"}


def _aux_worker_generation_kwargs(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict:
    """Cap auxiliary worker max_tokens and fit loopback context via /tokenize."""
    requested = max(1, min(int(max_tokens), int(os.getenv("RTLSTRATEGIST_AUX_WORKER_MAX_TOKENS", "4096"))))
    decision = choose_completion_tokens(messages, requested)
    if _env_disabled("RTLSTRATEGIST_AUX_WORKER_ENABLE_THINKING"):
        thinking_extra = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if _is_loopback_base_url(base_url)
            else _remote_disable_thinking_extra_body()
        )
    else:
        thinking_extra = _worker_thinking_extra_body(base_url)
    if os.getenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT") == "1" and _is_loopback_base_url(base_url):
        tokenize_url = re.sub(r"/v1$", "", base_url.rstrip("/")) + "/tokenize"
        body: dict = {"model": model, "messages": messages}
        if thinking_extra:
            body.update(thinking_extra)
        try:
            response = httpx.post(
                tokenize_url,
                json=body,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=_httpx_timeout(),
            )
            response.raise_for_status()
            payload = response.json()
            prompt_tokens = int(payload["count"])
            context_tokens = min(int(payload["max_model_len"]), decision.context_tokens)
            minimum = max(1, min(requested, int(os.getenv("RTLSTRATEGIST_MIN_COMPLETION_TOKENS", "256"))))
            available = context_tokens - prompt_tokens
            if available >= minimum:
                out: dict = {"max_tokens": min(requested, available)}
                if thinking_extra:
                    out["extra_body"] = dict(thinking_extra)
                return out
            completion_tokens = min(requested, minimum, max(1, context_tokens - 1))
            extra_body: dict = {
                "truncate_prompt_tokens": max(1, context_tokens - completion_tokens),
            }
            if thinking_extra:
                extra_body.update(thinking_extra)
            return {"max_tokens": completion_tokens, "extra_body": extra_body}
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
            est_prompt = sum(len(str(m.get("content") or "")) for m in messages) // 2 + 128
            safe_avail = max(1, decision.context_tokens - est_prompt)
            out = {"max_tokens": min(decision.completion_tokens, safe_avail)}
            if thinking_extra:
                out["extra_body"] = dict(thinking_extra)
            return out
    out = {"max_tokens": decision.completion_tokens}
    if thinking_extra:
        out["extra_body"] = dict(thinking_extra)
    return out


def _has_module_decl(text: str, name: str | None = None) -> bool:
    if name:
        return bool(re.search(rf"\bmodule\s+{re.escape(name)}\b", text))
    return bool(re.search(r"\bmodule\s+[A-Za-z_]\w*\s*(?:import\b|\(|#|;)", text))


def _has_endmodule(text: str) -> bool:
    return bool(re.search(r"\bendmodule\b", text))


def _has_complete_module(text: str) -> bool:
    cleaned = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text or "", flags=re.S)
    return bool(_BARE_MODULE_BLOCK_RE.search(cleaned))


def _dedupe_module_blocks(blocks: list[tuple[str, str]]) -> str:
    kept: dict[str, str] = {}
    order: list[str] = []
    for name, code in blocks:
        if name not in kept:
            order.append(name)
        kept[name] = code
    return "\n\n".join(kept[name] for name in order)


def _pick_verilog_from_text(
    text: str,
    expected_module: str | None,
    *,
    allow_non_module_fence: bool,
) -> str | None:
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(text) if m.group(1).strip()]
    last_closed_end = 0
    for m in _FENCE_RE.finditer(text):
        last_closed_end = m.end()
    tail = text[last_closed_end:]
    if "```" in tail:
        open_m = _OPEN_FENCE_RE.search(tail)
        if open_m:
            body = open_m.group(1).strip()
            if body and _has_module_decl(body):
                blocks.append(body)

    if blocks:
        if expected_module:
            for b in blocks:
                if _has_module_decl(b, expected_module) and _has_endmodule(b):
                    return b
            for b in blocks:
                if _has_module_decl(b, expected_module):
                    return b
        for b in blocks:
            if _has_module_decl(b, "TopModule") and _has_endmodule(b):
                return b
        for b in blocks:
            if _has_module_decl(b) and _has_endmodule(b):
                return b
        for b in blocks:
            if _has_module_decl(b):
                return b

    bare_matches = [
        (m.group("name"), m.group(0).strip())
        for m in _BARE_MODULE_BLOCK_RE.finditer(text)
    ]
    if bare_matches:
        target = expected_module or "TopModule"
        names = {name for name, _ in bare_matches}
        if target in names:
            if allow_non_module_fence:
                return _dedupe_module_blocks(bare_matches)
            # Inside unstripped thinking text, take only the latest target module span
            # (or target + preceding helpers if present).
            target_blocks = [m for m in bare_matches if m[0] == target]
            if len(bare_matches) > 1 and bare_matches[-1][0] == target:
                return _dedupe_module_blocks(bare_matches)
            return target_blocks[-1][1]
        if allow_non_module_fence:
            return bare_matches[-1][1]

    if allow_non_module_fence and blocks:
        return blocks[0]
    return None


def _extract_verilog(content: str, expected_module: str | None = None) -> str:
    after_think, had_think = _strip_thinking(content)
    if had_think:
        picked = _pick_verilog_from_text(
            after_think, expected_module, allow_non_module_fence=True,
        )
        if picked:
            return picked
        picked = _pick_verilog_from_text(
            content, expected_module, allow_non_module_fence=False,
        )
        if picked:
            return picked
    else:
        picked = _pick_verilog_from_text(
            content, expected_module, allow_non_module_fence=True,
        )
        if picked:
            return picked

    t = (after_think if had_think and after_think.strip() else content).strip()
    if t.startswith("```"):
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1 :]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    out = t.strip()
    if not _has_module_decl(out):
        return ""
    header = _MODULE_HEADER_START_RE.search(out)
    if header is None:
        return ""
    if header.start() > 0:
        prefix = out[:header.start()]
        if not re.fullmatch(
            r"(?:\s|//[^\n]*|/\*.*?\*/|`(?:timescale|define|include|ifdef|ifndef|else|endif|default_nettype)[^\n]*)*",
            prefix,
            re.DOTALL,
        ):
            out = out[header.start():].strip()
    return out


def _is_submodule_contract(text: str) -> bool:
    """Return True when `text` targets a decomposition helper submodule."""
    t = str(text or "")
    return bool(
        re.search(r"Design ONLY helper submodule\s+[A-Za-z_]\w*\b", t)
        or "Do NOT emit the public top module here" in t
    )


def _submodule_max_tokens() -> int | None:
    """Return optional completion token cap for helper submodule generation."""
    raw = os.getenv("RTLSTRATEGIST_DECOMP_SUBMODULE_MAX_TOKENS", "2048").strip()
    if not raw:
        return None
    val = int(raw)
    return val if val > 0 else None


def _submodule_disable_thinking() -> bool:
    """Return True when helper submodules should use concise non-thinking generation."""
    raw = os.getenv("RTLSTRATEGIST_DECOMP_SUBMODULE_ENABLE_THINKING", "0").strip().lower()
    return raw in {"0", "false", "no", "off", ""}


def _expected_module_from_contract(text: str) -> str | None:
    helper_match = re.search(r"Design ONLY helper submodule\s+([A-Za-z_]\w*)\b", text)
    if helper_match:
        return helper_match.group(1)
    marker = "Official interface contract."
    contract = text.split(marker, 1)[1] if marker in text else text
    match = _MODULE_DECL_RE.search(contract)
    return match.group("name") if match else None


def _normalize_single_top_module(rtl: str, expected: str | None) -> str:
    if not expected:
        return rtl
    declarations = list(_MODULE_DECL_RE.finditer(rtl))
    if len(declarations) != 1 or declarations[0].group("name") == expected:
        return rtl
    match = declarations[0]
    normalized = rtl[: match.start("name")] + expected + rtl[match.end("name") :]
    old_name = match.group("name")
    return re.sub(
        rf"(?m)^(\s*endmodule\s*:\s*){re.escape(old_name)}\b",
        rf"\g<1>{expected}",
        normalized,
        count=1,
    )


def _format_cex_hint(cex_hint: Optional["BMCResult"]) -> str:
    if cex_hint is None:
        return ""
    parts = ["Counterexample from formal verification:"]
    for cex in getattr(cex_hint, "counterexamples", []):
        parts.append(
            f"- Property `{cex.property_name}` violated at cycle {cex.cycle}; "
            f"signals: {cex.signal_values}"
        )
    return "\n".join(parts) if len(parts) > 1 else ""


class DesignerAgent:
    """LLM-based RTL generator/refiner."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.2,
        max_tokens: int = 32768,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._expected_top_module_var: ContextVar[str | None] = ContextVar(
            f"designer_expected_top_module_{id(self)}", default=None,
        )
        self.client = OpenAI(
            base_url=base_url, api_key=api_key,
            timeout=_httpx_timeout(), max_retries=0,
            http_client=httpx.Client(timeout=_httpx_timeout(),
                                     limits=_httpx_limits()),
        )
        self._usage_local = threading.local()
        self._usage_slot: ContextVar[list | None] = ContextVar("designer_usage_slot", default=None)

    @property
    def _expected_top_module(self) -> str | None:
        return self._expected_top_module_var.get()

    @_expected_top_module.setter
    def _expected_top_module(self, value: str | None) -> None:
        self._expected_top_module_var.set(value)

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

    def _tokenize_messages(
        self,
        messages: list[dict[str, str]],
        *,
        disable_thinking: bool = False,
    ) -> tuple[int, int]:
        tokenize_url = re.sub(r"/v1$", "", self.base_url) + "/tokenize"
        body: dict = {"model": self.model, "messages": messages}
        thinking_extra = None if disable_thinking else _worker_thinking_extra_body(self.base_url)
        if thinking_extra:
            body.update(thinking_extra)
        try:
            response = httpx.post(
                tokenize_url,
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=_httpx_timeout(),
            )
            response.raise_for_status()
            payload = response.json()
            return int(payload["count"]), int(payload["max_model_len"])
        except Exception:
            est_prompt = max(1, sum(len(str(m.get("content") or "")) for m in messages) // 3)
            max_len = int(
                os.getenv("RTLSTRATEGIST_CONTEXT_WINDOW_TOKENS")
                or os.getenv("RTLSTRATEGIST_CONTEXT_TOKENS")
                or "32768"
            )
            return est_prompt, max_len

    def _generation_kwargs(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens_override: int | None = None,
        disable_thinking: bool = False,
        allow_higher_override: bool = False,
    ) -> dict:
        # Always apply a local deterministic guard.  The provider tokenizer is
        # an optional refinement and cannot be the only safety check.
        if max_tokens_override is not None:
            target_max = (
                int(max_tokens_override)
                if allow_higher_override
                else min(self.max_tokens, int(max_tokens_override))
            )
        else:
            target_max = self.max_tokens
        adaptive_on = os.getenv("RTLSTRATEGIST_ADAPTIVE_REASONING", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        adaptive_dec: dict | None = None
        if adaptive_on and not disable_thinking:
            ctx = _ADAPTIVE_EFFORT_CTX.get() or {}
            a_effort, a_cap = resolve_adaptive_reasoning(ctx)
            if not allow_higher_override:
                target_max = min(target_max, a_cap)
            adaptive_dec = {
                "effort": a_effort,
                "cap": a_cap,
                "tier": str(ctx.get("tier") or "STANDARD").upper(),
                "stage": str(ctx.get("stage") or "generate"),
                "refine_round": int(ctx.get("refine_round", 0) or 0),
                "is_replan": bool(ctx.get("is_replan", False)),
            }
        _ADAPTIVE_DECISION.set(adaptive_dec)
        decision = choose_completion_tokens(messages, target_max)
        if disable_thinking:
            thinking_extra = (
                {"chat_template_kwargs": {"enable_thinking": False}}
                if _is_loopback_base_url(self.base_url)
                else _remote_disable_thinking_extra_body()
            )
            sampling_extra: dict = {}
        else:
            thinking_extra = _worker_thinking_extra_body(self.base_url)
            sampling_extra = {}
            if not _is_loopback_base_url(self.base_url):
                if adaptive_dec is not None:
                    sampling_extra["reasoning_effort"] = adaptive_dec["effort"]
                else:
                    effort = os.getenv("RTLSTRATEGIST_WORKER_REASONING_EFFORT", "").strip().lower()
                    if effort in {"none", "low", "medium", "high"}:
                        sampling_extra["reasoning_effort"] = effort
            if thinking_extra:
                if os.getenv("RTLSTRATEGIST_WORKER_TOP_P"):
                    sampling_extra["top_p"] = float(os.getenv("RTLSTRATEGIST_WORKER_TOP_P", "0.95"))
                if os.getenv("RTLSTRATEGIST_WORKER_PRESENCE_PENALTY"):
                    sampling_extra["presence_penalty"] = float(
                        os.getenv("RTLSTRATEGIST_WORKER_PRESENCE_PENALTY", "0.2")
                    )

        if os.getenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT") != "1" or not _is_loopback_base_url(self.base_url):
            out: dict = {"max_tokens": decision.completion_tokens, **sampling_extra}
            if thinking_extra:
                out["extra_body"] = dict(thinking_extra)
            return out
        if disable_thinking:
            try:
                prompt_tokens, context_tokens = self._tokenize_messages(
                    messages, disable_thinking=True,
                )
            except TypeError:
                prompt_tokens, context_tokens = self._tokenize_messages(messages)
        else:
            prompt_tokens, context_tokens = self._tokenize_messages(messages)
        context_tokens = min(context_tokens, decision.context_tokens)
        minimum = max(1, min(target_max, int(os.getenv("RTLSTRATEGIST_DESIGNER_MIN_COMPLETION_TOKENS", "1024"))))
        available = context_tokens - prompt_tokens
        if available >= minimum:
            out = {"max_tokens": min(target_max, available), **sampling_extra}
            if thinking_extra:
                out["extra_body"] = dict(thinking_extra)
            return out
        completion_tokens = max(1, min(target_max, minimum, max(1, context_tokens - 1)))
        extra_body: dict = {
            "truncate_prompt_tokens": context_tokens - completion_tokens,
        }
        if thinking_extra:
            extra_body.update(thinking_extra)
        return {
            "max_tokens": completion_tokens,
            "extra_body": extra_body,
            **sampling_extra,
        }

    def generate(
        self,
        spec: str,
        plan: Optional[str] = None,
        constraints: Optional[dict] = None,
        in_context_rtls: Optional[list[str]] = None,
    ) -> str:
        self._last_usage = None
        user_parts = []
        if in_context_rtls:
            ex_block = ["# Reference RTL from past successful similar specs (use as style guide, do NOT copy verbatim):"]
            for i, rtl in enumerate(in_context_rtls):
                ex_block.append(f"## Example {i+1}:\n```verilog\n{rtl[:2000]}\n```")
            user_parts.append("\n".join(ex_block))
        user_parts.append(f"Specification:\n{spec}")
        if plan:
            user_parts.append(f"Implementation plan:\n{plan}")
        if constraints:
            user_parts.append(f"Constraints: {constraints}")
        is_submodule = _is_submodule_contract(spec)
        expected = _expected_module_from_contract(spec)
        gen_cap = (
            _submodule_max_tokens()
            if is_submodule
            else _optional_positive_int_env("RTLSTRATEGIST_DESIGNER_GENERATE_MAX_TOKENS")
        )
        gen_nothink = _submodule_disable_thinking() if is_submodule else False
        rtl = self._chat(
            user_parts,
            expected_module=expected,
            max_tokens_override=gen_cap,
            disable_thinking=gen_nothink,
        )
        if os.getenv("RTLSTRATEGIST_DESIGNER_ENFORCE_EXPECTED_TOP_MODULE") == "1":
            if not is_submodule:
                self._expected_top_module = expected
            rtl = _normalize_single_top_module(rtl, expected)
        return rtl

    def refine(
        self,
        rtl: str,
        feedback: str,
        cex_hint: Optional["BMCResult"] = None,
    ) -> str:
        self._last_usage = None
        if (rtl or "").strip() and _has_module_decl(rtl):
            rtl_section = f"Current RTL:\n```verilog\n{rtl}\n```"
        else:
            rtl_section = (
                "Previous attempt failed to produce a complete synthesizable Verilog "
                "module (output was truncated or malformed). Write the complete module "
                "cleanly and concisely from the specification."
            )
        user_parts = [
            rtl_section,
            f"Feedback:\n{feedback}",
        ]
        cex_text = _format_cex_hint(cex_hint)
        if cex_text:
            user_parts.append(cex_text)
        user_parts.append(
            "Make the smallest targeted edit needed to fix the diagnosed mismatch "
            "or compile error; keep reasoning concise, preserve all working logic, "
            "and output ONLY a single ```verilog fenced code block."
        )
        expected = self._expected_top_module or _expected_module_from_contract(feedback)
        refine_cap = _optional_positive_int_env("RTLSTRATEGIST_DESIGNER_REFINE_MAX_TOKENS")
        disable_thinking = _env_disabled("RTLSTRATEGIST_DESIGNER_REFINE_ENABLE_THINKING")
        rtl = self._chat(
            user_parts,
            expected_module=expected,
            max_tokens_override=refine_cap,
            disable_thinking=disable_thinking,
        )
        if os.getenv("RTLSTRATEGIST_DESIGNER_ENFORCE_EXPECTED_TOP_MODULE") == "1":
            self._expected_top_module = expected
            rtl = _normalize_single_top_module(rtl, expected)
        return rtl

    def _chat(
        self,
        user_parts: list[str],
        expected_module: str | None = None,
        *,
        max_tokens_override: int | None = None,
        disable_thinking: bool = False,
    ) -> str:
        messages = [
            {"role": "system", "content": _active_system_prompt()},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
        ledger = current_operation_ledger()
        self._last_usage = None
        allow_local = _allow_local_ledger_retry(self.base_url)
        is_local = _is_loopback_base_url(self.base_url)
        cost_status = "not_applicable_local" if is_local else "estimated_published_rate"
        quota_preflight = "local_model_no_provider_quota" if is_local else "provider_usage_receipt"
        price_source = None if is_local else "published_api_rates"

        def _invoke(
            msgs: list[dict[str, str]],
            *,
            override_max: int | None,
            disable_thinking: bool,
            seed_offset: int = 0,
            allow_higher_override: bool = False,
        ):
            request = {
                "model": self.model,
                "messages": msgs,
                "temperature": self.temperature,
                "timeout": _httpx_timeout(),
                **self._generation_kwargs(
                    msgs,
                    max_tokens_override=override_max,
                    disable_thinking=disable_thinking,
                    allow_higher_override=allow_higher_override,
                ),
            }
            seed = _GENERATION_SEED.get()
            if seed is not None:
                request["seed"] = (seed + seed_offset) & 0x7FFFFFFF if seed_offset else seed
            return guarded_call(
                lambda: self.client.chat.completions.create(**request),
                provider="openai-compatible",
                model=self.model,
                request=request,
                ledger=ledger,
                cost_status=cost_status,
                quota_preflight=quota_preflight,
                price_source=price_source,
                allow_local_retry=allow_local,
            )

        def _once() -> str:
            api_calls = 1
            _ADAPTIVE_DECISION.set(None)
            resp = _invoke(
                messages,
                override_max=max_tokens_override,
                disable_thinking=disable_thinking,
            )
            adec = _ADAPTIVE_DECISION.get()
            u = getattr(resp, "usage", None)
            p_tok = (getattr(u, "prompt_tokens", 0) or 0) if u else 0
            c_tok = (getattr(u, "completion_tokens", 0) or 0) if u else 0
            known = u is not None
            if known:
                self._last_usage = {
                    "model": self.model,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "calls": api_calls,
                    "usage_status": "known",
                }
            choices = list(getattr(resp, "choices", None) or ())
            if not choices:
                raise RuntimeError("designer model returned empty choices")
            raw_content = getattr(getattr(choices[0], "message", None), "content", None) or ""
            finish_reason = getattr(choices[0], "finish_reason", None)
            rtl = _extract_verilog(
                raw_content,
                expected_module=expected_module,
            )
            trunc_fb_enabled = os.getenv("RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK", "0").strip().lower() in {
                "1", "true", "yes", "on",
            }
            is_loopback_thinking = (
                not disable_thinking
                and _worker_thinking_extra_body(self.base_url) is not None
            )
            remote_empty_trunc = (
                not _is_loopback_base_url(self.base_url)
                and (not raw_content.strip() or finish_reason == "length")
            )
            if trunc_fb_enabled and not _has_complete_module(rtl) and (is_loopback_thinking or remote_empty_trunc):
                if is_loopback_thinking:
                    fb_suffix = (
                        "\n\nIMPORTANT: Output ONLY the complete synthesizable Verilog "
                        "module inside a single ```verilog fenced code block immediately. No prose."
                    )
                    fb_override = min(self.max_tokens, 4096)
                    fb_disable_thinking = True
                    fb_higher = False
                else:
                    fb_suffix = (
                        "\n\nIMPORTANT: Keep internal reasoning concise and output ONLY the complete "
                        "synthesizable Verilog module inside a single ```verilog fenced code block immediately. No prose."
                    )
                    ctx_cap = int(
                        os.getenv("RTLSTRATEGIST_CONTEXT_WINDOW_TOKENS")
                        or os.getenv("RTLSTRATEGIST_CONTEXT_TOKENS")
                        or "32768"
                    )
                    fb_override = min(ctx_cap, max(self.max_tokens, min(16384, ctx_cap)))
                    fb_disable_thinking = False
                    fb_higher = True
                fb_messages = messages[:-1] + [{
                    "role": "user",
                    "content": messages[-1]["content"] + fb_suffix,
                }]
                api_calls = 2
                fb_resp = _invoke(
                    fb_messages,
                    override_max=fb_override,
                    disable_thinking=fb_disable_thinking,
                    seed_offset=1000003,
                    allow_higher_override=fb_higher,
                )
                u2 = getattr(fb_resp, "usage", None)
                if u2 is not None:
                    known = True
                    p_tok += getattr(u2, "prompt_tokens", 0) or 0
                    c_tok += getattr(u2, "completion_tokens", 0) or 0
                fb_choices = list(getattr(fb_resp, "choices", None) or ())
                fb_raw = getattr(getattr(fb_choices[0], "message", None), "content", None) or "" if fb_choices else ""
                fb_rtl = _extract_verilog(
                    fb_raw,
                    expected_module=expected_module,
                )
                if _has_module_decl(fb_rtl) and (_has_complete_module(fb_rtl) or not _has_module_decl(rtl)):
                    rtl = fb_rtl
            _usage_payload = (
                {
                    "model": self.model,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "calls": api_calls,
                    "usage_status": "known",
                }
                if known
                else None
            )
            if _usage_payload is not None and adec is not None:
                _usage_payload["adaptive_effort"] = adec["effort"]
                _usage_payload["adaptive_cap"] = adec["cap"]
                _usage_payload["adaptive_stage"] = adec["stage"]
                _usage_payload["adaptive_refine_round"] = adec["refine_round"]
            self._last_usage = _usage_payload
            return rtl

        # A formal run owns an operation ledger.  Once the request is sent,
        # unknown outcomes are reconciled by the caller instead of retried.
        if ledger is not None:
            return _once()

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return _once()
            except Exception as e:
                last_exc = e
                if attempt == self.max_retries:
                    raise
                delay = self.retry_base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                time.sleep(delay)
        raise last_exc  # unreachable
