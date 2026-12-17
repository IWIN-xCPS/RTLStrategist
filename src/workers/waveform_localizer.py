"""WaveformLocalizerAgent: localize RTL bugs from simulation counterexamples or traces."""
from __future__ import annotations

import json
import os
import re
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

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
    """Hard read timeout caps silent stalls on remote relays (RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC, default 180s)."""
    read_t = float(os.getenv(
        "RTLSTRATEGIST_HTTPX_OPENAI_READ_TIMEOUT_SEC",
        os.getenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "180"),
    ))
    total_t = float(os.getenv(
        "RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC",
        os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_TOTAL_TIMEOUT_SEC", str(read_t)),
    ))
    import time as _time
    deadline = _CANDIDATE_HTTP_DEADLINE.get()
    if deadline is not None:
        remaining = max(0.01, deadline - _time.monotonic())
        read_t = min(read_t, remaining)
        total_t = min(total_t, remaining)
    return httpx.Timeout(
        total_t,
        connect=min(float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_CONNECT_TIMEOUT_SEC", os.getenv("RTLSTRATEGIST_HTTPX_CONNECT_TIMEOUT_SEC", "10"))), total_t),
        read=read_t,
        write=min(float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_WRITE_TIMEOUT_SEC", os.getenv("RTLSTRATEGIST_HTTPX_WRITE_TIMEOUT_SEC", "30"))), total_t),
        pool=min(float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_POOL_TIMEOUT_SEC", os.getenv("RTLSTRATEGIST_HTTPX_POOL_TIMEOUT_SEC", "10"))), total_t),
    )


def _httpx_max_retries() -> int:
    return 0


def _httpx_limits() -> httpx.Limits:
    """Disable keep-alive so half-closed connections from remote relays are never reused."""
    return httpx.Limits(max_keepalive_connections=0)

if TYPE_CHECKING:
    from src.workers.formal_verifier import CEX
    from src.workers.simulator import SimResult
    from src.eda.vcd_diff import DivergenceReport


@dataclass
class LocalizationHint:
    suspect_signals: list[str] = field(default_factory=list)
    suspect_lines: list[int] = field(default_factory=list)
    suspect_cycles: list[int] = field(default_factory=list)
    natural_language_hint: str = ""


_SYSTEM_PROMPT = (
    "You are a Verilog debugging expert. Given an RTL design and a failure "
    "(either a formal counterexample with signal traces or a simulation log), "
    "identify the most likely buggy signals, source lines, and time cycles. "
    "Respond ONLY with a JSON object of the shape:\n"
    '{"suspect_signals": [str], "suspect_lines": [int], '
    '"suspect_cycles": [int], "natural_language_hint": str}'
)

from src.workers.planner import _decode_json_object

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_hint(content: str) -> LocalizationHint:
    d = _decode_json_object(content, ("natural_language_hint", "suspect_signals"))
    if d is None:
        m = _JSON_RE.search(content)
        if not m:
            body, had_think = _strip_thinking(content)
            text = (body if had_think and body.strip() else content).strip()
            return LocalizationHint(natural_language_hint=text[-2000:])
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            body, had_think = _strip_thinking(content)
            text = (body if had_think and body.strip() else content).strip()
            return LocalizationHint(natural_language_hint=text[-2000:])
    return LocalizationHint(
        suspect_signals=[str(x) for x in (d.get("suspect_signals") or []) if x is not None],
        suspect_lines=[
            int(m.group(0))
            for x in (d.get("suspect_lines") or [])
            if (m := re.search(r"-?\d+", str(x))) is not None
        ],
        suspect_cycles=[
            int(m.group(0))
            for x in (d.get("suspect_cycles") or [])
            if (m := re.search(r"-?\d+", str(x))) is not None
        ],
        natural_language_hint=str(d.get("natural_language_hint") or ""),
    )


_VCD_DIFF_SECTION_RE = re.compile(
    r"---\s*VCD diff vs reference\s*---\s*\n(.*?)(?:\n\n|\Z)", re.DOTALL,
)
_VCD_PORT_LINE_RE = re.compile(
    r"-\s+(\w+):\s+first diff at cycle\s+(\d+)\s*\(t=(\d+)\);\s*"
    r"expected=(\S+),\s*got=(\S+);\s*(\d+)\s+sample",
)
_PER_OUT_LINE_RE = re.compile(
    r"Per-output mismatches:\s*(.+)$", re.IGNORECASE,
)


def _build_zero_llm_hint(log: str,
                         failed: list[str]) -> Optional[LocalizationHint]:
    """If sim log already carries structured VCD-diff or per-output info, build
    a precise LocalizationHint without a LLM round-trip.

    Two signals trigger fast-path:
      (a) runtime-appended '--- VCD diff vs reference ---' section (port-level
          first-divergence cycles + expected/got from real reference VCD)
      (b) '_scan_pass_fail' per-output mismatch line in failed[]
    Returns None when neither is present (fall back to LLM).
    """
    signals: list[str] = []
    cycles: list[int] = []
    nl: list[str] = []

    m = _VCD_DIFF_SECTION_RE.search(log)
    if m:
        body = m.group(1)
        ports = []
        for line in body.splitlines():
            pm = _VCD_PORT_LINE_RE.search(line)
            if pm:
                ports.append(pm.groups())
        if ports:
            nl.append("VCD diff vs reference RTL pinpoints these divergences:")
            for port, cyc, _t, exp, got, n in ports:
                signals.append(port)
                cycles.append(int(cyc))
                nl.append(
                    f"  - `{port}` first diverges at cycle {cyc}: "
                    f"expected `{exp}`, got `{got}` ({n} samples differ)."
                )
            for line in body.splitlines():
                s = line.strip()
                if s.startswith(("pattern:", "edit hint:")):
                    nl.append(s)

    per_out_hits: dict[str, int] = {}
    for entry in failed or []:
        po = _PER_OUT_LINE_RE.search(entry)
        if po:
            for pair in po.group(1).split(","):
                pair = pair.strip()
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    try:
                        per_out_hits[k.strip()] = max(per_out_hits.get(k.strip(), 0), int(v.strip()))
                    except ValueError:
                        pass
    if per_out_hits:
        ranked = sorted(per_out_hits.items(), key=lambda kv: -kv[1])
        nl.append("Per-output mismatch counts (focus refinement here): "
                  + ", ".join(f"`{k}`={v}" for k, v in ranked))
        for k, _ in ranked:
            if k not in signals:
                signals.append(k)

    if not nl:
        return None
    return LocalizationHint(
        suspect_signals=signals,
        suspect_cycles=sorted(set(cycles)),
        natural_language_hint="\n".join(nl),
    )


class WaveformLocalizerAgent:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.1,
        max_tokens: int = 32768,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(
            base_url=base_url, api_key=api_key,
            timeout=_httpx_timeout(), max_retries=_httpx_max_retries(),
            http_client=httpx.Client(timeout=_httpx_timeout(),
                                     limits=_httpx_limits()),
        )
        self._usage_local = threading.local()
        self._usage_slot: ContextVar[list | None] = ContextVar("localizer_usage_slot", default=None)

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

    def from_cex(self, cex: "CEX", rtl: str) -> LocalizationHint:
        self._last_usage = None
        # Workflows can supply either a formal counterexample or simulation failure text.
        pname = getattr(cex, "property_name", None)
        if pname is None:
            user = (
                f"RTL:\n```verilog\n{rtl}\n```\n\n"
                f"Observed failure: {cex}\n"
            )
            return self._chat(user)
        user = (
            f"RTL:\n```verilog\n{rtl}\n```\n\n"
            f"Counterexample property: {pname}\n"
            f"Violation cycle: {getattr(cex, 'cycle', '?')}\n"
            f"Signal trace: {json.dumps(getattr(cex, 'signal_values', {}))}\n"
        )
        return self._chat(user)

    def from_vcd_diff(
        self,
        report: "DivergenceReport",
        rtl: str,
        use_llm_for_general: bool = True,
    ) -> LocalizationHint:
        """Zero-LLM hint when the structured report has a specific pattern.

        Falls back to LLM augmentation only when the heuristic classifier
        could not pin a primitive (pattern == 'general' / 'none' / missing)
        — saves cost on the common cases (bitwise, reset, sporadic).
        """
        self._last_usage = None
        if not report.diverged:
            self._last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            return LocalizationHint(natural_language_hint="no divergence vs reference")

        suspect_signals = [p.port for p in report.ports]
        suspect_cycles = sorted({p.first_diverge_cycle for p in report.ports})

        ptype = (report.pattern or {}).get("type") if report.pattern else None
        structured_hint = self._build_structured_hint(report)

        if ptype in ("reset_or_init", "bitwise", "sporadic"):
            self._last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            return LocalizationHint(
                suspect_signals=suspect_signals,
                suspect_cycles=suspect_cycles,
                natural_language_hint=structured_hint,
            )

        # general / unknown → ask LLM but with structured prior
        if not use_llm_for_general:
            self._last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            return LocalizationHint(
                suspect_signals=suspect_signals,
                suspect_cycles=suspect_cycles,
                natural_language_hint=structured_hint,
            )
        user = (
            f"RTL:\n```verilog\n{rtl}\n```\n\n"
            f"Structured divergence report (against reference):\n{structured_hint}\n\n"
            f"Use the above to pinpoint buggy signals and source lines. "
            f"Do not re-derive expectations — the `expected` field is from a known-good reference."
        )
        llm_hint = self._chat(user)
        # Merge: prefer LLM suspect_lines (deterministic ones rarely have them), keep our cycles
        if not llm_hint.suspect_signals:
            llm_hint.suspect_signals = suspect_signals
        if not llm_hint.suspect_cycles:
            llm_hint.suspect_cycles = suspect_cycles
        if not llm_hint.natural_language_hint:
            llm_hint.natural_language_hint = structured_hint
        return llm_hint

    @staticmethod
    def _build_structured_hint(report: "DivergenceReport") -> str:
        return report.summary()

    def from_sim_failure_v2(
        self,
        sim_result: "SimResult",
        rtl: str,
        testbench: str,
        spec: Optional[dict] = None,
        prior_rtl: Optional[str] = None,
    ) -> LocalizationHint:
        """A7: trajectory-conditioned hint chain.

        Pack spec excerpt + current RTL + prior RTL (so model sees what changed)
        + raw structured evidence (vcd_diff / per-output) + failed cases + sim log
        tail. Send to current tier model with bigger budget. Returns same
        LocalizationHint shape as `from_sim_failure` so callers/workflows don't
        need to change.

        Why: default mode is LLM-only with sim log; it can't see (a) what the
        spec actually required, (b) what the prior attempt looked like, so the
        model often re-makes the same mistake. Trajectory mode gives it both.
        """
        self._last_usage = None
        spec_excerpt = ""
        if spec:
            desc = (spec.get("description") or "").strip()
            sig = (spec.get("module_signature") or "").strip()
            spec_excerpt = (
                f"--- Spec (description) ---\n{desc[:1500]}\n\n"
                f"--- Module signature ---\n{sig[:800]}\n\n"
            )

        prior_rtl_block = ""
        if prior_rtl and prior_rtl.strip() and prior_rtl != rtl:
            prior_rtl_block = (
                f"--- Prior attempt (compare to current RTL above to see what "
                f"the last refine changed and whether it helped) ---\n"
                f"```verilog\n{prior_rtl[:2000]}\n```\n\n"
            )

        raw_hint = _build_zero_llm_hint(sim_result.log or "", sim_result.failed_tests)
        raw_evidence = (
            raw_hint.natural_language_hint if raw_hint else ""
        )
        raw_block = (
            f"--- Raw structured evidence (vcd_diff + per-output parser; "
            f"trust these numbers over your own inference) ---\n{raw_evidence}\n\n"
            if raw_evidence else ""
        )

        user = (
            f"{spec_excerpt}"
            f"--- Current RTL (this is what just failed) ---\n"
            f"```verilog\n{rtl}\n```\n\n"
            f"{prior_rtl_block}"
            f"--- Testbench (truncated) ---\n```verilog\n{testbench[:800]}\n```\n\n"
            f"--- Failed cases (up to 10) ---\n{(sim_result.failed_tests or [])[:10]}\n\n"
            f"--- Sim log (last 1500 chars) ---\n{(sim_result.log or '')[-1500:]}\n\n"
            f"{raw_block}"
            f"Diagnose the bug. Be specific about which signal/cycle goes wrong "
            f"and what the smallest fix is. If the prior attempt was on the "
            f"right track but incomplete, say so."
        )
        hint = self._chat(user)
        if raw_hint is not None:
            # Merge: keep LLM's natural language, but preserve raw evidence
            # signals/cycles so downstream consumers see both.
            merged_sig = list(dict.fromkeys(
                (hint.suspect_signals or []) + raw_hint.suspect_signals))
            hint.suspect_signals = merged_sig
            merged_cyc = sorted(set(
                (hint.suspect_cycles or []) + raw_hint.suspect_cycles))
            hint.suspect_cycles = merged_cyc
        return hint

    def from_sim_failure(
        self,
        sim_result: "SimResult",
        rtl: str,
        testbench: str,
        prefer_zero_llm: Optional[bool] = None,
        hybrid: Optional[bool] = None,
    ) -> LocalizationHint:
        # Three modes:
        # - default: LLM-only (baseline)
        # - prefer_zero_llm=True: zero-LLM raw structured (skip LLM entirely)
        # - hybrid=True: LLM-translated summary + raw structured evidence
        #   appended verbatim, so worker can pull precise cycle/expected/got
        #   when its self-attention prefers numbers over prose.
        # Env vars give experiment-mode toggles without call-site changes:
        #   RTLSTRATEGIST_PREFER_ZERO_LLM=1, RTLSTRATEGIST_HINT_HYBRID=1 (hybrid takes precedence)
        import os as _os
        self._last_usage = None
        if hybrid is None:
            hybrid = bool(int(_os.getenv("RTLSTRATEGIST_HINT_HYBRID", "0")))
        if prefer_zero_llm is None:
            prefer_zero_llm = bool(int(_os.getenv("RTLSTRATEGIST_PREFER_ZERO_LLM", "0")))
        log = sim_result.log or ""
        if hybrid:
            user = (
                f"RTL:\n```verilog\n{rtl}\n```\n\n"
                f"Testbench:\n```verilog\n{testbench}\n```\n\n"
                f"Failed cases: {sim_result.failed_tests}\n"
                f"Sim log (truncated):\n{log[-2000:]}\n"
            )
            llm_hint = self._chat(user)
            raw_hint = _build_zero_llm_hint(log, sim_result.failed_tests)
            if raw_hint is not None:
                llm_hint.natural_language_hint = (
                    (llm_hint.natural_language_hint or "")
                    + "\n\n--- Raw structured evidence (verbatim, from runtime "
                    "vcd_diff + per-output parser; trust these numbers over the "
                    "summary above) ---\n"
                    + raw_hint.natural_language_hint
                )
                merged_sig = list(dict.fromkeys(
                    (llm_hint.suspect_signals or []) + raw_hint.suspect_signals))
                llm_hint.suspect_signals = merged_sig
                merged_cyc = sorted(set(
                    (llm_hint.suspect_cycles or []) + raw_hint.suspect_cycles))
                llm_hint.suspect_cycles = merged_cyc
            return llm_hint
        if prefer_zero_llm:
            fast = _build_zero_llm_hint(log, sim_result.failed_tests)
            if fast is not None:
                self._last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
                return fast
        user = (
            f"RTL:\n```verilog\n{rtl}\n```\n\n"
            f"Testbench:\n```verilog\n{testbench}\n```\n\n"
            f"Failed cases: {sim_result.failed_tests}\n"
            f"Sim log (truncated):\n{log[-2000:]}\n"
        )
        return self._chat(user)

    def _chat(self, user_content: str) -> LocalizationHint:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        request = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            timeout=_httpx_timeout(),
            **_aux_worker_generation_kwargs(
                self.base_url, self.api_key, self.model, messages, self.max_tokens,
            ),
        )
        seed = current_generation_seed()
        if seed is not None:
            request["seed"] = seed
        is_local = _is_loopback_base_url(self.base_url)
        resp = guarded_call(
            lambda: self.client.chat.completions.create(**request),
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
            raise RuntimeError("waveform_localizer model returned empty choices")
        return _parse_hint(getattr(getattr(choices[0], "message", None), "content", None) or "")
