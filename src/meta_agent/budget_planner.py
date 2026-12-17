"""BudgetPlanner — per-spec complexity classification and workflow budget cap.

Heuristic fallback plus optional OpenAI-compatible complexity classifier producing
SpecBudget (max_workflow_calls, wall_timeout_sec).

Used by scripts/eval_run.py when --enable-budget is set; runtime enforces
max_workflow_calls via a facade-side counter that raises BudgetExceeded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from openai import OpenAI

from src.types import RTLSpec


class ComplexityLevel(Enum):
    SIMPLE = "SIMPLE"
    STANDARD = "STANDARD"
    COMPLEX = "COMPLEX"


@dataclass
class SpecBudget:
    complexity: ComplexityLevel
    max_workflow_calls: int
    wall_timeout_sec: int
    design_type: str = "combinational"
    reasoning: str = ""


_BUDGET_TABLE = {
    ComplexityLevel.SIMPLE:   (80,  240),
    ComplexityLevel.STANDARD: (150, 450),
    ComplexityLevel.COMPLEX:  (300, 1200),
}


_SYSTEM_PROMPT = "You are an RTL hardware design complexity classifier."

_USER_PROMPT = """\
Classify the following RTL specification as SIMPLE, STANDARD, or COMPLEX,
and infer its design type.

━━━ Classification rules (use as primary guidance) ━━━

SIMPLE — word count < 80 AND no COMPLEX keywords present.
  This covers ALL short/trivial designs regardless of phrasing, including:
  - Constant output (always drives 0, always outputs LOW/HIGH, always outputs a constant)
  - Single gate or wire-through (AND, OR, NOT, XOR, buffer, pass-through)
  - Simple MUX, decoder, encoder, adder, subtractor, comparator
  - Single D flip-flop or latch with straightforward behavior
  Examples: "output zero", "output one", "wire out = in", "2-to-1 mux", "D flip-flop".
  Rule: if word count < 80 and the design is clearly a single-operation or constant-output
  module, classify as SIMPLE — even if no specific hardware keyword appears.

COMPLEX — word count > 150, OR spec contains any of these keywords:
  pipeline, multi-stage, fsm, finite state, state machine, arbitration, arbiter,
  cache, fifo, queue, handshake, axi, apb, uart, spi, i2c, ps2, wishbone,
  memory controller, floating point, round robin, weighted, scoreboard,
  multi-cycle, lfsr, linear feedback, sequence detector, gray code, bcd,
  branch predictor, gshare, lemmings, saturating counter, pattern history,
  one-hot (when describing FSM encoding), fancy timer
  → Typical examples: AXI bus controller, pipelined ALU, complex FSM.

STANDARD — everything else (multi-output combinational, counters, shift registers,
  simple sequential circuits that don't meet SIMPLE or COMPLEX criteria).

━━━ Semantic override rules (your judgment takes priority) ━━━
- A spec < 80 words that only outputs a fixed constant or passes a signal through → SIMPLE
- Short spec but involves multi-signal FSM outputs or interleaved state behavior → COMPLEX
- Spec contains "fsm" but describes only 2–3 states with trivial outputs → STANDARD
- LFSR alone (simple feedback shift register, no surrounding logic) → STANDARD
- LFSR combined with complex enable logic or output processing → COMPLEX
- If unsure between STANDARD and COMPLEX for any FSM → prefer COMPLEX (safer)
- A design whose primary challenge is precise cycle-accurate timing → COMPLEX

━━━ Design type inference ━━━
design_type must be one of: "FSM", "pipeline", "counter", "shift_register",
"sequential", "combinational"

<input_spec>
{input_spec}
</input_spec>

Output ONLY valid JSON (no markdown, no extra text):
{{"complexity": "SIMPLE|STANDARD|COMPLEX", "design_type": "...", "reasoning": "<1-2 concise sentences>"}}"""


_SIMPLE_KEYWORDS = {
    "mux", "multiplexer", "selector", "decoder", "encoder",
    "adder", "subtractor", "comparator", "inverter", "buffer",
    "one-hot", "priority encoder", "magnitude",
    "and gate", "or gate", "nor gate", "nand gate", "xor gate", "xnor gate",
    "not gate", "xor", "xnor", "nand", "nor",
    "wire", "always outputs", "always drive", "always low", "always high", "constant",
    "flip-flop", "d flip-flop", "latch",
}

_COMPLEX_KEYWORDS = {
    "pipeline", "multi-stage", "arbitration", "arbiter", "cache",
    "fifo", "queue", "state machine", "fsm", "finite state",
    "handshake", "wishbone", "axi", "apb", "uart", "spi", "i2c",
    "memory controller", "barrel shifter", "floating point",
    "round robin", "weighted", "scoreboard", "multi-cycle",
    "lfsr", "linear feedback", "sequence detector", "gray code", "bcd",
    "galois", "fibonacci",
    "branch predictor", "gshare", "tournament", "speculative",
    "lemmings", "ps2", "onehot", "one-hot", "fancytimer", "fancy timer",
    "pattern history", "saturating counter", "history register",
}

_TINY_WORD_THRESHOLD = 20


def _infer_design_type(spec: str) -> str:
    s = spec.lower()
    if any(kw in s for kw in ["state machine", "fsm", "finite state"]):
        return "FSM"
    if any(kw in s for kw in ["pipeline", " stage "]):
        return "pipeline"
    if any(kw in s for kw in ["counter", "count up", "count down"]):
        return "counter"
    if "shift register" in s:
        return "shift_register"
    if any(kw in s for kw in ["clk", "clock", "flip-flop", "register"]):
        return "sequential"
    return "combinational"


def _spec_text(spec: RTLSpec) -> str:
    desc = spec.get("description") or ""
    sig = spec.get("module_signature") or ""
    return f"{desc}\n\n{sig}"


def heuristic_complexity(text: str) -> ComplexityLevel:
    """Offline complexity heuristic using word count and keyword signals (shared with difficulty.resolve)."""
    s = text.lower()
    word_count = len(text.split())
    if word_count > 150 or any(kw in s for kw in _COMPLEX_KEYWORDS):
        return ComplexityLevel.COMPLEX
    if word_count < _TINY_WORD_THRESHOLD or (
        word_count < 80 and any(kw in s for kw in _SIMPLE_KEYWORDS)
    ):
        return ComplexityLevel.SIMPLE
    return ComplexityLevel.STANDARD


class BudgetPlanner:
    """Classify spec complexity (LLM with heuristic fallback) → SpecBudget."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        timeout_sec: float = 30.0,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(
            base_url=base_url, api_key=api_key,
            timeout=timeout_sec, max_retries=0,
        )
        self.usage_total: dict = {"prompt": 0, "completion": 0, "calls": 0}

    def classify(self, spec: RTLSpec) -> SpecBudget:
        text = _spec_text(spec)
        result = self._classify_with_llm(text)
        if result is None:
            result = self._classify_heuristic(text)
        return result

    def _classify_with_llm(self, text: str) -> Optional[SpecBudget]:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=256,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",
                     "content": _USER_PROMPT.format(input_spec=text[:1500])},
                ],
            )
            u = getattr(resp, "usage", None)
            if u is not None:
                self.usage_total["prompt"] += int(getattr(u, "prompt_tokens", 0) or 0)
                self.usage_total["completion"] += int(getattr(u, "completion_tokens", 0) or 0)
                self.usage_total["calls"] += 1
            content = (resp.choices[0].message.content or "").strip()
            if content.startswith("```"):
                lines = content.splitlines()
                content = "\n".join(
                    ln for ln in lines if not ln.startswith("```")
                ).strip()
            data = json.loads(content)
            if not isinstance(data, dict):
                return None
        except Exception:
            return None

        cs = str(data.get("complexity", "STANDARD")).upper()
        if cs not in ComplexityLevel.__members__:
            cs = "STANDARD"
        complexity = ComplexityLevel[cs]
        design_type = data.get("design_type") or _infer_design_type(text)
        reasoning = data.get("reasoning", "")[:200]
        max_calls, wall = _BUDGET_TABLE[complexity]
        return SpecBudget(
            complexity=complexity,
            max_workflow_calls=max_calls,
            wall_timeout_sec=wall,
            design_type=design_type,
            reasoning=f"llm: {reasoning}",
        )

    def _classify_heuristic(self, text: str) -> SpecBudget:
        complexity = heuristic_complexity(text)
        design_type = _infer_design_type(text)
        max_calls, wall = _BUDGET_TABLE[complexity]
        return SpecBudget(
            complexity=complexity,
            max_workflow_calls=max_calls,
            wall_timeout_sec=wall,
            design_type=design_type,
            reasoning=f"heuristic: words={len(text.split())}",
        )
