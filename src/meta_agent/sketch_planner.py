"""Difficulty-trait sketch planner.

The planner emits StrategySketch, not executable workflow code. This keeps the
small model's job narrow: understand task difficulty/traits/risks and choose
resource/tool controls. A stronger Workflow Realizer can then turn the sketch
into Python workflow code.
"""
from __future__ import annotations

import json
import hashlib
import os
import re
import threading
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

from openai import OpenAI

from src.meta_agent.difficulty import resolve as resolve_difficulty
from src.meta_agent.strategy_sketch import (
    COMPLEXITY_DRIVERS, RISK_TAGS,
    StrategySketch,
    infer_workflow_family,
    normalize_strategy_sketch,
    validate_strategy_sketch,
)
from src.types import RTLSpec
from src.utils.operation_ledger import current_operation_ledger, guarded_call


def _is_loopback_url(base_url: str | None) -> bool:
    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _allow_local_planner_retry(base_url: str | None) -> bool:
    flag = os.getenv("RTLSTRATEGIST_ALLOW_LOCAL_LEDGER_RETRY", "0").strip().lower()
    return flag in {"1", "true", "yes", "on"} and _is_loopback_url(base_url)


def structured_json_options(model: str | None, base_url: str | None) -> dict:
    """Return optional JSON/thinking kwargs requested for non-loopback OpenAI-compatible endpoints."""
    del model
    if _is_loopback_url(base_url):
        return {}
    opts: dict = {}
    if os.getenv("RTLSTRATEGIST_JSON_OBJECT_MODE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        opts["response_format"] = {"type": "json_object"}
    if os.getenv("RTLSTRATEGIST_JSON_DISABLE_THINKING", "0").strip().lower() in {"1", "true", "yes", "on"}:
        opts["extra_body"] = {"thinking": {"type": "disabled"}}
    return opts


def _load_json_object(text: str) -> dict:
    def no_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out

    payload = str(text or "").strip()
    if "</think>" in payload:
        payload = payload.rsplit("</think>", 1)[1].strip()
    elif payload.startswith("<think>"):
        payload = payload[len("<think>"):].strip()
    fenced = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", payload, re.DOTALL | re.IGNORECASE)
    if fenced:
        payload = fenced.group(1).strip()
    try:
        value = json.loads(payload, object_pairs_hook=no_duplicates)
    except json.JSONDecodeError:
        start, end = payload.find("{"), payload.rfind("}")
        if start == -1 or end <= start:
            raise
        value = json.loads(payload[start : end + 1], object_pairs_hook=no_duplicates)
    if not isinstance(value, dict):
        raise ValueError("Planner response must be one JSON object")
    return value


def _spec_text(spec: RTLSpec) -> str:
    parts = [
        f"Specification: {spec.get('description') or ''}",
        f"Module interface: {spec.get('module_signature') or ''}",
    ]
    public_tb = spec.get("public_testbench")
    if public_tb is None and bool((spec.get("metadata") or {}).get("testbench_is_public")):
        public_tb = spec.get("testbench")
    parts.append(
        "Public testbench: " + (str(public_tb) if public_tb else "<not provided>")
    )
    return "\n".join(parts)


def bounded_execution_state(state: dict | None) -> dict:
    """Project runtime evidence onto the bounded outer-loop revision interface."""
    source = state if isinstance(state, dict) else {}
    keep = (
        "replan_reason", "current_family", "failure_signature",
        "failure_signature_history", "suggested_family_switch",
        "prev_sim_pass_rate", "prev_failed_tests", "prev_sim_error",
        "candidate_attempt", "candidate_feedback", "do_not_repeat",
        "task_rules", "task_rule_sources", "remaining_budget",
    )
    out = {key: source[key] for key in keep if key in source}
    out["prev_vcd_divergence"] = source.get("prev_vcd_divergence")
    out["prev_workflow_code"] = str(source.get("prev_workflow_code") or "")[:1200]
    out["prev_final_rtl"] = str(source.get("prev_final_rtl") or "")[:1800]
    return out


def _eval_seed(spec: RTLSpec) -> int | None:
    configured = os.getenv("RTLSTRATEGIST_EVAL_SEED")
    if configured is None:
        return None
    digest = hashlib.sha256(
        f"strategy-planner\neval_seed={int(configured)}\n"
        f"task={str(spec.get('task_id') or '')}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _score_from_tier(tier: str) -> int:
    return {"SIMPLE": 2, "STANDARD": 5, "COMPLEX": 8}.get(tier, 5)


def _infer_design_type(text: str) -> str:
    s = text.lower()
    if any(k in s for k in ("axi", "apb", "wishbone", "uart", "spi", "i2c",
                            "handshake", "valid", "ready")):
        return "protocol"
    if any(k in s for k in ("memory", "ram", "rom", "fifo", "queue")):
        return "memory"
    if any(k in s for k in ("pipeline", "multi-stage")):
        return "pipeline"
    if any(k in s for k in ("state machine", "finite state", "fsm")):
        return "fsm"
    if "shift register" in s or "lfsr" in s:
        return "shift_register"
    if any(k in s for k in ("counter", "count up", "count down", "timer")):
        return "counter"
    if any(k in s for k in ("adder", "subtractor", "multiply", "divider",
                            "arithmetic", "alu", "floating point")):
        return "arithmetic"
    if any(k in s for k in ("clk", "clock", "posedge", "negedge", "reset",
                            "flip-flop", "register")):
        return "sequential"
    return "combinational"


def _extract_widths(text: str) -> list[int]:
    vals: list[int] = []
    for hi, lo in re.findall(r"\[(\d+)\s*:\s*(\d+)\]", text):
        try:
            vals.append(abs(int(hi) - int(lo)) + 1)
        except Exception:
            pass
    return vals


def _infer_statefulness(design_type: str) -> str:
    if design_type == "fsm":
        return "fsm"
    if design_type == "memory":
        return "memory"
    if design_type in ("sequential", "counter", "shift_register", "protocol", "pipeline"):
        return "register"
    return "none"


def _infer_interface_type(text: str, design_type: str) -> str:
    s = text.lower()
    if any(k in s for k in ("axi", "apb", "wishbone", "bus")):
        return "bus_protocol"
    if any(k in s for k in ("valid", "ready", "req", "ack", "handshake")):
        return "valid_ready"
    if design_type in ("sequential", "counter", "shift_register", "fsm",
                       "protocol", "memory", "pipeline"):
        return "clocked"
    return "pure_logic"


def heuristic_strategy_sketch(spec: RTLSpec) -> StrategySketch:
    """Deterministic StrategySketch fallback used before learned planner exists."""
    text = _spec_text(spec)
    s = text.lower()
    words = len(text.split())
    tier = resolve_difficulty(spec)
    design_type = _infer_design_type(text)
    statefulness = _infer_statefulness(design_type)
    interface_type = _infer_interface_type(text, design_type)
    widths = _extract_widths(text)

    drivers: list[str] = []
    risks: list[str] = ["signature_mismatch", "testbench_strictness"]

    if words > 150:
        drivers.append("long_spec")
    if len(re.findall(r"\b(input|output|inout)\b", s)) >= 8:
        drivers.append("many_ports")
    if widths and max(widths) >= 16:
        drivers.append("wide_signal")
        risks.append("width_mismatch")
    if design_type in ("sequential", "counter", "shift_register", "fsm",
                       "protocol", "memory", "pipeline"):
        drivers.append("stateful")
        risks.extend(["reset_value", "off_by_one_cycle", "blocking_nonblocking"])
    if any(k in s for k in ("posedge", "negedge", "edge", "cycle", "clock")):
        drivers.append("cycle_timing")
        risks.append("off_by_one_cycle")
    if design_type == "fsm":
        drivers.append("fsm_transitions")
        risks.extend(["state_transition_error", "incomplete_case"])
    if design_type == "protocol":
        drivers.append("protocol_handshake")
        risks.append("handshake_violation")
    if design_type == "memory":
        drivers.append("memory_access")
    if any(k in s for k in ("submodule", "module hierarchy", "integrate",
                            "component")):
        drivers.append("multi_module")
    if design_type == "arithmetic":
        drivers.append("arithmetic_precision")
        risks.append("width_mismatch")
    if any(k in s for k in ("reset", "rst", "areset")):
        risks.extend(["reset_polarity", "reset_value"])
    if any(k in s for k in ("enable", "en ")):
        risks.append("enable_condition_error")
    if any(k in s for k in ("wrap", "overflow", "modulo")):
        risks.append("counter_wraparound")
    if any(k in s for k in ("ambiguous", "unspecified", "any valid")):
        drivers.append("ambiguous_spec")
    if any(k in s for k in ("lfsr", "linear feedback", "cellular automata",
                            "rule 90", "rule90", "rule 110", "rule110",
                            "conway", "game of life", "tap position")):
        drivers.append("cycle_timing")

    drivers = list(dict.fromkeys(drivers))[:6]
    risks = list(dict.fromkeys(risks))[:8]

    if tier == "SIMPLE":
        style = "direct_sim_refine"
        n_cand = 1
        refine = 1
        use_synth = False
        use_planner = False
        use_formal = False
        use_localizer = False
    elif tier == "COMPLEX":
        style = "debug_localize_refine"
        n_cand = 4
        refine = 4
        use_synth = True
        use_planner = design_type in ("fsm", "protocol", "memory", "pipeline") or "multi_module" in drivers
        use_formal = design_type in ("fsm", "protocol")
        use_localizer = True
        if use_planner:
            style = "decompose_integrate"
        elif use_formal:
            style = "formal_guided"
    else:
        style = "sim_refine_synth" if design_type != "combinational" else "direct_sim_refine"
        n_cand = 2
        refine = 2
        use_synth = design_type != "combinational" or "wide_signal" in drivers
        use_planner = False
        use_formal = False
        use_localizer = design_type in ("fsm", "counter", "shift_register")

    score = _score_from_tier(tier)
    if "long_spec" in drivers:
        score += 1
    if design_type in ("fsm", "protocol", "memory", "pipeline"):
        score += 1
    if "wide_signal" in drivers:
        score += 1
    score = max(1, min(10, score))

    sim_u = 0.82
    synth_u = 0.25
    formal_u = 0.08
    local_u = 0.18
    decomp_u = 0.08
    if design_type != "combinational" or "wide_signal" in drivers:
        synth_u += 0.3
    if design_type in ("fsm", "protocol"):
        formal_u += 0.55
        local_u += 0.35
    if design_type in ("memory", "counter", "shift_register", "pipeline"):
        local_u += 0.25
    if design_type in ("protocol", "memory", "pipeline") or "multi_module" in drivers:
        decomp_u += 0.5
    if tier == "COMPLEX":
        synth_u += 0.15
        local_u += 0.15
        decomp_u += 0.15
    if tier == "SIMPLE":
        synth_u -= 0.1
        formal_u -= 0.05
        local_u -= 0.05
        decomp_u -= 0.05
    util = {
        "simulation": max(0.0, min(1.0, sim_u)),
        "synthesis": max(0.0, min(1.0, synth_u)),
        "formal": max(0.0, min(1.0, formal_u)),
        "localization": max(0.0, min(1.0, local_u)),
        "decomposition": max(0.0, min(1.0, decomp_u)),
    }
    required_checks = ["simulation"]
    optional_checks: list[str] = []
    if "width_mismatch" in risks:
        required_checks.append("width")
    if any(r in risks for r in ("reset_polarity", "reset_value")):
        required_checks.append("reset")
    if use_synth:
        optional_checks.append("synthesis")
    if use_formal:
        optional_checks.append("formal")
    if use_localizer:
        optional_checks.append("localization")
    if use_planner:
        optional_checks.append("decomposition")
    if tier == "COMPLEX":
        stop_condition = "all_required_checks_pass"
    elif tier == "SIMPLE":
        stop_condition = "simulation_pass_and_no_syntax_error"
    else:
        stop_condition = "simulation_pass"

    raw = {
        "difficulty": {
            "tier": tier,
            "score": score,
            "confidence": 0.72 if spec.get("metadata", {}).get("difficulty") else 0.58,
        },
        "task_profile": {
            "design_type": design_type,
            "statefulness": statefulness,
            "interface_type": interface_type,
            "complexity_drivers": drivers,
            "risk_tags": risks,
        },
        "verification_utility": util,
        "strategy": {
            "workflow_style": style,
            "num_candidates": n_cand,
            "max_refine_rounds": refine,
            "required_checks": required_checks,
            "optional_checks": optional_checks,
            "stop_condition": stop_condition,
            "use_planner": use_planner,
            "use_simulator": True,
            "use_synthesis": use_synth,
            "use_formal": use_formal,
            "use_localizer": use_localizer,
        },
        "constraints": {
            "must_preserve_ports": True,
            "must_check_reset": any(r in risks for r in ("reset_polarity", "reset_value")),
            "must_check_width": "width_mismatch" in risks,
            "avoid_extra_modules": not use_planner,
        },
        "_internal_markers": " ".join(
            marker for marker in (
                "fp16" if "fp16" in s else "",
                "fp32" if "fp32" in s else "",
                "floating point" if "floating point" in s else "",
                "mantissa" if "mantissa" in s else "",
                "exponent" if "exponent" in s else "",
                "nan" if "nan" in s else "",
                "inf" if "inf" in s else "",
                "i2c" if "i2c" in s else "",
                "open-drain" if ("open-drain" in s or "open drain" in s) else "",
                "sda" if "sda" in s else "",
                "scl" if "scl" in s else "",
                "ack" if "ack" in s else "",
                "start" if "start" in s else "",
                "stop" if "stop" in s else "",
            ) if marker
        )[:240],
    }
    if any(k in s for k in ("lfsr", "linear feedback", "cellular automata",
                            "rule 90", "rule90", "rule 110", "rule110",
                            "conway", "game of life", "tap position",
                            "recurrence")):
        raw["workflow_family"] = "cycle_timing_sequential"
    else:
        raw["workflow_family"] = infer_workflow_family(raw)
    return normalize_strategy_sketch(raw)


_SYSTEM_PROMPT = (
    "You are a compact verification-aware RTL StrategySketch planner. "
    "Infer decisions only from the public task inputs. Return one object "
    "conforming to the supplied StrategySketch response schema. Set the task "
    "profile and one workflow family; identify semantic risks; score the utility "
    "of decomposition, simulation, synthesis, formal checking, and waveform "
    "localization; allocate candidates and repair effort within the supplied "
    "bounds; select permitted tools; and preserve all module, interface, clock, "
    "reset, and protocol constraints. Output JSON only. Do not emit RTL, "
    "WorkflowSpec, free-form rationale, Markdown, or claims based on hidden "
    "tests or reference implementations. Do not write workflow code."
)

_USER_PROMPT = """\
Given this RTL spec, emit a StrategySketch JSON.

Allowed difficulty.tier: SIMPLE, STANDARD, COMPLEX.
Allowed task_profile.design_type: combinational, sequential, counter,
shift_register, fsm, protocol, memory, arithmetic, pipeline, unknown.
Allowed task_profile.statefulness: none, register, fsm, memory.
Allowed task_profile.interface_type: pure_logic, clocked, valid_ready,
bus_protocol.
Allowed top-level workflow_family: boolean_truth_table,
datapath_arithmetic, cycle_timing_sequential, fsm_state_table,
protocol_transaction, storage_pointer.
Allowed strategy.workflow_style: direct, direct_sim_refine, sim_refine_synth,
decompose_integrate, formal_guided, debug_localize_refine.
strategy.required_checks and strategy.optional_checks may include:
simulation, synthesis, formal, localization, decomposition, width, reset.
Allowed strategy.stop_condition: syntax_clean, simulation_pass,
simulation_pass_and_no_syntax_error, all_required_checks_pass, budget_exhausted.
verification_utility fields are 0..1 expected usefulness scores for:
simulation, synthesis, formal, localization, decomposition.

Example showing every required key. Replace values to fit this task:
""" + json.dumps(StrategySketch().to_dict(), ensure_ascii=False, separators=(",", ":")).replace(
    "{", "{{"
).replace("}", "}}") + "\nAllowed complexity_drivers: " + ", ".join(
    sorted(COMPLEXITY_DRIVERS)
) + "\nAllowed risk_tags: " + ", ".join(sorted(RISK_TAGS)) + """
Use 1..10 for difficulty.score, 0..1 for confidence, 1..16 candidates,
and 0..8 repair rounds. Return every key, including boolean tool switches.
Use exactly the keys in the example. Do not add notes or explanations.
Spec:
{spec_text}
"""

ADAPTATION_SYSTEM_PROMPT = (
    "The fixed controller has selected outer-loop replanning. Revise strategy "
    "only where the bounded execution evidence shows that the incumbent workflow "
    "was mis-specified, non-diagnostic, or exhausted. Return one sparse "
    "strategy_delta object conforming to the supplied response schema. Include "
    "only changed fields, preserve interface and tool constraints, and keep all "
    "resource values within their declared bounds. Preserve the incumbent "
    "workflow_family (omit workflow_family from strategy_delta) unless the "
    "execution evidence and specification clearly prove the incumbent "
    "workflow_family misclassified the task's design type; when the incumbent "
    "family already matches the task but tools or repair strategy failed, keep "
    "workflow_family unchanged and instead adjust strategy controls (such as "
    "workflow_style, use_localizer, use_synthesis, use_formal, use_planner, "
    "required_checks, optional_checks, or constraints) while avoiding "
    "previously failed workflow actions. Output JSON only. Do not repeat "
    "unchanged fields; do not select repair, replan, or stop; and do not emit "
    "RTL, WorkflowSpec, or free-form text."
)

ADAPTATION_USER_PROMPT = """\
The fixed controller selected outer-loop replanning. Emit the StrategySketch
field update that should be applied before realizing the replacement workflow.

Spec:
{spec_text}

Incumbent StrategySketch:
{strategy_sketch}

Execution state:
{execution_state}
"""


@dataclass
class SketchPlanner:
    mode: str = "heuristic"  # heuristic | teacher | learned
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.0

    def __post_init__(self) -> None:
        self.client = None
        self.usage_total: dict = {"prompt": 0, "completion": 0, "calls": 0}
        self._usage_lock = threading.Lock()
        if self.mode in ("teacher", "learned"):
            ledger_active = bool(current_operation_ledger() is not None or os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH"))
            self.client = OpenAI(
                base_url=self.base_url or "http://localhost:8000/v1",
                api_key=self.api_key or "EMPTY",
                timeout=float(os.getenv("RTLSTRATEGIST_PLANNER_HTTP_TIMEOUT_SEC", "300")),
                max_retries=0 if ledger_active else 1,
            )

    def _chat_json_validated(self, request: dict, parser):
        """Send a planner JSON request, allowing two teacher-mode schema repair retries."""
        ledger = current_operation_ledger()
        is_local = _is_loopback_url(self.base_url)
        cost_status = "not_applicable_local" if is_local else "estimated_published_rate"
        quota_preflight = "local_model_no_provider_quota" if is_local else "provider_usage_receipt"
        price_source = None if is_local else "published_api_rates"
        allow_local = _allow_local_planner_retry(self.base_url)

        def _call(req: dict) -> str:
            resp = guarded_call(
                lambda: self.client.chat.completions.create(**req),
                provider="openai-compatible",
                model=str(self.model or req.get("model") or ""),
                request=req,
                ledger=ledger,
                cost_status=cost_status,
                quota_preflight=quota_preflight,
                price_source=price_source,
                allow_local_retry=allow_local,
            )
            usage = getattr(resp, "usage", None)
            with self._usage_lock:
                self.usage_total["calls"] += 1
                if usage is None or any(getattr(usage, k, None) is None for k in ("prompt_tokens", "completion_tokens")):
                    self.usage_total["unknown"] = self.usage_total.get("unknown", 0) + 1
                self.usage_total["prompt"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                self.usage_total["completion"] += int(getattr(usage, "completion_tokens", 0) or 0)
            choices = getattr(resp, "choices", None) or []
            if not choices or getattr(choices[0], "finish_reason", None) == "length":
                return ""
            return (getattr(getattr(choices[0], "message", None), "content", "") or "").strip()

        max_attempts = 3 if self.mode == "teacher" else 1
        messages = list(request["messages"])
        for attempt in range(max_attempts):
            req = request if attempt == 0 else {**request, "messages": messages}
            text = _call(req)
            try:
                if not text:
                    raise ValueError("empty or truncated Planner response")
                return parser(text)
            except (ValueError, json.JSONDecodeError) as exc:
                if attempt + 1 >= max_attempts:
                    raise
                messages = [
                    *messages,
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"Schema validation error: {exc}. Fix it and return valid JSON only.",
                    },
                ]

    def plan(self, spec: RTLSpec) -> StrategySketch:
        fallback = heuristic_strategy_sketch(spec)
        if self.mode == "heuristic":
            return fallback
        require_remote = os.getenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "0").lower() in {
            "1", "true", "yes",
        }
        if self.client is None or not self.model:
            if require_remote:
                raise RuntimeError(
                    "SketchPlanner remote inference failed: missing client or model"
                )
            return fallback
        try:
            sys_prompt = _SYSTEM_PROMPT
            if self.mode == "teacher":
                sys_prompt += (
                    " Strictly use ONLY the exact keys shown in the example JSON; "
                    "never add extra keys. Keep required_checks and optional_checks disjoint, "
                    "keep use_simulator true, keep task_profile.complexity_drivers <= 6 items "
                    "and task_profile.risk_tags <= 8 items, and use only the allowed enum values."
                )
            request = dict(
                model=self.model,
                temperature=self.temperature,
                max_tokens=768,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user",
                     "content": _USER_PROMPT.format(spec_text=_spec_text(spec))},
                ],
            )
            seed = _eval_seed(spec)
            if seed is not None:
                request["seed"] = seed
            request.update(structured_json_options(self.model, self.base_url))

            def parse_plan(raw_text: str) -> StrategySketch:
                data = _load_json_object(raw_text)
                validate_strategy_sketch(data)
                sketch = normalize_strategy_sketch(data)
                if sketch.strategy.num_candidates < 1:
                    sketch.strategy.num_candidates = fallback.strategy.num_candidates
                return sketch

            return self._chat_json_validated(request, parse_plan)
        except Exception as exc:
            if require_remote:
                raise RuntimeError(
                    f"SketchPlanner remote inference failed: {type(exc).__name__}: {exc}"
                ) from exc
            return fallback

    def revise(
        self,
        spec: RTLSpec,
        previous_sketch: StrategySketch | dict,
        execution_state: dict,
    ) -> dict:
        """Emit the paper's feedback-conditioned outer-loop strategy delta.

        This method validates the delta. The runner records and applies it
        before invoking the Workflow Realizer.
        """
        from src.train.strategy_data import (
            apply_strategy_delta,
            normalize_adaptation_decision,
        )

        incumbent = normalize_strategy_sketch(previous_sketch)
        state = execution_state if isinstance(execution_state, dict) else {}
        bounded_state = bounded_execution_state(state)

        def heuristic_decision() -> dict:
            trigger = state.get("trigger") if isinstance(state.get("trigger"), dict) else state
            reason = str(trigger.get("reason") or state.get("replan_reason") or "").lower()
            sig = str(trigger.get("failure_signature") or state.get("failure_signature") or "").lower()
            suggested = str(trigger.get("suggested_family_switch") or "").strip()
            allow_family_switch = (
                bool(suggested)
                and suggested != incumbent.workflow_family
                and sig not in ("generic_sim_failure", "sim_fail_no_evidence")
                and "family_mismatch_signal" in reason
            )
            if allow_family_switch:
                raw = {
                    "strategy_delta": {"workflow_family": suggested},
                }
            else:
                new_style = (
                    "debug_localize_refine"
                    if not incumbent.strategy.use_localizer
                    else "sim_refine_synth"
                    if (
                        incumbent.task_profile.design_type != "combinational"
                        and not incumbent.strategy.use_synthesis
                    )
                    else incumbent.strategy.workflow_style
                )
                strat_delta: dict = {
                    "workflow_style": new_style,
                    "use_localizer": True,
                    "max_refine_rounds": max(1, incumbent.strategy.max_refine_rounds),
                }
                if incumbent.task_profile.design_type != "combinational":
                    strat_delta["use_synthesis"] = True
                strat_delta = {k: v for k, v in strat_delta.items() if getattr(incumbent.strategy, k) != v}
                if not strat_delta:
                    raise ValueError("no distinct heuristic repair available")
                raw = {"strategy_delta": {"strategy": strat_delta}}
            decision = normalize_adaptation_decision(raw)
            apply_strategy_delta(incumbent.to_dict(), decision["strategy_delta"])
            return decision

        if self.mode == "heuristic":
            return heuristic_decision()
        require_remote = os.getenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "0").lower() in {
            "1", "true", "yes",
        }
        if self.client is None or not self.model:
            if require_remote:
                raise RuntimeError("SketchPlanner revision failed: missing client or model")
            return heuristic_decision()
        try:
            rev_sys_prompt = ADAPTATION_SYSTEM_PROMPT
            if self.mode == "teacher":
                rev_sys_prompt += (
                    ' Strictly return ONLY a JSON object with a single top-level key "strategy_delta", '
                    'e.g. {"strategy_delta":{"strategy":{"workflow_style":"debug_localize_refine",'
                    '"use_localizer":true,"use_synthesis":true}}}. '
                    'Keep the incumbent workflow_family unchanged (omit "workflow_family") whenever it fits '
                    'the specification; only switch workflow_family if execution evidence proves the '
                    'incumbent family misclassified the task (never switch sequential/FSM/arithmetic '
                    'designs to boolean_truth_table or non-bus counter/shift/FSM/arithmetic designs '
                    'to protocol_transaction). Keep strategy.max_refine_rounds >= 1 within '
                    'remaining_budget (or omit max_refine_rounds). '
                    'Never omit "strategy_delta", never add extra top-level keys (such as "rationale"), '
                    "keep required_checks and optional_checks disjoint, keep use_simulator true, "
                    "and use only allowed enum values and keys present in Incumbent StrategySketch."
                )
            request = dict(
                model=self.model,
                temperature=self.temperature,
                max_tokens=768,
                messages=[
                    {"role": "system", "content": rev_sys_prompt},
                    {
                        "role": "user",
                        "content": ADAPTATION_USER_PROMPT.format(
                            spec_text=_spec_text(spec),
                            strategy_sketch=json.dumps(
                                incumbent.to_dict(), ensure_ascii=False, default=str,
                            )[:3500],
                            execution_state=json.dumps(
                                bounded_state, ensure_ascii=False, default=str,
                            )[:5000],
                        ),
                    },
                ],
            )
            seed = _eval_seed(spec)
            if seed is not None:
                request["seed"] = seed
            request.update(structured_json_options(self.model, self.base_url))

            def parse_revision(raw_text: str) -> dict:
                decision = normalize_adaptation_decision(_load_json_object(raw_text), strict=True)
                apply_strategy_delta(incumbent.to_dict(), decision["strategy_delta"])
                return decision

            return self._chat_json_validated(request, parse_revision)
        except Exception as exc:
            if require_remote:
                raise RuntimeError(
                    f"SketchPlanner revision failed: {type(exc).__name__}: {exc}"
                ) from exc
            return heuristic_decision()
