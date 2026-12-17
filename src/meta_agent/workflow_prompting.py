"""Family-specific prompt contracts for StrategySketch-conditioned workflows."""
from __future__ import annotations

import os

from src.meta_agent.strategy_sketch import WORKFLOW_FAMILIES, StrategySketch, normalize_strategy_sketch


FAMILY_PROMPT_CONTRACTS: dict[str, dict[str, str]] = {
    "boolean_truth_table": {
        "semantic_object": "truth table, minterms, and Boolean equations",
        "designer": "derive input rows or equations before writing RTL",
        "evidence": "failing input row, expected value, got value",
        "repair": "repair Boolean equation or case condition",
    },
    "datapath_arithmetic": {
        "semantic_object": "width/sign policy, overflow, saturation, and bit slicing",
        "designer": "state signedness, width extension, truncation, and boundary cases",
        "evidence": "arithmetic case class, operands, expected value, got value",
        "repair": "repair width/sign extension, saturation, or slice expression",
    },
    "cycle_timing_sequential": {
        "semantic_object": "reset value, recurrence, pulse width, and next-cycle semantics",
        "designer": "separate current-cycle values from next-cycle updates",
        "evidence": "first failing cycle, signal, expected value, got value",
        "repair": "repair reset, enable, pulse, or nonblocking update order",
    },
    "fsm_state_table": {
        "semantic_object": "state table, transition table, output table, and reset state",
        "designer": "derive states, reset state, transitions, and output timing",
        "evidence": "state/input/expected-next/got-next or output timing mismatch",
        "repair": "repair transition condition, output equation, or reset state",
    },
    "protocol_transaction": {
        "semantic_object": "transaction phases, handshake invariants, and hold rules",
        "designer": "derive phase model, valid-ready rules, and transaction scenarios",
        "evidence": "violated phase, handshake invariant, hold rule, or request/grant rule",
        "repair": "repair phase transition, backpressure hold, or grant/update rule",
    },
    "storage_pointer": {
        "semantic_object": "storage layout, read/write latency, pointers, and data hold",
        "designer": "derive pointer update order, full/empty behavior, and read latency",
        "evidence": "pointer/address/data-hold mismatch or read-during-write case",
        "repair": "repair pointer update, full/empty condition, latency, or data hold",
    },
    "recurrence_cellular": {
        "semantic_object": "recurrence equation, taps, boundary rules, and parallel update",
        "designer": "derive recurrence/tap equations and bit-index update semantics",
        "evidence": "bit index, cycle, expected recurrence value, got value",
        "repair": "repair tap selection, boundary condition, or parallel update equation",
    },
}


def family_contract(family: str) -> dict[str, str]:
    if family not in WORKFLOW_FAMILIES:
        family = "boolean_truth_table"
    return FAMILY_PROMPT_CONTRACTS[family]


def _scaffold_enabled() -> bool:
    return os.getenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", "0").strip().lower() in {"1", "true", "yes", "on"}


def _subfamily_markers(sketch: StrategySketch) -> str:
    bits = [
        sketch.workflow_family,
        sketch.internal_markers,
        sketch.task_profile.design_type,
        " ".join(sketch.task_profile.complexity_drivers),
        " ".join(sketch.task_profile.risk_tags),
    ]
    return " ".join(bits).lower()


def constrained_family_scaffold(sketch: StrategySketch | dict | None) -> str:
    """Return optional workflow-family constraints for the Realizer prompt."""
    c = normalize_strategy_sketch(sketch)
    text = _subfamily_markers(c)
    if c.workflow_family == "datapath_arithmetic" and any(
        k in text for k in ("float", "fp16", "fp32", "nan", "inf", "mantissa", "exponent", "underflow")
    ):
        return (
            "Constrained family scaffold: floating-point/special datapath.\n"
            "- Preserve this stage order: unpack -> special-case guard -> core datapath -> normalize -> pack.\n"
            "- Make every intermediate width explicit before writing RTL.\n"
            "- Encode only the special cases requested by the spec: zero/denormal, Inf/NaN, overflow, underflow.\n"
            "- Do not add unrequested IEEE-754 behavior such as rounding modes, subnormal payloads, or NaN payload propagation.\n"
            "- Repair locally within the failing stage; do not rewrite unrelated stages after simulation feedback."
        )
    if c.workflow_family == "protocol_transaction" and any(
        k in text for k in ("i2c", "open-drain", "open drain", "sda", "scl", "ack", "start", "stop")
    ):
        return (
            "Constrained family scaffold: open-drain serial protocol.\n"
            "- Use an explicit phase FSM: IDLE -> START -> SEND_ADDR -> ADDR_ACK -> SEND_DATA -> DATA_ACK -> STOP -> DONE.\n"
            "- Model open-drain outputs through *_oe signals only; never drive a released line high.\n"
            "- Define ack sampling at one named phase/cycle and keep busy/done/ack_error mutually consistent.\n"
            "- Keep phase counter and bit counter updates in one sequential block with reset defaults.\n"
            "- Repair locally within the violated phase; do not rewrite the whole controller after trace feedback."
        )
    if c.workflow_family == "fsm_state_table":
        return (
            "Constrained family scaffold: reset-safe Mealy FSM.\n"
            "- Derive the state/output table first; for Mealy outputs, drive outputs combinationally from current state and inputs.\n"
            "- If one-hot encoding is requested, use explicit one-hot localparams and reset to exactly one active bit.\n"
            "- Make reset behavior deterministic from time zero when the benchmark samples reset edges: initialize the state register to the reset state when legal, and also assign it in the async/sync reset branch.\n"
            "- Include a default invalid-state recovery to the reset state; do not let X/illegal one-hot states leak into public outputs.\n"
            "- Repair only the reset state, transition table, or output table cell identified by simulation feedback."
        )
    return ""


def compile_family_prompt(sketch: StrategySketch | dict | None, evidence_state: dict | None = None) -> str:
    """Render concise binding instructions for the selected RTL workflow family."""
    c = normalize_strategy_sketch(sketch)
    contract = family_contract(c.workflow_family)
    evidence_state = evidence_state if isinstance(evidence_state, dict) else {}
    lines = [
        f"RTL workflow family: {c.workflow_family}",
        f"Semantic object: {contract['semantic_object']}",
        f"Designer prompt focus: {contract['designer']}",
        f"Evidence schema: {contract['evidence']}",
        f"Repair target: {contract['repair']}",
        "Interface contract: preserve top module, all ports, widths, and reset policy.",
    ]
    if evidence_state.get("failure_signature"):
        lines.append(f"Current failure signature: {evidence_state['failure_signature']}")
    if evidence_state.get("failure_signature_history"):
        lines.append(
            "Recent failure signatures: "
            + ", ".join(str(x) for x in evidence_state["failure_signature_history"])[:120]
        )
    if evidence_state.get("candidate_feedback"):
        lines.append(f"Candidate feedback: {evidence_state['candidate_feedback']}")
    if evidence_state.get("do_not_repeat"):
        lines.append(f"Do not repeat: {evidence_state['do_not_repeat']}")
    task_rules = [
        str(x).strip()
        for x in (evidence_state.get("task_rules") or [])
        if str(x).strip()
    ][:8]
    if task_rules:
        sources = [
            str(x).strip()
            for x in (evidence_state.get("task_rule_sources") or [])
            if str(x).strip()
        ][:6]
        header = "Runtime task-specific rules"
        if sources:
            header += " from " + ", ".join(sources)
        lines.append(header + ":")
        lines.extend(f"- {rule}" for rule in task_rules)
    if c.strategy.use_formal:
        lines.append("Use SVA/formal only after interface and simulation evidence justify it.")
    if c.strategy.use_localizer:
        lines.append("Use waveform localization for partial simulation failures.")
    if _scaffold_enabled():
        scaffold = constrained_family_scaffold(c)
        if scaffold:
            lines.append(scaffold)
    return "\n".join(lines)


def compile_designer_plan(sketch: StrategySketch | dict | None) -> str:
    c = normalize_strategy_sketch(sketch)
    contract = family_contract(c.workflow_family)
    checks = ", ".join(c.strategy.required_checks + c.strategy.optional_checks)
    risks = ", ".join(c.task_profile.risk_tags) or "none"
    text = (
        f"Follow workflow family {c.workflow_family}. "
        f"First reason over {contract['semantic_object']}. "
        f"Semantic risk focus: {risks}. "
        f"Preserve the exact module interface. "
        f"Prioritize checks: {checks or 'simulation'}. "
        f"Repair target if feedback appears: {contract['repair']}."
    )
    if _scaffold_enabled():
        scaffold = constrained_family_scaffold(c)
        if scaffold:
            text += "\n" + scaffold
    return text
