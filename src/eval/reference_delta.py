"""Reference-guided repair diagnostics for official-golden failures."""
from __future__ import annotations

import re
from typing import Any


_MISMATCH_RE = re.compile(r"Mismatches:\s*(\d+)\s+in\s+(\d+)", re.IGNORECASE)


def _has_rounding(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ("round", "guard", "sticky"))


def _has_zero_special_case(text: str) -> bool:
    return bool(re.search(r"\[\s*14\s*:\s*10\s*\].*?5'b0+|exponent_\w+\s*==\s*0", text, re.DOTALL))


def _signal_names(trace_report: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for item in trace_report.get("fail_outputs") or []:
        sig = item.get("signal")
        if isinstance(sig, str) and sig:
            out.append(sig)
    for sig in trace_report.get("suspect_signals") or []:
        if isinstance(sig, str) and sig:
            out.append(sig)
    return list(dict.fromkeys(out))


def _mismatch_signature(trace_report: dict[str, Any]) -> str:
    signals = _signal_names(trace_report)
    signal = signals[0] if signals else "output"
    mismatches = trace_report.get("total_mismatches")
    if mismatches is None:
        for s in trace_report.get("failed_tests") or []:
            m = _MISMATCH_RE.search(str(s))
            if m:
                mismatches = int(m.group(1))
                break
    if mismatches is not None:
        return f"{signal}:mismatch_count={mismatches}"
    return f"{signal}:official_mismatch"


def build_reference_delta_diagnosis(
    candidate_rtl: str,
    reference_rtl: str | None,
    trace_report: dict[str, Any] | None,
) -> dict[str, Any]:
    """Use trace and reference differences to identify repair targets and constraints."""
    trace = trace_report or {}
    reference = reference_rtl or ""
    candidate = candidate_rtl or ""
    candidate_only: list[str] = []
    reference_semantics: list[str] = []
    must_change: list[str] = []
    must_not_change: list[str] = [
        "Do not rewrite unrelated modules or change the public module interface.",
        "Do not add behavior that is absent from the official reference RTL.",
    ]

    if _has_rounding(candidate) and not _has_rounding(reference):
        candidate_only.append("Candidate contains rounding/guard/sticky logic that is not present in the reference RTL.")
        must_change.append("Remove or neutralize candidate-only rounding behavior unless the reference RTL requires it.")
        must_not_change.append("Do not add IEEE rounding, subnormal, NaN payload, or other semantic extensions unless reference RTL implements them.")
    if _has_zero_special_case(reference):
        reference_semantics.append("Reference RTL has an explicit zero/denormal special-case path.")
        if not _has_zero_special_case(candidate):
            must_change.append("Add the reference zero/denormal special-case behavior.")
    if "module RefModule" in reference:
        reference_semantics.append("Official golden behavior is defined by RefModule; match its simplified semantics exactly.")
    elif reference:
        reference_semantics.append("Official golden behavior is defined by the provided reference RTL; match it exactly.")

    signals = _signal_names(trace)
    snippets = []
    for block in trace.get("suspect_blocks") or []:
        snippet = block.get("code_snippet")
        if isinstance(snippet, str) and snippet.strip():
            snippets.append(snippet.strip()[:500])

    edit_targets = signals[:]
    for snippet in snippets:
        for name in ("result", "out", "norm", "mant", "exp", "state", "next"):
            if name in snippet and name not in edit_targets:
                edit_targets.append(name)

    return {
        "failure_signature": _mismatch_signature(trace),
        "candidate_behavior": candidate_only or ["Candidate differs from official golden behavior according to the trace report."],
        "candidate_only_semantics": candidate_only,
        "reference_behavior": reference_semantics or ["Use the official trace and reference RTL as the only semantic authority."],
        "reference_semantics": reference_semantics,
        "likely_root_cause": (
            "Candidate semantic drift from the official reference, not just a formatting or interface issue."
            if candidate_only or reference_semantics else
            "Official trace indicates a functional mismatch; patch only the suspect driver cone."
        ),
        "edit_targets": edit_targets or ["suspect output driver"],
        "must_change": must_change or ["Patch the smallest RTL block needed to change the failing official output behavior."],
        "must_not_change": must_not_change,
        "suspect_blocks": snippets[:5],
    }


def official_repair_improved(before: dict[str, Any] | None, after: dict[str, Any] | None) -> tuple[bool, str]:
    """Return whether a repair should be accepted into the candidate set."""
    b = before or {}
    a = after or {}
    if bool(a.get("passed")):
        return True, "official_pass"
    b_err = bool(b.get("error_msg"))
    a_err = bool(a.get("error_msg"))
    if b_err and not a_err:
        return True, "compile_error_fixed"
    try:
        b_rate = float(b.get("pass_rate", 0.0) or 0.0)
        a_rate = float(a.get("pass_rate", 0.0) or 0.0)
    except Exception:
        b_rate = a_rate = 0.0
    if a_rate > b_rate:
        return True, "official_pass_rate_improved"
    return False, "no_official_improvement"
