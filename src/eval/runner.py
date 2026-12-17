"""EvalRunner: end-to-end benchmark evaluation (WorkflowGenerator -> Runtime -> RewardComputer).

Writes ``results/<run_name>.json`` with per-spec reward breakdowns and pass@k summaries.
"""
from __future__ import annotations

import copy
import json
import hashlib
import math
import os
import re
import shutil
import signal
import tempfile
import threading
import time
from contextlib import nullcontext
from contextvars import ContextVar, copy_context
from concurrent.futures import ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as _FuturesTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from src.eval.artifact_integrity import task_digest, task_directory_name

from src.utils.subprocess_utils import safe_cleanup_tempdir
from src.eval.trace_logger import TraceLogger
from src.eval.paper_models import validate_paper_models
from src.eval.public_testbench import (
    PUBLIC_TESTBENCH_HANDLE,
    PublicCVDPTestbench,
    PublicVerilogTestbench,
    PublishedTestbench,
)
from src.eval.official_aux import (
    AuxTBGenerator,
    AuxSVAGenerator,
    GoldenTBManager,
    VerificationVerdict,
    _sanitize_single_line_module_header,
    build_official_trace_report,
    format_contract_module_signature,
    parse_module_contract,
    rank_candidates_official_first,
    run_cvdp_harness,
)
from src.eval.reference_delta import (
    build_reference_delta_diagnosis,
    official_repair_improved,
)
from src.eval.sea import (
    RASE_REPORTING_FAMILIES,
    public_execution_receipt,
    aggregate_coverage,
    evidence_events_from_candidate,
    SEMANTIC_RISKS,
    observed_risk_vector,
    public_task_risk_profile,
    rase_at_1m,
    rase_components,
    risk_targeted_revision,
    revision_target_vector,
    score_candidate,
)
from src.eval.live_events import LiveEventWriter
from src.eval.rtl_gate import gate_rtl_interface, write_gate
from src.eval.sealed_judge import run_sealed_cvdp_judge, run_sealed_official_judge
from src.meta_agent.difficulty import resolve as resolve_difficulty
from src.meta_agent.sketch_planner import bounded_execution_state
from src.meta_agent.strategy_sketch import StrategySketch, normalize_strategy_sketch
from src.meta_agent.workflow_types import WorkflowGenerator
from src.train.strategy_data import apply_strategy_delta
from src.reward.computer import RewardComputer
from src.types import RTLSpec, WorkflowResult
from src.utils.pricing import cost_usd as _cost_usd, price_status as _price_status
from src.utils.operation_ledger import OperationLedger, current_operation_ledger
from src.workers.simulator import SimulatorAgent
from src.workers.designer import candidate_http_deadline
from src.workflow_runtime.runtime import WorkflowRuntime, simulation_input_hashes
from src.workflow_runtime.sandbox import SandboxError, dry_run_with_mock


@dataclass
class EvalConfig:
    pass_k: tuple[int, ...] = (1,)
    n_candidates: int = 1
    timeout_sec: int = 600
    reasoning_budget: int = 4096
    budget_planner: object = None  # Optional[BudgetPlanner]; None = no per-spec cap
    tier_escalate: bool = False  # retry once with next-higher tier on failure
    tier_escalate_threshold: float = 0.5  # reward.total below this → upgrade & retry
    tier_escalate_max_steps: int = 1  # how many tier-upgrade steps allowed (1 = one bump)
    early_stop_on_pass: bool = False  # break candidate loop once one passes (saves wall on n>1)
    # Per-tier candidate budget. None -> use n_candidates for every tier.
    # Maps tier name (SIMPLE/STANDARD/COMPLEX) -> n. Unspecified tier falls to n_candidates.
    n_candidates_by_tier: Optional[dict] = None
    candidate_budget_cap: Optional[int] = None
    run_identity: str | None = None
    experiment_identity: str | None = None
    preserve_strategy_resources: bool = False
    # Online re-planning: on EDA failure (sim<1.0) feed execution state back to the
    # workflow generator to regenerate a corrected workflow, IN-PLACE upgrading that candidate's
    # result (keeps standard pass@k=any(successes), i.e. run-level pass@1 is true
    # as soon as any candidate reaches sim>=1.0.
    online_replan: bool = False
    replan_max_rounds: int = 1
    strategy_planner: object = None  # Optional[SketchPlanner]
    strategy_fields: str = "full"  # full | difficulty_only | traits_only | resource_only
    use_official_aux_verifier: bool = True
    official_simulator: str = "verilator"
    aux_simulator: str = "iverilog"
    aux_timeout_sec: int = 60
    official_timeout_sec: int = 120
    official_repair_top_k: int = 0
    official_repair_rounds: int = 1
    run_aux_formal: bool = False
    aux_formal_depth: int = 20
    aux_formal_timeout_sec: int = 120
    oracle_isolation: bool = False
    golden_tb_feedback: bool = True
    # Enforce the evaluation protocol used in the paper.
    paper_protocol: bool = False
    paper_ablation: str = "none"
    published_testbench_dir: Optional[Path] = field(default=None, kw_only=True)
    paper_model_profile: str = field(default="same-backbone", kw_only=True)
    capture_public_replan_state: bool = field(default=False, kw_only=True)
    replay_public_replan_state: Optional[dict] = field(default=None, kw_only=True)
    min_refine_rounds: int = field(default=0, kw_only=True)
    zero_budget_replan_rounds: int = field(default=0, kw_only=True)
    max_workflow_calls: Optional[int] = None
    replan_feedback_mode: str = "evidence"  # evidence | blind


_TIER_ORDER = ["SIMPLE", "STANDARD", "COMPLEX"]
_DEFAULT_N_CANDIDATES_BY_TIER = {"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4}
_DEFAULT_MIN_REFINE_BY_TIER = {"STANDARD": 2, "COMPLEX": 3}
_COMPLEX_HIGH_RISK_CANDIDATES = 6
_COMPLEX_HIGH_RISK_REFINE = 4
_RASE_REPORTING_FAMILY_ALIASES = {
    "boolean": "boolean_truth_table",
    "boolean_truth_table": "boolean_truth_table",
    "arithmetic": "datapath_arithmetic",
    "datapath": "datapath_arithmetic",
    "datapath_arithmetic": "datapath_arithmetic",
    "sequential": "cycle_timing_sequential",
    "cycle_timing_sequential": "cycle_timing_sequential",
    "fsm": "fsm_state_table",
    "fsm_state_table": "fsm_state_table",
    "protocol": "protocol_transaction",
    "protocol_transaction": "protocol_transaction",
    "storage": "storage_pointer",
    "storage_pointer": "storage_pointer",
    "recurrence": "cycle_timing_sequential",
    "recurrence_cellular": "cycle_timing_sequential",
}
_FAMILY_ALT_ORDER: dict[str, list[str]] = {
    "protocol_handshake": ["protocol_transaction", "fsm_state_table", "cycle_timing_sequential", "storage_pointer"],
    "storage_pointer": ["storage_pointer", "cycle_timing_sequential", "datapath_arithmetic", "protocol_transaction"],
    "fsm_transition": ["fsm_state_table", "storage_pointer", "protocol_transaction", "cycle_timing_sequential"],
    "recurrence_cellular": ["recurrence_cellular", "datapath_arithmetic", "boolean_truth_table", "protocol_transaction"],
    "datapath_arithmetic": ["datapath_arithmetic", "boolean_truth_table", "cycle_timing_sequential", "storage_pointer"],
    "cycle_timing": ["cycle_timing_sequential", "protocol_transaction", "fsm_state_table", "datapath_arithmetic"],
    "generic_sim_failure": ["boolean_truth_table", "cycle_timing_sequential", "datapath_arithmetic"],
    "sim_fail_no_evidence": ["boolean_truth_table", "cycle_timing_sequential", "protocol_transaction"],
}
_REPLAN_FAILURE_NO_RETRY: set[str] = {
    "timeout",
    "candidate_shortfall",
    "infra_exception",
    "infra_unresolved",
    "sim_fail_no_err",
}
_REPLAN_STAGNATION_THRESHOLD = 3
_SEA_RESIDUAL_TO_FAMILY = {
    "special": "datapath_arithmetic",
    "overflow": "datapath_arithmetic",
    "width": "datapath_arithmetic",
    "signedness": "datapath_arithmetic",
    "state": "fsm_state_table",
    "timing": "cycle_timing_sequential",
    "protocol": "protocol_transaction",
    "storage": "storage_pointer",
    "reset": "cycle_timing_sequential",
    "combinational": "boolean_truth_table",
}


def _next_tier(t: Optional[str]) -> Optional[str]:
    if t is None:
        return None
    try:
        i = _TIER_ORDER.index(t)
    except ValueError:
        return None
    return _TIER_ORDER[i + 1] if i + 1 < len(_TIER_ORDER) else None


def _trace_for_rtl(rtl, trace, intermediate_rtls):
    digest = hashlib.sha256((rtl or "").encode("utf-8")).hexdigest()
    for call in trace:
        if call.tool in ("verilator", "iverilog"):
            tested = (call.artifacts or {}).get("rtl_sha256")
            if tested is None:
                # A step-based receipt identifies the RTL by its position in the trace.
                step = (getattr(call, "inputs", None) or {}).get("rtl_step")
                if type(step) is not int or not 0 <= step < len(intermediate_rtls):
                    continue
                if intermediate_rtls[step] != rtl:
                    continue
            elif tested != digest:
                continue
        yield call


def _current_trace(wf_res):
    return _trace_for_rtl(getattr(wf_res, "rtl", ""), wf_res.trace,
                          getattr(wf_res, "intermediate_rtls", ()))


def _failure_signature(wf_res) -> str:
    parts: list[str] = []
    if getattr(wf_res, "error", None):
        parts.append(str(wf_res.error))
    for c in _current_trace(wf_res):
        if getattr(c, "tool", None) in ("verilator", "iverilog"):
            a = getattr(c, "artifacts", {}) or {}
            if a.get("failed_tests"):
                parts.append(str(a.get("failed_tests")))
            if a.get("error_msg"):
                parts.append(str(a.get("error_msg")))
            if a.get("vcd_divergence"):
                parts.append(str(a.get("vcd_divergence")))
    text = " ".join(parts).lower()
    if any(k in text for k in ("valid", "ready", "handshake", "req", "ack", "grant", "apb", "axi")):
        return "protocol_handshake"
    if any(k in text for k in ("fifo", "pointer", "ptr", "memory", "ram", "addr", "read", "write")):
        return "storage_pointer"
    if any(k in text for k in ("state", "fsm", "transition")):
        return "fsm_transition"
    if any(k in text for k in ("lfsr", "tap", "rule90", "rule110", "cellular", "bit index")):
        return "cycle_timing_sequential"
    if any(k in text for k in ("width", "signed", "overflow", "underflow", "slice")):
        return "datapath_arithmetic"
    if any(k in text for k in ("cycle", "reset", "arst", "srst", "areset", "posedge", "pulse", "off-by-one", "off by one")):
        return "cycle_timing"
    if text:
        return "generic_sim_failure"
    return "sim_fail_no_evidence"


def _suggest_family_switch(current_family: Optional[str], failure_signature: str) -> Optional[str]:
    mapping = {
        "protocol_handshake": "protocol_transaction",
        "storage_pointer": "storage_pointer",
        "fsm_transition": "fsm_state_table",
        "cycle_timing_sequential": "cycle_timing_sequential",
        "datapath_arithmetic": "datapath_arithmetic",
        "cycle_timing": "cycle_timing_sequential",
    }
    suggested = mapping.get(failure_signature)
    if suggested and suggested != current_family:
        return suggested
    return None


def _suggest_family_switch_from_history(
    current_family: Optional[str],
    failure_signature: str,
    blocked_families: list[str] | None = None,
    *,
    allow_alt_fallback: bool = True,
) -> Optional[str]:
    blocked = {str(f).strip() for f in (blocked_families or []) if f}
    if current_family and current_family in blocked:
        blocked.remove(current_family)

    primary = _suggest_family_switch(current_family, failure_signature)
    if primary and primary not in blocked:
        return primary

    if not allow_alt_fallback:
        return None

    candidates = _FAMILY_ALT_ORDER.get(failure_signature, [])
    for fam in candidates:
        if fam != current_family and fam not in blocked:
            return fam
    return None


def _dedupe_list(items: list[str]) -> list[str]:
    return list(dict.fromkeys([s for s in items if s]))


def _stagnation_reaches_threshold(
    history: list[str] | None,
    signature: str,
    threshold: int = _REPLAN_STAGNATION_THRESHOLD,
) -> bool:
    hist = history or []
    if threshold <= 0:
        return False
    return len(hist) >= threshold and len({str(x) for x in hist[-threshold:]}) == 1 and str(hist[-1]) == str(signature)


def _has_family_alternative(
    signature: str,
    blocked_families: list[str] | None = None,
    preferred: Optional[str] = None,
) -> bool:
    blocked = {str(f).strip() for f in (blocked_families or []) if f}
    preferred_s = str(preferred).strip() if preferred else ""
    for fam in _FAMILY_ALT_ORDER.get(signature, []):
        if fam and fam != preferred_s and fam not in blocked:
            return True
    return False


def _candidate_family_from_gen(gen) -> str:
    md = getattr(gen, "metadata", None) or {}
    if isinstance(md, dict):
        wf_spec = md.get("workflow_spec")
        if isinstance(wf_spec, dict):
            fam = wf_spec.get("family")
            if isinstance(fam, str) and fam.strip():
                return fam.strip()
        for key in ("workflow_family", "family"):
            fam = md.get(key)
            if isinstance(fam, str) and fam.strip():
                return fam.strip()
    return ""


def _workflow_changed(prev_code: str | None, next_code: str | None) -> bool:
    return (prev_code or "").strip() != (next_code or "").strip()


def _should_trigger_replan(
    bd: dict,
    wf_res,
    strategy_sketch: Optional[dict],
    *,
    failure_signature_history: list[str] | None = None,
    blocked_families: list[str] | None = None,
    allow_alt_fallback: bool = True,
) -> tuple[bool, dict]:
    if bd.get("sim", 0.0) >= 1.0:
        return False, {"reason": "simulation_passed"}
    card = normalize_strategy_sketch(strategy_sketch)
    failure_signature = _failure_signature(wf_res)
    if failure_signature in _REPLAN_FAILURE_NO_RETRY:
        return False, {"reason": "infra_failure_no_replan"}
    sig_hist = failure_signature_history or []
    repeated_stagnation = _stagnation_reaches_threshold(sig_hist, failure_signature)
    base_suggested = _suggest_family_switch(card.workflow_family, failure_signature)
    suggested = _suggest_family_switch_from_history(
        card.workflow_family,
        failure_signature,
        blocked_families,
        allow_alt_fallback=allow_alt_fallback or repeated_stagnation,
    )
    if suggested is None and base_suggested is None and failure_signature == "generic_sim_failure":
        # Keep a bounded hint when there is evidence but no family mapping.
        suggested = base_suggested
    reasons = []
    if repeated_stagnation:
        if not _has_family_alternative(failure_signature, blocked_families=blocked_families, preferred=card.workflow_family):
            return False, {
                "reason": "replan_exhausted_no_new_family",
                "failure_signature": failure_signature,
                "current_family": card.workflow_family,
                "suggested_family_switch": suggested,
                "do_not_repeat": [card.workflow_family] + list(dict.fromkeys(blocked_families or [])),
                "failure_signature_history": list(sig_hist),
            }
        reasons.append("family_retry_candidate_available")
        reasons.append("repeated_signature_stagnation")
    if suggested is not None:
        reasons.append("family_mismatch_signal")
    if card.strategy.max_refine_rounds >= 2:
        reasons.append("local_refine_budget_available_or_exhausted")
    if card.strategy.use_localizer is False and failure_signature not in ("sim_fail_no_evidence", "generic_sim_failure"):
        reasons.append("missing_diagnostic_tool")
    if not reasons:
        reasons.append("failed_verification")
    if card.strategy.max_refine_rounds < 1:
        reasons.append("workflow_has_no_internal_refine_budget")
    if not allow_alt_fallback and suggested is None and not repeated_stagnation:
        do_not_repeat = [f for f in dict.fromkeys(blocked_families or []) if f != card.workflow_family]
    else:
        do_not_repeat = [card.workflow_family] + list(dict.fromkeys(blocked_families or []))
    return True, {
        "reason": ",".join(reasons),
        "failure_signature": failure_signature,
        "current_family": card.workflow_family,
        "suggested_family_switch": suggested,
        "do_not_repeat": do_not_repeat,
        "failure_signature_history": list(failure_signature_history or []),
        "candidate_feedback": "repeat_guard_on_failure_stagnation",
    }


def _build_sea_replan_trigger(
    sea: dict,
    strategy_sketch: Optional[dict],
    current_tool_schedule: list[str] | None = None,
    official_improved: bool = False,
) -> dict:
    revision_trace = sea.get("revision_trace") if isinstance(sea.get("revision_trace"), dict) else {}
    rtr_gate = os.getenv("RTLSTRATEGIST_SEA_RTR_REPLAN_GATE", "0").strip().lower() in {"1", "true", "yes", "on"}
    if rtr_gate and revision_trace and not official_improved:
        rtr = revision_trace.get("rtr")
        rdr = float(revision_trace.get("rdr", 0.0) or 0.0)
        try:
            rtr_val = float(rtr)
        except Exception:
            rtr_val = 1.0
        family = str(revision_trace.get("failure_family") or "")
        if (rtr is not None and rtr_val < 0.15) or rdr >= 0.5:
            current_family = ""
            try:
                current_family = normalize_strategy_sketch(strategy_sketch).workflow_family
            except Exception:
                current_family = ""
            suggested = _SEA_RESIDUAL_TO_FAMILY.get(family)
            if suggested == current_family:
                suggested = None
            return {
                "should_replan": True,
                "reason": "sea_low_rtr" if rtr_val < 0.15 else "sea_high_rdr",
                "residual_dimension": family,
                "residual_value": 1.0 - max(0.0, min(1.0, rtr_val)),
                "coverage": rtr_val,
                "missing_evidence": True,
                "suggested_family_switch": suggested,
            }
    residual_dim = str(sea.get("largest_observed_residual") or "")
    residuals = sea.get("observed_residual") if isinstance(sea.get("observed_residual"), dict) else {}
    residual_val = float(residuals.get(residual_dim, 0.0) or 0.0)
    coverage = sea.get("coverage") if isinstance(sea.get("coverage"), dict) else {}
    coverage_val = float(coverage.get(residual_dim, 0.0) or 0.0)
    schedule_text = " ".join(current_tool_schedule or [])
    missing_evidence = coverage_val < 0.35
    if residual_dim == "protocol":
        missing_evidence = missing_evidence or ("formal" not in schedule_text and "waveform" not in schedule_text)
    elif residual_dim in {"state", "timing", "storage"}:
        missing_evidence = missing_evidence or "waveform" not in schedule_text
    elif residual_dim in {"special", "overflow", "width", "signedness"}:
        missing_evidence = missing_evidence or "reference" not in schedule_text
    stalled = float(sea.get("stall_rate", 0.0) or 0.0) >= 0.5
    drift = bool(sea.get("drift"))
    should = bool(residual_dim and residual_val >= 0.25 and missing_evidence and (stalled or drift) and not official_improved)
    current_family = ""
    try:
        current_family = normalize_strategy_sketch(strategy_sketch).workflow_family
    except Exception:
        current_family = ""
    suggested = _SEA_RESIDUAL_TO_FAMILY.get(residual_dim)
    if suggested == current_family:
        suggested = None
    return {
        "should_replan": should,
        "reason": "sea_residual_gap" if should else "sea_no_replan",
        "residual_dimension": residual_dim,
        "residual_value": residual_val,
        "coverage": coverage_val,
        "missing_evidence": missing_evidence,
        "suggested_family_switch": suggested,
    }


def _dominant_semantic_family(vec: dict) -> str:
    if not isinstance(vec, dict) or not vec:
        return ""
    key, value = max(
        ((k, float(vec.get(k, 0.0) or 0.0)) for k in SEMANTIC_RISKS),
        key=lambda kv: (kv[1], kv[0]),
    )
    return key if value > 0.0 else ""


def _build_runtime_revision_trace(wf_res, candidate: dict) -> dict | None:
    rtls = [str(x or "") for x in (getattr(wf_res, "intermediate_rtls", None) or [])]
    final_rtl = str(getattr(wf_res, "rtl", "") or "")
    rtls = [x for x in rtls if x.strip()]
    if final_rtl.strip() and (not rtls or final_rtl.strip() != rtls[-1].strip()):
        rtls.append(final_rtl)
    if len(rtls) < 2:
        return None
    observed = observed_risk_vector(candidate)
    if not any(float(observed.get(k, 0.0) or 0.0) > 0.0 for k in SEMANTIC_RISKS):
        return None
    scores = []
    targets = []
    for before, after in zip(rtls, rtls[1:]):
        target = revision_target_vector(before, after)
        score = risk_targeted_revision(observed, target)
        if score is not None:
            scores.append(float(score))
            targets.append(target)
    if not scores:
        return None
    family = _dominant_semantic_family(observed)
    return {
        "rtr": round(sum(scores) / len(scores), 6),
        "min_rtr": round(min(scores), 6),
        "step_count": len(scores),
        "failure_family": family,
        "observed_risk": observed,
        "last_revision_target": targets[-1] if targets else {},
    }


def _candidate_failure_class(bd: dict, wf_res) -> str:
    if bd.get("sim", 0.0) >= 1.0:
        return "pass"
    return _failure_signature(wf_res)


def _infer_task_rules_from_evidence(trace, error=None) -> tuple[list[str], list[str]]:
    """Infer task-specific repair rules from the workflow trace and error text."""
    snippets: list[str] = []
    sources: list[str] = []
    if error:
        snippets.append(str(error))
        sources.append("workflow_error")
    for c in trace:
        tool = str(getattr(c, "tool", "") or "")
        if tool in ("verilator", "iverilog"):
            artifacts = getattr(c, "artifacts", {}) or {}
            snippets.extend(str(x) for x in (artifacts.get("failed_tests") or []))
            if artifacts.get("error_msg"):
                snippets.append(str(artifacts.get("error_msg")))
            if artifacts.get("vcd_divergence"):
                snippets.append(json.dumps(artifacts.get("vcd_divergence"), ensure_ascii=False, default=str))
            sources.append(tool)
    text = " ".join(snippets).lower()
    rules: list[str] = []

    def add(rule: str) -> None:
        if rule not in rules:
            rules.append(rule)

    if any(k in text for k in ("reset", "initial", "time zero", "first divergence")):
        add("Make reset and initial-cycle behavior deterministic before comparing post-reset outputs.")
    if any(k in text for k in ("done", "valid", "ready", "ack", "completion", "pulse")):
        add("Align completion and handshake outputs to the official cycle timing; avoid stretching or missing completion pulses.")
    if any(k in text for k in ("start", "busy", "operation", "transaction", "input changes", "hold")):
        add("When an operation or transaction starts, sample required public inputs internally and ignore unrelated input changes while busy.")
    if any(k in text for k in (
        "cycle",
        "posedge",
        "negedge",
        "off-by-one",
        "off by one",
        "first mismatch at time",
        "first mismatch occurred at time",
    )):
        add("Separate current-cycle observations from next-cycle register updates and verify the first failing cycle.")
    if any(k in text for k in ("width", "signed", "overflow", "underflow", "slice", "mismatch bit")):
        add("Make width extension, signedness, truncation, and output slicing explicit at every datapath boundary.")
    if any(k in text for k in ("state", "fsm", "transition", "illegal")):
        add("Derive state transitions and output timing explicitly, including reset and invalid-state recovery.")
    if any(k in text for k in ("memory", "ram", "fifo", "pointer", "addr", "read", "write")):
        add("State read/write latency, pointer/address update order, and data-hold behavior before patching storage logic.")
    return rules[:8], _dedupe_list(sources)[:6]


def _infer_task_rules_from_trace_report(trace_report: dict | None) -> tuple[list[str], list[str]]:
    if not isinstance(trace_report, dict):
        return [], []
    artifacts = {
        "failed_tests": trace_report.get("failed_tests") or [],
        "error_msg": trace_report.get("error_msg"),
        "vcd_divergence": {
            "suspect_signals": trace_report.get("suspect_signals") or [],
            "suspect_blocks": trace_report.get("suspect_blocks") or [],
            "summary": trace_report.get("summary") or "",
        },
    }
    rules, sources = _infer_task_rules_from_evidence(
        [SimpleNamespace(tool="verilator", artifacts=artifacts)]
    )
    if rules and "official_trace" not in sources:
        sources.append("official_trace")
    return rules, _dedupe_list(sources)


def _build_replan_state(gen, wf_res, strategy_sketch: Optional[dict] = None,
                        trigger: Optional[dict] = None) -> dict:
    """Pack failed execution state for online workflow re-planning.
    Reads the last sim ToolCall's artifacts (pass_rate/failed_tests/error) from the
    workflow trace (runtime records them under verilator/iverilog ToolCall.artifacts)."""
    pr = ft = serr = vcd = None
    for c in _current_trace(wf_res):
        if getattr(c, "tool", None) in ("verilator", "iverilog"):
            a = getattr(c, "artifacts", {}) or {}
            pr = a.get("pass_rate", pr)
            ft = a.get("failed_tests", ft)
            serr = a.get("error_msg", serr)
            vcd = a.get("vcd_divergence")
    trigger = trigger or {}
    task_rules, task_rule_sources = _infer_task_rules_from_evidence(_current_trace(wf_res), wf_res.error)
    return {
        "instruction": ("Your previous workflow FAILED verification (sim did not fully "
                        "pass). Diagnose the structured simulation evidence below, "
                        "especially per-output mismatch and VCD divergence when present, "
                        "then emit a corrected workflow that makes the smallest targeted "
                        "RTL change needed to fix the observed behavior."),
        "replan_reason": trigger.get("reason"),
        "current_family": trigger.get("current_family"),
        "failure_signature": trigger.get("failure_signature") or _failure_signature(wf_res),
        "suggested_family_switch": trigger.get("suggested_family_switch"),
        "do_not_repeat": trigger.get("do_not_repeat") or [],
        "strategy_sketch": strategy_sketch,
        "failure_signature_history": trigger.get("failure_signature_history") or [],
        "candidate_feedback": trigger.get("candidate_feedback") or "failed_retry",
        "task_rules": trigger.get("task_rules") or task_rules,
        "task_rule_sources": trigger.get("task_rule_sources") or task_rule_sources,
        "candidate_attempt": trigger.get("candidate_attempt"),
        "prev_workflow_code": getattr(gen, "workflow_code", None),
        "prev_final_rtl": getattr(wf_res, "rtl", None),
        "prev_error": getattr(wf_res, "error", None),
        "prev_sim_pass_rate": pr,
        "prev_failed_tests": (ft or [])[:8],
        "prev_sim_error": serr,
        "prev_vcd_divergence": vcd,
    }


def _build_infra_retry_state(
    i: int,
    gen,
    hist: dict,
    *,
    failure_signature: str,
) -> dict:
    h = hist or {}
    blocked = list(dict.fromkeys(h.get("families", [])))
    cur_family = h.get("last_family") or _candidate_family_from_gen(gen)
    suggested = _suggest_family_switch_from_history(
        cur_family, failure_signature, blocked_families=blocked,
    )
    return {
        "reason": "infra_retry",
        "failure_signature": failure_signature,
        "do_not_repeat": blocked,
        "candidate_feedback": "infra_retry",
        "candidate_attempt": h.get("attempt", 0),
        "current_family": cur_family,
        "suggested_family_switch": suggested,
        "failure_signature_history": h.get("recent_failures", []),
        "failure_class": failure_signature,
        "failure_signature_history_size": len(h.get("failure_signatures", [])),
    }


@dataclass
class SpecResult:
    task_id: str
    candidates: list[dict] = field(default_factory=list)  # per-candidate reward + success
    pass_at_k: dict[int, bool] = field(default_factory=dict)
    complexity: Optional[str] = None  # SIMPLE / STANDARD / COMPLEX (when budget on)
    tier: Optional[str] = None
    design_type: Optional[str] = None
    budget_reasoning: Optional[str] = None
    intrinsic_difficulty: Optional[str] = None  # from spec.metadata.difficulty
    intrinsic_S: Optional[int] = None
    candidate_budget: Optional[int] = None
    strategy_sketch: Optional[dict] = None
    escalated: bool = False  # True if tier was upgraded on retry
    escalated_to: Optional[str] = None
    adaptive_aborted: bool = False  # True if cand loop ended early on streak
    adaptive_aborted_after: Optional[int] = None  # how many cands were actually run
    replanned: bool = False  # True if any candidate was upgraded by online re-planning
    replan_rounds: int = 0  # max replan rounds used across candidates
    eval_status: str = "pending"  # pass | rtl_fail | incomplete_infra
    oracle_isolated: bool = False
    reference_isolated: bool = False
    golden_tb_feedback_enabled: bool = False
    public_tb_feedback_enabled: bool = False
    sealed_official_verdict: Optional[dict] = None
    sealed_judge_type: Optional[str] = None
    model_token_usage: dict = field(default_factory=dict)
    task_risk_profile: dict = field(default_factory=dict)
    rase: dict = field(default_factory=dict)
    reporting_family: Optional[str] = None


def _candidate_sim(cand: dict) -> float:
    return float((cand.get("reward") or {}).get("sim", 0.0) or 0.0)


def _candidate_token_total(cand: dict) -> int:
    tu = cand.get("token_usage") or {}
    total = int(tu.get("prompt", 0) or 0) + int(tu.get("completion", 0) or 0)
    if total:
        return total
    for mv in (tu.get("by_model") or {}).values():
        total += int(mv.get("prompt", 0) or 0) + int(mv.get("completion", 0) or 0)
    return total


def _merge_token_usage(total: dict, addition: dict | None) -> dict:
    """Losslessly add every attempted worker call, including rejected replans."""
    out = dict(total or {})
    add = addition or {}
    for key in ("prompt", "completion"):
        out[key] = int(out.get(key, 0) or 0) + int(add.get(key, 0) or 0)
    add_calls = int(add.get("calls", 0) or 0)
    if add_calls == 0:
        add_calls = sum(
            int(values.get("calls", 0) or 0)
            for values in (add.get("by_model") or {}).values()
        )
    out["calls"] = int(out.get("calls", 0) or 0) + add_calls
    by_model = {
        str(model): dict(values)
        for model, values in (out.get("by_model") or {}).items()
    }
    for model, values in (add.get("by_model") or {}).items():
        bucket = by_model.setdefault(
            str(model), {"prompt": 0, "completion": 0, "calls": 0}
        )
        for key in ("prompt", "completion", "calls"):
            bucket[key] = int(bucket.get(key, 0) or 0) + int(values.get(key, 0) or 0)
    out["by_model"] = by_model
    for key in ("unknown_usage_calls", "refinement_calls"):
        if key in out or key in add:
            out[key] = int(out.get(key, 0) or 0) + int(add.get(key, 0) or 0)
    if isinstance(add.get("lazy_skipped"), dict):
        lazy = {str(k): int(v or 0) for k, v in (out.get("lazy_skipped") or {}).items()}
        for k, v in add["lazy_skipped"].items():
            lazy[str(k)] = lazy.get(str(k), 0) + int(v or 0)
        out["lazy_skipped"] = lazy
    if out.get("early_official_pass") or add.get("early_official_pass"):
        out["early_official_pass"] = bool(out.get("early_official_pass") or add.get("early_official_pass"))
    if isinstance(add.get("cfa_initial_rtl"), dict) and "cfa_initial_rtl" not in out:
        out["cfa_initial_rtl"] = dict(add["cfa_initial_rtl"])
    if "policy_status" in add:
        out["policy_status"] = add["policy_status"]
    return out


def _usage_snapshot(component: object | None) -> dict[str, int]:
    usage = getattr(component, "usage_total", None) or {}
    return {
        key: int(usage.get(key, 0) or 0)
        for key in ("prompt", "completion", "calls", "unknown")
        if key != "unknown" or usage.get(key)
    }


def _usage_delta(after: dict, before: dict) -> dict[str, int]:
    return {
        key: max(0, int(after.get(key, 0)) - int(before.get(key, 0)))
        for key in ("prompt", "completion", "calls", "unknown")
        if key != "unknown" or after.get(key)
    }


def _candidate_operation_binding(ledger_path: str | None) -> dict | None:
    if not ledger_path:
        return None
    path = Path(ledger_path)
    ledger = OperationLedger(path)
    planner_model = os.getenv("RTLSTRATEGIST_STRATEGY_PLANNER_MODEL")
    realizer_model = os.getenv("RTLSTRATEGIST_WORKFLOW_REALIZER_MODEL")
    worker_model = os.getenv("RTLSTRATEGIST_WORKER_MODEL")
    operations = []
    for row in sorted(
        ledger.records().values(),
        key=lambda item: str(item.get("operation_id") or ""),
    ):
        model = row.get("model")
        role = (
            "planner"
            if (planner_model and model == planner_model and model != realizer_model and model != worker_model)
            else "realizer"
            if model == realizer_model
            else "worker"
            if model == worker_model
            else "unexpected"
        )
        operations.append({
            "operation_id": row.get("operation_id"),
            "role": role,
            "model": model,
            "request_hash": row.get("request_hash"),
            "response_sha256": row.get("response_sha256"),
            "status": row.get("status"),
            "usage": row.get("usage"),
            "usage_status": row.get("usage_status"),
            "cost_status": row.get("cost_status"),
            "quota_preflight": row.get("quota_preflight"),
            "price_source": row.get("price_source"),
            "seq": row.get("seq"),
        })
    return {
        "operation_ledger_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "operations": operations,
    }


def _candidate_timeout_budget(n_candidates: int, n_workers: int) -> tuple[float, float]:
    cand_timeout = float(os.getenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "900"))
    total_timeout_env = os.getenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_SEC")
    if total_timeout_env:
        total_timeout = max(cand_timeout, float(total_timeout_env))
        if os.getenv("RTLSTRATEGIST_ALLOW_LONG_CAND_TIMEOUT", "0").strip().lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            max_total = float(os.getenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_MAX_SEC", "3600"))
            total_timeout = min(total_timeout, max_total)
    else:
        if os.getenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_MAX_SEC") is not None:
            # Enable a total wall-clock cap only when explicitly configured.
            max_total = float(os.getenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_MAX_SEC", "3600"))
            total_timeout = min(cand_timeout, max_total)
        else:
            total_timeout = float("inf")
    return cand_timeout, total_timeout


def _run_with_futures_timeout(
    fn,
    timeout_sec: float | int,
    *,
    label: str = "call",
) -> Any:
    if timeout_sec <= 0:
        return fn()

    ex = ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(copy_context().run, fn)
    try:
        return fut.result(timeout=float(timeout_sec))
    except _FuturesTimeoutError as e:
        raise TimeoutError(f"{label}_timeout({timeout_sec:.0f}s)") from e
    finally:
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            ex.shutdown(wait=False)


def _infra_retry_max() -> int:
    return max(0, int(os.getenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "5")))


def _is_infra_unfinished_candidate(cand: dict) -> bool:
    failure_class = str(cand.get("failure_class") or "")
    return bool(
        cand.get("timed_out")
        or cand.get("candidate_shortfall")
        or cand.get("infra_unresolved")
        or failure_class.startswith("infra_")
        or failure_class in {
            "timeout",
            "candidate_shortfall",
            "infra_exception",
            "infra_unresolved",
            "infra_sim_timeout",
            "infra_verilator_crash",
        }
    )


def _should_retry_infra_candidate(cand: dict) -> bool:
    return _is_infra_unfinished_candidate(cand) and bool(cand.get("infra_retryable", True))


def _mark_infra_unresolved(cand: dict) -> None:
    cand["infra_unresolved"] = True
    failure_class = str(cand.get("failure_class") or "")
    if failure_class.startswith("infra_") and failure_class != "infra_unresolved":
        return
    cand["failure_class"] = "infra_unresolved"


def _rerank_candidates_for_submission(candidates: list[dict]) -> list[dict]:
    """Select the best internally verified RTL as the submitted answer.

    External pass@1 follows the common agentic RTL convention: internal
    multi-candidate search submits one final RTL. Every candidate and its cost
    stays in the record for audit/training data.
    """
    if any(c.get("official_verdict") for c in candidates):
        return rank_candidates_official_first(candidates)

    real = [c for c in candidates if not c.get("candidate_shortfall")]
    markers = [c for c in candidates if c.get("candidate_shortfall")]
    for i, c in enumerate(real):
        c.setdefault("original_candidate_index", i)
        c["selected"] = False

    def key(c: dict):
        r = c.get("reward") or {}
        formal_ok = bool(c.get("formal_proven") or float(r.get("formal", 0.0) or 0.0) >= 1.0)
        rtl_gate_ok = bool((c.get("rtl_gate") or {}).get("ok"))
        has_rtl = bool((c.get("rtl_preview") or "").strip())
        return (
            _candidate_sim(c) >= 1.0,
            _candidate_sim(c),
            formal_ok,
            float(r.get("synth", 0.0) or 0.0),
            float(r.get("syntax", 0.0) or 0.0),
            float(r.get("total", 0.0) or 0.0),
            rtl_gate_ok,
            has_rtl,
            -_candidate_token_total(c),
            -float(c.get("wall_time_sec", 0.0) or 0.0),
            -int(c.get("original_candidate_index", 0) or 0),
        )

    ordered = sorted(real, key=key, reverse=True)
    if ordered:
        ordered[0]["selected"] = True
    for c in markers:
        c.setdefault("original_candidate_index", None)
        c["selected"] = False
    return ordered + markers


def _tool_call_counts(trace) -> dict:
    counts: dict[str, int] = {}
    for c in trace:
        t = getattr(c, "tool", "?")
        counts[t] = counts.get(t, 0) + 1
    return counts


def _trace_summary(trace) -> dict:
    counts = _tool_call_counts(trace)
    durations: dict[str, float] = {}
    successful_calls = 0
    for c in trace:
        t = getattr(c, "tool", "?")
        durations[t] = durations.get(t, 0.0) + float(getattr(c, "duration_sec", 0.0) or 0.0)
        successful_calls += int(int(getattr(c, "return_code", 1) or 0) == 0)
    total_calls = sum(counts.values())
    return {
        "tool_calls": counts,
        "tool_durations_sec": {k: round(v, 2) for k, v in durations.items()},
        "total_calls": total_calls,
        "successful_calls": successful_calls,
        "failed_calls": total_calls - successful_calls,
        "success_rate": successful_calls / total_calls if total_calls else None,
    }


def _pass_at_k(successes: list[bool], k: int) -> bool:
    return any(successes)


_PASS_K_REPORT = (1, 3, 5)


def _spec_func_pass(spec_candidates: list[dict], k: int) -> bool:
    """Global run-level pass@k under strict oracle:

    If any sampled or repaired candidate in this run gets sim>=1.0, treat pass@k
    as true for any k in the configured pass-k set.
    """
    return any((c.get("reward") or {}).get("sim", 0) >= 1.0 for c in spec_candidates)


_ERR_CLASS_RE = re.compile(r"\b(\w+(?:Error|Exception|Warning|Failure))\b")
_ERR_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{8,}\b")


def _err_bucket(cand: dict) -> str:
    """Normalize a cand's error/log into a coarse failure-mode key.

    Strategy (in priority order):
      1. Match a Python error class name (XxxError / XxxException) → use that.
      2. Otherwise strip hex addrs + long numeric runs and take prefix 30 chars.
    Passing cands return "". None error → "sim_fail_no_err".
    """
    r = cand.get("reward") or {}
    if r.get("sim", 0.0) >= 1.0:
        return ""
    err = (cand.get("error") or "")
    if not err:
        return "sim_fail_no_err"
    m = _ERR_CLASS_RE.search(err)
    if m:
        return f"cls:{m.group(1)}"
    e = _ERR_HEX_RE.sub("", err)
    e = re.sub(r"\d{4,}", "", e)  # only strip long numeric runs (line numbers/addrs)
    e = re.sub(r"\s+", " ", e).strip()
    return f"msg:{e[:30]}"


def _should_adaptive_abort(results: list, tier: Optional[str], n_total: int) -> bool:
    """Return whether remaining candidates should abort early on a repeated failure streak.

    Triggers iff ALL of:
      - env RTLSTRATEGIST_ADAPTIVE_CAND=1 (default on)
      - tier == COMPLEX (only worth saving on 8-cand budget)
      - already ran ≥ max(3, n_total // 2) cands
      - no cand has passed yet (otherwise early_stop_on_pass handles it)
      - last 2 completed cands share the same _err_bucket
    """
    if not bool(int(os.getenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1"))):
        return False
    if (tier or "").upper() != "COMPLEX":
        return False
    done = [c for c in results if c is not None]
    if len(done) < max(3, n_total // 2):
        return False
    if any((c.get("reward") or {}).get("sim", 0.0) >= 1.0 for c in done):
        return False  # pass; let early_stop_on_pass do its thing
    last_buckets = [_err_bucket(c) for c in done[-3:]]
    if not all(last_buckets):
        return False
    if len(last_buckets) >= 3 and len(set(last_buckets)) == 1:
        return True
    return last_buckets[-2] == last_buckets[-1]


def _mask_strategy_sketch(card: StrategySketch, fields_mode: str) -> StrategySketch:
    """Ablation helper: keep only selected StrategySketch fields."""
    if fields_mode == "full":
        return card
    data = card.to_dict()
    if fields_mode == "difficulty_only":
        data["task_profile"] = {}
        data["verification_utility"] = {}
        data["strategy"] = {}
        data["constraints"] = {}
    elif fields_mode == "traits_only":
        data["difficulty"] = {}
        data["verification_utility"] = {}
        data["strategy"] = {}
        data["constraints"] = {}
    elif fields_mode == "resource_only":
        data["difficulty"] = {}
        data["task_profile"] = {}
        data["verification_utility"] = {}
        data["constraints"] = {}
    elif fields_mode == "utility_only":
        data["difficulty"] = {}
        data["task_profile"] = {}
        data["strategy"] = {}
        data["constraints"] = {}
    else:
        return card
    return normalize_strategy_sketch(data)


def _parse_tier_int_env(name: str) -> dict[str, int]:
    raw = os.getenv(name, "").strip()
    out: dict[str, int] = {}
    if not raw:
        return out
    for pair in raw.split(","):
        if "=" not in pair:
            continue
        key, val = pair.split("=", 1)
        key = key.strip().upper()
        try:
            out[key] = int(val.strip())
        except Exception:
            continue
    return out


def _complex_high_risk(card: StrategySketch, spec: Optional[RTLSpec] = None) -> bool:
    if (card.difficulty.tier or "").upper() != "COMPLEX":
        return False
    spec = spec or {}
    profile = card.task_profile
    tokens = [
        spec.get("description", ""),
        spec.get("module_signature", ""),
        card.workflow_family,
        profile.design_type,
        profile.statefulness,
        profile.interface_type,
        *profile.complexity_drivers,
        *profile.risk_tags,
    ]
    marker = " ".join(str(x).lower() for x in tokens)
    if any(k in marker for k in (
        "floating point", "fp16", "fp32", "ieee", "normalize", "normalization",
        "rounding", "mantissa", "exponent",
    )):
        return True
    drivers = set(profile.complexity_drivers or [])
    risks = set(profile.risk_tags or [])
    timing_or_protocol = bool(
        drivers & {"cycle_timing", "protocol_handshake", "edge_sensitive"}
        or profile.interface_type in {"valid_ready", "bus_protocol"}
        or profile.design_type in {"protocol", "pipeline"}
        or card.workflow_family in {"protocol_transaction", "cycle_timing_sequential"}
    )
    risk_dense = len(risks & {
        "signature_mismatch", "width_mismatch", "off_by_one_cycle",
        "handshake_violation", "testbench_strictness", "reset_polarity",
        "reset_value",
    }) >= 3
    if timing_or_protocol and risk_dense:
        return True
    if "multi_module" in drivers and (
        profile.design_type in {"arithmetic", "pipeline", "protocol"}
        or card.workflow_family in {"datapath_arithmetic", "protocol_transaction"}
    ):
        return True
    return False


def _paper_resources(card: StrategySketch, spec: RTLSpec) -> StrategySketch:
    """Apply Appendix A.3 bounds independently of exploratory environment overrides."""
    tier = card.difficulty.tier
    count = _DEFAULT_N_CANDIDATES_BY_TIER[tier]
    cap = 6 if tier == "COMPLEX" and _complex_high_risk(card, spec) else count
    low, high = {"SIMPLE": (1, 2), "STANDARD": (2, 4), "COMPLEX": (3, 4)}[tier]
    card.strategy.num_candidates = min(cap, max(count, card.strategy.num_candidates))
    card.strategy.max_refine_rounds = min(high, max(low, card.strategy.max_refine_rounds))
    return card


def _apply_strategy_resource_floors(card: StrategySketch, spec: Optional[RTLSpec] = None) -> StrategySketch:
    tier = (card.difficulty.tier or "").upper()
    cand_floors = dict(_DEFAULT_N_CANDIDATES_BY_TIER)
    env_cand_floors = _parse_tier_int_env("RTLSTRATEGIST_STRATEGY_MIN_CANDIDATES_BY_TIER")
    cand_floors.update(env_cand_floors)
    cand_caps = _parse_tier_int_env("RTLSTRATEGIST_STRATEGY_MAX_CANDIDATES_BY_TIER")
    refine_floors = dict(_DEFAULT_MIN_REFINE_BY_TIER)
    refine_floors.update(_parse_tier_int_env("RTLSTRATEGIST_STRATEGY_MIN_REFINE_BY_TIER"))
    refine_caps = _parse_tier_int_env("RTLSTRATEGIST_STRATEGY_MAX_REFINE_BY_TIER")
    if tier in cand_floors:
        card.strategy.num_candidates = max(
            int(card.strategy.num_candidates),
            int(cand_floors[tier]),
        )
    high_risk = _complex_high_risk(card, spec)
    default_cap = _COMPLEX_HIGH_RISK_CANDIDATES if high_risk else cand_floors.get(tier)
    if tier in cand_caps:
        card.strategy.num_candidates = min(
            int(card.strategy.num_candidates),
            max(1, int(cand_caps[tier])),
        )
    elif tier in cand_floors and tier not in env_cand_floors:
        card.strategy.num_candidates = min(
            int(card.strategy.num_candidates),
            max(1, int(default_cap or cand_floors[tier])),
        )
    if tier in refine_floors:
        card.strategy.max_refine_rounds = max(
            int(card.strategy.max_refine_rounds),
            int(refine_floors[tier]),
        )
    if tier in refine_caps:
        card.strategy.max_refine_rounds = min(
            int(card.strategy.max_refine_rounds),
            max(0, int(refine_caps[tier])),
        )
    if high_risk:
        card.strategy.num_candidates = max(
            int(card.strategy.num_candidates),
            _COMPLEX_HIGH_RISK_CANDIDATES,
        )
        card.strategy.max_refine_rounds = max(
            int(card.strategy.max_refine_rounds),
            _COMPLEX_HIGH_RISK_REFINE,
        )
        if tier in cand_caps:
            card.strategy.num_candidates = min(
                int(card.strategy.num_candidates),
                max(1, int(cand_caps[tier])),
            )
        elif tier not in env_cand_floors:
            card.strategy.num_candidates = min(
                int(card.strategy.num_candidates),
                _COMPLEX_HIGH_RISK_CANDIDATES,
            )
        if tier in refine_caps:
            card.strategy.max_refine_rounds = min(
                int(card.strategy.max_refine_rounds),
                max(0, int(refine_caps[tier])),
            )
    return card


_OFFICIAL_TB_VERDICT_RE = re.compile(
    r"\$finish\b|\$stop\b|Mismatches:\s*%?0?d?\s+in|Mismatches:\s*\d+\s+in|"
    r"Total mismatched samples|No mismatched samples|SIMULATION PASSED|"
    r"SIMULATION FAILED|Your Design Passed|={3,}\s*Error\s*={3,}|"
    r"^\s*(?:PASS|FAIL):|\$display\s*\(\s*\"(?:PASS|FAIL):",
    re.IGNORECASE | re.MULTILINE,
)


def _official_tb_is_runnable_or_scored(testbench: str) -> bool:
    """Return True if a TB has a clear termination or verdict signal.

    Unit tests and smoke specs often use `module tb; endmodule` placeholders.
    Running those under Verilator can create an infinite official judge with no
    possible pass/fail marker. Real benchmark TBs contain $finish/$stop or
    canonical verdict text, so they remain eligible for Official-Aux.
    """
    tb = str(testbench or "")
    return bool("module" in tb and _OFFICIAL_TB_VERDICT_RE.search(tb))


_PRIVATE_METADATA_FRAGMENTS = (
    "reference",
    "golden",
    "official",
    "testbench",
    "test_harness",
    "canonical_solution",
    "cvdp_harness",
)

_PUBLIC_METHOD_METADATA_KEYS = {
    "benchmark",
    "variant",
    "difficulty",
    "difficulty_source",
    "S",
    "split",
    "source",
    "task_family",
    "workflow_family",
    "design_type",
    "statefulness",
    "interface_type",
    "risk_tags",
    "semantic_risks",
    "public_tags",
    "grpo_cfa_original_task_id",
    "grpo_cfa_repeat_index",
    "grpo_cfa_variant",
}


def _oracle_free_metadata(metadata: dict | None) -> dict:
    return {
        str(key): value
        for key, value in dict(metadata or {}).items()
        if str(key) in _PUBLIC_METHOD_METADATA_KEYS
        and not any(fragment in str(key).lower() for fragment in _PRIVATE_METADATA_FRAGMENTS)
    }


def _build_oracle_free_method_spec(
    spec: RTLSpec,
    *,
    golden_tb_feedback: bool,
    paper_protocol: bool = False,
    published_testbench: Optional[object] = None,
) -> tuple[RTLSpec, object, str]:
    official_tb = str(spec.get("testbench") or "") if golden_tb_feedback else ""
    contract = published_testbench.contract if published_testbench else parse_module_contract(
        module_signature=str(spec.get("module_signature") or ""),
        description=str(spec.get("description") or ""),
        official_tb=official_tb,
    )
    if isinstance(published_testbench, PublishedTestbench):
        signature = format_contract_module_signature(contract)
    else:
        raw_sig = _sanitize_single_line_module_header(str(spec.get("module_signature") or "").strip())
        is_empty_stub = bool(
            re.fullmatch(r"module\s+\w+\s*\(\s*\)\s*;?(?:\s*endmodule)?", raw_sig)
        )
        if raw_sig and not is_empty_stub:
            signature = raw_sig
        else:
            signature = format_contract_module_signature(contract)
    description = str(spec.get("description") or "")
    if (spec.get("metadata") or {}).get("interface_source") == "description":
        top = spec["metadata"]["cvdp_top_module"]
        signature = f"module {top}"
        description = (
            f"Required public top-level identifier: {top}. This overrides any conflicting "
            "spelling below. Implement all ports and parameters described below.\n" + description
        )
    public_tb = str(spec.get("public_testbench") or "").strip()
    if published_testbench:
        public_tb = str(getattr(published_testbench, "handle", PUBLIC_TESTBENCH_HANDLE))
    method_tb = official_tb or public_tb or AuxTBGenerator().generate(contract, golden_tb=None)
    metadata = _oracle_free_metadata(spec.get("metadata") or {})
    if paper_protocol:
        metadata = {key: value for key, value in metadata.items() if key in {"benchmark", "variant"}}
    method_spec: RTLSpec = {
        "task_id": str(spec.get("task_id") or ""),
        "description": description,
        "module_signature": signature,
        "testbench": method_tb,
        "public_testbench": public_tb,
        "reference_rtl": None,
        "metadata": metadata,
    }
    return method_spec, contract, AuxSVAGenerator().generate(contract)


def _cvdp_harness_ready(metadata: dict | None) -> bool:
    md = metadata or {}
    harness = md.get("cvdp_harness") if isinstance(md, dict) else None
    files = harness.get("files") if isinstance(harness, dict) else None
    return bool(md.get("benchmark") == "cvdp" and isinstance(files, dict) and files)


def _prepend_reference_for_refmodule_tb(rtl: str, testbench: str, reference_rtl: str | None) -> str:
    if not reference_rtl:
        return rtl
    if "RefModule" not in testbench or "module RefModule" in testbench:
        return rtl
    return str(reference_rtl) + "\n\n" + rtl


_SV_REFERENCE_FEATURE_RE = re.compile(
    r"\b(?:always_comb|always_ff|always_latch|logic|bit|typedef|enum|struct|"
    r"interface|modport|function\s+automatic|task\s+automatic)\b|"
    r"\blocalparam\s+(?:logic|int)\b",
    re.MULTILINE,
)


def _official_should_retry_with_verilator(
    configured_simulator: str,
    sim_result,
    testbench: str,
    reference_rtl: str | None,
) -> bool:
    if str(configured_simulator) != "iverilog":
        return False
    if getattr(sim_result, "error_msg", None) != "iverilog compile failed":
        return False
    sv_source = str(reference_rtl or "") + "\n" + str(testbench or "")
    return bool(_SV_REFERENCE_FEATURE_RE.search(sv_source))


def _official_sim_with_sv_fallback(
    rtl: str,
    testbench: str,
    reference_rtl: str | None,
    configured_simulator: str,
    timeout_sec: int,
):
    sim_name = str(configured_simulator)
    res = SimulatorAgent(sim_name, trace=False).run(rtl, testbench, timeout_sec=timeout_sec)
    metadata = {"simulator": sim_name}
    if not _official_should_retry_with_verilator(sim_name, res, testbench, reference_rtl):
        return res, metadata
    retry = SimulatorAgent("verilator", trace=False).run(rtl, testbench, timeout_sec=timeout_sec)
    metadata = {
        "simulator": "verilator",
        "fallback_from": sim_name,
        "fallback_reason": "iverilog_sv_reference_compile_failed",
        "fallback_original_error_msg": getattr(res, "error_msg", None),
        "fallback_original_log_excerpt": str(getattr(res, "log", "") or "")[:2000],
    }
    return retry, metadata


_SIM_RETURN_CODE_RE = re.compile(r"\breturncode=(-?\d+)\b")


def _sim_signal_from_error(error_msg: str | None) -> int | None:
    m = _SIM_RETURN_CODE_RE.search(str(error_msg or ""))
    if not m:
        return None
    rc = int(m.group(1))
    if rc < 0:
        return abs(rc)
    if rc >= 128:
        return rc - 128
    return None


def _sim_infra_failure_reason(simulator: str | None, sim_result) -> str | None:
    sim = str(simulator or "").lower()
    err = str(getattr(sim_result, "error_msg", "") or "")
    if "timeout" in err.lower():
        return f"{sim}_timeout" if sim else "sim_timeout"
    if sim == "verilator" and _sim_signal_from_error(err) is not None:
        return "verilator_crash"
    return None


def _attach_sim_infra_failure(verdict: dict, simulator: str | None, sim_result) -> dict:
    reason = _sim_infra_failure_reason(simulator, sim_result)
    if not reason:
        return verdict
    verdict["infra_failure"] = True
    verdict["infra_failure_reason"] = reason
    sig = _sim_signal_from_error(getattr(sim_result, "error_msg", None))
    if sig is not None:
        verdict["sim_signal"] = sig
    return verdict


def _official_infra_failure_class(verdict: dict | None) -> str | None:
    if not verdict or not verdict.get("infra_failure"):
        return None
    reason = str(verdict.get("infra_failure_reason") or "sim_infra")
    if reason == "verilator_crash":
        return "infra_verilator_crash"
    if reason.endswith("_timeout"):
        return "infra_sim_timeout"
    return f"infra_{reason}"


def _workflow_provider_infra_failure_class(wf_res) -> str | None:
    error = str(getattr(wf_res, "error", None) or "")
    if not error:
        return None
    lowered = error.lower()
    status_match = re.search(r"(?:error code|status(?: code)?)[^0-9]{0,8}(429|5\d\d)", lowered)
    if status_match is None:
        status_match = re.search(r"\b(429|500|501|502|503|504)\b", lowered)
    if status_match is not None and any(marker in lowered for marker in (
        "api", "openai", "internalservererror",
        "ratelimiterror", "service_unavailable", "badgateway",
    )):
        return f"infra_provider_{status_match.group(1)}"
    if any(marker in lowered for marker in (
        "apiconnectionerror", "apitimeouterror", "connecterror",
        "connection reset", "connection refused", "readtimeout",
        "remoteprotocolerror",
    )):
        return "infra_provider_connection"
    return None


def _build_summary(per_spec, agg, by_model, meta_usage, budget_usage, wall_sec,
                   meta_model: str = "local-workflow-realizer",
                   judge_model: str = "gemini-3-pro",
                   strategy_usage: Optional[dict] = None,
                   strategy_model: str = "local"):
    """Summary block for report.json: per-difficulty + overall (pass / tokens / cost).

    pass@k is computed under STRICT functional rule (sim_pass_rate >= 1.0), NOT
    the runtime's lax `total > 0` rule — the latter counts RTL that compiles +
    synthesizes but fails the testbench.

    Worker cost uses the model name recorded in token_usage.by_model so non-local
    models (gemini-* etc.) are billed correctly. Local checkpoints map to $0.
    """
    from collections import defaultdict

    def _empty_bucket():
        b = {
            "n": 0,
            "wall_sec": 0.0,
            "worker_prompt": 0, "worker_completion": 0,
            "worker_cost": 0.0,
            "cost_status": "known",
            "unknown_cost_models": [],
            "worker_by_model": {},  # model -> {"prompt","completion","calls"}
            "lax_pass1": 0,  # diagnostic pass count under the relaxed criterion
            "status_pass": 0,
            "status_rtl_fail": 0,
            "status_incomplete_infra": 0,
            "status_incomplete_generation": 0,
        }
        for k in _PASS_K_REPORT:
            b[f"pass{k}"] = 0
        return b

    bd: dict = defaultdict(_empty_bucket)
    for s in per_spec:
        diff = s.intrinsic_difficulty or "<no-label>"
        b = bd[diff]
        b["n"] += 1
        if s.eval_status == "pass":
            b["status_pass"] += 1
        elif s.eval_status == "incomplete_infra":
            b["status_incomplete_infra"] += 1
        elif s.eval_status == "incomplete_generation":
            b["status_incomplete_generation"] += 1
        elif s.eval_status == "rtl_fail":
            b["status_rtl_fail"] += 1
        for k in _PASS_K_REPORT:
            strict_pass = (
                bool(s.pass_at_k.get(k, False))
                if bool(getattr(s, "sealed_official_verdict", None) is not None or getattr(s, "oracle_isolated", False))
                else _spec_func_pass(s.candidates, k)
            )
            if strict_pass:
                b[f"pass{k}"] += 1
        if s.pass_at_k.get(1, False):
            b["lax_pass1"] += 1
        for c in s.candidates:
            b["wall_sec"] += float(c.get("wall_time_sec", 0) or 0)
            tu = c.get("token_usage") or {}
            for m, mv in (tu.get("by_model") or {}).items():
                p = int(mv.get("prompt", 0) or 0)
                cc = int(mv.get("completion", 0) or 0)
                b["worker_prompt"] += p
                b["worker_completion"] += cc
                b["worker_cost"] += _cost_usd(p, cc, m)
                if _price_status(m) == "unknown":
                    b["cost_status"] = "unknown"
                    if m not in b["unknown_cost_models"]:
                        b["unknown_cost_models"].append(m)
                bm = b["worker_by_model"].setdefault(
                    m, {"prompt": 0, "completion": 0, "calls": 0})
                bm["prompt"] += p
                bm["completion"] += cc
                bm["calls"] += int(mv.get("calls", 0) or 0)

    worker_cost = sum(_cost_usd(mv["prompt"], mv["completion"], m)
                      for m, mv in by_model.items())
    meta_cost = _cost_usd(meta_usage.get("prompt", 0),
                          meta_usage.get("completion", 0), meta_model)
    judge_cost = _cost_usd(budget_usage.get("prompt", 0),
                           budget_usage.get("completion", 0), judge_model)
    strategy_usage = strategy_usage or {"prompt": 0, "completion": 0, "calls": 0}
    strategy_cost = _cost_usd(strategy_usage.get("prompt", 0),
                              strategy_usage.get("completion", 0), strategy_model)
    total_cost = worker_cost + meta_cost + judge_cost + strategy_cost
    cost_status = "known"
    unknown_cost_models = []
    used_models = list(by_model)
    for role_model, role_usage in (
        (meta_model, meta_usage),
        (judge_model, budget_usage),
        (strategy_model, strategy_usage),
    ):
        u = role_usage or {}
        if (u.get("prompt", 0) or u.get("completion", 0) or u.get("calls", 0)):
            used_models.append(role_model)
    for model in used_models:
        if _price_status(model) == "unknown":
            cost_status = "unknown"
            if model not in unknown_cost_models:
                unknown_cost_models.append(model)
    n_total = sum(b["n"] for b in bd.values()) or 1

    by_difficulty = {}
    diff_order = ["Easy", "Medium", "Hard", "<no-label>"]
    for k in diff_order:
        if k not in bd:
            continue
        b = bd[k]
        n = b["n"]
        prorated_judge = judge_cost * (n / n_total) if judge_cost else 0.0
        prorated_meta = meta_cost * (n / n_total) if meta_cost else 0.0
        prorated_strategy = strategy_cost * (n / n_total) if strategy_cost else 0.0
        entry = {
            "n": n,
            "lax_pass_at_1": round(b["lax_pass1"] / n, 4) if n else 0.0,  # diagnostic
            "status_counts": {
                "pass": b["status_pass"],
                "rtl_fail": b["status_rtl_fail"],
                "incomplete_infra": b["status_incomplete_infra"],
                "incomplete_generation": b["status_incomplete_generation"],
            },
            "wall_sec_total": round(b["wall_sec"], 1),
            "worker_prompt_tok": b["worker_prompt"],
            "worker_completion_tok": b["worker_completion"],
            "worker_by_model": b["worker_by_model"],
            "cost_status": b["cost_status"],
            "unknown_cost_models": b["unknown_cost_models"],
            "cost_usd": {
                "worker": round(b["worker_cost"], 4),
                "meta_agent_prorated": round(prorated_meta, 4),
                "strategy_planner_prorated": round(prorated_strategy, 4),
                "budget_judge_prorated": round(prorated_judge, 4),
                "total_prorated": round(
                    b["worker_cost"] + prorated_meta + prorated_strategy + prorated_judge, 4),
            },
        }
        for kk in _PASS_K_REPORT:
            entry[f"pass_at_{kk}"] = round(b[f"pass{kk}"] / n, 4) if n else 0.0
        by_difficulty[k] = entry

    from datetime import datetime, timezone
    overall = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "n": n_total,
        "lax_pass_at_1": round(sum(b["lax_pass1"] for b in bd.values()) / n_total, 4),
        "status_counts": {
            "pass": sum(b["status_pass"] for b in bd.values()),
            "rtl_fail": sum(b["status_rtl_fail"] for b in bd.values()),
            "incomplete_infra": sum(b["status_incomplete_infra"] for b in bd.values()),
            "incomplete_generation": sum(b["status_incomplete_generation"] for b in bd.values()),
        },
        "wall_sec": round(wall_sec, 1),
        "wall_min": round(wall_sec / 60, 1),
        "worker_prompt_tok": sum(b["worker_prompt"] for b in bd.values()),
        "worker_completion_tok": sum(b["worker_completion"] for b in bd.values()),
        "worker_by_model": by_model,
        "cost_status": cost_status,
        "unknown_cost_models": unknown_cost_models,
        "meta_agent_calls": meta_usage.get("calls", 0),
        "meta_agent_prompt_tok": meta_usage.get("prompt", 0),
        "meta_agent_completion_tok": meta_usage.get("completion", 0),
        "budget_judge_calls": budget_usage.get("calls", 0),
        "budget_judge_prompt_tok": budget_usage.get("prompt", 0),
        "budget_judge_completion_tok": budget_usage.get("completion", 0),
        "strategy_planner_calls": strategy_usage.get("calls", 0),
        "strategy_planner_prompt_tok": strategy_usage.get("prompt", 0),
        "strategy_planner_completion_tok": strategy_usage.get("completion", 0),
        "cost_usd": {
            "worker": round(worker_cost, 4),
            "meta_agent": round(meta_cost, 4),
            "strategy_planner": round(strategy_cost, 4),
            "budget_judge": round(judge_cost, 4),
            "total": round(total_cost, 4),
        },
    }
    for kk in _PASS_K_REPORT:
        hits = sum(b[f"pass{kk}"] for b in bd.values())
        overall[f"pass_at_{kk}"] = round(hits / n_total, 4)

    return {
        "overall": overall,
        "by_difficulty": by_difficulty,
        "strategy_metrics": _build_strategy_metrics(per_spec),
        "sea_metrics": _build_sea_metrics(per_spec),
    }


def _spec_result_from_dict(item: dict):
    raw_pass = item.get("pass_at_k") or {}
    pass_at_k = {}
    for k, v in raw_pass.items():
        try:
            pass_at_k[int(k)] = bool(v)
        except (TypeError, ValueError):
            continue
    sketch = item.get("strategy_sketch") if isinstance(item.get("strategy_sketch"), dict) else {}
    risk_profile = item.get("task_risk_profile") if isinstance(item.get("task_risk_profile"), dict) else {}
    reporting_family = (
        item.get("reporting_family")
        or risk_profile.get("workflow_family")
        or sketch.get("workflow_family")
        or "unknown"
    )
    candidates = list(item.get("candidates") or [])
    return SimpleNamespace(
        task_id=str(item.get("task_id") or ""),
        pass_at_k=pass_at_k,
        eval_status=str(item.get("eval_status") or ("pass" if pass_at_k.get(1) else "rtl_fail")),
        intrinsic_difficulty=item.get("intrinsic_difficulty"),
        oracle_isolated=bool(item.get("oracle_isolated", False)),
        sealed_official_verdict=item.get("sealed_official_verdict"),
        candidates=candidates,
        strategy_sketch=sketch or None,
        replanned=bool(item.get("replanned", any(c.get("replanned") for c in candidates if isinstance(c, dict)))),
        replan_rounds=int(
            item.get(
                "replan_rounds",
                max((c.get("replan_rounds", 0) for c in candidates if isinstance(c, dict)), default=0),
            )
            or 0
        ),
        reporting_family=str(reporting_family),
        rase=dict(item.get("rase") or {}),
        model_token_usage=dict(item.get("model_token_usage") or {}),
    )


def build_evaluation_report(
    per_spec: list[Any],
    *,
    pass_k: tuple[int, ...] = (1,),
    wall_time_sec: float = 0.0,
    meta_usage: Optional[dict] = None,
    budget_usage: Optional[dict] = None,
    strategy_usage: Optional[dict] = None,
    meta_model: str = "local-workflow-realizer",
    judge_model: str = "gemini-3-pro",
    strategy_model: str = "local",
    protocol: Optional[dict] = None,
    strict_rase: bool = False,
) -> dict:
    """Aggregate Pass@k, token usage, cost summary, and RASE@1M from per-spec results."""
    adapters = [_spec_result_from_dict(s) if isinstance(s, dict) else s for s in per_spec]
    agg: dict[int, float] = {}
    for k in pass_k:
        hits = sum(1 for s in adapters if s.pass_at_k.get(k, False))
        agg[k] = hits / len(adapters) if adapters else 0.0

    prompt_total = 0
    completion_total = 0
    by_model: dict = {}
    for s in adapters:
        for c in s.candidates:
            if not isinstance(c, dict):
                continue
            tu = c.get("token_usage") or {}
            prompt_total += int(tu.get("prompt", 0) or 0)
            completion_total += int(tu.get("completion", 0) or 0)
            for m, mv in (tu.get("by_model") or {}).items():
                bm = by_model.setdefault(m, {"prompt": 0, "completion": 0, "calls": 0})
                bm["prompt"] += int(mv.get("prompt", 0) or 0)
                bm["completion"] += int(mv.get("completion", 0) or 0)
                bm["calls"] += int(mv.get("calls", 0) or 0)

    meta_u = dict(meta_usage or {})
    budget_u = dict(budget_usage or {})
    strategy_u = dict(strategy_usage or {})
    summary = _build_summary(
        adapters,
        agg,
        by_model,
        meta_u,
        budget_u,
        wall_time_sec,
        meta_model=meta_model,
        judge_model=judge_model,
        strategy_usage=strategy_u,
        strategy_model=strategy_model or "local",
    )
    rase_records = [
        {
            "workflow_family": result.reporting_family or "unknown",
            "passed": bool(result.rase.get("passed", result.pass_at_k.get(1, False))),
            "alignment": result.rase.get("alignment", 0.0),
            "aligned_success": result.rase.get("aligned_success", 0.0),
            "raw_model_tokens": result.rase.get("raw_model_tokens", 0),
        }
        for result in adapters
    ]
    try:
        if any((c.get("token_usage") or {}).get("unknown_usage_calls") for r in adapters for c in r.candidates):
            raise ValueError("RASE unavailable: worker token usage missing")
        if any(role.get("unknown") for result in adapters
               for role in (getattr(result, "model_token_usage", {}) or {}).values()
               if isinstance(role, dict)):
            raise ValueError("RASE unavailable: provider token usage missing")
        summary["rase_at_1m"] = rase_at_1m(rase_records)
    except ValueError as exc:
        if strict_rase:
            raise
        summary["rase_at_1m"] = {
            "rase_at_1m": None,
            "available": False,
            "reason": str(exc),
        }
    return {
        **({"protocol": dict(protocol)} if protocol is not None else {}),
        "summary": summary,
        "n_specs": len(adapters),
        "pass_at_k": {str(k): v for k, v in agg.items()},
        "wall_time_sec": wall_time_sec,
        "token_usage": {
            "worker_prompt": prompt_total,
            "worker_completion": completion_total,
            "worker_by_model": by_model,
            "meta_agent": meta_u,
            "strategy_planner": strategy_u,
            "budget_judge": budget_u,
        },
    }


def _attach_sea_diagnostics(spec_result: SpecResult) -> None:
    """Attach Strategy-Evidence Alignment diagnostics to each candidate."""
    for cand in spec_result.candidates:
        if not isinstance(cand, dict) or cand.get("candidate_shortfall"):
            continue
        if isinstance(cand.get("sea"), dict):
            continue
        try:
            cand["sea"] = score_candidate(
                cand,
                strategy_sketch=spec_result.strategy_sketch,
                task_risk=(getattr(spec_result, "task_risk_profile", None) or {}).get("risk_vector") or None,
            )
        except Exception as e:
            cand["sea"] = {
                "error": f"{type(e).__name__}: {str(e)[:120]}",
            }


def _build_sea_metrics(per_spec) -> dict:
    from collections import Counter, defaultdict

    by_family: dict = defaultdict(lambda: {
        "n": 0,
        "coverage": [],
        "hit": [],
        "drift": 0,
        "stall": [],
        "residual": Counter(),
    })
    all_candidates = []
    for s in per_spec:
        family = ((s.strategy_sketch or {}).get("workflow_family") if s.strategy_sketch else None) or "<none>"
        for c in s.candidates:
            sea = c.get("sea") if isinstance(c, dict) else None
            if not isinstance(sea, dict) or sea.get("error"):
                continue
            all_candidates.append(sea)
            b = by_family[family]
            b["n"] += 1
            if sea.get("coverage_on_observed") is not None:
                b["coverage"].append(float(sea["coverage_on_observed"]))
            if sea.get("planned_observed_hit_rate") is not None:
                b["hit"].append(float(sea["planned_observed_hit_rate"]))
            if sea.get("drift"):
                b["drift"] += 1
            b["stall"].append(float(sea.get("stall_rate", 0.0) or 0.0))
            residual = sea.get("largest_observed_residual")
            if residual:
                b["residual"][str(residual)] += 1

    def _avg(vals):
        return round(sum(vals) / len(vals), 6) if vals else None

    def _summ(items: list[dict]) -> dict:
        residual = Counter()
        coverage = []
        hit = []
        stall = []
        drift = 0
        for sea in items:
            if sea.get("coverage_on_observed") is not None:
                coverage.append(float(sea["coverage_on_observed"]))
            if sea.get("planned_observed_hit_rate") is not None:
                hit.append(float(sea["planned_observed_hit_rate"]))
            if sea.get("drift"):
                drift += 1
            stall.append(float(sea.get("stall_rate", 0.0) or 0.0))
            if sea.get("largest_observed_residual"):
                residual[str(sea["largest_observed_residual"])] += 1
        n = len(items)
        return {
            "n_candidates": n,
            "coverage_on_observed_avg": _avg(coverage),
            "planned_observed_hit_rate_avg": _avg(hit),
            "drift_rate": round(drift / n, 6) if n else 0.0,
            "stall_rate_avg": _avg(stall),
            "top_residual_counts": dict(residual),
        }

    families = {}
    for family, b in sorted(by_family.items()):
        n = b["n"]
        families[family] = {
            "n_candidates": n,
            "coverage_on_observed_avg": _avg(b["coverage"]),
            "planned_observed_hit_rate_avg": _avg(b["hit"]),
            "drift_rate": round(b["drift"] / n, 6) if n else 0.0,
            "stall_rate_avg": _avg(b["stall"]),
            "top_residual_counts": dict(b["residual"]),
        }
    return {
        "overall": _summ(all_candidates),
        "by_workflow_family": families,
    }


def _build_strategy_metrics(per_spec) -> dict:
    from collections import defaultdict

    by_family: dict = defaultdict(lambda: {
        "n": 0,
        "pass1": 0,
        "replanned": 0,
        "family_switch": 0,
        "tool_calls": 0,
        "trigger_reasons": {},
    })
    total = {
        "n": len(per_spec),
        "with_strategy_sketch": 0,
        "replanned": 0,
        "family_switch": 0,
        "replan_rounds": 0,
        "trigger_reasons": {},
    }
    for s in per_spec:
        card = s.strategy_sketch or {}
        family = card.get("workflow_family") or "<none>"
        if s.strategy_sketch:
            total["with_strategy_sketch"] += 1
        b = by_family[family]
        b["n"] += 1
        if s.pass_at_k.get(1, False):
            b["pass1"] += 1
        if s.replanned:
            b["replanned"] += 1
            total["replanned"] += 1
        total["replan_rounds"] += int(s.replan_rounds or 0)
        for c in s.candidates:
            b["tool_calls"] += int((c.get("trace_summary") or {}).get("total_calls", 0) or 0)
            trig = c.get("replan_trigger") or {}
            reason = trig.get("reason")
            if reason and reason != "disabled":
                b["trigger_reasons"][reason] = b["trigger_reasons"].get(reason, 0) + 1
                total["trigger_reasons"][reason] = total["trigger_reasons"].get(reason, 0) + 1
            if c.get("replan_family_switch"):
                b["family_switch"] += 1
                total["family_switch"] += 1
    families = {}
    for fam, b in sorted(by_family.items()):
        n = b["n"] or 1
        families[fam] = {
            "n": b["n"],
            "pass_at_1": round(b["pass1"] / n, 4),
            "replan_rate": round(b["replanned"] / n, 4),
            "family_switch_count": b["family_switch"],
            "avg_tool_calls": round(b["tool_calls"] / n, 3),
            "trigger_reasons": b["trigger_reasons"],
        }
    n_total = total["n"] or 1
    return {
        "overall": {
            "n": total["n"],
            "strategy_sketch_rate": round(total["with_strategy_sketch"] / n_total, 4),
            "replan_rate": round(total["replanned"] / n_total, 4),
            "family_switch_count": total["family_switch"],
            "avg_replan_rounds": round(total["replan_rounds"] / n_total, 4),
            "trigger_reasons": total["trigger_reasons"],
        },
        "by_workflow_family": families,
    }


def _extras_from_workflow_result(rtl: str, trace, intermediate_rtls=()) -> dict:
    """Extract sim_pass_rate, synth_success, and formal_proven from the trace.

    Read structured metrics from ``ToolCall.artifacts`` when available and use
    return codes otherwise. Across repeated calls, take the maximum pass rate
    and the logical OR of synthesis and formal successes.
    """
    sim_pass = 0.0
    sim_seen = False
    syntax_ok = False
    synth_ok = False
    formal_proven = False
    formal_seen = False
    for c in _trace_for_rtl(rtl, trace, intermediate_rtls):
        art = getattr(c, "artifacts", None) or {}
        if c.tool in ("verilator", "iverilog", "yosys", "simulator", "synthesizer"):
            err_low = str(art.get("error_msg") or "").lower()
            compiled = (
                getattr(c, "return_code", 1) == 0
                and "compile failed" not in err_low
                and "timeout" not in err_low
                and "not on path" not in err_low
            )
            syntax_ok = syntax_ok or compiled
        if c.tool in ("verilator", "iverilog"):
            sim_seen = True
            if "pass_rate" in art:
                sim_pass = max(sim_pass, float(art["pass_rate"]))
            elif getattr(c, "return_code", 1) == 0:
                sim_pass = max(sim_pass, 1.0)
        elif c.tool == "yosys":
            if "success" in art:
                synth_ok = synth_ok or bool(art["success"])
            else:
                synth_ok = synth_ok or (getattr(c, "return_code", 1) == 0)
        elif c.tool == "sby":
            formal_seen = True
            if "proven" in art:
                formal_proven = formal_proven or bool(art["proven"])
            else:
                formal_proven = formal_proven or (getattr(c, "return_code", 1) == 0)
    out = {"syntax_ok": syntax_ok, "sim_pass_rate": sim_pass if sim_seen else 0.0,
           "synth_success": synth_ok}
    if formal_seen:
        out["formal_proven"] = formal_proven
    return out


def _candidate_rank_key(bd: dict, wf_res=None, rtl_text: str | None = None) -> tuple[float, float, int, int, float]:
    rtl_val = str(getattr(wf_res, "rtl", "") if wf_res is not None else (rtl_text or "") or "").strip()
    return (
        round(float((bd or {}).get("sim", 0.0) or 0.0), 6),
        round(float((bd or {}).get("syntax", 0.0) or 0.0), 6),
        1 if getattr(wf_res, "success", False) else 0,
        1 if rtl_val else 0,
        float((bd or {}).get("total", 0.0) or 0.0),
    )


def _preserve_partial_progress_on_failure(bd: dict, wf_res, extras: dict) -> dict:
    """Retain verified syntax/sim progress on late-timeout/failed workflows for rerank & priors."""
    if not getattr(wf_res, "success", True) and str(getattr(wf_res, "rtl", "") or "").strip():
        old_syn = float(bd.get("syntax", 0.0) or 0.0)
        old_sim = float(bd.get("sim", 0.0) or 0.0)
        if extras.get("syntax_ok"):
            bd["syntax"] = max(old_syn, 1.0)
        sim_rate = float(extras.get("sim_pass_rate", 0.0) or 0.0)
        if sim_rate > 0.0:
            bd["sim"] = max(old_sim, sim_rate)
        delta_syn = float(bd.get("syntax", 0.0) or 0.0) - old_syn
        delta_sim = float(bd.get("sim", 0.0) or 0.0) - old_sim
        if delta_syn or delta_sim:
            bd["total"] = round(
                float(bd.get("total", 0.0) or 0.0) + delta_syn * 1.0 + delta_sim * 2.0,
                4,
            )
    return bd


class EvalRunner:
    def __init__(
        self,
        workflow_generator: WorkflowGenerator,
        runtime: WorkflowRuntime,
        reward_computer: Optional[RewardComputer] = None,
        config: Optional[EvalConfig] = None,
        trace_logger: Optional[TraceLogger] = None,
        artifacts_dir: Optional[Path] = None,
    ) -> None:
        self.meta = workflow_generator
        self.runtime = runtime
        self.reward = reward_computer or RewardComputer()
        self.config = config or EvalConfig()
        if self.config.paper_model_profile != "same-backbone" and not self.config.paper_protocol:
            raise ValueError("a paper model profile requires paper_protocol")
        if self.config.paper_protocol:
            self._validate_paper_protocol()
        if self.config.replan_feedback_mode not in {"evidence", "blind"}:
            raise ValueError(
                "replan_feedback_mode must be 'evidence' or 'blind'"
            )
        self.trace_logger = trace_logger
        # Per-task artifacts: <artifacts_dir>/<task_id>/{rtl_cand{i}.sv,
        # workflow_cand{i}.py, intermediate_cand{i}_step{j}.sv, result.json}
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        if self.artifacts_dir is not None:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def _generate_workflow(self, *args, **kwargs):
        """Run the realizer under the same operation ledger as the runtime."""
        active_ledger = current_operation_ledger()
        if active_ledger is not None:
            return self.meta.generate_workflow(*args, **kwargs)
        configured = os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH")
        path = configured or (
            self.artifacts_dir / "foundation" / "operations.jsonl"
            if self.artifacts_dir is not None else None
        )
        ledger = OperationLedger(path) if path else None
        scope = ledger.scope() if ledger is not None else nullcontext()
        with scope:
            return self.meta.generate_workflow(*args, **kwargs)

    def _validate_paper_protocol(self) -> None:
        """Validate the evaluation settings against the paper protocol."""
        cfg = self.config
        errors: list[str] = []
        if tuple(cfg.pass_k) != (1,):
            errors.append("pass_k must be exactly (1,)")
        use_sketch = cfg.paper_ablation != "without-strategy-sketch"
        use_replanning = cfg.paper_ablation != "without-replanning"
        if (cfg.strategy_planner is not None) != use_sketch:
            errors.append("Strategy Planner presence must match the paper ablation")
        if cfg.online_replan != use_replanning or int(cfg.replan_max_rounds) != 1:
            errors.append("the paper ablation determines whether one replan is available")
        if cfg.replan_feedback_mode != "evidence":
            errors.append("replanning must use execution evidence")
        if not cfg.oracle_isolation or cfg.golden_tb_feedback:
            errors.append("private references and golden-testbench feedback must be sealed")
        if cfg.use_official_aux_verifier or int(cfg.official_repair_top_k) != 0:
            errors.append("official/private judging cannot be used for selection or repair")
        if cfg.run_aux_formal:
            errors.append("out-of-workflow auxiliary formal diagnostics must be disabled")
        if cfg.budget_planner is not None or cfg.tier_escalate:
            errors.append("unreported budget judging and tier escalation must be disabled")
        if not cfg.preserve_strategy_resources:
            errors.append("validated StrategySketch resources must be preserved")
        expected = dict(_DEFAULT_N_CANDIDATES_BY_TIER)
        actual = {
            str(k).upper(): int(v)
            for k, v in (cfg.n_candidates_by_tier or {}).items()
        }
        if actual != expected:
            errors.append(f"candidate panel must be {expected}")
        if cfg.candidate_budget_cap is not None:
            errors.append("candidate_budget_cap must not override the StrategySketch")
        if cfg.max_workflow_calls is not None:
            errors.append("max_workflow_calls must be unset for the reported protocol")
        expected_realization = "typed" if use_sketch else "no_planner"
        if getattr(self.meta, "realization_mode", None) != expected_realization:
            errors.append(f"Workflow Realizer must use {expected_realization} mode")
        worker = getattr(self.runtime, "llm_config", None)
        try:
            validate_paper_models(
                cfg.paper_model_profile, realizer=getattr(self.meta, "model_path", ""),
                worker=getattr(worker, "model", ""), realizer_url=getattr(self.meta, "base_url", None),
                worker_url=getattr(worker, "base_url", None),
                planner_url=getattr(cfg.strategy_planner, "base_url", None), use_planner=use_sketch,
                fixed_realizer=cfg.paper_ablation == "without-adaptive-workflow",
                planner_model=getattr(cfg.strategy_planner, "model", None),
            )
        except ValueError as exc:
            errors.append(str(exc))
        if errors:
            raise ValueError("invalid paper_protocol configuration: " + "; ".join(errors))

    def _paper_model_metadata(self) -> dict:
        if not self.config.paper_protocol:
            return {}
        return {
            "paper_model_profile": self.config.paper_model_profile,
            "paper_ablation": self.config.paper_ablation,
            "model_roles": {
                "planner": getattr(self.config.strategy_planner, "model", None),
                "realizer": getattr(self.meta, "model_path", None),
                "realizer_implementation": type(self.meta).__name__,
                "worker": self.runtime.llm_config.model,
            },
        }

    def _task_dir(self, task_id: str) -> Optional[Path]:
        if self.artifacts_dir is None:
            return None
        safe = task_directory_name(task_id)
        d = self.artifacts_dir / safe
        d.mkdir(parents=True, exist_ok=True)
        return d

    def run_one(self, spec: RTLSpec) -> SpecResult:
        cfg = self.config
        if (cfg.capture_public_replan_state or cfg.replay_public_replan_state) and (
            not cfg.oracle_isolation or cfg.golden_tb_feedback
        ):
            raise ValueError("training replan contexts require a sealed evaluator")
        replay = (
            {"replan_state": bounded_execution_state(cfg.replay_public_replan_state)}
            if cfg.replay_public_replan_state else {}
        )
        source_meta = spec.get("metadata") or {}
        spec_difficulty = spec.get("intrinsic_difficulty") or spec.get("difficulty")
        reporting_family = str(
            spec.get("reporting_family")
            or spec.get("semantic_family")
            or source_meta.get("reporting_family")
            or source_meta.get("semantic_family")
            or ""
        ).strip()
        reporting_family = _RASE_REPORTING_FAMILY_ALIASES.get(
            reporting_family.lower(), reporting_family,
        )
        frozen_risk = (
            spec.get("reporting_risk_vector")
            or spec.get("risk_vector")
            or source_meta.get("reporting_risk_vector")
            or source_meta.get("risk_vector")
        )
        has_explicit_family = bool(reporting_family)
        has_explicit_risk = frozen_risk is not None
        derived_profile = None
        if not reporting_family:
            derived_profile = public_task_risk_profile(spec)
            reporting_family = str(derived_profile["workflow_family"])
        if cfg.paper_protocol and reporting_family not in RASE_REPORTING_FAMILIES:
            raise ValueError(
                f"invalid frozen RASE reporting_family {reporting_family!r} for "
                f"task {spec.get('task_id') or '?'}"
            )
        if cfg.paper_protocol:
            if frozen_risk is None:
                derived_profile = derived_profile or public_task_risk_profile(spec)
                frozen_risk = dict(derived_profile["risk_vector"])
            if not isinstance(frozen_risk, dict) or set(frozen_risk) != set(SEMANTIC_RISKS):
                raise ValueError(
                    f"paper RASE requires the frozen ten-dimensional risk_vector "
                    f"for task {spec.get('task_id') or '?'}"
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= float(value) <= 1.0
                for value in frozen_risk.values()
            ):
                raise ValueError("frozen RASE risk_vector values must lie in [0, 1]")
        realizer_usage_before = _usage_snapshot(self.meta)
        planner_usage_before = _usage_snapshot(cfg.strategy_planner)
        budget_usage_before = _usage_snapshot(cfg.budget_planner)
        sealed_spec = spec if cfg.oracle_isolation else None
        golden_tb_feedback = bool(cfg.oracle_isolation and cfg.golden_tb_feedback)
        published_testbench = None
        if cfg.published_testbench_dir is not None:
            if not cfg.oracle_isolation or golden_tb_feedback or not cfg.paper_protocol:
                raise ValueError("Public testbench augmentation requires independent final adjudication")
            published_testbench = PublishedTestbench(spec, cfg.published_testbench_dir)
        elif cfg.paper_protocol and cfg.oracle_isolation and not golden_tb_feedback:
            if _cvdp_harness_ready(source_meta):
                published_testbench = PublicCVDPTestbench(spec)
            elif (
                str(spec.get("testbench") or "").strip()
                and "RefModule" not in str(spec.get("testbench") or "")
                and str(source_meta.get("benchmark") or "").lower()
                in {"rtllm", "rtllm-v2.0", "rtllm-v2", "rtllm-v1.1"}
            ):
                published_testbench = PublicVerilogTestbench(spec)
        trusted_reference_rtl = str(
            (sealed_spec or spec).get("reference_rtl") or ""
        ) if (not cfg.oracle_isolation or golden_tb_feedback) else ""
        method_contract = None
        method_aux_sva = None
        if cfg.oracle_isolation:
            spec, method_contract, method_aux_sva = _build_oracle_free_method_spec(
                spec,
                golden_tb_feedback=golden_tb_feedback,
                paper_protocol=cfg.paper_protocol,
                published_testbench=published_testbench,
            )
        # Classify complexity first so n_candidates can be tier-aware
        uses_public_tb = published_testbench is not None
        sr = SpecResult(
            task_id=spec["task_id"],
            oracle_isolated=bool(cfg.oracle_isolation and not golden_tb_feedback and not uses_public_tb),
            reference_isolated=cfg.oracle_isolation,
            golden_tb_feedback_enabled=bool(golden_tb_feedback or uses_public_tb),
            public_tb_feedback_enabled=uses_public_tb,
            reporting_family=reporting_family or None,
        )
        sr.task_risk_profile = (
            {
                "schema": "frozen_task_risk_v1",
                "workflow_family": reporting_family,
                "risk_vector": {key: float(frozen_risk[key]) for key in SEMANTIC_RISKS},
                "source": (
                    "predeclared_method_independent_annotation"
                    if has_explicit_family and has_explicit_risk
                    else "public_spec_metadata_interface"
                ),
            }
            if cfg.paper_protocol else public_task_risk_profile(spec)
        )
        meta = spec.get("metadata") or {}
        sr.intrinsic_difficulty = spec_difficulty or source_meta.get("difficulty")
        sr.intrinsic_S = source_meta.get("S")
        resolved_tier = resolve_difficulty(spec)
        budget = cfg.budget_planner.classify(spec) if cfg.budget_planner else None
        wall = budget.wall_timeout_sec if budget else cfg.timeout_sec
        max_calls = cfg.max_workflow_calls
        if budget is not None:
            budget_max_calls = int(budget.max_workflow_calls)
            max_calls = (
                budget_max_calls
                if max_calls is None
                else min(int(max_calls), budget_max_calls)
            )
        tier = budget.complexity.value if budget else resolved_tier
        strategy_sketch = None
        if cfg.strategy_planner is not None:
            try:
                strategy_sketch = cfg.strategy_planner.plan(spec)
                strategy_sketch = _mask_strategy_sketch(strategy_sketch, cfg.strategy_fields)
                if not cfg.preserve_strategy_resources:
                    strategy_sketch = _apply_strategy_resource_floors(strategy_sketch, spec)
                if int(cfg.min_refine_rounds or 0) > 0:
                    strategy_sketch.strategy.max_refine_rounds = max(
                        int(strategy_sketch.strategy.max_refine_rounds),
                        int(cfg.min_refine_rounds),
                    )
                    if (
                        strategy_sketch.strategy.workflow_style == "direct"
                        and strategy_sketch.strategy.max_refine_rounds >= 1
                    ):
                        strategy_sketch.strategy.workflow_style = "direct_sim_refine"
                if cfg.paper_protocol:
                    strategy_sketch = _paper_resources(strategy_sketch, spec)
                tier = strategy_sketch.difficulty.tier
                sr.strategy_sketch = strategy_sketch.to_dict()
            except Exception:
                if cfg.paper_protocol or os.getenv("RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE", "0").lower() in {
                    "1", "true", "yes",
                }:
                    raise
                strategy_sketch = None
        # Pick n_candidates per difficulty tier; CLI/env/strategy can raise the default floors.
        n_cand = max(1, int(cfg.n_candidates))
        if cfg.n_candidates_by_tier:
            tier_candidate_budget = {
                str(k).upper(): int(v) for k, v in cfg.n_candidates_by_tier.items()
            }
            if tier and tier in tier_candidate_budget:
                n_cand = max(n_cand, int(tier_candidate_budget[tier]))
        if strategy_sketch is not None and cfg.strategy_fields in ("full", "resource_only"):
            n_cand = max(1, int(strategy_sketch.strategy.num_candidates))
        if cfg.candidate_budget_cap is not None:
            n_cand = min(n_cand, max(1, int(cfg.candidate_budget_cap)))
        sr.candidate_budget = n_cand
        task_dir = self._task_dir(sr.task_id)
        audit_realizer = (
            cfg.paper_ablation != "without-adaptive-workflow"
            and getattr(self.meta, "require_validated_response", False) is True
        )
        realizer_calls = []
        generation_errors = []

        def generate(phase, index, *args, **kwargs):
            if not audit_realizer:
                return self._generate_workflow(*args, **kwargs)
            try:
                generated = self._generate_workflow(*args, **kwargs)
                if len(generated) != kwargs["n_candidates"]:
                    raise ValueError("Realizer candidate panel is incomplete")
                for offset, item in enumerate(generated):
                    md = item.metadata or {}
                    attempts = md.get("operation_receipts") or []
                    payloads = md.pop("_provider_payloads", [])
                    fallback = (cfg.paper_protocol and md.get("fallback") is True
                                and md.get("fallback_source") == "validated_sketch"
                                and len(attempts) == 3 and all(a.get("validated") is False for a in attempts))
                    accepted = md.get("fallback") is False and attempts and attempts[-1].get("validated") is True
                    if (not (fallback or accepted) or md.get("workflow_spec_validation_error")
                            or len(payloads) != len(attempts)):
                        raise ValueError("Realizer workflow has no accepted provider response")
                    code = item.workflow_code.encode("utf-8")
                    digest = hashlib.sha256(code).hexdigest()
                    relative = f"realizer_calls/{digest}.py"
                    if task_dir is not None:
                        artifact = task_dir / relative
                        artifact.parent.mkdir(exist_ok=True)
                        artifact.write_bytes(code)
                        for attempt, payload in zip(attempts, payloads):
                            response_path = f"realizer_calls/{attempt['response_sha256']}.json"
                            (task_dir / response_path).write_bytes(payload)
                            attempt["response_file"] = response_path
                    realizer_calls.append({"phase": phase, "candidate_index": index + offset,
                                           "workflow_sha256": digest, "workflow_file": relative,
                                           "validated": True, "fallback": fallback, "attempts": attempts})
                return generated
            except Exception as exc:
                # Candidate execution handles operational failures locally. Keep
                # the error so even an unaccepted replan prevents official judging.
                generation_errors.append(exc)
                raise

        reuse_initial_wf = (
            os.getenv("RTLSTRATEGIST_REUSE_INITIAL_WORKFLOW", "0").strip().lower()
            in {"1", "true", "yes", "on"}
            and n_cand > 1
        )
        if reuse_initial_wf:
            gens = generate("initial", 0,
                spec,
                reasoning_budget=cfg.reasoning_budget,
                n_candidates=1,
                strategy_sketch=sr.strategy_sketch,
                **replay,
            )
            if gens:
                base_gen = gens[0]
                base_rc = (
                    next(
                        (
                            c for c in realizer_calls
                            if c.get("phase") == "initial" and c.get("candidate_index") == 0
                        ),
                        None,
                    )
                    if audit_realizer
                    else None
                )
                for _reuse_idx in range(1, n_cand):
                    cloned = copy.deepcopy(base_gen)
                    c_md = dict(getattr(cloned, "metadata", None) or {})
                    c_md["reused_from_candidate"] = 0
                    cloned.metadata = c_md
                    gens.append(cloned)
                    if audit_realizer and base_rc is not None:
                        realizer_calls.append({
                            **copy.deepcopy(base_rc),
                            "candidate_index": _reuse_idx,
                            "reused_from_candidate": 0,
                        })
        else:
            gens = generate("initial", 0,
                spec,
                reasoning_budget=cfg.reasoning_budget,
                n_candidates=n_cand,
                strategy_sketch=sr.strategy_sketch,
                **replay,
            )
        topup_attempts = 0
        max_topup_attempts = max(n_cand * 2, n_cand + 2)
        while len(gens) < n_cand and topup_attempts < max_topup_attempts:
            topup_attempts += 1
            try:
                extra_gens = generate("initial", len(gens),
                    spec,
                    reasoning_budget=cfg.reasoning_budget,
                    n_candidates=1,
                    strategy_sketch=sr.strategy_sketch,
                    **replay,
                )
            except Exception:
                extra_gens = []
            if extra_gens:
                gens.append(extra_gens[0])
        candidate_shortfall = max(0, n_cand - len(gens))
        if budget is not None:
            sr.complexity = budget.complexity.value
            sr.tier = tier
            sr.design_type = budget.design_type
            sr.budget_reasoning = budget.reasoning
        else:
            sr.complexity = resolved_tier
            sr.tier = resolved_tier
        official_tb_record = None
        aux_contract = method_contract
        aux_tb = None
        aux_sva = method_aux_sva
        effective_module_signature = str(spec.get("module_signature") or "")
        cvdp_ready = _cvdp_harness_ready(meta)
        official_ready = bool(
            (not cfg.oracle_isolation or golden_tb_feedback)
            and
            cfg.use_official_aux_verifier
            and (
                cvdp_ready
                or (
                    spec.get("testbench")
                    and _official_tb_is_runnable_or_scored(str(spec.get("testbench") or ""))
                )
            )
        )
        live = LiveEventWriter(None, task_dir)
        live.emit(
            "task_start",
            task_id=sr.task_id,
            tier=tier,
            candidate_budget=n_cand,
            official_ready=official_ready,
        )
        if task_dir is not None:
            try:
                (task_dir / "spec.json").write_text(
                    json.dumps({
                        "task_id": spec.get("task_id"),
                        "description": spec.get("description"),
                        "module_signature": spec.get("module_signature"),
                        "difficulty": meta.get("difficulty"),
                        "complexity": sr.complexity,
                        "candidate_budget": sr.candidate_budget,
                        "strategy_sketch": sr.strategy_sketch,
                    }, indent=2, ensure_ascii=False), encoding="utf-8")
                if spec.get("testbench"):
                    (task_dir / "testbench.sv").write_text(
                        spec["testbench"], encoding="utf-8")
                if spec.get("reference_rtl"):
                    (task_dir / "reference.sv").write_text(
                        spec["reference_rtl"], encoding="utf-8")
            except Exception:
                pass
        if official_ready and not cvdp_ready:
            try:
                official_tb_record = GoldenTBManager(task_dir.parent if task_dir else None).prepare(
                    str(spec.get("testbench") or ""),
                    task_id=sr.task_id,
                )
                aux_contract = parse_module_contract(
                    module_signature=str(spec.get("module_signature") or ""),
                    description=str(spec.get("description") or ""),
                    official_tb=official_tb_record.original_tb,
                )
                effective_module_signature = format_contract_module_signature(aux_contract)
                aux_tb = AuxTBGenerator().generate(
                    aux_contract,
                    golden_tb=official_tb_record.safe_tb,
                )
                aux_sva = AuxSVAGenerator().generate(aux_contract)
                if task_dir is not None:
                    (task_dir / "contract.json").write_text(
                        json.dumps(aux_contract.to_dict(), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    (task_dir / "aux_tb.sv").write_text(aux_tb, encoding="utf-8")
                    (task_dir / "aux_sva.sv").write_text(aux_sva, encoding="utf-8")
            except Exception as e:
                official_ready = False
                if task_dir is not None:
                    try:
                        (task_dir / "aux_verifier_error.txt").write_text(
                            f"{type(e).__name__}: {e}\n", encoding="utf-8")
                    except Exception:
                        pass
        elif cfg.oracle_isolation:
            aux_tb = str(spec.get("testbench") or "")
            if task_dir is not None and aux_contract is not None:
                (task_dir / "contract.json").write_text(
                    json.dumps(aux_contract.to_dict(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                if published_testbench:
                    (task_dir / "aux_tb.sv").write_bytes(published_testbench.augmented.encode("utf-8"))
                else:
                    (task_dir / "aux_tb.sv").write_text(aux_tb, encoding="utf-8")
                (task_dir / "aux_sva.sv").write_text(str(aux_sva or ""), encoding="utf-8")
        runtime_spec = dict(spec)
        runtime_spec["reference_rtl"] = None
        if effective_module_signature:
            runtime_spec["module_signature"] = effective_module_signature

        def _execute_with_trusted_reference(workflow_code: str, **kwargs):
            candidate_index = int(kwargs.pop("eval_candidate_index", 0) or 0)
            replan_round = int(kwargs.pop("eval_replan_round", 0) or 0)
            policy_spec = kwargs.pop("_workflow_policy_spec", None)
            execution_spec = dict(runtime_spec)
            incumbent = kwargs.pop("public_incumbent_rtl", None)
            remaining_repairs = kwargs.pop("remaining_repairs", None)
            if incumbent:
                execution_spec["_public_incumbent_rtl"] = incumbent
            if type(remaining_repairs) is int:
                execution_spec["_remaining_repairs"] = max(0, remaining_repairs)
            execution_metadata = dict(execution_spec.get("metadata") or {})
            configured_seed = os.getenv("RTLSTRATEGIST_EVAL_SEED")
            if configured_seed is not None:
                execution_metadata.update({
                    "eval_seed": int(configured_seed),
                    "eval_candidate_index": candidate_index,
                    "eval_replan_round": replan_round,
                })
            execution_spec["metadata"] = execution_metadata
            local = self.runtime._live_event_local
            missing = object()
            previous = getattr(local, "trusted_reference_rtl", missing)
            if trusted_reference_rtl:
                local.trusted_reference_rtl = trusted_reference_rtl
            try:
                # The reported method uses the validated typed workflow.  A
                # hidden generic fallback would change its repair budget and
                # must therefore be an explicit failure in paper mode.
                if cfg.paper_protocol or cfg.capture_public_replan_state or cfg.replay_public_replan_state:
                    kwargs["sandbox_fallback"] = False
                execute_kwargs = dict(kwargs)
                if published_testbench:
                    execute_kwargs["published_testbench"] = published_testbench
                if policy_spec:
                    active_ledger = current_operation_ledger()
                    execute_kwargs.update({
                        "workflow_spec": policy_spec,
                        "strict_policy": True,
                        "workspace_root": (task_dir or self.artifacts_dir or Path.cwd()),
                        "run_id": f"{execution_spec.get('task_id', 'task')}-candidate-{candidate_index}-replan-{replan_round}",
                        "ledger_path": (
                            str(active_ledger.path)
                            if active_ledger is not None and active_ledger.path is not None
                            else os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH")
                            or str((task_dir or self.artifacts_dir or Path.cwd()) / "foundation" / "operations.jsonl")
                        ),
                    })
                return self.runtime.execute_workflow(
                    workflow_code,
                    execution_spec,
                    **execute_kwargs,
                )
            finally:
                if previous is missing:
                    try:
                        delattr(local, "trusted_reference_rtl")
                    except AttributeError:
                        pass
                else:
                    local.trusted_reference_rtl = previous
        n_workers = max(1, int(os.getenv("RTLSTRATEGIST_CAND_PARALLEL", "1")))
        n_workers = min(n_workers, len(gens))
        if cfg.paper_protocol:
            # The first eligible candidate in the fixed candidate order owns
            # the single outer round in this task-run.
            n_workers = 1
        outer_replan_started = False
        outer_replan_lock = threading.Lock()
        mem = getattr(self.meta, "experience_memory", None) or getattr(self.runtime, "experience_memory", None)
        mem_lock = threading.Lock() if n_workers > 1 else None
        trace_lock = threading.Lock() if (
            n_workers > 1 and self.trace_logger is not None) else None
        verifier_lock = threading.Lock() if n_workers > 1 else None
        base_family = None
        if strategy_sketch is not None:
            try:
                base_family = normalize_strategy_sketch(strategy_sketch).workflow_family
            except Exception:
                base_family = None
        base_family = base_family or "boolean_truth_table"
        submission_rtls: dict[int, str] = {}
        candidate_histories: dict[int, dict] = {i: {
            "families": [base_family],
            "attempt": 0,
            "failure_signatures": [],
            "last_failure_signature": None,
            "last_attempt_feedback": "none",
            "recent_failures": [],
            "last_family": base_family,
        } for i in range(len(gens))}

        def _candidate_history(i: int) -> dict:
            return candidate_histories.setdefault(i, {
                "families": [base_family],
                "attempt": 0,
                "failure_signatures": [],
                "last_failure_signature": None,
                "last_attempt_feedback": "none",
                "recent_failures": [],
                "last_family": base_family,
            })

        def _register_attempt(i: int, wf_res, bd: dict, *,
                              gen=None,
                              extra_feedback: str = "execution") -> None:
            h = _candidate_history(i)
            family = _candidate_family_from_gen(gen) if gen is not None else ""
            if family:
                h["families"] = _dedupe_list(h["families"] + [family])
                h["last_family"] = family
            h["attempt"] += 1
            sig = _failure_signature(wf_res)
            h["failure_signatures"].append(sig)
            h["recent_failures"] = h["failure_signatures"][-6:]
            h["last_failure_signature"] = sig
            h["last_attempt_feedback"] = extra_feedback
            h["last_bd_total"] = float((bd or {}).get("total", 0.0))

        def _build_retry_state(
            i: int,
            wf_res,
            bd: dict,
            reason: dict,
            gen=None,
            trigger_family_block: list[str] | None = None,
        ) -> dict:
            h = _candidate_history(i)
            wf_family = _candidate_family_from_gen(gen) if gen is not None else ""
            cur_family = reason.get("current_family") or wf_family or base_family
            sig = _failure_signature(wf_res)
            stagnated = _stagnation_reaches_threshold(h["recent_failures"], sig)
            blocked = list(dict.fromkeys(
                (reason.get("do_not_repeat") or []) + (trigger_family_block or []) + h["families"]
            ))
            blocked = _dedupe_list(blocked)
            suggested = _suggest_family_switch_from_history(
                cur_family,
                sig,
                blocked_families=blocked,
                allow_alt_fallback=(not cfg.paper_protocol) or stagnated,
            )
            if cfg.paper_protocol and suggested is None and not stagnated:
                blocked = [f for f in blocked if f != cur_family]
            return {
                "reason": reason.get("reason"),
                "failure_signature": sig,
                "stagnation_count": len(h["recent_failures"]),
                "failure_signature_repeats": len([x for x in h["recent_failures"] if x == sig]),
                "failure_signature_history": h["recent_failures"],
                "failure_class": reason.get("candidate_failure_class") or None,
                "current_family": cur_family,
                "do_not_repeat": blocked,
                "suggested_family_switch": suggested,
                "candidate_feedback": reason.get("candidate_feedback") or "execution_retry",
                "candidate_attempt": h["attempt"],
                "candidate_family": wf_family,
                "failure_signature_set": len(set(h["failure_signatures"])),
                "family_seen_count": len(h["families"]),
            }

        def _run_aux_and_official(rtl: str, cand_index) -> tuple[dict | None, dict | None]:
            if not official_ready or not rtl:
                return None, None
            live.emit(
                "official_aux_start",
                task_id=sr.task_id,
                candidate=cand_index,
                rtl_len=len(rtl or ""),
            )
            def _run() -> tuple[dict | None, dict | None]:
                aux_dict = None
                official_dict = None
                if cvdp_ready:
                    official_dict = run_cvdp_harness(
                        rtl,
                        meta,
                        task_dir or Path("."),
                        timeout_sec=int(cfg.official_timeout_sec),
                    )
                    trace_report = build_official_trace_report(rtl, official_dict)
                    if task_dir is not None:
                        official_path = task_dir / f"official_verdict_cand{cand_index}.json"
                        trace_path = task_dir / f"trace_report_cand{cand_index}.json"
                        official_log_path = task_dir / f"official_log_cand{cand_index}.txt"
                        official_dict["verdict_path"] = str(official_path)
                        official_dict["log_path"] = str(official_log_path)
                        official_dict["trace_report_path"] = str(trace_path)
                        official_path.write_text(
                            json.dumps(official_dict, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        trace_path.write_text(
                            json.dumps(trace_report, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        official_log_path.write_text(
                            str(official_dict.get("log") or official_dict.get("error_msg") or ""),
                            encoding="utf-8",
                        )
                    live.emit(
                        "official_done",
                        task_id=sr.task_id,
                        candidate=cand_index,
                        pass_rate=official_dict.get("pass_rate"),
                        passed=official_dict.get("passed"),
                        error_msg=official_dict.get("error_msg"),
                        simulator=official_dict.get("simulator"),
                        fallback_from=None,
                        trace_report_path=official_dict.get("trace_report_path"),
                    )
                    official_dict["trace_report_path"] = (
                        official_dict.get("trace_report_path")
                        or (str(trace_path) if task_dir is not None else None)
                    )
                    return None, official_dict
                if aux_tb:
                    aux_rtl = _prepend_reference_for_refmodule_tb(
                        rtl, aux_tb, trusted_reference_rtl)
                    aux_res, aux_sim_meta = _official_sim_with_sv_fallback(
                        aux_rtl,
                        aux_tb,
                        trusted_reference_rtl,
                        str(cfg.aux_simulator),
                        int(cfg.aux_timeout_sec),
                    )
                    aux_dict = VerificationVerdict.from_sim_result(aux_res).to_dict()
                    aux_dict.update(aux_sim_meta)
                    binding = simulation_input_hashes(rtl, aux_tb, aux_rtl)
                    aux_dict.update(binding)
                    _attach_sim_infra_failure(
                        aux_dict,
                        aux_dict.get("simulator") or str(cfg.aux_simulator),
                        aux_res,
                    )
                    if task_dir is not None:
                        aux_path = task_dir / f"aux_verdict_cand{cand_index}.json"
                        aux_log_path = task_dir / f"aux_log_cand{cand_index}.txt"
                        aux_dict["verdict_path"] = str(aux_path)
                        aux_dict["log_path"] = str(aux_log_path)
                        aux_path.write_text(
                            json.dumps(aux_dict, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        aux_log_path.write_text(
                            aux_res.log or aux_res.error_msg or "", encoding="utf-8")
                    live.emit(
                        "aux_done",
                        **binding,
                        task_id=sr.task_id,
                        candidate=cand_index,
                        pass_rate=aux_dict.get("pass_rate") if aux_dict else None,
                        passed=aux_dict.get("passed") if aux_dict else None,
                        error_msg=aux_dict.get("error_msg") if aux_dict else None,
                    )
                official_tb = (
                    official_tb_record.safe_tb
                    if official_tb_record is not None and official_tb_record.patch_report.safe
                    else str(spec.get("testbench") or "")
                )
                official_rtl = _prepend_reference_for_refmodule_tb(
                    rtl, official_tb, trusted_reference_rtl)
                off_res, official_sim_meta = _official_sim_with_sv_fallback(
                    official_rtl,
                    official_tb,
                    trusted_reference_rtl,
                    str(cfg.official_simulator),
                    int(cfg.official_timeout_sec),
                )
                official_dict = VerificationVerdict.from_sim_result(off_res).to_dict()
                official_dict.update(official_sim_meta)
                _attach_sim_infra_failure(
                    official_dict,
                    official_dict.get("simulator") or str(cfg.official_simulator),
                    off_res,
                )
                trace_report = build_official_trace_report(rtl, official_dict)
                if task_dir is not None:
                    official_path = task_dir / f"official_verdict_cand{cand_index}.json"
                    trace_path = task_dir / f"trace_report_cand{cand_index}.json"
                    official_log_path = task_dir / f"official_log_cand{cand_index}.txt"
                    official_dict["verdict_path"] = str(official_path)
                    official_dict["log_path"] = str(official_log_path)
                    official_dict["trace_report_path"] = str(trace_path)
                    official_path.write_text(
                        json.dumps(official_dict, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    trace_path.write_text(
                        json.dumps(trace_report, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    official_log_path.write_text(
                        off_res.log or off_res.error_msg or "", encoding="utf-8")
                live.emit(
                    "official_done",
                    task_id=sr.task_id,
                    candidate=cand_index,
                    pass_rate=official_dict.get("pass_rate") if official_dict else None,
                    passed=official_dict.get("passed") if official_dict else None,
                    error_msg=official_dict.get("error_msg") if official_dict else None,
                    simulator=official_dict.get("simulator") if official_dict else None,
                    fallback_from=official_dict.get("fallback_from") if official_dict else None,
                    trace_report_path=official_dict.get("trace_report_path") if official_dict else None,
                )
                official_dict["trace_report_path"] = (
                    str(task_dir / f"trace_report_cand{cand_index}.json")
                    if task_dir is not None else None
                )
                return aux_dict, official_dict
            if verifier_lock is not None:
                with verifier_lock:
                    return _run()
            return _run()

        def _score_official_silent(rtl: str) -> dict | None:
            if not official_ready or not rtl:
                return None
            if cvdp_ready:
                cvdp_tmp = tempfile.TemporaryDirectory(prefix="rtlstrategist_cvdp_silent_")
                try:
                    return run_cvdp_harness(
                        rtl,
                        meta,
                        Path(cvdp_tmp.name),
                        timeout_sec=int(cfg.official_timeout_sec),
                    )
                finally:
                    safe_cleanup_tempdir(cvdp_tmp)
            official_tb = (
                official_tb_record.safe_tb
                if official_tb_record is not None and official_tb_record.patch_report.safe
                else str(spec.get("testbench") or "")
            )
            official_rtl = _prepend_reference_for_refmodule_tb(
                rtl, official_tb, trusted_reference_rtl)
            off_res, official_sim_meta = _official_sim_with_sv_fallback(
                official_rtl,
                official_tb,
                trusted_reference_rtl,
                str(cfg.official_simulator),
                int(cfg.official_timeout_sec),
            )
            verdict = VerificationVerdict.from_sim_result(off_res).to_dict()
            verdict.update(official_sim_meta)
            _attach_sim_infra_failure(
                verdict,
                verdict.get("simulator") or str(cfg.official_simulator),
                off_res,
            )
            return verdict

        def _official_verdict_key(verdict: dict | None, gate: dict | None) -> tuple:
            if not verdict:
                return (False, -1.0, False, -1, False)
            gate_ok = bool((gate or {}).get("ok", True))
            passed = bool(verdict.get("passed"))
            pass_rate = float(verdict.get("pass_rate", 0.0) or 0.0)
            no_compile_error = not bool(verdict.get("error_msg"))
            mismatches = verdict.get("mismatches")
            mismatch_key = -int(mismatches) if isinstance(mismatches, int) else -10**9
            return (gate_ok, passed, pass_rate, no_compile_error, mismatch_key)

        def _rollback_to_best_official_rtl(wf_res, cand_index: int):
            if os.getenv("RTLSTRATEGIST_BEST_RTL_ROLLBACK", "1").strip().lower() in {"0", "false", "no", "off"}:
                return wf_res, None
            versions: list[tuple[str, str]] = []
            for j, rtl in enumerate(getattr(wf_res, "intermediate_rtls", []) or []):
                if str(rtl or "").strip():
                    versions.append((f"step{j:02d}_intermediate", str(rtl)))
            if str(getattr(wf_res, "rtl", "") or "").strip():
                versions.append(("final", str(wf_res.rtl)))
                if len(versions) == 1:
                    return wf_res, None
            best = None
            public_sim_by_sha: dict[str, tuple[bool, float]] = {}
            if not official_ready:
                for call in (getattr(wf_res, "trace", []) or []):
                    if getattr(call, "tool", None) not in {"verilator", "iverilog"}:
                        continue
                    art = getattr(call, "artifacts", None) or {}
                    sha_key = art.get("rtl_sha256")
                    if not sha_key:
                        continue
                    score = (art.get("error_msg") is None, float(art.get("pass_rate", 0.0) or 0.0))
                    if sha_key not in public_sim_by_sha or score > public_sim_by_sha[sha_key]:
                        public_sim_by_sha[sha_key] = score
            # Prefer the final version on ties, then the most recent valid edit.
            for label, rtl in reversed(versions):
                gate = gate_rtl_interface(rtl or "", effective_module_signature).to_dict()
                if not bool(gate.get("ok")):
                    continue
                verdict = _score_official_silent(rtl) if official_ready else None
                if official_ready:
                    key = _official_verdict_key(verdict, gate)
                elif public_sim_by_sha:
                    rtl_sha = hashlib.sha256(rtl.encode("utf-8")).hexdigest()
                    sim_score = public_sim_by_sha.get(rtl_sha, (False, -1.0))
                    key = (True, sim_score[0], sim_score[1])
                else:
                    key = (True,)
                if best is None or key > best["key"]:
                    best = {"label": label, "rtl": rtl, "gate": gate, "verdict": verdict, "key": key}
                if not official_ready and not public_sim_by_sha:
                    break
            if not best or best["rtl"] == (wf_res.rtl or ""):
                return wf_res, None
            returned_rtl = wf_res.rtl or ""
            before = _score_official_silent(returned_rtl) if official_ready else None
            rollback_path = None
            if task_dir is not None:
                rollback_path = task_dir / f"rtl_cand{cand_index}_best_so_far.sv"
                rollback_path.write_bytes(best["rtl"].encode("utf-8"))
                if returned_rtl:
                    (task_dir / f"rtl_cand{cand_index}_before_rollback.sv").write_bytes(returned_rtl.encode("utf-8"))
            wf_res = WorkflowResult(
                rtl=best["rtl"],
                success=bool(getattr(wf_res, "success", False)),
                trace=list(getattr(wf_res, "trace", []) or []),
                intermediate_rtls=list(getattr(wf_res, "intermediate_rtls", []) or []),
                error=getattr(wf_res, "error", None),
                wall_time_sec=float(getattr(wf_res, "wall_time_sec", 0.0) or 0.0),
                token_usage=dict(getattr(wf_res, "token_usage", {}) or {}),
            )
            info = {
                "from": "final",
                "to": best["label"],
                "before_rtl_sha256": hashlib.sha256(returned_rtl.encode("utf-8")).hexdigest(),
                "after_rtl_sha256": hashlib.sha256(best["rtl"].encode("utf-8")).hexdigest(),
                "rtl_path": str(rollback_path) if rollback_path else None,
                "before_official": before,
                "after_official": best["verdict"],
                "after_gate": best["gate"],
            }
            live.emit(
                "best_so_far_rollback",
                task_id=sr.task_id,
                candidate=cand_index,
                from_step="final",
                to_step=best["label"],
                rtl_path=str(rollback_path) if rollback_path else None,
                before_pass_rate=(before or {}).get("pass_rate") if before else None,
                after_pass_rate=(best["verdict"] or {}).get("pass_rate") if best["verdict"] else None,
            )
            return wf_res, info

        def _run_aux_formal(rtl: str, cand_index) -> dict | None:
            if not cfg.run_aux_formal or not aux_sva or not rtl:
                return None
            try:
                res = self.runtime.formal.bmc(
                    rtl,
                    aux_sva,
                    depth=int(cfg.aux_formal_depth),
                    timeout_sec=int(cfg.aux_formal_timeout_sec),
                )
                verdict = {
                    "proven": bool(getattr(res, "proven", False)),
                    "timed_out": list(getattr(res, "timed_out", []) or []),
                    "counterexamples": [
                        getattr(c, "property_name", str(c))
                        for c in (getattr(res, "counterexamples", []) or [])
                    ],
                    "error_msg": getattr(res, "error_msg", None),
                    "log_excerpt": str(getattr(res, "log", "") or "")[:4000],
                }
            except Exception as e:
                verdict = {
                    "proven": False,
                    "error": f"{type(e).__name__}: {e}",
                }
            if task_dir is not None:
                try:
                    formal_path = task_dir / f"aux_formal_verdict_cand{cand_index}.json"
                    verdict["verdict_path"] = str(formal_path)
                    formal_path.write_text(
                        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            return verdict

        def _emit_runtime_event(candidate_index: int):
            def _cb(event: str, **payload):
                live.emit(
                    event,
                    task_id=sr.task_id,
                    candidate=candidate_index,
                    **payload,
                )
            return _cb

        def _write_rtl_step(
            rtl: str,
            *,
            cand_index,
            step_label: str,
            legacy_path: Path | None = None,
        ) -> tuple[Path | None, dict]:
            gate = gate_rtl_interface(rtl or "", effective_module_signature)
            out_path = None
            if task_dir is not None:
                try:
                    cand_dir = task_dir / f"cand{cand_index}"
                    cand_dir.mkdir(parents=True, exist_ok=True)
                    out_path = cand_dir / f"{step_label}.sv"
                    out_path.write_bytes((rtl or "").encode("utf-8"))
                    write_gate(cand_dir / f"{step_label}.gate.json", gate)
                    if legacy_path is not None:
                        legacy_path.write_bytes((rtl or "").encode("utf-8"))
                except Exception:
                    out_path = None
            live.emit(
                "rtl_gate",
                task_id=sr.task_id,
                candidate=cand_index,
                step=step_label,
                rtl_path=str(out_path) if out_path else (str(legacy_path) if legacy_path else None),
                **gate.to_dict(),
            )
            return out_path or legacy_path, gate.to_dict()

        cand_timeout, cand_total_timeout = _candidate_timeout_budget(
            n_candidates=len(gens),
            n_workers=n_workers,
        )
        _task_tok_cap = int(os.getenv("RTLSTRATEGIST_TASK_TOKEN_CAP", "0") or 0)
        _task_hard_cap = int(os.getenv("RTLSTRATEGIST_TASK_HARD_TOKEN_CAP", "0") or 0)
        _stagnant_fail_cands = int(os.getenv("RTLSTRATEGIST_STAGNANT_FAIL_CANDS", "0") or 0)
        _completed_worker_tok_box = {"total": 0}

        def _cand_total_worker_tok(cand_dict: dict) -> int:
            tu = cand_dict.get("token_usage") or {}
            return int(tu.get("prompt", 0) or 0) + int(tu.get("completion", 0) or 0)

        def _should_token_budget_abort(final_map: dict[int, dict], cum_tok: int) -> str | None:
            if _task_hard_cap > 0 and cum_tok >= _task_hard_cap:
                return f"task_hard_token_cap({cum_tok}>={_task_hard_cap})"
            if _stagnant_fail_cands >= 2 and _task_tok_cap > 0 and cum_tok >= _task_tok_cap:
                fail_entries = [
                    (
                        str(final_map[k].get("failure_signature") or "").strip(),
                        float((final_map[k].get("reward") or {}).get("sim", 0.0) or 0.0),
                    )
                    for k in sorted(final_map)
                    if (final_map[k].get("reward") or {}).get("sim", 0.0) < 1.0
                ]
                if len(fail_entries) >= _stagnant_fail_cands:
                    tail = fail_entries[-_stagnant_fail_cands:]
                    tail_sigs = [s for s, _ in tail]
                    improved = (tail[-1][1] - tail[-2][1]) > 0.05
                    if tail_sigs[-1] and len(set(tail_sigs)) == 1 and not improved:
                        return f"stagnant_fail_token_cap({tail_sigs[-1]},{cum_tok}>={_task_tok_cap})"
            return None

        def _process_cand(i: int, gen):
            nonlocal outer_replan_started
            candidate_strategy_sketch = (
                dict(sr.strategy_sketch) if sr.strategy_sketch is not None else None
            )
            strategy_revisions: list[dict] = []
            live.emit(
                "candidate_start",
                task_id=sr.task_id,
                candidate=i,
                attempt=_candidate_history(i)["attempt"] + 1,
            )
            # Pre-execution dry-run with mock runtime; if workflow has
            # UnboundLocalError/AttributeError/NameError/syntax issues, re-sample
            # one fresh workflow before real LLM calls occur. Cap at 1 retry.
            dry_run_retry = 0
            dry_run_first_err = None
            hist = _candidate_history(i)
            try:
                dry_err = dry_run_with_mock(gen.workflow_code)
            except SandboxError as e:
                dry_err = f"sandbox:{e}"
            if dry_err is not None:
                dry_run_first_err = dry_err
                try:
                    new_gens = generate("dry_run_replacement", i,
                        spec, reasoning_budget=cfg.reasoning_budget,
                        n_candidates=1, replan_state={
                            "reason": "dry_run_safety_retry",
                            "failure_signature": "sandbox_error",
                            "failure_signature_history": hist["recent_failures"],
                            "do_not_repeat": hist["families"],
                            "candidate_feedback": "dry_run_retry",
                            "candidate_attempt": hist["attempt"] + 1,
                        },
                        strategy_sketch=sr.strategy_sketch,
                    )
                except Exception:
                    new_gens = []
                if new_gens:
                    cand_new = new_gens[0]
                    try:
                        dry_err2 = dry_run_with_mock(cand_new.workflow_code)
                    except SandboxError as e:
                        dry_err2 = f"sandbox:{e}"
                    # Keep the original error if the replacement also fails its dry run.
                    if dry_err2 is None:
                        gen = cand_new
                        dry_run_retry = 1
            ep_id = None
            if self.trace_logger is not None:
                if trace_lock is not None:
                    with trace_lock:
                        ep_id = self.trace_logger.start_episode(runtime_spec, gen.workflow_code)
                else:
                    ep_id = self.trace_logger.start_episode(runtime_spec, gen.workflow_code)
            prev_cb = getattr(self.runtime._live_event_local, "callback", None)
            self.runtime._live_event_local.callback = _emit_runtime_event(i)
            prev_probe_local = getattr(self.runtime, "_early_stop_probe_local", None)
            prev_probe = (
                getattr(prev_probe_local, "probe", None)
                if prev_probe_local is not None
                else getattr(self.runtime, "_official_early_stop_probe", None)
            )
            early_probe_state = {"count": 0, "seen": set()}

            def _official_early_stop_probe(rtl: str) -> dict | None:
                enabled = os.getenv("RTLSTRATEGIST_OFFICIAL_EARLY_EXIT", "1").strip().lower() not in {
                    "0", "false", "no", "off",
                }
                if not enabled or not official_ready or not rtl:
                    return None
                min_chars = int(os.getenv("RTLSTRATEGIST_OFFICIAL_EARLY_EXIT_MIN_RTL_CHARS", "32"))
                if len(rtl or "") < min_chars:
                    return None
                h = hashlib.sha256((rtl or "").encode("utf-8")).hexdigest()
                if h in early_probe_state["seen"]:
                    return None
                cap = int(os.getenv("RTLSTRATEGIST_OFFICIAL_EARLY_EXIT_MAX_PROBES", "3"))
                if early_probe_state["count"] >= max(0, cap):
                    return None
                early_probe_state["seen"].add(h)
                gate = gate_rtl_interface(rtl or "", effective_module_signature).to_dict()
                if not bool(gate.get("ok")):
                    live.emit(
                        "official_early_probe_skipped",
                        task_id=sr.task_id,
                        candidate=i,
                        skip_reason="rtl_gate_failed",
                        rtl_gate=gate,
                    )
                    return None
                early_probe_state["count"] += 1
                verdict = _score_official_silent(rtl)
                live.emit(
                    "official_early_probe_done",
                    task_id=sr.task_id,
                    candidate=i,
                    pass_rate=(verdict or {}).get("pass_rate") if verdict else None,
                    passed=(verdict or {}).get("passed") if verdict else None,
                    error_msg=(verdict or {}).get("error_msg") if verdict else None,
                    probe_count=early_probe_state["count"],
                )
                if verdict and bool(verdict.get("passed")) and float(verdict.get("pass_rate", 0.0) or 0.0) >= 1.0:
                    return verdict
                return None

            if official_ready:
                if prev_probe_local is not None:
                    prev_probe_local.probe = _official_early_stop_probe
                else:
                    setattr(self.runtime, "_official_early_stop_probe", _official_early_stop_probe)
            init_remaining_repairs = (
                (cfg.replay_public_replan_state or {}).get("remaining_budget", {})
                or {}
            ).get("max_refine_rounds")
            if (
                init_remaining_repairs is None
                and cfg.replay_public_replan_state is None
                and cfg.paper_protocol
                and cfg.online_replan
                and int(cfg.replan_max_rounds or 1) > 0
            ):
                init_wf_spec = (getattr(gen, "metadata", None) or {}).get("workflow_spec") or {}
                init_limit = (init_wf_spec.get("repair_policy") or {}).get("max_refine_rounds")
                if type(init_limit) is int and init_limit >= 2:
                    with outer_replan_lock:
                        if not outer_replan_started:
                            init_remaining_repairs = init_limit - 1
            try:
                wf_res = _execute_with_trusted_reference(
                    gen.workflow_code, timeout_sec=wall, max_calls=max_calls,
                    tier=tier, eval_candidate_index=i,
                    public_incumbent_rtl=(cfg.replay_public_replan_state or {}).get("prev_final_rtl"),
                    _workflow_policy_spec=(gen.metadata or {}).get("workflow_spec"),
                    remaining_repairs=init_remaining_repairs,
                )
            finally:
                if prev_probe_local is not None:
                    if prev_probe is None:
                        try:
                            delattr(prev_probe_local, "probe")
                        except AttributeError:
                            pass
                    else:
                        prev_probe_local.probe = prev_probe
                elif prev_probe is None:
                    try:
                        delattr(self.runtime, "_official_early_stop_probe")
                    except AttributeError:
                        pass
                else:
                    setattr(self.runtime, "_official_early_stop_probe", prev_probe)
                if prev_cb is None:
                    try:
                        delattr(self.runtime._live_event_local, "callback")
                    except AttributeError:
                        pass
                else:
                    self.runtime._live_event_local.callback = prev_cb
            wf_res, rollback_info = _rollback_to_best_official_rtl(wf_res, i)
            aggregate_token_usage = _merge_token_usage({}, wf_res.token_usage)
            if task_dir is not None:
                try:
                    workflow_artifact = task_dir / f"workflow_cand{i}.py"
                    workflow_artifact.write_bytes(gen.workflow_code.encode("utf-8"))
                    live.emit(
                        "workflow_written",
                        task_id=sr.task_id,
                        candidate=i,
                        path=str(workflow_artifact),
                        workflow_changed=True,
                    )
                    rtl_artifact = None
                    rtl_gate = None
                    if wf_res.rtl:
                        rtl_artifact = task_dir / f"rtl_cand{i}.sv"
                        _, rtl_gate = _write_rtl_step(
                            wf_res.rtl,
                            cand_index=i,
                            step_label="final",
                            legacy_path=rtl_artifact,
                        )
                    for j, ir in enumerate(wf_res.intermediate_rtls):
                        _write_rtl_step(
                            ir,
                            cand_index=i,
                            step_label=f"step{j:02d}_intermediate",
                            legacy_path=task_dir / f"intermediate_cand{i}_step{j}.sv",
                        )
                except Exception:
                    workflow_artifact = None
                    rtl_artifact = None
                    rtl_gate = None
            else:
                workflow_artifact = None
                rtl_artifact = None
                rtl_gate = gate_rtl_interface(
                    wf_res.rtl or "", effective_module_signature
                ).to_dict()
            extras = _extras_from_workflow_result(wf_res.rtl, wf_res.trace, wf_res.intermediate_rtls)
            aux_verdict, official_verdict = _run_aux_and_official(wf_res.rtl, i)
            aux_formal_verdict = _run_aux_formal(wf_res.rtl, i)
            if official_verdict is not None:
                extras["sim_pass_rate"] = float(official_verdict.get("pass_rate", 0.0) or 0.0)
                extras["syntax_ok"] = not bool(official_verdict.get("error_msg"))
            if aux_formal_verdict is not None:
                extras["formal_proven"] = bool(aux_formal_verdict.get("proven"))
            bd = _preserve_partial_progress_on_failure(
                self.reward.compute(wf_res, spec, extras=extras),
                wf_res,
                extras,
            )
            if official_verdict is not None:
                bd["sim"] = float(official_verdict.get("pass_rate", 0.0) or 0.0)
            _register_attempt(i, wf_res, bd, gen=gen)
            official_infra_class = _official_infra_failure_class(official_verdict)
            provider_infra_class = _workflow_provider_infra_failure_class(wf_res)
            candidate_infra_class = provider_infra_class or official_infra_class
            if self.trace_logger is not None and ep_id is not None:
                if trace_lock is not None:
                    with trace_lock:
                        for c in wf_res.trace:
                            self.trace_logger.log_tool_call(ep_id, c)
                        for r in wf_res.intermediate_rtls:
                            self.trace_logger.log_intermediate_rtl(ep_id, r, "intermediate")
                        self.trace_logger.end_episode(ep_id, wf_res, bd)
                else:
                    for c in wf_res.trace:
                        self.trace_logger.log_tool_call(ep_id, c)
                    for r in wf_res.intermediate_rtls:
                        self.trace_logger.log_intermediate_rtl(ep_id, r, "intermediate")
                    self.trace_logger.end_episode(ep_id, wf_res, bd)
            # C2 online re-planning: if this candidate failed verification (sim<1.0),
            # feed the execution state back to the workflow generator and re-run, upgrading THIS
            # candidate's result in place. Run-level pass uses ANY successful candidate
            # (sim>=1.0), so pass@1 can become true if any repaired candidate passes.
            # Runs inside the per-cand wall-timeout pool, so the extra exec is already
            # hang-guarded.
            public_results = [wf_res]
            replan_rounds_done = 0
            replan_trigger = {"reason": "disabled"}
            replan_history = list(hist["recent_failures"])
            if candidate_infra_class is not None:
                should_replan = False
                replan_trigger = {
                    "reason": (
                        "provider_infra_failure_no_replan"
                        if provider_infra_class is not None
                        else "official_infra_failure_no_replan"
                    ),
                    "failure_class": candidate_infra_class,
                    "failure_signature": candidate_infra_class,
                    "candidate_feedback": candidate_infra_class,
                }
            else:
                should_replan, replan_trigger = _should_trigger_replan(
                    bd, wf_res, sr.strategy_sketch,
                    failure_signature_history=replan_history,
                    blocked_families=hist["families"],
                    allow_alt_fallback=not cfg.paper_protocol,
                )
            workflow_spec_md = {}
            gen_md = getattr(gen, "metadata", None) or {}
            if isinstance(gen_md, dict) and isinstance(gen_md.get("workflow_spec"), dict):
                workflow_spec_md = gen_md.get("workflow_spec") or {}
            sea_candidate = {
                "reward": dict(bd),
                "trace_summary": _trace_summary(wf_res.trace),
                "official_verdict": official_verdict,
                "aux_verdict": aux_verdict,
                "aux_formal_verdict": aux_formal_verdict,
                "failure_signature": hist["last_failure_signature"] or _failure_signature(wf_res),
                "failure_signature_history": list(hist["failure_signatures"]),
                "dry_run_retry": dry_run_retry,
            }
            try:
                sea_replan = score_candidate(
                    sea_candidate,
                    strategy_sketch=sr.strategy_sketch,
                )
                revision_trace = _build_runtime_revision_trace(wf_res, sea_candidate)
                if revision_trace is not None:
                    sea_replan["revision_trace"] = revision_trace
                sea_trigger = _build_sea_replan_trigger(
                    sea_replan,
                    strategy_sketch=sr.strategy_sketch,
                    current_tool_schedule=list(workflow_spec_md.get("tool_schedule") or []),
                    official_improved=bd.get("sim", 0.0) >= 1.0,
                )
                if candidate_infra_class is None and sea_trigger.get("should_replan"):
                    should_replan = True
                    replan_trigger = {
                        **replan_trigger,
                        "reason": sea_trigger["reason"],
                        "failure_signature": sea_trigger["residual_dimension"],
                        "suggested_family_switch": sea_trigger.get("suggested_family_switch"),
                        "sea": sea_trigger,
                        "candidate_feedback": (
                            "sea_residual_gap:"
                            f"{sea_trigger['residual_dimension']}"
                        ),
                    }
            except Exception:
                pass
            def replan_state():
                state = _build_replan_state(
                    gen, wf_res, strategy_sketch=candidate_strategy_sketch,
                    trigger=_build_retry_state(i, wf_res, bd, replan_trigger, gen=gen),
                )
                repair = workflow_spec_md.get("repair_policy") or {}
                limit = repair.get("max_refine_rounds")
                if type(limit) is int:
                    spent = int((wf_res.token_usage or {}).get("refinement_calls", 0))
                    rem = max(0, limit - spent)
                    if limit == 0 and int(cfg.zero_budget_replan_rounds or 0) > 0:
                        rem = int(cfg.zero_budget_replan_rounds)
                    state["remaining_budget"] = {"max_refine_rounds": rem}
                return state

            replan_family_switch = False
            replan_workflow_changed = False
            replan_artifacts: list[dict[str, Any]] = []
            public_replan_state = None
            if cfg.capture_public_replan_state and should_replan and candidate_strategy_sketch:
                public_replan_state = bounded_execution_state(replan_state())
                public_replan_state["strategy_sketch"] = candidate_strategy_sketch
                public_replan_state["prev_final_rtl"] = wf_res.rtl
            may_replan = cfg.online_replan and should_replan
            replan_skipped_reason = None
            if may_replan and _task_tok_cap > 0:
                _cur_cand_tok = int(aggregate_token_usage.get("prompt", 0) or 0) + int(
                    aggregate_token_usage.get("completion", 0) or 0
                )
                if _completed_worker_tok_box["total"] + _cur_cand_tok >= _task_tok_cap:
                    may_replan = False
                    replan_skipped_reason = "task_token_cap"
                    live.emit(
                        "replan_skipped_token_cap",
                        task_id=sr.task_id,
                        candidate=i,
                        current_tokens=_completed_worker_tok_box["total"] + _cur_cand_tok,
                        cap=_task_tok_cap,
                    )
            if may_replan and cfg.paper_protocol:
                state = replan_state()
                remaining = (state.get("remaining_budget") or {}).get("max_refine_rounds", 0)
                with outer_replan_lock:
                    may_replan = bool(remaining > 0 and not outer_replan_started)
                    outer_replan_started = outer_replan_started or may_replan
            if may_replan:
                for _r in range(int(cfg.replan_max_rounds or 1)):
                    if not should_replan:
                        break
                    reasoned_trigger = _build_retry_state(
                        i, wf_res, bd, replan_trigger, gen=gen,
                    )
                    rstate = replan_state()
                    public_rstate = bounded_execution_state(rstate) if cfg.paper_protocol else rstate
                    if cfg.paper_protocol and cfg.paper_ablation == "without-strategy-sketch":
                        public_rstate["incumbent_workflow_spec"] = workflow_spec_md
                    if candidate_strategy_sketch is not None and cfg.strategy_planner is not None and hasattr(
                        cfg.strategy_planner, "revise"
                    ):
                        decision = cfg.strategy_planner.revise(
                            spec, candidate_strategy_sketch, public_rstate,
                        )
                        strategy_revisions.append(dict(decision))
                        candidate_strategy_sketch = apply_strategy_delta(
                            candidate_strategy_sketch,
                            decision.get("strategy_delta") or {},
                        )
                        if cfg.paper_protocol:
                            candidate_strategy_sketch = _paper_resources(
                                normalize_strategy_sketch(candidate_strategy_sketch), spec,
                            ).to_dict()
                        elif not cfg.preserve_strategy_resources:
                            bounded_revision = _apply_strategy_resource_floors(
                                normalize_strategy_sketch(candidate_strategy_sketch), spec,
                            )
                            candidate_strategy_sketch = bounded_revision.to_dict()
                        init_limit = (workflow_spec_md.get("repair_policy") or {}).get("max_refine_rounds")
                        replan_floor = max(
                            int(cfg.min_refine_rounds or 0),
                            int(cfg.zero_budget_replan_rounds or 0) if init_limit == 0 else 0,
                        )
                        if replan_floor > 0:
                            strat_dict = dict(candidate_strategy_sketch.get("strategy") or {})
                            if int(strat_dict.get("max_refine_rounds", 0) or 0) < 1:
                                strat_dict["max_refine_rounds"] = replan_floor
                            elif int(cfg.min_refine_rounds or 0) > 0:
                                strat_dict["max_refine_rounds"] = max(
                                    int(strat_dict.get("max_refine_rounds", 0) or 0),
                                    int(cfg.min_refine_rounds),
                                )
                            if (
                                strat_dict.get("workflow_style") == "direct"
                                and int(strat_dict.get("max_refine_rounds", 0) or 0) >= 1
                            ):
                                strat_dict["workflow_style"] = "direct_sim_refine"
                            candidate_strategy_sketch = {**candidate_strategy_sketch, "strategy": strat_dict}
                        public_rstate["strategy_revision"] = decision
                        public_rstate["strategy_sketch"] = candidate_strategy_sketch
                    try:
                        rgens = generate("replan", i,
                            spec, reasoning_budget=cfg.reasoning_budget,
                            n_candidates=1,
                            replan_state=(
                                public_rstate
                                if cfg.replan_feedback_mode == "evidence"
                                else None
                            ),
                            strategy_sketch=candidate_strategy_sketch,
                        )
                    except Exception:
                        rgens = []
                    if not rgens:
                        break
                    rgen = rgens[0]
                    changed_this_round = _workflow_changed(
                        getattr(gen, "workflow_code", None),
                        getattr(rgen, "workflow_code", None),
                    )
                    replan_workflow_changed = replan_workflow_changed or changed_this_round
                    if reasoned_trigger.get("suggested_family_switch"):
                        hist["families"] = _dedupe_list(
                            hist["families"] + [str(reasoned_trigger["suggested_family_switch"])]
                        )
                    prev_cb = getattr(self.runtime._live_event_local, "callback", None)
                    self.runtime._live_event_local.callback = _emit_runtime_event(i)
                    live.emit(
                        "replan_start",
                        task_id=sr.task_id,
                        candidate=i,
                        round=replan_rounds_done + 1,
                        workflow_changed=changed_this_round,
                        trigger=reasoned_trigger,
                    )
                    try:
                        rwf = _execute_with_trusted_reference(
                            rgen.workflow_code, timeout_sec=wall,
                            max_calls=max_calls, tier=tier,
                            eval_candidate_index=i,
                            eval_replan_round=replan_rounds_done + 1,
                            _workflow_policy_spec=(getattr(rgen, "metadata", None) or {}).get("workflow_spec"),
                            public_incumbent_rtl=wf_res.rtl if cfg.paper_protocol else None,
                            remaining_repairs=(
                                (rstate.get("remaining_budget") or {}).get("max_refine_rounds")
                                if cfg.paper_protocol else None
                            ),
                        )
                    finally:
                        if prev_cb is None:
                            try:
                                delattr(self.runtime._live_event_local, "callback")
                            except AttributeError:
                                pass
                        else:
                            self.runtime._live_event_local.callback = prev_cb
                    rwf, _ = _rollback_to_best_official_rtl(rwf, i)
                    public_results.append(rwf)
                    aggregate_token_usage = _merge_token_usage(
                        aggregate_token_usage, rwf.token_usage,
                    )
                    replan_round = replan_rounds_done + 1
                    replan_artifact: dict[str, Any] = {
                        "round": replan_round,
                        "accepted": False,
                        "workflow": None,
                        "rtl": None,
                        "intermediate_rtls": [],
                        "error": rwf.error,
                    }
                    r_provider_infra_class = _workflow_provider_infra_failure_class(rwf)
                    rworkflow_artifact = None
                    rrtl_artifact = None
                    rrtl_gate = None
                    if task_dir is not None:
                        try:
                            rworkflow_artifact = (
                                task_dir / f"workflow_cand{i}_replan{replan_round}.py"
                            )
                            rworkflow_artifact.write_bytes(rgen.workflow_code.encode("utf-8"))
                            rintermediate_artifacts = []
                            for j, ir in enumerate(rwf.intermediate_rtls):
                                path = (
                                    task_dir
                                    / f"intermediate_cand{i}_replan{replan_round}_step{j}.sv"
                                )
                                _write_rtl_step(
                                    ir,
                                    cand_index=i,
                                    step_label=(
                                        f"replan{replan_round}_step{j:02d}_intermediate"
                                    ),
                                    legacy_path=path,
                                )
                                rintermediate_artifacts.append(str(path))
                            if rwf.rtl:
                                rrtl_artifact = (
                                    task_dir / f"rtl_cand{i}_replan{replan_round}.sv"
                                )
                                _, rrtl_gate = _write_rtl_step(
                                    rwf.rtl,
                                    cand_index=i,
                                    step_label=f"replan{replan_round}_final",
                                    legacy_path=rrtl_artifact,
                                )
                            replan_artifact.update({
                                "workflow": str(rworkflow_artifact),
                                "rtl": str(rrtl_artifact) if rrtl_artifact else None,
                                "intermediate_rtls": rintermediate_artifacts,
                                "rtl_gate": rrtl_gate,
                            })
                        except Exception as exc:
                            replan_artifact["artifact_error"] = str(exc)
                    replan_artifacts.append(replan_artifact)
                    if r_provider_infra_class is not None:
                        rbd = {
                            "syntax": 0.0,
                            "sim": 0.0,
                            "synth": 0.0,
                            "formal": 0.0,
                            "cost_penalty": 0.0,
                            "complexity_bonus": 0.0,
                            "total": 0.0,
                        }
                        _register_attempt(
                            i, rwf, rbd, gen=rgen, extra_feedback="provider_infra"
                        )
                        replan_rounds_done += 1
                        candidate_infra_class = r_provider_infra_class
                        provider_infra_class = r_provider_infra_class
                        replan_trigger = {
                            "reason": "provider_infra_failure_no_replan",
                            "failure_class": r_provider_infra_class,
                            "failure_signature": r_provider_infra_class,
                            "candidate_feedback": r_provider_infra_class,
                        }
                        break
                    rextras = _extras_from_workflow_result(rwf.rtl, rwf.trace, rwf.intermediate_rtls)
                    replan_tag = f"{i}_replan{replan_rounds_done + 1}"
                    r_aux_verdict, r_official_verdict = _run_aux_and_official(
                        rwf.rtl, replan_tag)
                    r_aux_formal_verdict = _run_aux_formal(
                        rwf.rtl, replan_tag)
                    if r_official_verdict is not None:
                        rextras["sim_pass_rate"] = float(
                            r_official_verdict.get("pass_rate", 0.0) or 0.0)
                        rextras["syntax_ok"] = not bool(r_official_verdict.get("error_msg"))
                    if r_aux_formal_verdict is not None:
                        rextras["formal_proven"] = bool(r_aux_formal_verdict.get("proven"))
                    rbd = _preserve_partial_progress_on_failure(
                        self.reward.compute(rwf, spec, extras=rextras),
                        rwf,
                        rextras,
                    )
                    if r_official_verdict is not None:
                        rbd["sim"] = float(r_official_verdict.get("pass_rate", 0.0) or 0.0)
                    r_official_infra_class = _official_infra_failure_class(r_official_verdict)
                    if r_official_infra_class is not None:
                        rbd["total"] = 0.0
                    _register_attempt(i, rwf, rbd, gen=rgen, extra_feedback="replan_retry")
                    replan_rounds_done += 1
                    if r_official_infra_class is not None:
                        replan_trigger = {
                            "reason": "official_infra_failure_no_replan",
                            "failure_class": r_official_infra_class,
                            "failure_signature": r_official_infra_class,
                            "candidate_feedback": r_official_infra_class,
                        }
                        break
                    prev_family = _candidate_family_from_gen(gen)
                    next_family = _candidate_family_from_gen(rgen)
                    actual_family_switch = bool(next_family and next_family != prev_family)
                    if actual_family_switch:
                        replan_family_switch = True
                    reward_before_replan = float(bd.get("total", 0.0) or 0.0)
                    reward_after_replan = float(rbd.get("total", 0.0) or 0.0)
                    has_rtl_before = bool(str(getattr(wf_res, "rtl", "") or "").strip())
                    has_rtl_after = bool(str(getattr(rwf, "rtl", "") or "").strip())
                    replan_accepted = (
                        (has_rtl_after or not has_rtl_before)
                        and _candidate_rank_key(rbd, rwf) > _candidate_rank_key(bd, wf_res)
                    )
                    replan_artifact.update({
                        "accepted": replan_accepted,
                        "reward_before": reward_before_replan,
                        "reward_after": reward_after_replan,
                    })
                    if replan_accepted:
                        gen, wf_res, bd = rgen, rwf, rbd
                        gen_md = getattr(rgen, "metadata", None) or {}
                        aux_verdict = r_aux_verdict
                        official_verdict = r_official_verdict
                        aux_formal_verdict = r_aux_formal_verdict
                        extras = rextras
                        if task_dir is not None:
                            try:
                                rtl_artifact = rrtl_artifact
                                rtl_gate = rrtl_gate
                                workflow_artifact = rworkflow_artifact
                                live.emit(
                                    "replan_accepted",
                                    task_id=sr.task_id,
                                    candidate=i,
                                    round=replan_rounds_done,
                                    workflow_path=str(workflow_artifact),
                                    rtl_path=str(rtl_artifact),
                                    reward_before=reward_before_replan,
                                    reward_after=reward_after_replan,
                                )
                            except Exception:
                                pass
                    if bd.get("sim", 0.0) >= 1.0:
                        break
                    should_replan, replan_trigger = _should_trigger_replan(
                        rbd, rwf, candidate_strategy_sketch,
                        failure_signature_history=list(hist["recent_failures"]),
                        blocked_families=hist["families"],
                        allow_alt_fallback=not cfg.paper_protocol,
                    )
            sim_pass = bool((bd or {}).get("sim", 0.0) >= 1.0)
            cand = {
                "success": sim_pass,
                "_submission_rtl": str(wf_res.rtl or ""),
                "rtl_preview": wf_res.rtl[:200],
                "reward": dict(bd),
                "formal_proven": bool(extras.get("formal_proven", False)),
                "error": wf_res.error,
                "wall_time_sec": wf_res.wall_time_sec,
                "trace_summary": _trace_summary(wf_res.trace),
                "token_usage": aggregate_token_usage,
                "strategy_sketch": candidate_strategy_sketch,
                "generator_metadata": dict(gen_md),
                "strategy_revisions": strategy_revisions,
                "rtl_artifact": str(rtl_artifact) if rtl_artifact else None,
                "workflow_artifact": str(workflow_artifact) if workflow_artifact else None,
                "dry_run_retry": dry_run_retry,
                "dry_run_first_err": dry_run_first_err,
                "aux_verdict": aux_verdict,
                "official_verdict": official_verdict,
                "aux_formal_verdict": aux_formal_verdict,
                "replanned": replan_rounds_done > 0,
                "replan_rounds": replan_rounds_done,
                "replan_workflow_changed": replan_workflow_changed,
                "replan_trigger": replan_trigger,
                "replan_family_switch": replan_family_switch,
                "replan_artifacts": replan_artifacts,
                "failure_signature": hist["last_failure_signature"] or "",
                "failure_signature_history": list(hist["failure_signatures"]),
                "candidate_attempt": hist["attempt"],
                "candidate_feedback": hist["last_attempt_feedback"],
                "failure_class": _candidate_failure_class(bd, wf_res),
                "rtl_gate": rtl_gate,
                "best_so_far_rollback": bool(rollback_info),
                "rollback_from_step": (rollback_info or {}).get("from"),
                "rollback_to_step": (rollback_info or {}).get("to"),
                "rollback_info": rollback_info,
                "original_candidate_index": i,
                "selected": False,
            }
            if cfg.oracle_isolation and not golden_tb_feedback:
                cand["public_execution"] = public_execution_receipt(public_results)
                cand["public_eda_calls"] = sum(
                    int(call.tool in {"iverilog", "verilator", "sby", "yosys"})
                    for result in public_results for call in result.trace
                )
            if public_replan_state is not None:
                cand["public_replan_state"] = public_replan_state
            if (wf_res.token_usage or {}).get("early_official_pass"):
                cand["early_official_pass"] = True
                cand["official_early_probe_count"] = early_probe_state["count"]
            if candidate_infra_class is not None:
                cand["failure_class"] = candidate_infra_class
                cand["failure_signature"] = candidate_infra_class
                cand["infra_unresolved"] = True
                has_rtl = bool((wf_res.rtl or "").strip())
                already_progressed = bool(
                    has_rtl
                    and (
                        float((bd or {}).get("sim", 0.0) or 0.0) > 0.0
                        or (bool((rtl_gate or {}).get("ok")) and float((bd or {}).get("syntax", 0.0) or 0.0) > 0.0)
                        or (
                            provider_infra_class == "infra_provider_connection"
                            and float(wf_res.wall_time_sec or 0.0) >= 0.5 * float(cand_timeout)
                        )
                    )
                )
                cand["infra_retryable"] = bool(
                    provider_infra_class is not None and not already_progressed
                )
                cand["candidate_feedback"] = candidate_infra_class
            live.emit(
                "candidate_done",
                task_id=sr.task_id,
                candidate=i,
                success=sim_pass,
                sim=(bd or {}).get("sim"),
                total=(bd or {}).get("total"),
                failure_class=cand["failure_class"],
                rtl_gate=rtl_gate,
                replanned=replan_rounds_done > 0,
            )
            if mem is not None:
                spec_text = (spec.get("description") or "") + " " + (spec.get("module_signature") or "")
                try:
                    if sim_pass:
                        if mem_lock is not None:
                            with mem_lock:
                                mem.store(spec_text, gen.workflow_code,
                                          float(bd["total"]), trace=wf_res.trace,
                                          rtl=wf_res.rtl)
                                if hasattr(mem, "update_quality"):
                                    mem.update_quality(success=True)
                        else:
                            mem.store(spec_text, gen.workflow_code,
                                      float(bd["total"]), trace=wf_res.trace,
                                      rtl=wf_res.rtl)
                            if hasattr(mem, "update_quality"):
                                mem.update_quality(success=True)
                    elif hasattr(mem, "update_quality"):
                        if mem_lock is not None:
                            with mem_lock:
                                mem.update_quality(success=False)
                        else:
                            mem.update_quality(success=False)
                except Exception:
                    pass
            if replan_skipped_reason:
                cand["replan_skipped_reason"] = replan_skipped_reason
            should_stop = bool(cfg.early_stop_on_pass and bd.get("sim", 0.0) >= 1.0)
            if should_stop and os.getenv("RTLSTRATEGIST_EARLY_STOP_REQUIRE_SYNTH", "0").strip().lower() in {
                "1", "true", "yes", "on",
            }:
                trace_synth_ok = any(
                    getattr(tc, "tool", None) == "yosys"
                    and (
                        getattr(tc, "return_code", None) == 0
                        or bool(getattr(tc, "success", False))
                    )
                    for tc in _current_trace(wf_res)
                )
                if trace_synth_ok:
                    cand["early_stop_synth_checked"] = True
                    cand["early_stop_synth_ok"] = True
                    cand["early_stop_synth_source"] = "trace"
                elif (
                    shutil.which("yosys")
                    and getattr(self.runtime, "synthesizer", None) is not None
                    and (wf_res.rtl or "").strip()
                ):
                    try:
                        _syn = self.runtime.synthesizer.synth(wf_res.rtl)
                        _syn_ok = bool(getattr(_syn, "success", False))
                    except Exception:
                        _syn_ok = False
                    cand["early_stop_synth_checked"] = True
                    cand["early_stop_synth_ok"] = _syn_ok
                    cand["early_stop_synth_source"] = "gate"
                    live.emit(
                        "early_stop_synth_gate",
                        task_id=sr.task_id,
                        candidate=i,
                        synth_ok=_syn_ok,
                    )
                    should_stop = _syn_ok
                else:
                    cand["early_stop_synth_checked"] = False
                    cand["early_stop_synth_source"] = "unavailable"
            return i, cand, should_stop

        # Per-cand wall hard cap (RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC, default 900s = 15min).
        # Protects against silent LLM hangs in worker threads where signal.alarm
        # can't fire. Total timeout is capped by default to avoid 2h+ shard tails.

        def _fail_cand_for_timeout(i: int, timeout_kind: str = "wall", timeout_sec: float | None = None) -> dict:
            h = _candidate_history(i)
            h["attempt"] += 1
            h["failure_signatures"].append("timeout")
            h["recent_failures"] = h["failure_signatures"][-6:]
            h["last_failure_signature"] = "timeout"
            h["last_attempt_feedback"] = "timeout"
            live.emit(
                "candidate_timeout",
                task_id=sr.task_id,
                candidate=i,
                timeout_sec=cand_timeout if timeout_sec is None else timeout_sec,
                timeout_kind=timeout_kind,
            )
            effective_timeout = cand_timeout if timeout_sec is None else timeout_sec
            return {
                "success": False,
                "rtl_preview": "",
                "reward": {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                            "synth": 0.0, "formal": 0.0, "cost_penalty": 0.0,
                            "complexity_bonus": 0.0},
                "error": (
                    f"{timeout_kind}_timeout({effective_timeout:.0f}s)"
                    if timeout_kind != "wall"
                    else f"cand_wall_timeout({effective_timeout:.0f}s)"
                ),
                "wall_time_sec": float(effective_timeout),
                "trace_summary": {"tool_calls": {}, "tool_durations_sec": {}, "total_calls": 0},
                "token_usage": {},
                "dry_run_retry": 0,
                "dry_run_first_err": None,
                "timed_out": True,
                "cand_index": i,
                "failure_class": "timeout",
                "infra_retries": 0,
                "failure_signature": "timeout",
                "failure_signature_history": list(_candidate_history(i)["recent_failures"]),
                "candidate_attempt": h["attempt"],
                "candidate_feedback": "timeout",
                "original_candidate_index": i,
                "selected": False,
            }

        def _run_with_wall_timer(i: int, gen, timeout_sec: float):
            with candidate_http_deadline(timeout_sec):
                if timeout_sec <= 0:
                    return _process_cand(i, gen)
                # signal.alarm is only available on the main thread; worker threads
                # rely on the HTTP absolute deadline and future wait timeout.
                if (threading.current_thread() is not threading.main_thread()
                        or not hasattr(signal, "SIGALRM")
                        or not hasattr(signal, "alarm")):
                    # A Future only bounds the caller's wait. The repeated-run CLI
                    # additionally bounds the lifetime of the task process.
                    executor = ThreadPoolExecutor(max_workers=1)
                    future = executor.submit(copy_context().run, _process_cand, i, gen)
                    try:
                        return future.result(timeout=timeout_sec)
                    except _FuturesTimeoutError as exc:
                        future.cancel()
                        raise TimeoutError(f"cand_wall_timeout({int(timeout_sec)}s)") from exc
                    finally:
                        try:
                            executor.shutdown(wait=False, cancel_futures=True)
                        except TypeError:
                            executor.shutdown(wait=False)
                prev_handler = None
                def _timeout_handler(signum, frame):
                    raise TimeoutError(f"cand_wall_timeout({int(timeout_sec)}s)")

                try:
                    prev_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(max(1, int(math.ceil(timeout_sec))))
                    return _process_cand(i, gen)
                finally:
                    signal.alarm(0)
                    if prev_handler is not None:
                        signal.signal(signal.SIGALRM, prev_handler)

        def _replacement_gen(i: int, timeout_sec: float | None = None):
            hist = _candidate_history(i)
            cur_gen = pending.get(i) if pending else None
            pseudo = type("PseudoWF", (), {
                "error": hist.get("last_failure_signature") or "timeout",
                "trace": [],
                "rtl": "",
            })()
            failure_signature = hist.get("last_failure_signature") or "timeout"
            trigger = _build_infra_retry_state(
                i,
                cur_gen,
                hist,
                failure_signature=failure_signature,
            )
            if not trigger.get("do_not_repeat"):
                trigger["do_not_repeat"] = hist.get("families", [])
            rstate = _build_retry_state(
                i, pseudo, {"total": 0.0}, reason=trigger, gen=cur_gen,
            )
            def _generate_one():
                return generate("infra_replacement", i,
                    spec,
                    reasoning_budget=cfg.reasoning_budget,
                    n_candidates=1,
                    replan_state=_build_replan_state(
                        pseudo,
                        pseudo,
                        strategy_sketch=sr.strategy_sketch,
                        trigger=rstate,
                    ),
                    strategy_sketch=sr.strategy_sketch,
                )

            try:
                if timeout_sec is not None and timeout_sec <= 0:
                    return None
                if timeout_sec is not None and timeout_sec < float("inf"):
                    repl = _run_with_futures_timeout(
                        _generate_one,
                        timeout_sec,
                        label="infra_replacement_generation",
                    )
                else:
                    repl = _generate_one()
            except Exception:
                repl = []
            return repl[0] if repl else None

        max_infra_retries = _infra_retry_max()
        pending: dict[int, object] = {i: gen for i, gen in enumerate(gens)}
        attempts: dict[int, int] = {i: 0 for i in pending}
        final: dict[int, dict] = {}
        best_prior: dict[int, tuple[tuple[float, float, float], dict, str]] = {}
        attempt_usage_totals: dict[int, dict] = {}
        stop_after_pass = False

        def _record_attempt_usage(idx: int, cand_dict: dict) -> None:
            attempt_usage_totals[idx] = _merge_token_usage(
                attempt_usage_totals.get(idx) or {},
                cand_dict.get("token_usage"),
            )

        def _cand_score_tuple(cand_dict: dict) -> tuple[float, float, float]:
            r = cand_dict.get("reward") or {}
            return (
                float(r.get("sim", 0.0) or 0.0),
                float(r.get("syntax", 0.0) or 0.0),
                float(r.get("total", 0.0) or 0.0),
            )

        def _remember_prior(idx: int, cand_dict: dict) -> None:
            rtl_text = submission_rtls.get(idx, "")
            if not rtl_text:
                return
            score = _cand_score_tuple(cand_dict)
            if score <= (0.0, 0.0, 0.0):
                return
            if idx not in best_prior or score > best_prior[idx][0]:
                best_prior[idx] = (score, dict(cand_dict), rtl_text)

        def _restore_if_worse(idx: int, cand_dict: dict) -> dict:
            if idx not in best_prior:
                selected_cand = dict(cand_dict)
            else:
                prior_score, prior_cand, prior_rtl = best_prior[idx]
                if prior_score > _cand_score_tuple(cand_dict):
                    submission_rtls[idx] = prior_rtl
                    selected_cand = dict(prior_cand)
                    selected_cand["infra_retries"] = cand_dict.get("infra_retries", 0)
                    if "infra_unresolved" in cand_dict:
                        selected_cand["infra_unresolved"] = cand_dict["infra_unresolved"]
                else:
                    selected_cand = dict(cand_dict)
            if idx in attempt_usage_totals:
                selected_cand["token_usage"] = _merge_token_usage({}, attempt_usage_totals[idx])
            return selected_cand

        wall_deadline = time.time() + cand_total_timeout
        while pending and not stop_after_pass:
            now = time.time()
            if wall_deadline < float("inf") and now >= wall_deadline:
                for i in list(pending):
                    cand = _fail_cand_for_timeout(
                        i,
                        timeout_kind="total",
                        timeout_sec=max(0.0, cand_total_timeout),
                    )
                    cand["infra_retries"] = max(0, attempts.get(i, 0) - 1)
                    _record_attempt_usage(i, cand)
                    _mark_infra_unresolved(cand)
                    final[i] = _restore_if_worse(i, cand)
                    pending.pop(i, None)
                break

            batch_items = list(pending.items())[:max(1, n_workers)]
            for i, _ in batch_items:
                attempts[i] += 1
            wait_timeout = cand_timeout
            if wall_deadline < float("inf"):
                wait_timeout = min(cand_timeout, max(0.0, wall_deadline - time.time()))
            # For n_workers == 1, run inline so signal.alarm works on the main thread.
            if max(1, n_workers) == 1:
                i, gen = batch_items[0]
                try:
                    _, cand, should_stop = _run_with_wall_timer(i, gen, wait_timeout)
                    submission_rtls[i] = cand.pop("_submission_rtl", "")
                except TimeoutError:
                    cand = _fail_cand_for_timeout(i, timeout_kind="wall", timeout_sec=wait_timeout)
                    should_stop = False
                except Exception as e:
                    cand = _fail_cand_for_timeout(i, timeout_kind="wall", timeout_sec=wait_timeout)
                    cand["error"] = f"cand_failed({type(e).__name__}): {str(e)[:120]}"
                    cand["failure_class"] = "infra_exception"
                    should_stop = False

                cand["infra_retries"] = max(0, attempts[i] - 1)
                _record_attempt_usage(i, cand)
                _remember_prior(i, cand)
                if _should_retry_infra_candidate(cand) and attempts[i] <= max_infra_retries:
                    replacement_timeout = (
                        max(0.0, wall_deadline - time.time())
                        if wall_deadline < float("inf")
                        else None
                    )
                    repl = _replacement_gen(i, replacement_timeout)
                    if repl is None and wall_deadline < float("inf") and time.time() >= wall_deadline:
                        _mark_infra_unresolved(cand)
                        final[i] = _restore_if_worse(i, cand)
                        pending.pop(i, None)
                    else:
                        pending[i] = repl or pending[i]
                    continue
                if _is_infra_unfinished_candidate(cand):
                    _mark_infra_unresolved(cand)
                final[i] = _restore_if_worse(i, cand)
                pending.pop(i, None)
                _completed_worker_tok_box["total"] = sum(
                    _cand_total_worker_tok(c) for c in final.values()
                )
                if should_stop:
                    stop_after_pass = True
                    break
                _tok_abort = _should_token_budget_abort(final, _completed_worker_tok_box["total"])
                if _tok_abort and pending:
                    sr.adaptive_aborted = True
                    sr.adaptive_aborted_after = len(final)
                    live.emit(
                        "task_token_budget_abort",
                        task_id=sr.task_id,
                        completed_candidates=len(final),
                        cumulative_worker_tokens=_completed_worker_tok_box["total"],
                        reason=_tok_abort,
                    )
                    break
                if not cfg.paper_protocol and _should_adaptive_abort(list(final.values()), tier, len(gens)):
                    sr.adaptive_aborted = True
                    sr.adaptive_aborted_after = len(final)
                    break
                continue

            pool = ThreadPoolExecutor(max_workers=len(batch_items))
            futs_map = {
                pool.submit(copy_context().run, _run_with_wall_timer, i, gen, wait_timeout): i
                for i, gen in batch_items
            }
            if wait_timeout <= 0:
                done = set()
                not_done = set(futs_map)
            else:
                done, not_done = wait(futs_map, timeout=wait_timeout)
            try:
                for f in done:
                    i = futs_map[f]
                    try:
                        _, cand, should_stop = f.result(timeout=0)
                        submission_rtls[i] = cand.pop("_submission_rtl", "")
                    except Exception as e:
                        cand = _fail_cand_for_timeout(i)
                        cand["error"] = f"cand_failed({type(e).__name__}): {str(e)[:120]}"
                        cand["failure_class"] = "infra_exception"
                        should_stop = False
                    cand["infra_retries"] = max(0, attempts[i] - 1)
                    _record_attempt_usage(i, cand)
                    _remember_prior(i, cand)
                    if _should_retry_infra_candidate(cand) and attempts[i] <= max_infra_retries:
                        replacement_timeout = (
                            max(0.0, wall_deadline - time.time())
                            if wall_deadline < float("inf")
                            else None
                        )
                        repl = _replacement_gen(i, replacement_timeout)
                        if repl is None and wall_deadline < float("inf") and time.time() >= wall_deadline:
                            _mark_infra_unresolved(cand)
                            final[i] = _restore_if_worse(i, cand)
                            pending.pop(i, None)
                        else:
                            pending[i] = repl or pending[i]
                        continue
                    if _is_infra_unfinished_candidate(cand):
                        _mark_infra_unresolved(cand)
                    final[i] = _restore_if_worse(i, cand)
                    pending.pop(i, None)
                    if should_stop:
                        stop_after_pass = True
                        break
                for f in not_done:
                    i = futs_map[f]
                    timeout_kind = "wall"
                    if wait_timeout < cand_timeout:
                        timeout_kind = "total"
                    cand = _fail_cand_for_timeout(
                        i,
                        timeout_kind=timeout_kind,
                        timeout_sec=wait_timeout,
                    )
                    cand["infra_retries"] = max(0, attempts[i] - 1)
                    _record_attempt_usage(i, cand)
                    if _should_retry_infra_candidate(cand) and attempts[i] <= max_infra_retries:
                        replacement_timeout = (
                            max(0.0, wall_deadline - time.time())
                            if wall_deadline < float("inf")
                            else None
                        )
                        repl = _replacement_gen(i, replacement_timeout)
                        if repl is None and wall_deadline < float("inf") and time.time() >= wall_deadline:
                            _mark_infra_unresolved(cand)
                            final[i] = _restore_if_worse(i, cand)
                            pending.pop(i, None)
                        else:
                            pending[i] = repl or pending[i]
                    else:
                        _mark_infra_unresolved(cand)
                        final[i] = _restore_if_worse(i, cand)
                        pending.pop(i, None)
            finally:
                if hasattr(pool, "shutdown"):
                    try:
                        pool.shutdown(wait=False, cancel_futures=True)
                    except TypeError:
                        pool.shutdown(wait=False)
            _completed_worker_tok_box["total"] = sum(
                _cand_total_worker_tok(c) for c in final.values()
            )
            _tok_abort = _should_token_budget_abort(final, _completed_worker_tok_box["total"])
            if _tok_abort and pending:
                sr.adaptive_aborted = True
                sr.adaptive_aborted_after = len(final)
                live.emit(
                    "task_token_budget_abort",
                    task_id=sr.task_id,
                    completed_candidates=len(final),
                    cumulative_worker_tokens=_completed_worker_tok_box["total"],
                    reason=_tok_abort,
                )
                break
            if not cfg.paper_protocol and _should_adaptive_abort(list(final.values()), tier, len(gens)):
                sr.adaptive_aborted = True
                sr.adaptive_aborted_after = len(final)
                break

        sr.candidates = [final[i] for i in sorted(final)]

        # Multi-step tier escalation loop. Each
        # iteration retries the LAST workflow_code under the next-stronger tier.
        # Stops on first strict pass or when no further tier is available.
        if (cfg.tier_escalate and tier is not None and sr.candidates
                and (sr.candidates[0].get("reward") or {}).get("sim", 0.0) < 1.0):
            cur_tier = tier
            last_gen = gens[-1] if gens else None
            for step in range(int(cfg.tier_escalate_max_steps or 1)):
                # if any prior candidate already passed strict, stop
                if any((c.get("reward") or {}).get("sim", 0.0) >= 1.0 for c in sr.candidates):
                    break
                up_tier = _next_tier(cur_tier)
                if up_tier is None or last_gen is None:
                    break
                # Also gate escalation on dry-run; if the carried-over
                # workflow_code is self-explode, re-sample once before retry.
                esc_dry_run_retry = 0
                esc_dry_run_first_err = None
                try:
                    esc_dry_err = dry_run_with_mock(last_gen.workflow_code)
                except SandboxError as e:
                    esc_dry_err = f"sandbox:{e}"
                if esc_dry_err is not None:
                    esc_dry_run_first_err = esc_dry_err
                    try:
                        esc_new = self._generate_workflow(
                            spec, reasoning_budget=cfg.reasoning_budget,
                            n_candidates=1,
                        )
                    except Exception:
                        esc_new = []
                    if esc_new:
                        try:
                            esc_dry_err2 = dry_run_with_mock(esc_new[0].workflow_code)
                        except SandboxError as e:
                            esc_dry_err2 = f"sandbox:{e}"
                        if esc_dry_err2 is None:
                            last_gen = esc_new[0]
                            esc_dry_run_retry = 1
                esc_index = len(sr.candidates)
                prev_cb = getattr(self.runtime._live_event_local, "callback", None)
                self.runtime._live_event_local.callback = _emit_runtime_event(esc_index)
                live.emit(
                    "escalation_start",
                    task_id=sr.task_id,
                    candidate=esc_index,
                    step=step + 1,
                    tier=up_tier,
                )
                try:
                    wf_res2 = _execute_with_trusted_reference(
                        last_gen.workflow_code, timeout_sec=wall,
                        max_calls=max_calls, tier=up_tier,
                        eval_candidate_index=esc_index,
                    )
                finally:
                    if prev_cb is None:
                        try:
                            delattr(self.runtime._live_event_local, "callback")
                        except AttributeError:
                            pass
                    else:
                        self.runtime._live_event_local.callback = prev_cb
                esc_tag = f"{esc_index}_escalation{step + 1}"
                esc_workflow_artifact = None
                esc_rtl_artifact = None
                if task_dir is not None:
                    try:
                        esc_workflow_artifact = task_dir / f"workflow_cand{esc_index}.py"
                        esc_workflow_artifact.write_bytes(last_gen.workflow_code.encode("utf-8"))
                        if wf_res2.rtl:
                            esc_rtl_artifact = task_dir / f"rtl_cand{esc_index}.sv"
                            esc_rtl_artifact.write_bytes(wf_res2.rtl.encode("utf-8"))
                        for j, ir in enumerate(wf_res2.intermediate_rtls):
                            (task_dir / f"intermediate_cand{esc_index}_step{j}.sv").write_text(
                                ir, encoding="utf-8")
                    except Exception:
                        esc_workflow_artifact = None
                        esc_rtl_artifact = None
                extras2 = _extras_from_workflow_result(wf_res2.rtl, wf_res2.trace, wf_res2.intermediate_rtls)
                esc_aux_verdict, esc_official_verdict = _run_aux_and_official(wf_res2.rtl, esc_tag)
                esc_aux_formal_verdict = _run_aux_formal(wf_res2.rtl, esc_tag)
                if esc_official_verdict is not None:
                    extras2["sim_pass_rate"] = float(esc_official_verdict.get("pass_rate", 0.0) or 0.0)
                    extras2["syntax_ok"] = not bool(esc_official_verdict.get("error_msg"))
                if esc_aux_formal_verdict is not None:
                    extras2["formal_proven"] = bool(esc_aux_formal_verdict.get("proven"))
                bd2 = self.reward.compute(wf_res2, spec, extras=extras2)
                if esc_official_verdict is not None:
                    bd2["sim"] = float(esc_official_verdict.get("pass_rate", 0.0) or 0.0)
                prev_cand = sr.candidates[-1]
                has_rtl_prev = bool(str(prev_cand.get("rtl_preview") or "").strip())
                has_rtl_esc = bool(str(getattr(wf_res2, "rtl", "") or "").strip())
                prev_rank = (
                    round(float(prev_cand["reward"].get("sim", 0.0) or 0.0), 6),
                    round(float(prev_cand["reward"].get("syntax", 0.0) or 0.0), 6),
                    1 if prev_cand.get("success") else 0,
                    1 if has_rtl_prev else 0,
                    float(prev_cand["reward"].get("total", 0.0) or 0.0),
                )
                if (has_rtl_esc or not has_rtl_prev) and _candidate_rank_key(bd2, wf_res2) > prev_rank:
                    sr.escalated = True
                    sr.escalated_to = up_tier
                    submission_rtls[esc_index] = str(wf_res2.rtl or "")
                    sr.candidates.append({
                        "success": wf_res2.success,
                        "rtl_preview": wf_res2.rtl[:200],
                        "reward": dict(bd2),
                        "formal_proven": bool(extras2.get("formal_proven", False)),
                        "error": wf_res2.error,
                        "wall_time_sec": wf_res2.wall_time_sec,
                        "trace_summary": _trace_summary(wf_res2.trace),
                        "token_usage": dict(wf_res2.token_usage or {}),
                        "rtl_artifact": str(esc_rtl_artifact) if esc_rtl_artifact else None,
                        "workflow_artifact": str(esc_workflow_artifact) if esc_workflow_artifact else None,
                        "aux_verdict": esc_aux_verdict,
                        "official_verdict": esc_official_verdict,
                        "aux_formal_verdict": esc_aux_formal_verdict,
                        "from_escalation": True,
                        "escalation_step": step + 1,
                        "dry_run_retry": esc_dry_run_retry,
                        "dry_run_first_err": esc_dry_run_first_err,
                        "failure_class": _candidate_failure_class(bd2, wf_res2),
                        "original_candidate_index": esc_index,
                        "selected": False,
                    })
                    mem = getattr(self.meta, "experience_memory", None) or getattr(self.runtime, "experience_memory", None)
                    if mem is not None and bd2.get("total", 0.0) > 0:
                        spec_text = (spec.get("description") or "") + " " + (spec.get("module_signature") or "")
                        try:
                            mem.store(spec_text, last_gen.workflow_code,
                                      float(bd2["total"]), trace=wf_res2.trace,
                                      rtl=wf_res2.rtl)
                        except Exception:
                            pass
                else:
                    prev_cand["token_usage"] = _merge_token_usage(
                        prev_cand.get("token_usage") or {},
                        getattr(wf_res2, "token_usage", None),
                    )
                cur_tier = up_tier

        # Surface online re-planning usage at the spec level
        sr.replanned = any(c.get("replanned") for c in sr.candidates)
        sr.replan_rounds = max((c.get("replan_rounds", 0) for c in sr.candidates), default=0)
        if candidate_shortfall:
            sr.candidates.append({
                "success": False,
                "rtl_preview": "",
                "reward": {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                            "synth": 0.0, "formal": 0.0, "cost_penalty": 0.0,
                            "complexity_bonus": 0.0},
                "error": f"candidate_shortfall(expected={n_cand}, got={len(gens)})",
                "wall_time_sec": 0.0,
                "trace_summary": {"tool_calls": {}, "tool_durations_sec": {}, "total_calls": 0},
                "token_usage": {},
                "candidate_shortfall": True,
                "failure_class": "candidate_shortfall",
                "original_candidate_index": None,
                "selected": False,
            })
        sr.candidates = _rerank_candidates_for_submission(sr.candidates)

        def _run_external_official_repair(candidates: list[dict]) -> list[dict]:
            if (
                not official_ready
                or task_dir is None
                or int(cfg.official_repair_top_k or 0) <= 0
                or any((c.get("reward") or {}).get("sim", 0.0) >= 1.0 for c in candidates)
            ):
                return []
            repaired: list[dict] = []
            try:
                official_repair_timeout_sec = float(os.getenv("RTLSTRATEGIST_OFFICIAL_REPAIR_TIMEOUT_SEC", "120"))
            except ValueError:
                official_repair_timeout_sec = 120.0
            if official_repair_timeout_sec < 0:
                official_repair_timeout_sec = 0.0

            def _record_repair_gate_failure(
                source_idx: int,
                repair_idx: int,
                repaired_round: int,
                repaired_code: str,
                reference_delta: dict[str, Any],
                trace_report_path: str,
                source_gate: dict[str, Any],
                repaired_gate: dict[str, Any],
                source_candidate_rtl_path: str,
                repaired_rtl_path: Path,
            ) -> dict:
                repair_tag = f"{source_idx}_repair{repair_idx}"
                delta = {
                    "source_candidate_index": source_idx,
                    "repair_round": repaired_round,
                    "before_rtl": source_candidate_rtl_path,
                    "after_rtl": str(repaired_rtl_path),
                    "repair_rtl_fragment": repaired_code or "",
                    "trace_report": trace_report_path,
                    "reference_delta_diagnosis": reference_delta,
                    "accepted": False,
                    "acceptance_reason": "rtl_gate_failed",
                    "official_verdict": None,
                    "aux_verdict": None,
                    "aux_formal_verdict": None,
                    "rtl_gate": repaired_gate,
                }
                repair_delta_path = task_dir / f"repair_delta_cand{repair_tag}.json"
                repair_delta_path.write_text(
                    json.dumps(delta, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                return {
                    "success": False,
                    "rtl_preview": (repaired_code or "")[:200],
                    "reward": {
                        "total": 0.0,
                        "sim": 0.0,
                        "syntax": 0.0,
                        "synth": 0.0,
                        "formal": 0.0,
                        "cost_penalty": 0.0,
                        "complexity_bonus": 0.0,
                    },
                    "error": "official_repair_rejected_rtl_gate",
                    "wall_time_sec": 0.0,
                    "trace_summary": {"tool_calls": {"official_repair": 1}, "tool_durations_sec": {}, "total_calls": 1},
                    "token_usage": {},
                    "rtl_artifact": str(repaired_rtl_path),
                    "from_official_repair": True,
                    "source_candidate_index": source_idx,
                    "repair_round": repaired_round,
                    "repair_delta": str(repair_delta_path),
                    "aux_verdict": None,
                    "official_verdict": None,
                    "aux_formal_verdict": None,
                    "rtl_gate": repaired_gate,
                    "failure_class": "official_repair_gate_failed",
                    "repaired_gate": source_gate,
                    "original_candidate_index": len(candidates) + len(repaired),
                    "selected": False,
                }

            top = [c for c in candidates if not _is_infra_unfinished_candidate(c)]
            for cand in top[: int(cfg.official_repair_top_k or 0)]:
                source_idx = cand.get("original_candidate_index")
                rtl_path = cand.get("rtl_artifact")
                if not rtl_path or not Path(rtl_path).exists():
                    continue
                source_gate = cand.get("rtl_gate") or {}
                if source_gate and not bool(source_gate.get("ok", True)):
                    live.emit(
                        "official_repair_skip",
                        task_id=sr.task_id,
                        candidate=source_idx,
                        reason="source_rtl_gate_failed",
                        rtl_gate=source_gate,
                    )
                    continue
                trace_path = (cand.get("official_verdict") or {}).get("trace_report_path")
                if not trace_path or not Path(trace_path).exists():
                    continue
                rtl_before = Path(rtl_path).read_text(encoding="utf-8")
                trace_report = json.loads(Path(trace_path).read_text(encoding="utf-8"))
                cur_rtl = rtl_before
                for round_idx in range(max(1, int(cfg.official_repair_rounds or 1))):
                    reference_delta = build_reference_delta_diagnosis(
                        cur_rtl,
                        spec.get("reference_rtl"),
                        trace_report,
                    )
                    task_rules, task_rule_sources = _infer_task_rules_from_trace_report(trace_report)
                    task_rules_text = ""
                    if task_rules:
                        src_text = ", ".join(task_rule_sources or ["official_trace"])
                        task_rules_text = (
                            "<runtime_task_specific_rules>\n"
                            f"Runtime task-specific rules inferred from {src_text}; "
                            "these are derived from this run's official evidence, not hard-coded task rules.\n"
                            + "\n".join(f"- {rule}" for rule in task_rules)
                            + "\n</runtime_task_specific_rules>\n"
                        )
                    feedback = (
                        "Official golden TB failed. Use the trace report and diagnosis below as ground truth. "
                        "Apply a minimal patch to the suspect RTL block only; do not rewrite unrelated modules, "
                        "do not change the public module interface, and do not add behavior absent from the reference RTL. "
                        "Return the complete replacement RTL, not a diff or snippet: include the public top module, "
                        "all helper modules it instantiates, and every required endmodule. "
                        "The repaired RTL must be rejudged by the official golden TB.\n"
                        "<official_interface_contract>\n"
                        "Copy this public module interface exactly: same module name, port names, directions, widths, "
                        "and reset sync/async/polarity from the problem statement. Helper modules are allowed only if "
                        "the public top module still exposes this exact interface.\n"
                        f"{effective_module_signature}\n"
                        "</official_interface_contract>\n"
                        f"{task_rules_text}"
                        f"<reference_delta_diagnosis_json>\n{json.dumps(reference_delta, ensure_ascii=False)}\n"
                        "</reference_delta_diagnosis_json>\n"
                        f"<official_trace_report_json>\n{json.dumps(trace_report, ensure_ascii=False)}\n"
                        "</official_trace_report_json>\n"
                    )
                    prompt_path = task_dir / f"repair_prompt_cand{source_idx}_round{round_idx + 1}.txt"
                    prompt_path.write_text(feedback, encoding="utf-8")
                    live.emit(
                        "official_repair_start",
                        task_id=sr.task_id,
                        candidate=source_idx,
                        round=round_idx + 1,
                        trace_report=trace_path,
                        prompt_path=str(prompt_path),
                    )
                    designer_obj = getattr(self.runtime, "designer", None)
                    slot_var = getattr(designer_obj, "_usage_slot", None)
                    slot: list | None = None
                    slot_token = None
                    if isinstance(slot_var, ContextVar):
                        slot = [None]
                        slot_token = slot_var.set(slot)
                    elif hasattr(designer_obj, "_last_usage"):
                        designer_obj._last_usage = None
                    try:
                        t0 = time.time()
                        repaired_rtl = _run_with_futures_timeout(
                            lambda: self.runtime.designer.refine(cur_rtl, feedback),
                            official_repair_timeout_sec,
                            label="official_repair_refine",
                        )
                        wall_time_sec = time.time() - t0
                    except Exception as e:
                        wall_time_sec = 0.0
                        raw_u = slot[0] if slot is not None else getattr(designer_obj, "_last_usage", None)
                        repair_token_usage = {}
                        if isinstance(raw_u, dict) and (raw_u.get("prompt_tokens") or raw_u.get("completion_tokens")):
                            pm = str(raw_u.get("model") or getattr(designer_obj, "model", "unknown"))
                            pt = int(raw_u.get("prompt_tokens", 0) or 0)
                            ct = int(raw_u.get("completion_tokens", 0) or 0)
                            calls = int(raw_u.get("calls", 1) or 1)
                            repair_token_usage = {
                                "prompt": pt,
                                "completion": ct,
                                "calls": calls,
                                "by_model": {pm: {"prompt": pt, "completion": ct, "calls": calls}},
                            }
                        repaired.append({
                            "success": False,
                            "rtl_preview": cur_rtl[:200],
                            "reward": {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                                        "synth": 0.0, "formal": 0.0,
                                        "cost_penalty": 0.0, "complexity_bonus": 0.0},
                            "error": f"official_repair_failed({type(e).__name__}): {str(e)[:120]}",
                            "wall_time_sec": wall_time_sec,
                            "trace_summary": {
                                "tool_calls": {"official_repair": 1},
                                "tool_durations_sec": {"official_repair": wall_time_sec},
                                "total_calls": 1,
                            },
                            "token_usage": repair_token_usage,
                            "from_official_repair": True,
                            "source_candidate_index": source_idx,
                            "repair_round": round_idx + 1,
                            "failure_class": "official_repair_exception",
                            "repair_timeout_sec": official_repair_timeout_sec,
                            "selected": False,
                        })
                        live.emit(
                            "official_repair_exception",
                            task_id=sr.task_id,
                            candidate=source_idx,
                            round=round_idx + 1,
                            timeout_sec=official_repair_timeout_sec,
                            error=f"official_repair_failed({type(e).__name__})",
                        )
                        break
                    finally:
                        raw_u = slot[0] if slot is not None else getattr(designer_obj, "_last_usage", None)
                        if slot_token is not None and isinstance(slot_var, ContextVar):
                            slot_var.reset(slot_token)
                    repair_token_usage = {}
                    if isinstance(raw_u, dict) and (raw_u.get("prompt_tokens") or raw_u.get("completion_tokens")):
                        pm = str(raw_u.get("model") or getattr(designer_obj, "model", "unknown"))
                        pt = int(raw_u.get("prompt_tokens", 0) or 0)
                        ct = int(raw_u.get("completion_tokens", 0) or 0)
                        calls = int(raw_u.get("calls", 1) or 1)
                        repair_token_usage = {
                            "prompt": pt,
                            "completion": ct,
                            "calls": calls,
                            "by_model": {pm: {"prompt": pt, "completion": ct, "calls": calls}},
                        }
                    repair_tag = f"{source_idx}_repair{round_idx}"
                    repair_rtl_path = task_dir / f"rtl_cand{repair_tag}.sv"
                    _, repaired_gate = _write_rtl_step(
                        repaired_rtl or "",
                        cand_index=repair_tag,
                        step_label="official_repair",
                        legacy_path=repair_rtl_path,
                    )
                    if not bool(repaired_gate.get("ok")):
                        failed = _record_repair_gate_failure(
                            source_idx=source_idx,
                            repair_idx=round_idx,
                            repaired_round=round_idx + 1,
                            repaired_code=repaired_rtl or "",
                            reference_delta=reference_delta,
                            trace_report_path=trace_path,
                            source_gate=cand.get("rtl_gate", {}),
                            source_candidate_rtl_path=str(rtl_path),
                            repaired_gate=repaired_gate,
                            repaired_rtl_path=repair_rtl_path,
                        )
                        failed["token_usage"] = dict(repair_token_usage)
                        repaired.append(failed)
                        live.emit(
                            "official_repair_rejected",
                            task_id=sr.task_id,
                            candidate=source_idx,
                            round=round_idx + 1,
                            reason="rtl_gate_failed",
                            rtl_gate=repaired_gate,
                            repair_delta=str(task_dir / f"repair_delta_cand{repair_tag}.json"),
                        )
                        break
                    aux_v, off_v = _run_aux_and_official(repaired_rtl or "", repair_tag)
                    formal_v = _run_aux_formal(repaired_rtl or "", repair_tag)
                    wf_repair = WorkflowResult(
                        rtl=repaired_rtl or "",
                        success=True,
                        trace=[],
                        intermediate_rtls=[cur_rtl, repaired_rtl or ""],
                        error=None,
                        wall_time_sec=0.0,
                        token_usage=repair_token_usage,
                    )
                    extras = {
                        "sim_pass_rate": float((off_v or {}).get("pass_rate", 0.0) or 0.0),
                        "syntax_ok": not bool((off_v or {}).get("error_msg")),
                    }
                    if formal_v is not None:
                        extras["formal_proven"] = bool(formal_v.get("proven"))
                    bd = self.reward.compute(wf_repair, spec, extras=extras)
                    bd["sim"] = extras["sim_pass_rate"]
                    accepted, acceptance_reason = official_repair_improved(
                        cand.get("official_verdict"),
                        off_v,
                    )
                    delta = {
                        "source_candidate_index": source_idx,
                        "repair_round": round_idx + 1,
                        "before_rtl": str(rtl_path),
                        "after_rtl": str(repair_rtl_path),
                        "trace_report": trace_path,
                        "reference_delta_diagnosis": reference_delta,
                        "accepted": accepted,
                        "acceptance_reason": acceptance_reason,
                        "official_verdict": off_v,
                        "aux_verdict": aux_v,
                        "aux_formal_verdict": formal_v,
                    }
                    repair_delta_path = task_dir / f"repair_delta_cand{repair_tag}.json"
                    repair_delta_path.write_text(
                        json.dumps(delta, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    if not accepted:
                        cand["token_usage"] = _merge_token_usage(
                            cand.get("token_usage") or {},
                            repair_token_usage,
                        )
                        live.emit(
                            "official_repair_rejected",
                            task_id=sr.task_id,
                            candidate=source_idx,
                            round=round_idx + 1,
                            reason=acceptance_reason,
                            repair_delta=str(repair_delta_path),
                        )
                        break
                    live.emit(
                        "official_repair_accepted",
                        task_id=sr.task_id,
                        candidate=source_idx,
                        round=round_idx + 1,
                        reason=acceptance_reason,
                        sim=bd.get("sim"),
                        repair_delta=str(repair_delta_path),
                    )
                    repaired.append({
                        "success": True,
                        "rtl_preview": (repaired_rtl or "")[:200],
                        "reward": dict(bd),
                        "formal_proven": bool((formal_v or {}).get("proven")),
                        "error": None,
                        "wall_time_sec": wall_time_sec,
                        "trace_summary": {"tool_calls": {"official_repair": 1}, "tool_durations_sec": {}, "total_calls": 1},
                        "token_usage": dict(repair_token_usage),
                        "rtl_artifact": str(repair_rtl_path),
                        "from_official_repair": True,
                        "source_candidate_index": source_idx,
                        "repair_round": round_idx + 1,
                        "repair_delta": str(repair_delta_path),
                        "aux_verdict": aux_v,
                        "official_verdict": off_v,
                        "aux_formal_verdict": formal_v,
                        "rtl_gate": repaired_gate,
                        "failure_class": "pass" if bd.get("sim", 0.0) >= 1.0 else "official_repair_still_fails",
                        "original_candidate_index": len(candidates) + len(repaired),
                        "selected": False,
                    })
                    cur_rtl = repaired_rtl or cur_rtl
                    if bd.get("sim", 0.0) >= 1.0:
                        return repaired
            return repaired

        sr.candidates.extend(_run_external_official_repair(sr.candidates))
        sr.candidates = _rerank_candidates_for_submission(sr.candidates)
        selected = next((c for c in sr.candidates if c.get("selected")), None)
        selected_rtl = ""
        if selected is not None:
            selected_idx = selected.get("original_candidate_index")
            if selected_idx is not None and (
                not selected.get("timed_out") or selected.get("rtl_artifact")
            ):
                selected_rtl = submission_rtls.get(int(selected_idx), "")
            if not selected_rtl:
                src_path = selected.get("rtl_artifact")
                if src_path and Path(src_path).exists():
                    selected_rtl = Path(src_path).read_text(encoding="utf-8")
        if generation_errors:
            raise RuntimeError("Realizer evidence is incomplete before sealed judging") from generation_errors[0]
        if audit_realizer and selected_rtl:
            workflow = selected.get("workflow_artifact")
            if not workflow or not Path(workflow).is_file():
                raise ValueError("selected candidate has no retained workflow")
            actual = hashlib.sha256(Path(workflow).read_bytes()).hexdigest()
            if not any(c["candidate_index"] == selected["original_candidate_index"]
                       and c["workflow_sha256"] == actual for c in realizer_calls):
                raise ValueError("selected workflow does not match a validated Realizer output")
        if task_dir is not None and selected_rtl:
            (task_dir / "final_selected_rtl.sv").write_bytes(selected_rtl.encode("utf-8"))
            (task_dir / "final_selected_rtl.sha256").write_text(
                hashlib.sha256(selected_rtl.encode("utf-8")).hexdigest() + "\n",
                encoding="utf-8",
            )
        sealed_judge_infra_unknown = False
        if cfg.oracle_isolation:
            verdict_path = task_dir / "sealed_official_verdict.json" if task_dir is not None else None
            receipt_path = task_dir / "sealed_official_receipt.json" if task_dir is not None else None
            if selected_rtl and sealed_spec is not None:
                sealed_metadata = sealed_spec.get("metadata") or {}
                if _cvdp_harness_ready(sealed_metadata) or (
                    cfg.paper_protocol and sealed_metadata.get("benchmark") == "cvdp"
                ):
                    sr.sealed_judge_type = "cvdp_python_harness"
                    sr.sealed_official_verdict = run_sealed_cvdp_judge(
                        selected_rtl,
                        metadata=sealed_metadata,
                        timeout_sec=int(cfg.official_timeout_sec),
                        output_path=verdict_path,
                        receipt_path=receipt_path,
                    )
                else:
                    sr.sealed_judge_type = "verilog_tb"
                    sealed_aux_files = sealed_metadata.get("testbench_files")
                    sr.sealed_official_verdict = run_sealed_official_judge(
                        selected_rtl,
                        testbench=str(sealed_spec.get("testbench") or ""),
                        reference_rtl=str(sealed_spec.get("reference_rtl") or ""),
                        simulator=str(cfg.official_simulator),
                        timeout_sec=int(cfg.official_timeout_sec),
                        output_path=verdict_path,
                        receipt_path=receipt_path,
                        aux_files=sealed_aux_files if isinstance(sealed_aux_files, dict) else None,
                    )
            else:
                sr.sealed_official_verdict = {"passed": False}
            if selected is not None:
                selected["sealed_official_verdict"] = dict(sr.sealed_official_verdict)
                selected["final_rtl_sha256"] = hashlib.sha256(selected_rtl.encode("utf-8")).hexdigest()
                active_ledger = current_operation_ledger()
                ledger_binding_path: str | None = (
                    str(active_ledger.path)
                    if active_ledger is not None and active_ledger.path is not None
                    else os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH")
                )
                if not ledger_binding_path and task_dir is not None:
                    for rel_ledger in (task_dir / "foundation" / "operations.jsonl", task_dir / "operations.jsonl"):
                        if rel_ledger.is_file():
                            ledger_binding_path = str(rel_ledger)
                            break
                if not ledger_binding_path and self.artifacts_dir is not None:
                    for rel_ledger in (
                        self.artifacts_dir / "foundation" / "operations.jsonl",
                        self.artifacts_dir / "operations.jsonl",
                    ):
                        if rel_ledger.is_file():
                            ledger_binding_path = str(rel_ledger)
                            break
                selected["operation_binding"] = _candidate_operation_binding(ledger_binding_path)
                workflow_path = selected.get("workflow_artifact")
                if not workflow_path and selected.get("original_candidate_index") is not None and task_dir is not None:
                    candidate_workflow = task_dir / f"workflow_cand{selected['original_candidate_index']}.py"
                    if candidate_workflow.exists():
                        workflow_path = str(candidate_workflow)
                if workflow_path and Path(workflow_path).is_file():
                    selected["workflow_sha256"] = hashlib.sha256(Path(workflow_path).read_bytes()).hexdigest()
                rtl_path = selected.get("rtl_artifact")
                if rtl_path and Path(rtl_path).is_file():
                    selected["rtl_artifact_sha256"] = hashlib.sha256(Path(rtl_path).read_bytes()).hexdigest()
            if receipt_path is not None and receipt_path.exists():
                try:
                    sealed_judge_infra_unknown = (
                        json.loads(receipt_path.read_text(encoding="utf-8")).get("status")
                        != "succeeded"
                    )
                except (OSError, ValueError, TypeError):
                    sealed_judge_infra_unknown = True
        if task_dir is not None:
            try:
                candidate_artifacts = []
                for c in sr.candidates:
                    if c.get("candidate_shortfall"):
                        continue
                    official_v = c.get("official_verdict") or {}
                    aux_v = c.get("aux_verdict") or {}
                    formal_v = c.get("aux_formal_verdict") or {}
                    idx = c.get("original_candidate_index")
                    workflow_path = c.get("workflow_artifact")
                    if workflow_path is None and idx is not None:
                        candidate_workflow = task_dir / f"workflow_cand{idx}.py"
                        if candidate_workflow.exists():
                            workflow_path = str(candidate_workflow)
                    candidate_artifacts.append({
                        "original_candidate_index": idx,
                        "rtl": c.get("rtl_artifact"),
                        "workflow": workflow_path,
                        "aux_verdict": aux_v.get("verdict_path"),
                        "aux_log": aux_v.get("log_path"),
                        "aux_formal_verdict": formal_v.get("verdict_path"),
                        "official_verdict": official_v.get("verdict_path"),
                        "official_log": official_v.get("log_path"),
                        "trace_report": official_v.get("trace_report_path"),
                        "repair_delta": c.get("repair_delta"),
                        "replan_attempts": c.get("replan_artifacts") or [],
                        "selected": bool(c.get("selected")),
                        "from_official_repair": bool(c.get("from_official_repair")),
                    })
                manifest = {
                    "schema": (
                        "reference_isolated_public_tb_v1"
                        if uses_public_tb
                        else "oracle_isolated_sealed_judge_v1"
                        if cfg.oracle_isolation and not golden_tb_feedback
                        else "reference_isolated_golden_feedback_v1"
                        if cfg.oracle_isolation
                        else "official_golden_aux_verifier_v1"
                    ),
                    "contract": str(task_dir / "contract.json"),
                    "aux_tb": str(task_dir / "aux_tb.sv"),
                    "aux_sva": str(task_dir / "aux_sva.sv"),
                    "final_selected_rtl": str(task_dir / "final_selected_rtl.sv"),
                    "sealed_official_verdict": (
                        str(task_dir / "sealed_official_verdict.json")
                        if cfg.oracle_isolation
                        else None
                    ),
                    "sealed_official_receipt": (
                        str(task_dir / "sealed_official_receipt.json")
                        if cfg.oracle_isolation
                        else None
                    ),
                    "sealed_judge_type": sr.sealed_judge_type,
                    "candidate_count": len([c for c in sr.candidates if not c.get("candidate_shortfall")]),
                    "candidate_artifacts": candidate_artifacts,
                }
                if official_tb_record is not None:
                    manifest["official_tb"] = {
                        "original": str(task_dir / "official_tb.original.sv"),
                        "safe": str(task_dir / "official_tb.safe.sv"),
                        "patch_report": str(task_dir / "official_tb.patch_report.json"),
                    }
                (task_dir / "training_artifacts_manifest.json").write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
            except Exception:
                pass
        internal_successes = [(c.get("reward") or {}).get("sim", 0.0) >= 1.0 for c in sr.candidates]
        if cfg.oracle_isolation:
            sealed_pass = bool((sr.sealed_official_verdict or {}).get("passed"))
            for k in cfg.pass_k:
                sr.pass_at_k[k] = sealed_pass
            sr.eval_status = (
                "pass"
                if sealed_pass
                else "incomplete_infra"
                if (
                    sealed_judge_infra_unknown
                    or (bool(sr.candidates) and all(_is_infra_unfinished_candidate(c) for c in sr.candidates))
                )
                else "rtl_fail"
            )
        else:
            for k in cfg.pass_k:
                sr.pass_at_k[k] = _pass_at_k(internal_successes, k)
            if any(internal_successes):
                sr.eval_status = "pass"
            elif any(_is_infra_unfinished_candidate(c) for c in sr.candidates):
                sr.eval_status = "incomplete_infra"
            else:
                sr.eval_status = "rtl_fail"
        _attach_sea_diagnostics(sr)
        worker_tokens = sum(_candidate_token_total(candidate) for candidate in sr.candidates)
        realizer_delta = _usage_delta(_usage_snapshot(self.meta), realizer_usage_before)
        planner_delta = _usage_delta(
            _usage_snapshot(cfg.strategy_planner), planner_usage_before,
        )
        budget_delta = _usage_delta(
            _usage_snapshot(cfg.budget_planner), budget_usage_before,
        )
        sr.model_token_usage = {
            "worker": worker_tokens,
            "workflow_realizer": realizer_delta,
            "strategy_planner": planner_delta,
            "budget_judge": budget_delta,
            "raw_model_tokens": (
                worker_tokens
                + realizer_delta["prompt"] + realizer_delta["completion"]
                + planner_delta["prompt"] + planner_delta["completion"]
                + budget_delta["prompt"] + budget_delta["completion"]
            ),
        }
        selected_for_rase = next(
            (candidate for candidate in sr.candidates if candidate.get("selected")),
            sr.candidates[0] if sr.candidates else {},
        )
        selected_sea = selected_for_rase.get("sea") or {}
        coverage = selected_sea.get("coverage") or {}
        if cfg.paper_protocol:
            coverage = aggregate_coverage(
                event for candidate in sr.candidates
                if "public_execution" in candidate
                for event in evidence_events_from_candidate(candidate)
            )
        sr.rase = rase_components(
            passed=bool(sr.pass_at_k.get(1, False)),
            task_risk=sr.task_risk_profile.get("risk_vector") or {},
            evidence_coverage=coverage,
            raw_model_tokens=int(sr.model_token_usage["raw_model_tokens"]),
        )
        if task_dir is not None:
            if published_testbench:
                published_testbench.write_probe(task_dir / "published_probe.sv")
            try:
                result_path = task_dir / "result.json"
                tmp_result = task_dir / f".result.json.tmp.{os.getpid()}.{threading.get_ident()}"
                tmp_result.write_text(
                    json.dumps({
                        "task_id": sr.task_id,
                        **self._paper_model_metadata(),
                        "run_identity": cfg.run_identity,
                        "experiment_identity": cfg.experiment_identity,
                        "submitted": bool(selected_rtl),
                        "spec_digest": task_digest(sealed_spec or spec),
                        "reporting_family": sr.reporting_family,
                        **({"realizer_calls": realizer_calls} if audit_realizer else {}),
                        "eval_seed": int(os.environ["RTLSTRATEGIST_EVAL_SEED"]) if "RTLSTRATEGIST_EVAL_SEED" in os.environ else None,
                        "complexity": sr.complexity,
                        "tier": sr.tier,
                        "intrinsic_difficulty": sr.intrinsic_difficulty,
                        "candidate_budget": sr.candidate_budget,
                        "strategy_sketch": sr.strategy_sketch,
                        "model_token_usage": sr.model_token_usage,
                        "task_risk_profile": sr.task_risk_profile,
                        "rase": sr.rase,
                        "artifact_schema": (
                            "reference_isolated_public_tb_v1"
                            if uses_public_tb
                            else "oracle_isolated_sealed_judge_v1"
                            if cfg.oracle_isolation and not golden_tb_feedback
                            else "reference_isolated_golden_feedback_v1"
                            if cfg.oracle_isolation
                            else "official_golden_aux_verifier_v1"
                        ),
                        "oracle_isolated": sr.oracle_isolated,
                        "reference_isolated": sr.reference_isolated,
                        "golden_tb_feedback_enabled": sr.golden_tb_feedback_enabled,
                        "public_tb_feedback_enabled": sr.public_tb_feedback_enabled,
                        "min_refine_rounds": int(cfg.min_refine_rounds or 0),
                        "zero_budget_replan_rounds": int(cfg.zero_budget_replan_rounds or 0),
                        **({"public_testbench_augmentation": published_testbench.receipt()}
                           if published_testbench else {}),
                        "sealed_official_verdict": sr.sealed_official_verdict,
                        "sealed_official_receipt": (
                            str(task_dir / "sealed_official_receipt.json")
                            if cfg.oracle_isolation and task_dir is not None
                            else None
                        ),
                        "sealed_judge_type": sr.sealed_judge_type,
                        "pass_at_k": {str(k): bool(v) for k, v in sr.pass_at_k.items()},
                        "eval_status": sr.eval_status,
                        "candidates": sr.candidates,
                        "escalated": sr.escalated,
                        "escalated_to": sr.escalated_to,
                        "replanned": sr.replanned,
                        "replan_rounds": sr.replan_rounds,
                        "adaptive_aborted": sr.adaptive_aborted,
                        "adaptive_aborted_after": sr.adaptive_aborted_after,
                    }, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
                os.replace(tmp_result, result_path)
            except Exception:
                if cfg.run_identity or cfg.paper_protocol:
                    raise
        return sr

    def run(self, specs: list[RTLSpec], output_path: Optional[Path] = None) -> dict:
        t0 = time.time()
        per_spec: list[SpecResult] = []
        for i, spec in enumerate(specs):
            t_spec = time.time()
            sr = self.run_one(spec)
            _attach_sea_diagnostics(sr)
            per_spec.append(sr)
            passed = sr.pass_at_k.get(1, False)
            err = ""
            if sr.candidates:
                err = (sr.candidates[0].get("error") or "")[:60]
            reward_val = float((sr.candidates[0].get("reward") or {}).get("total", 0.0)) if sr.candidates else 0.0
            print(f"[{i+1}/{len(specs)}] {spec['task_id']:<28} "
                  f"pass={passed!s:<5} reward={reward_val:.2f} "
                  f"esc={sr.escalated} t={time.time()-t_spec:.1f}s err='{err}'",
                  flush=True)

        meta_usage = dict(getattr(self.meta, "usage_total", {}) or {})
        budget_usage = {}
        bp = getattr(self.config, "budget_planner", None)
        if bp is not None:
            budget_usage = dict(getattr(bp, "usage_total", {}) or {})
        strategy_usage = {}
        sp = getattr(self.config, "strategy_planner", None)
        if sp is not None:
            strategy_usage = dict(getattr(sp, "usage_total", {}) or {})

        meta_model = getattr(self.meta, "model_path", None) or "local-workflow-realizer"
        judge_model = "gemini-3-pro"
        if bp is not None:
            judge_model = getattr(bp, "model", judge_model)
        strategy_model = getattr(sp, "model", None) if sp is not None else None
        any_public_tb = bool(
            self.config.published_testbench_dir
            or any(s.public_tb_feedback_enabled for s in per_spec)
        )
        report = build_evaluation_report(
            per_spec,
            pass_k=self.config.pass_k,
            wall_time_sec=time.time() - t0,
            meta_usage=meta_usage,
            budget_usage=budget_usage,
            strategy_usage=strategy_usage,
            meta_model=meta_model,
            judge_model=judge_model,
            strategy_model=strategy_model or "local",
            strict_rase=bool(self.config.paper_protocol),
            protocol={
                "paper_protocol": bool(self.config.paper_protocol),
                **self._paper_model_metadata(),
                "pass_k": list(self.config.pass_k),
                "typed_workflow_spec": getattr(self.meta, "realization_mode", None) == "typed",
                "online_replan": bool(self.config.online_replan),
                "replan_max_rounds": int(self.config.replan_max_rounds),
                "oracle_isolation": bool(self.config.oracle_isolation and not any_public_tb),
                "reference_isolation": bool(self.config.oracle_isolation),
                "golden_tb_feedback": bool(self.config.golden_tb_feedback or any_public_tb),
                "public_tb_feedback": any_public_tb,
                "min_refine_rounds": int(self.config.min_refine_rounds or 0),
                "zero_budget_replan_rounds": int(self.config.zero_budget_replan_rounds or 0),
                "n_candidates_by_tier": dict(self.config.n_candidates_by_tier or {}),
                "max_workflow_calls": self.config.max_workflow_calls,
            },
        )
        report["per_spec"] = [
            {
                "task_id": s.task_id,
                "run_identity": self.config.run_identity,
                "eval_seed": int(os.environ["RTLSTRATEGIST_EVAL_SEED"]) if os.getenv("RTLSTRATEGIST_EVAL_SEED") else None,
                "reporting_family": s.reporting_family,
                "pass_at_k": {str(k): v for k, v in s.pass_at_k.items()},
                "eval_status": s.eval_status,
                "oracle_isolated": s.oracle_isolated,
                "reference_isolated": s.reference_isolated,
                "golden_tb_feedback_enabled": s.golden_tb_feedback_enabled,
                "public_tb_feedback_enabled": s.public_tb_feedback_enabled,
                "sealed_official_verdict": s.sealed_official_verdict,
                "sealed_judge_type": s.sealed_judge_type,
                "complexity": s.complexity,
                "tier": s.tier,
                "design_type": s.design_type,
                "budget_reasoning": s.budget_reasoning,
                "intrinsic_difficulty": s.intrinsic_difficulty,
                "intrinsic_S": s.intrinsic_S,
                "candidate_budget": s.candidate_budget,
                "strategy_sketch": s.strategy_sketch,
                "model_token_usage": s.model_token_usage,
                "task_risk_profile": s.task_risk_profile,
                "rase": s.rase,
                "escalated": s.escalated,
                "escalated_to": s.escalated_to,
                "replanned": s.replanned,
                "replan_rounds": s.replan_rounds,
                "candidates": s.candidates,
            }
            for s in per_spec
        ]
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
            tmp_out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            os.replace(tmp_out, output_path)
        return report
