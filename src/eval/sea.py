"""Measure semantic-risk coverage from saved strategy and evidence artifacts."""
from __future__ import annotations

import hashlib
import re
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.meta_agent.difficulty import resolve as resolve_difficulty
from src.meta_agent.strategy_sketch import (
    WORKFLOW_FAMILIES,
    StrategySketch,
    normalize_strategy_sketch,
)
from src.meta_agent.workflow_spec import WorkflowSpec, workflow_spec_from_sketch


RASE_REPORTING_FAMILIES: tuple[str, ...] = WORKFLOW_FAMILIES

SEMANTIC_RISKS: tuple[str, ...] = (
    "width",
    "signedness",
    "overflow",
    "special",
    "combinational",
    "state",
    "timing",
    "protocol",
    "storage",
    "reset",
)

EVIDENCE_MODALITIES: tuple[str, ...] = (
    "syntax",
    "official_simulation",
    "official_trace",
    "reference_delta",
    "formal",
    "sva",
    "synthesis",
    "aux_simulation",
    "llm_hint",
)

RELIABILITY: dict[str, float] = {
    "syntax": 0.55,
    "official_simulation": 1.00,
    "official_trace": 0.90,
    "reference_delta": 0.85,
    "formal": 0.85,
    "sva": 0.70,
    "synthesis": 0.60,
    "aux_simulation": 0.55,
    "llm_hint": 0.30,
}

MODALITY_TO_RISK: dict[str, dict[str, float]] = {
    "syntax": {
        "width": 0.65, "signedness": 0.25, "overflow": 0.10,
        "special": 0.10, "combinational": 0.45, "state": 0.20,
        "timing": 0.15, "protocol": 0.10, "storage": 0.20,
        "reset": 0.10,
    },
    "official_simulation": {
        "width": 0.35, "signedness": 0.25, "overflow": 0.35, "special": 0.35,
        "combinational": 0.45, "state": 0.45, "timing": 0.45,
        "protocol": 0.35, "storage": 0.35, "reset": 0.35,
    },
    "official_trace": {
        "state": 0.90, "timing": 0.90, "protocol": 0.75,
        "storage": 0.70, "width": 0.45, "overflow": 0.45,
        "signedness": 0.35, "special": 0.50, "reset": 0.55,
        "combinational": 0.45,
    },
    "reference_delta": {
        "special": 1.00, "overflow": 0.80, "width": 0.65,
        "signedness": 0.55, "combinational": 0.45, "state": 0.45,
        "timing": 0.40, "protocol": 0.45, "storage": 0.45,
        "reset": 0.35,
    },
    "formal": {
        "protocol": 0.95, "state": 0.85, "timing": 0.75,
        "storage": 0.80, "reset": 0.55, "overflow": 0.45,
        "width": 0.45,
    },
    "sva": {
        "protocol": 0.75, "state": 0.65, "timing": 0.60,
        "storage": 0.55, "reset": 0.45, "overflow": 0.35,
    },
    "synthesis": {
        "width": 0.75, "signedness": 0.35, "combinational": 0.65,
        "storage": 0.40, "reset": 0.25,
    },
    "aux_simulation": {
        "combinational": 0.45, "state": 0.35, "timing": 0.35,
        "protocol": 0.30, "storage": 0.30, "width": 0.30,
        "overflow": 0.30, "special": 0.25, "reset": 0.25,
    },
    "llm_hint": {
        "width": 0.25, "signedness": 0.25, "overflow": 0.25,
        "special": 0.25, "combinational": 0.25, "state": 0.25,
        "timing": 0.25, "protocol": 0.25, "storage": 0.25,
        "reset": 0.25,
    },
}

RISK_TAG_TO_SEM: dict[str, dict[str, float]] = {
    "signature_mismatch": {"width": 0.8, "combinational": 0.4},
    "width_mismatch": {"width": 1.0},
    "reset_polarity": {"reset": 1.0, "timing": 0.35},
    "reset_value": {"reset": 1.0, "state": 0.4},
    "off_by_one_cycle": {"timing": 1.0, "state": 0.45},
    "blocking_nonblocking": {"timing": 0.75, "state": 0.55},
    "incomplete_case": {"combinational": 0.65, "state": 0.55, "special": 0.35},
    "latch_inference": {"combinational": 0.75, "state": 0.45},
    "state_transition_error": {"state": 1.0, "timing": 0.35},
    "enable_condition_error": {"state": 0.55, "timing": 0.55, "protocol": 0.35},
    "handshake_violation": {"protocol": 1.0, "timing": 0.55, "state": 0.35},
    "counter_wraparound": {"overflow": 0.75, "timing": 0.45, "state": 0.45},
    "testbench_strictness": {"special": 0.45, "timing": 0.35, "reset": 0.25},
}

DESIGN_TYPE_TO_SEM: dict[str, dict[str, float]] = {
    "combinational": {"combinational": 1.0},
    "sequential": {"state": 0.55, "timing": 0.75, "reset": 0.35},
    "counter": {"state": 0.55, "timing": 0.55, "overflow": 0.65, "reset": 0.35},
    "shift_register": {"state": 0.55, "timing": 0.75, "storage": 0.35},
    "fsm": {"state": 1.0, "timing": 0.55, "reset": 0.35},
    "protocol": {"protocol": 1.0, "state": 0.55, "timing": 0.55},
    "memory": {"storage": 1.0, "timing": 0.45, "protocol": 0.35},
    "arithmetic": {"width": 0.70, "signedness": 0.55, "overflow": 0.75, "combinational": 0.45},
    "pipeline": {"timing": 0.85, "state": 0.65, "storage": 0.45},
}

FAMILY_TO_SEM: dict[str, dict[str, float]] = {
    "boolean_truth_table": {"combinational": 1.0, "special": 0.25},
    "datapath_arithmetic": {"width": 0.80, "signedness": 0.65, "overflow": 0.85, "special": 0.45},
    "cycle_timing_sequential": {"timing": 1.0, "state": 0.70, "reset": 0.45},
    "fsm_state_table": {"state": 1.0, "timing": 0.65, "reset": 0.35},
    "protocol_transaction": {"protocol": 1.0, "timing": 0.70, "state": 0.55},
    "storage_pointer": {"storage": 1.0, "timing": 0.55, "state": 0.45, "protocol": 0.35},
    "recurrence_cellular": {"state": 0.65, "timing": 0.50, "width": 0.45, "combinational": 0.45},
}

FAILURE_SIGNATURE_TO_SEM: dict[str, dict[str, float]] = {
    "protocol_handshake": {"protocol": 1.0, "timing": 0.60, "state": 0.45},
    "storage_pointer": {"storage": 1.0, "timing": 0.55, "state": 0.45},
    "fsm_transition": {"state": 1.0, "timing": 0.50, "reset": 0.25},
    "recurrence_cellular": {"state": 0.75, "timing": 0.45, "width": 0.45},
    "datapath_arithmetic": {"width": 0.80, "signedness": 0.65, "overflow": 0.75, "special": 0.45},
    "cycle_timing": {"timing": 1.0, "state": 0.55, "reset": 0.45},
    "generic_sim_failure": {"combinational": 0.35, "state": 0.35, "timing": 0.35},
    "sim_fail_no_evidence": {},
}


@dataclass(frozen=True)
class EvidenceEvent:
    modality: str
    risk_vector: dict[str, float]
    reliability: float = 1.0
    dup_key: tuple[str, str] | None = None
    cost: float = 0.0
    timestamp: float | None = None


def _zero() -> dict[str, float]:
    return {k: 0.0 for k in SEMANTIC_RISKS}


def _merge_max(dst: dict[str, float], src: dict[str, float], scale: float = 1.0) -> None:
    for k, v in src.items():
        if k in dst:
            dst[k] = max(dst[k], max(0.0, min(1.0, float(v) * scale)))


def _normalize(vec: dict[str, float]) -> dict[str, float]:
    return {k: max(0.0, min(1.0, float(vec.get(k, 0.0) or 0.0))) for k in SEMANTIC_RISKS}


def _word_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    alts = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9_])(?:{alts})(?![a-z0-9_])", re.I)


_TEXT_RISK_CHECKS: list[tuple[re.Pattern[str], dict[str, float]]] = [
    (_word_pattern(("width", "slice", "bit", "bits", "trunc")), {"width": 0.70}),
    (_word_pattern(("signed", "unsigned", "sign extension")), {"signedness": 0.75}),
    (_word_pattern(("overflow", "underflow", "wrap", "round", "guard", "sticky")), {"overflow": 0.70, "special": 0.45}),
    (_word_pattern(("nan", "inf", "denormal", "subnormal", "special", "zero")), {"special": 0.75}),
    (_word_pattern(("combinational", "procasswire", "syntax")), {"combinational": 0.65}),
    (_word_pattern(("state", "fsm", "transition")), {"state": 0.70}),
    (_word_pattern(("cycle", "posedge", "latency", "timing", "off-by-one", "off by one")), {"timing": 0.70}),
    (_word_pattern(("valid", "ready", "handshake", "req", "ack", "grant", "axi", "apb")), {"protocol": 0.75}),
    (_word_pattern(("fifo", "memory", "ram", "pointer", "ptr", "addr", "read", "write")), {"storage": 0.75}),
    (_word_pattern(("reset", "rst")), {"reset": 0.70}),
]


def _text_risk(text: str) -> dict[str, float]:
    t = str(text or "")
    out = _zero()
    for pattern, vec in _TEXT_RISK_CHECKS:
        if pattern.search(t):
            _merge_max(out, vec)
    return out


def _public_task_text(spec: dict[str, Any]) -> str:
    metadata = spec.get("metadata") if isinstance(spec.get("metadata"), dict) else {}
    public_metadata = {
        key: metadata.get(key)
        for key in ("benchmark", "category", "difficulty", "task_family", "task_type")
        if metadata.get(key) is not None
    }
    return "\n".join([
        str(spec.get("task_id") or ""),
        str(spec.get("description") or ""),
        str(spec.get("module_signature") or ""),
        " ".join(f"{key}={value}" for key, value in sorted(public_metadata.items())),
    ]).lower()


def _public_workflow_family(spec: dict[str, Any], text: str) -> str:
    metadata = spec.get("metadata") if isinstance(spec.get("metadata"), dict) else {}
    declared = str(
        metadata.get("task_family")
        or metadata.get("task_type")
        or spec.get("task_family")
        or ""
    ).strip()
    if declared in WORKFLOW_FAMILIES:
        return declared

    family_patterns = (
        ("cycle_timing_sequential", (
            r"\blfsr\b", r"cellular autom", r"\brule\s*(?:90|110)\b",
            r"\bconway\b", r"\brecurrence\b",
        )),
        ("protocol_transaction", (
            r"\baxi(?:lite|stream)?\b", r"\bapb\b", r"valid[-_/ ]?ready",
            r"\bhandshake\b", r"\breq(?:uest)?\b.*\back\b",
            r"\bpsel\w*\b", r"\bpenable\b", r"\bpready\b",
            r"\bbus protocol\b", r"\btransaction\b",
        )),
        ("storage_pointer", (
            r"\bfifo\b", r"\bram\b", r"\bmemory\b", r"register file",
            r"\bqueue\b", r"\bstack\b", r"read pointer", r"write pointer",
            r"\baddress(?:es|ing)?\b.*\b(?:read|write)\b",
        )),
        ("fsm_state_table", (
            r"\bfsm\b", r"finite state", r"state machine", r"state transition",
            r"\bstates?\s*:",
        )),
        ("datapath_arithmetic", (
            r"\barithmetic\b", r"\balu\b", r"\badder\b", r"\bsubtract",
            r"\bmultipl", r"\bdivider\b", r"floating[- ]point", r"fixed[- ]point",
            r"\baccumulat", r"\baverage\b", r"\bqam\b", r"\bconvolution",
        )),
        ("cycle_timing_sequential", (
            r"\bposedge\b", r"\bnegedge\b", r"\bclock(?:ed)?\b", r"\bclk\w*\b",
            r"\bcounter\b", r"shift register", r"\bpipeline", r"edge detect",
            r"\bsequential\b", r"\blatency\b",
        )),
    )
    for family, patterns in family_patterns:
        if any(re.search(pattern, text) for pattern in patterns):
            return family
    return "boolean_truth_table"


def public_task_risk_profile(spec: dict[str, Any]) -> dict[str, Any]:
    """Build the frozen method-independent task profile used by canonical RASE."""
    public_spec = spec if isinstance(spec, dict) else {}
    text = _public_task_text(public_spec)
    family = _public_workflow_family(public_spec, text)
    risk = _zero()
    _merge_max(risk, FAMILY_TO_SEM.get(family, {}))

    cue_vectors = (
        ((r"\[[^\]]*:[^\]]*\]", r"bit[- ]?width", r"\bwidth\b", r"sign extension", r"zero extension", r"\bpacked\b"),
         {"width": 0.75}),
        ((r"\bsigned\b", r"\bunsigned\b", r"sign extension"), {"signedness": 0.85}),
        ((r"\boverflow\b", r"\bunderflow\b", r"\bwrap", r"\bsaturat", r"\bcarry\b", r"\bborrow\b", r"\bround"),
         {"overflow": 0.8}),
        ((r"\bnan\b", r"\binfinity\b", r"\bdenormal", r"\bsubnormal", r"don't care", r"\bdefault case\b", r"\bboundary\b"),
         {"special": 0.8}),
        ((r"\bcombinational\b", r"always_comb", r"truth table", r"\bmux\b", r"\bdecoder\b", r"\bencoder\b"),
         {"combinational": 0.9}),
        ((r"\bfsm\b", r"finite state", r"state machine", r"state transition", r"\bcounter\b", r"shift register"),
         {"state": 0.85}),
        ((r"\bposedge\b", r"\bnegedge\b", r"\bclock(?:ed)?\b", r"\bclk\w*\b", r"\bcycle\b", r"\blatency\b", r"\bpipeline"),
         {"timing": 0.9}),
        ((r"\baxi(?:lite|stream)?\b", r"\bapb\b", r"valid[-_/ ]?ready", r"\bhandshake\b", r"\bpsel\w*\b", r"\bpenable\b", r"\bpready\b"),
         {"protocol": 1.0}),
        ((r"\bfifo\b", r"\bram\b", r"\bmemory\b", r"register file", r"read pointer", r"write pointer"),
         {"storage": 1.0}),
        ((r"\breset\b", r"\brst\w*\b", r"\bpresetn\b"), {"reset": 0.9}),
    )
    for patterns, vector in cue_vectors:
        if any(re.search(pattern, text) for pattern in patterns):
            _merge_max(risk, vector)

    return {
        "schema": "public_task_risk_v1",
        "workflow_family": family,
        "difficulty": resolve_difficulty(public_spec),
        "risk_vector": _normalize(risk),
        "source": "public_spec_metadata_interface",
    }


def rase_components(
    *,
    passed: bool,
    task_risk: dict[str, float],
    evidence_coverage: dict[str, float],
    raw_model_tokens: int,
    eps: float = 1e-8,
) -> dict[str, float | bool]:
    """Compute the per-task terms consumed by paper Eq. (11), RASE@1M."""
    tokens = int(raw_model_tokens)
    if tokens < 0:
        raise ValueError("raw_model_tokens must be non-negative")
    risk = _normalize(task_risk)
    evidence = _normalize(evidence_coverage)
    overlap = sum(risk[k] * evidence[k] for k in SEMANTIC_RISKS)
    risk_mass = sum(risk.values())
    evidence_mass = sum(evidence.values())
    coverage = overlap / (risk_mass + eps)
    precision = overlap / (evidence_mass + eps)
    alignment = 2.0 * coverage * precision / (coverage + precision + eps)
    aligned_success = float(bool(passed)) * alignment
    return {
        "passed": bool(passed),
        "coverage": coverage,
        "precision": precision,
        "alignment": alignment,
        "aligned_success": aligned_success,
        "raw_model_tokens": tokens,
    }


def rase_at_1m(records: list[dict], *, eps: float = 1e-8) -> dict:
    """Family-macro RASE@1M from terminal aligned success and all raw tokens.

    Each record must contain ``workflow_family``, ``aligned_success`` and
    ``raw_model_tokens``. No price conversion or bounded budget factor is used.
    """
    grouped: dict[str, dict[str, float]] = {}
    for record in records:
        family = str(record.get("workflow_family") or "unknown")
        bucket = grouped.setdefault(family, {
            "aligned_success": 0.0,
            "raw_model_tokens": 0.0,
            "n": 0.0,
            "successes": 0.0,
            "successful_alignment": 0.0,
        })
        bucket["aligned_success"] += float(record.get("aligned_success", 0.0) or 0.0)
        passed = bool(record.get(
            "passed", float(record.get("aligned_success", 0.0) or 0.0) > 0.0,
        ))
        alignment = float(record.get(
            "alignment", record.get("aligned_success", 0.0),
        ) or 0.0)
        bucket["n"] += 1.0
        bucket["successes"] += float(passed)
        bucket["successful_alignment"] += float(passed) * alignment
        tokens = int(record.get("raw_model_tokens", 0) or 0)
        if tokens < 0:
            raise ValueError("raw_model_tokens must be non-negative")
        bucket["raw_model_tokens"] += tokens
    invalid_zero_cost = sorted(
        family for family, values in grouped.items()
        if values["aligned_success"] > 0.0 and values["raw_model_tokens"] <= 0.0
    )
    if invalid_zero_cost:
        raise ValueError(
            "positive aligned success requires non-zero raw model-token accounting: "
            + ", ".join(invalid_zero_cost)
        )
    by_family = {
        family: (
            values["aligned_success"] / (values["raw_model_tokens"] / 1_000_000.0)
            if values["raw_model_tokens"] > 0.0 else 0.0
        )
        for family, values in grouped.items()
    }
    decomposition = {}
    for family, values in grouped.items():
        n = values["n"]
        successes = values["successes"]
        decomposition[family] = {
            "n": int(n),
            "successful_runs": int(successes),
            "pass_at_1": successes / n if n else 0.0,
            "alignment_given_success": (
                values["successful_alignment"] / successes if successes else 0.0
            ),
            "mean_raw_model_tokens": values["raw_model_tokens"] / n if n else 0.0,
            "rase_at_1m": by_family[family],
        }
    return {
        "rase_at_1m": sum(by_family.values()) / len(by_family) if by_family else 0.0,
        "by_family": by_family,
        "num_families": len(by_family),
        "raw_model_tokens": int(sum(v["raw_model_tokens"] for v in grouped.values())),
        "aligned_success": sum(v["aligned_success"] for v in grouped.values()),
        "decomposition": decomposition,
    }


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = max(0.0, min(1.0, probability)) * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def cluster_bootstrap_rase(
    records: list[dict], *, n_resamples: int = 10_000, seed: int = 0,
) -> dict[str, Any]:
    """Task-cluster bootstrap, stratified by workflow family.

    Every sampled task contributes all of its repeated runs. Sampling a task
    twice duplicates its complete run cluster, as required by the estimator.
    """
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    by_family_task: dict[str, dict[str, list[dict]]] = {}
    for record in records:
        family = str(record.get("workflow_family") or "")
        task_id = str(record.get("task_id") or "")
        if not family or not task_id:
            raise ValueError("bootstrap records require workflow_family and task_id")
        by_family_task.setdefault(family, {}).setdefault(task_id, []).append(record)
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        draw = []
        for family in sorted(by_family_task):
            tasks = by_family_task[family]
            task_ids = sorted(tasks)
            for _slot in task_ids:
                chosen = rng.choice(task_ids)
                draw.extend(tasks[chosen])
        samples.append(float(rase_at_1m(draw)["rase_at_1m"]))
    point = float(rase_at_1m(records)["rase_at_1m"])
    return {
        "rase_at_1m": point,
        "ci95": [_percentile(samples, 0.025), _percentile(samples, 0.975)],
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "cluster": "task_with_all_repeated_runs",
    }


def macro_binary_agreement(
    labels_a: list[dict[str, Any]],
    labels_b: list[dict[str, Any]],
    *,
    dimensions: tuple[str, ...] = SEMANTIC_RISKS,
) -> dict[str, Any]:
    """Per-dimension Cohen kappa and macro-F1 agreement."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("agreement inputs must be non-empty and equally sized")
    per_dimension = {}
    for dimension in dimensions:
        pairs = [
            (bool(left.get(dimension, False)), bool(right.get(dimension, False)))
            for left, right in zip(labels_a, labels_b)
        ]
        n = len(pairs)
        observed = sum(left == right for left, right in pairs) / n
        pa = sum(left for left, _ in pairs) / n
        pb = sum(right for _, right in pairs) / n
        expected = pa * pb + (1.0 - pa) * (1.0 - pb)
        kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else 1.0
        tp = sum(left and right for left, right in pairs)
        fp = sum(left and not right for left, right in pairs)
        fn = sum(not left and right for left, right in pairs)
        f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
        per_dimension[dimension] = {"cohen_kappa": kappa, "f1": f1}
    return {
        "macro_cohen_kappa": sum(
            row["cohen_kappa"] for row in per_dimension.values()
        ) / len(per_dimension),
        "macro_f1": sum(row["f1"] for row in per_dimension.values()) / len(per_dimension),
        "per_dimension": per_dimension,
        "n_items": len(labels_a),
    }


def family_macro_average(
    records: Iterable[dict[str, Any]],
    *,
    value_key: str = "rase",
) -> dict[str, Any]:
    """Average within canonical RTL families, then macro-average families."""
    values: dict[str, list[float]] = {family: [] for family in WORKFLOW_FAMILIES}
    for record in records:
        family = str(record.get("workflow_family") or "")
        value = record.get(value_key)
        if family not in values or value is None or isinstance(value, bool):
            continue
        values[family].append(float(value))
    by_family = {
        family: sum(items) / len(items)
        for family, items in values.items()
        if items
    }
    macro = sum(by_family.values()) / len(by_family) if by_family else None
    return {
        "macro": macro,
        "n_families": len(by_family),
        "by_family": by_family,
        "missing_families": [family for family in WORKFLOW_FAMILIES if family not in by_family],
    }


def planned_risk_vector(
    strategy_sketch: StrategySketch | dict | None,
    workflow_spec: WorkflowSpec | dict | None = None,
) -> dict[str, float]:
    sketch = normalize_strategy_sketch(strategy_sketch)
    out = _zero()
    _merge_max(out, FAMILY_TO_SEM.get(sketch.workflow_family, {}), 1.0)
    _merge_max(out, DESIGN_TYPE_TO_SEM.get(sketch.task_profile.design_type, {}), 0.9)
    for tag in sketch.task_profile.risk_tags:
        _merge_max(out, RISK_TAG_TO_SEM.get(tag, {}), 1.0)
    if sketch.constraints.must_check_reset:
        _merge_max(out, {"reset": 0.75})
    if sketch.constraints.must_check_width:
        _merge_max(out, {"width": 0.75})
    if workflow_spec is not None:
        ws = workflow_spec if isinstance(workflow_spec, WorkflowSpec) else workflow_spec_from_sketch(sketch)
        _merge_max(out, _text_risk(" ".join([*(str(item) for item in ws.evidence_schema), *ws.tool_schedule])), 0.35)
    return _normalize(out)


def modality_vector(modality: str) -> dict[str, float]:
    return _normalize(MODALITY_TO_RISK.get(str(modality), {}))


def aggregate_coverage(events: Iterable[EvidenceEvent]) -> dict[str, float]:
    grouped: dict[tuple[str, str] | int, dict[str, float]] = {}
    for index, event in enumerate(events):
        key = event.dup_key or index
        hit = grouped.setdefault(key, _zero())
        vec = _normalize(event.risk_vector)
        rel = max(0.0, min(1.0, float(event.reliability)))
        for k in SEMANTIC_RISKS:
            hit[k] = max(hit[k], rel * vec[k])
    coverage = _zero()
    for k in SEMANTIC_RISKS:
        miss = 1.0
        for hit in grouped.values():
            miss *= 1.0 - max(0.0, min(1.0, hit[k]))
        coverage[k] = 1.0 - miss
    return _normalize(coverage)


def coverage_on_risk(risk: dict[str, float], coverage: dict[str, float]) -> float | None:
    r = _normalize(risk)
    e = _normalize(coverage)
    denom = sum(r.values())
    if denom <= 1e-9:
        return None
    return max(0.0, min(1.0, sum(r[k] * e[k] for k in SEMANTIC_RISKS) / denom))


def residual_vector(risk: dict[str, float], coverage: dict[str, float]) -> dict[str, float]:
    r = _normalize(risk)
    e = _normalize(coverage)
    return {k: round(r[k] * (1.0 - e[k]), 6) for k in SEMANTIC_RISKS}


def revision_target_vector(before_rtl: str, after_rtl: str) -> dict[str, float]:
    before = str(before_rtl or "")
    after = str(after_rtl or "")
    if before == after:
        return _zero()
    changed = "\n".join(
        line[1:]
        for line in __import__("difflib").unified_diff(
            before.splitlines(),
            after.splitlines(),
            lineterm="",
        )
        if line[:1] in {"+", "-"} and not line.startswith(("+++", "---"))
    )
    out = _text_risk(changed)
    lower_changed = changed.lower()
    if re.search(r"\[[^\]]+:[^\]]+\]|'d|'b|[{}]", changed):
        _merge_max(out, {"width": 0.75})
    if re.search(r"\b(?:signed|unsigned)\b", lower_changed):
        _merge_max(out, {"signedness": 0.75})
    if _word_pattern(("overflow", "underflow", "saturate", "saturated", "saturating", "round", "guard", "sticky", "carry")).search(lower_changed):
        _merge_max(out, {"overflow": 0.75, "special": 0.45})
    if _word_pattern(("nan", "inf", "denormal", "subnormal")).search(lower_changed):
        _merge_max(out, {"special": 0.85})
    if "<=" in lower_changed or _word_pattern(("always_ff", "posedge", "negedge")).search(lower_changed):
        _merge_max(out, {"timing": 0.70, "state": 0.45})
    if re.search(r"\b(?:state|next_state|fsm)\b", lower_changed):
        _merge_max(out, {"state": 0.80})
    if _word_pattern(("valid", "ready", "req", "ack", "grant", "apb", "axi", "spi", "i2c", "uart")).search(lower_changed):
        _merge_max(out, {"protocol": 0.80, "timing": 0.35})
    if _word_pattern(("fifo", "ram", "mem", "addr", "ptr", "pointer", "read", "write", "occupancy")).search(lower_changed):
        _merge_max(out, {"storage": 0.80})
    if _word_pattern(("rst", "reset", "rst_n", "reset_n", "areset", "srst")).search(lower_changed):
        _merge_max(out, {"reset": 0.85, "timing": 0.35})
    if "?" in lower_changed or _word_pattern(("assign", "always_comb", "case", "if", "else")).search(lower_changed):
        _merge_max(out, {"combinational": 0.55})
    return _normalize(out)


def risk_targeted_revision(
    observed_risk: dict[str, float],
    revision_target: dict[str, float],
    eps: float = 1e-8,
) -> float | None:
    observed = _normalize(observed_risk)
    target = _normalize(revision_target)
    denom = sum(observed.values()) + sum(target.values())
    if denom <= eps:
        return None
    overlap = sum(min(observed[k], target[k]) for k in SEMANTIC_RISKS)
    return max(0.0, min(1.0, (2.0 * overlap) / (denom + eps)))


def repair_drift_rate(repair_deltas: list[dict[str, Any]], n: int = 2) -> float:
    if not repair_deltas:
        return 0.0
    drifted = 0
    streak = 0
    for delta in repair_deltas:
        diagnosis = delta.get("reference_delta_diagnosis") if isinstance(delta.get("reference_delta_diagnosis"), dict) else {}
        nonref = bool(diagnosis.get("candidate_only_semantics"))
        streak = streak + 1 if nonref else 0
        reason = str(delta.get("acceptance_reason") or "")
        accepted = bool(delta.get("accepted"))
        no_gain = (not accepted and reason in {"no_official_improvement", "official_regression"}) or bool(delta.get("stall"))
        if streak >= max(1, int(n)) and no_gain:
            drifted += 1
    return round(drifted / len(repair_deltas), 6)


def _trace_report_from_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    off = candidate.get("official_verdict") if isinstance(candidate.get("official_verdict"), dict) else {}
    trace = off.get("trace_report") if isinstance(off.get("trace_report"), dict) else {}
    if trace:
        return trace
    path = off.get("trace_report_path")
    if isinstance(path, str) and path and Path(path).exists():
        try:
            import json
            return json.loads(Path(path).read_text(errors="ignore"))
        except Exception:
            return {}
    return {}


def _repair_delta_from_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    delta = candidate.get("repair_delta")
    if isinstance(delta, dict):
        return delta
    if isinstance(delta, str) and delta and Path(delta).exists():
        try:
            import json
            return json.loads(Path(delta).read_text(errors="ignore"))
        except Exception:
            return {}
    return {}


def _repair_deltas_from_candidate(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    raw_list = candidate.get("repair_deltas")
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, dict):
                out.append(item)
            elif isinstance(item, str) and item and Path(item).exists():
                try:
                    import json
                    data = json.loads(Path(item).read_text(errors="ignore"))
                    if isinstance(data, dict):
                        out.append(data)
                except Exception:
                    pass
    single = _repair_delta_from_candidate(candidate)
    if single:
        out.append(single)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in out:
        key = str(item.get("after_rtl") or item.get("repair_delta") or item)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def observed_risk_vector(candidate: dict[str, Any]) -> dict[str, float]:
    out = _zero()
    public = candidate.get("public_execution")
    if isinstance(public, dict):
        for event in public.get("events", []):
            if event.get("failed"):
                _merge_max(out, event["risk_vector"])
        return out
    sig = str(candidate.get("failure_signature") or candidate.get("failure_class") or "")
    _merge_max(out, FAILURE_SIGNATURE_TO_SEM.get(sig, {}))
    trace = _trace_report_from_candidate(candidate)
    for key in ("risk_vector", "observed_risk"):
        vec = trace.get(key)
        if isinstance(vec, dict):
            _merge_max(out, vec)
    text_bits: list[str] = [sig]
    for item in trace.get("fail_outputs") or []:
        if isinstance(item, dict):
            text_bits.append(str(item.get("signal") or ""))
    text_bits.extend(str(x) for x in (trace.get("failed_tests") or []))
    text_bits.append(str(trace.get("error_msg") or ""))
    if trace.get("first_mismatch_time") is not None:
        _merge_max(out, {"timing": 0.45})
    _merge_max(out, _text_risk(" ".join(text_bits)))
    return _normalize(out)


def public_execution_receipt(results) -> dict:
    """Record only EDA observations and edits visible before sealed evaluation."""
    timeline = []
    observations = []
    unregistered_rtls = {}
    for result in results:
        rtls = list(result.intermediate_rtls or [])
        base = len(timeline)
        timeline.extend(rtls)
        for call in result.trace:
            artifact = call.artifacts or {}
            contributes_coverage = True
            opens_opportunity = False
            formal_status: str | None = None
            if call.tool in {"iverilog", "verilator"} and "passed" in artifact:
                modality, failed = "aux_simulation", not artifact["passed"]
                opens_opportunity = failed
            elif call.tool == "yosys" and "success" in artifact:
                modality, failed = "synthesis", not artifact["success"]
                opens_opportunity = failed
            elif call.tool == "sby" and "proven" in artifact:
                modality = "formal"
                has_cex = bool(artifact.get("n_counterexamples"))
                timed_out = bool(artifact.get("timed_out"))
                has_err = bool(artifact.get("error_msg"))
                is_proven = bool(artifact.get("proven")) and not has_cex and not timed_out and not has_err
                if is_proven:
                    failed = False
                    formal_status = "proven"
                elif has_cex:
                    failed = True
                    opens_opportunity = True
                    formal_status = "counterexample"
                else:
                    failed = False
                    contributes_coverage = False
                    formal_status = "infra_error" if has_err else ("timeout" if timed_out else "unknown")
            elif call.tool in {"localizer", "waveform_localizer"}:
                modality = "llm_hint"
                failed = False
                contributes_coverage = not bool(artifact.get("error_msg"))
            elif call.tool == "sva_writer":
                modality = "sva"
                failed = False
                contributes_coverage = not bool(artifact.get("error_msg"))
            else:
                continue
            step = call.inputs.get("rtl_step")
            known_step = type(step) is int and 0 <= step < len(rtls)
            if known_step:
                step_digest = hashlib.sha256(rtls[step].encode("utf-8")).hexdigest()
                known_step = artifact.get("rtl_sha256", step_digest) == step_digest
            if not known_step:
                if modality != "aux_simulation" or not artifact.get("rtl_sha256"):
                    continue
                step = None
                if "unregistered_rtl" in artifact:
                    unregistered_rtls[artifact["rtl_sha256"]] = artifact["unregistered_rtl"]
            text = " ".join([
                str(artifact.get("error_msg") or ""), str(call.stdout or ""),
                *(str(item) for item in (artifact.get("failed_tests") or [])),
                str(artifact.get("vcd_divergence") or ""),
            ])
            if not contributes_coverage:
                risk = _zero()
            elif "procasswire" in text.lower():
                risk = _normalize({"combinational": 0.35})
            else:
                risk = _text_risk(text)
                if not any(risk.values()) and (failed or modality == "llm_hint") and not artifact.get("error_msg"):
                    risk = modality_vector(modality)
            observed_after = call.inputs.get("observed_after_step", step)
            position = base + step if step is not None else None
            observed_position = base + observed_after if type(observed_after) is int else None
            if modality == "aux_simulation" and known_step and "rtl_sha256" not in artifact:
                artifact = {**artifact, "rtl_sha256": step_digest}
            observations.append((
                position, observed_position, modality, failed, contributes_coverage,
                opens_opportunity, formal_status, risk, artifact,
            ))

    events, opportunities = [], []
    for step, observed_after, modality, failed, contributes_coverage, opens_opportunity, formal_status, risk, artifact in observations:
        index = len(events)
        if not contributes_coverage:
            event_risk = _zero()
        elif modality == "llm_hint":
            event_risk = risk
        else:
            event_risk = risk if failed else modality_vector(modality)
        events.append({
            "modality": modality, "rtl_step": step, "observed_after_step": observed_after, "failed": failed,
            "contributes_coverage": contributes_coverage,
            **({"formal_status": formal_status} if formal_status is not None else {}),
            "risk_vector": event_risk,
            "pass_rate": artifact.get("pass_rate"),
            **{key: artifact[key] for key in ("rtl_sha256", "testbench_sha256", "effective_rtl_sha256")
               if key in artifact},
        })
        if not opens_opportunity or step is None or observed_after is None:
            continue
        before = timeline[step]
        # Restoring a past version is an edit relative to the failing RTL.
        successor = next(
            (i for i in range(observed_after + 1, len(timeline))
             if timeline[i].strip() and timeline[i].strip() != before.strip()),
            None,
        )
        target = revision_target_vector(before, timeline[successor]) if successor is not None else _zero()
        opportunities.append({
            "event_index": index, "rtl_step": step, "next_rtl_step": successor,
            "observed_source": modality, "observed_risk": risk,
            "revision_target": target, "rtr": risk_targeted_revision(risk, target) or 0.0,
        })
    receipt = {"events": events, "revision_opportunities": opportunities}
    if unregistered_rtls:
        receipt["unregistered_rtls"] = unregistered_rtls
    return receipt


def evidence_events_from_candidate(candidate: dict[str, Any]) -> list[EvidenceEvent]:
    public = candidate.get("public_execution")
    if isinstance(public, dict):
        return [
            EvidenceEvent(event["modality"], event["risk_vector"], RELIABILITY[event["modality"]])
            for event in public.get("events", [])
            if event.get("contributes_coverage", True) is not False
        ]
    events: list[EvidenceEvent] = []
    off = candidate.get("official_verdict") if isinstance(candidate.get("official_verdict"), dict) else {}
    trace = _trace_report_from_candidate(candidate)
    sig = str(candidate.get("failure_signature") or candidate.get("failure_class") or "")
    if off:
        events.append(EvidenceEvent(
            "official_simulation",
            modality_vector("official_simulation"),
            RELIABILITY["official_simulation"],
            ("official_simulation", sig),
        ))
    if trace:
        rv = modality_vector("official_trace")
        _merge_max(rv, observed_risk_vector(candidate), 0.5)
        events.append(EvidenceEvent(
            "official_trace",
            rv,
            RELIABILITY["official_trace"],
            ("official_trace", str(trace.get("failure_signature") or sig)),
        ))
    formal = candidate.get("aux_formal_verdict")
    if isinstance(formal, dict):
        events.append(EvidenceEvent(
            "formal",
            modality_vector("formal"),
            RELIABILITY["formal"],
            ("formal", sig),
        ))
    aux = candidate.get("aux_verdict")
    if isinstance(aux, dict):
        events.append(EvidenceEvent(
            "aux_simulation",
            modality_vector("aux_simulation"),
            RELIABILITY["aux_simulation"],
            ("aux_simulation", sig),
        ))
    calls = (candidate.get("trace_summary") or {}).get("tool_calls") or {}
    if int(calls.get("verilator", 0) or 0) + int(calls.get("iverilog", 0) or 0) > 0:
        events.append(EvidenceEvent(
            "aux_simulation",
            modality_vector("aux_simulation"),
            RELIABILITY["aux_simulation"],
            ("runtime_simulation", sig),
        ))
    if int(calls.get("yosys", 0) or 0) > 0:
        events.append(EvidenceEvent(
            "synthesis",
            modality_vector("synthesis"),
            RELIABILITY["synthesis"],
            ("synthesis", sig),
        ))
    if int(calls.get("sby", 0) or 0) > 0:
        events.append(EvidenceEvent(
            "formal",
            modality_vector("formal"),
            RELIABILITY["formal"],
            ("formal", sig),
        ))
    if candidate.get("dry_run_retry") or candidate.get("replan_trigger"):
        events.append(EvidenceEvent(
            "llm_hint",
            modality_vector("llm_hint"),
            RELIABILITY["llm_hint"],
            ("llm_hint", sig),
        ))
    return events


def planned_observed_hit_rate(
    planned: dict[str, float],
    observed: dict[str, float],
    top_m: int = 3,
    threshold: float = 0.15,
) -> float | None:
    obs_support = {k for k, v in _normalize(observed).items() if v >= threshold}
    if not obs_support:
        return None
    ranked = sorted(_normalize(planned).items(), key=lambda kv: (-kv[1], kv[0]))
    top = [k for k, v in ranked if v > 0.0][:max(1, int(top_m))]
    if not top:
        return 0.0
    return len(set(top) & obs_support) / len(top)


def stall_rate(signatures: list[str] | None) -> float:
    sigs = [str(s) for s in (signatures or []) if s]
    if len(sigs) < 2:
        return 0.0
    repeats = sum(1 for a, b in zip(sigs, sigs[1:]) if a == b)
    return repeats / (len(sigs) - 1)


def drift_detected(repair_deltas: list[dict[str, Any]], n: int = 2, stall: bool = False) -> bool:
    if n <= 0:
        return False
    streak = 0
    no_gain = False
    for delta in repair_deltas:
        diagnosis = delta.get("reference_delta_diagnosis") if isinstance(delta.get("reference_delta_diagnosis"), dict) else {}
        nonref = bool(diagnosis.get("candidate_only_semantics"))
        if nonref:
            streak += 1
        else:
            streak = 0
        reason = str(delta.get("acceptance_reason") or "")
        accepted = bool(delta.get("accepted"))
        if (not accepted and reason in {"no_official_improvement", "official_regression"}) or stall:
            no_gain = True
    return streak >= n and no_gain


def evidence_gap(
    planned_risk: dict[str, float],
    workflow_spec: WorkflowSpec,
    threshold: float = 0.6,
) -> dict[str, float]:
    planned_events = planned_evidence_events(workflow_spec)
    coverage = aggregate_coverage(planned_events)
    out: dict[str, float] = {}
    for k, risk in _normalize(planned_risk).items():
        if risk >= threshold and coverage[k] < 0.40:
            out[k] = risk
    return out


def planned_evidence_events(workflow_spec: WorkflowSpec) -> list[EvidenceEvent]:
    text = " ".join(str(item) for item in [*workflow_spec.tool_schedule, *workflow_spec.evidence_schema, *workflow_spec.agent_roles])
    events: list[EvidenceEvent] = []
    schedule = set(workflow_spec.tool_schedule)
    if "simulation" in schedule or "official_simulation" in text:
        events.append(EvidenceEvent("official_simulation", modality_vector("official_simulation"), RELIABILITY["official_simulation"], ("planned", "official_simulation")))
    if "waveform" in text or "trace" in text or "localize" in text:
        events.append(EvidenceEvent("official_trace", modality_vector("official_trace"), RELIABILITY["official_trace"], ("planned", "official_trace")))
    if "reference_delta" in text or "reference-delta" in text:
        events.append(EvidenceEvent("reference_delta", modality_vector("reference_delta"), RELIABILITY["reference_delta"], ("planned", "reference_delta")))
    if "formal_check" in schedule or "formal" in text:
        events.append(EvidenceEvent("formal", modality_vector("formal"), RELIABILITY["formal"], ("planned", "formal")))
        events.append(EvidenceEvent("sva", modality_vector("sva"), RELIABILITY["sva"], ("planned", "sva")))
    if "synthesis_check" in schedule or "synthesis" in text:
        events.append(EvidenceEvent("synthesis", modality_vector("synthesis"), RELIABILITY["synthesis"], ("planned", "synthesis")))
    return events


def _candidate_repair_deltas(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    return _repair_deltas_from_candidate(candidate)


def score_candidate(
    candidate: dict[str, Any],
    strategy_sketch: StrategySketch | dict | None = None,
    workflow_spec: WorkflowSpec | dict | None = None,
    drift_n: int = 2,
    task_risk: dict[str, float] | None = None,
) -> dict[str, Any]:
    planned = planned_risk_vector(strategy_sketch, workflow_spec)
    observed = observed_risk_vector(candidate)
    coverage = aggregate_coverage(evidence_events_from_candidate(candidate))
    con_obs = coverage_on_risk(observed, coverage)
    residual = residual_vector(observed, coverage)
    largest = max(residual.items(), key=lambda kv: (kv[1], kv[0]))[0]
    basis = _normalize(task_risk) if task_risk is not None else planned
    if any(basis.values()) and any(coverage.values()):
        alignment = float(
            rase_components(
                passed=True,
                task_risk=basis,
                evidence_coverage=coverage,
                raw_model_tokens=0,
            )["alignment"]
        )
    else:
        alignment = 0.0
    drift = drift_detected(
        _candidate_repair_deltas(candidate),
        n=drift_n,
        stall=stall_rate(candidate.get("failure_signature_history")) >= 1.0,
    )
    return {
        "planned_risk": planned,
        "observed_risk": observed,
        "coverage": coverage,
        "coverage_on_observed": con_obs,
        "alignment": alignment,
        "observed_residual": residual,
        "largest_observed_residual": largest,
        "drift": drift,
        "stall_rate": stall_rate(candidate.get("failure_signature_history")),
        "planned_observed_hit_rate": planned_observed_hit_rate(planned, observed),
    }
