"""Difficulty resolution mapping any task spec to canonical {SIMPLE, STANDARD, COMPLEX}.

Precedence:
  1. Intrinsic metadata["difficulty"] (dataset label such as Easy/Medium/Hard)
     or top-level difficulty field when present.
  2. BudgetPlanner-stamped metadata["complexity"] when --enable-budget is active.
  3. Offline task complexity from budget_planner.heuristic_complexity.

Used consistently by prompt conditioning and difficulty-aware reward shaping so training and
evaluation share identical tier semantics.
"""
from __future__ import annotations

from typing import Optional

from src.meta_agent.budget_planner import _spec_text, heuristic_complexity
from src.types import RTLSpec

CANON = ("SIMPLE", "STANDARD", "COMPLEX")

_LABEL_MAP = {
    "easy": "SIMPLE", "simple": "SIMPLE", "low": "SIMPLE", "trivial": "SIMPLE",
    "medium": "STANDARD", "standard": "STANDARD", "intermediate": "STANDARD",
    "moderate": "STANDARD", "normal": "STANDARD",
    "hard": "COMPLEX", "complex": "COMPLEX", "difficult": "COMPLEX",
    "high": "COMPLEX", "advanced": "COMPLEX",
}


def normalize_label(x: object) -> Optional[str]:
    """Normalize an arbitrary difficulty label to CANON; return None if unrecognized."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if not s or s == "none":
        return None
    if s.upper() in CANON:
        return s.upper()
    return _LABEL_MAP.get(s)


def resolve(spec: RTLSpec) -> str:
    """Return the canonical difficulty tier for spec according to module precedence."""
    md = spec.get("metadata") or {}
    # Intrinsic difficulty first; then BudgetPlanner complexity; finally offline heuristic.
    for v in (md.get("difficulty"), spec.get("difficulty"), md.get("complexity")):
        lbl = normalize_label(v)
        if lbl:
            return lbl
    return heuristic_complexity(_spec_text(spec)).value
