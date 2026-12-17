"""Unit tests for the task difficulty resolver."""
from src.meta_agent.difficulty import CANON, normalize_label, resolve


def _spec(**kw):
    base = {
        "task_id": "t", "description": "", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    base.update(kw)
    return base


def test_normalize_label_intrinsic_variants():
    assert normalize_label("Easy") == "SIMPLE"
    assert normalize_label("easy") == "SIMPLE"
    assert normalize_label("Medium") == "STANDARD"
    assert normalize_label("HARD") == "COMPLEX"
    assert normalize_label("hard") == "COMPLEX"


def test_normalize_label_canon_passthrough():
    for c in CANON:
        assert normalize_label(c) == c
        assert normalize_label(c.lower()) == c


def test_normalize_label_unknown_is_none():
    assert normalize_label(None) is None
    assert normalize_label("none") is None
    assert normalize_label("None") is None
    assert normalize_label("") is None
    assert normalize_label("banana") is None


def test_resolve_prefers_intrinsic_difficulty_over_stamped_complexity():
    # Intrinsic difficulty takes priority over stamped budget complexity
    s = _spec(metadata={"complexity": "SIMPLE", "difficulty": "Hard"})
    assert resolve(s) == "COMPLEX"


def test_resolve_uses_stamped_complexity_when_no_intrinsic():
    # Fall back to BudgetPlanner stamped complexity when no intrinsic label exists
    s = _spec(metadata={"complexity": "COMPLEX"})
    assert resolve(s) == "COMPLEX"


def test_resolve_intrinsic_difficulty_when_no_stamp():
    s = _spec(metadata={"difficulty": "Hard"})
    assert resolve(s) == "COMPLEX"
    s2 = _spec(metadata={"difficulty": "Easy"})
    assert resolve(s2) == "SIMPLE"


def test_resolve_top_level_difficulty_for_training_data():
    # GRPO training sample: top-level difficulty with empty metadata
    s = _spec(difficulty="medium", metadata={})
    assert resolve(s) == "STANDARD"


def test_resolve_falls_back_to_heuristic_complex_keyword():
    # No labels -> offline heuristic; COMPLEX keyword triggers COMPLEX
    s = _spec(description="An asynchronous FIFO with gray-code pointers", metadata={})
    assert resolve(s) == "COMPLEX"


def test_resolve_falls_back_to_heuristic_simple():
    # Very short description + simple cue -> SIMPLE
    s = _spec(description="output always zero", module_signature="module top(output o);", metadata={})
    assert resolve(s) == "SIMPLE"


def test_resolve_always_returns_canon():
    for s in (_spec(), _spec(metadata={"difficulty": "weird"}),
              _spec(description="a 2 to 1 mux", metadata={})):
        assert resolve(s) in CANON
