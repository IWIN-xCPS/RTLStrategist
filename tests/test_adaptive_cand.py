"""Adaptive candidate termination on repeated-failure streak.

Verifies `_err_bucket` normalization and `_should_adaptive_abort` gate logic.
"""
from src.eval.runner import _err_bucket, _should_adaptive_abort


def _fail_cand(err: str):
    return {"reward": {"sim": 0.0, "total": 0.0}, "error": err}


def _pass_cand():
    return {"reward": {"sim": 1.0, "total": 1.0}, "error": None}


# --- _err_bucket ---

def test_err_bucket_empty_for_passing_cand():
    assert _err_bucket(_pass_cand()) == ""


def test_err_bucket_strips_hex_and_digits():
    """Same error class with different addresses/line numbers → same bucket."""
    a = _fail_cand("ValueError at address 0xdeadbeef line 23456")
    b = _fail_cand("ValueError at address 0xcafe1234 line 99999")
    assert _err_bucket(a) == _err_bucket(b) == "cls:ValueError"


def test_err_bucket_distinguishes_different_errors():
    a = _fail_cand("TypeError on line 10")
    b = _fail_cand("UnboundLocalError on line 10")
    assert _err_bucket(a) != _err_bucket(b)


def test_err_bucket_keeps_short_digit_distinction():
    """'E1' vs 'E2' should NOT collide — different short msgs are different buckets."""
    a = _fail_cand("E1")
    b = _fail_cand("E2")
    assert _err_bucket(a) != _err_bucket(b)


def test_err_bucket_class_name_dominates_variable():
    """UnboundLocalError with diff variable names → same bucket via class match."""
    a = _fail_cand("UnboundLocalError: 'foo'")
    b = _fail_cand("UnboundLocalError: 'bar'")
    assert _err_bucket(a) == _err_bucket(b) == "cls:UnboundLocalError"


def test_err_bucket_none_error_handled():
    c = {"reward": {"sim": 0.0}, "error": None}
    b = _err_bucket(c)
    assert b == "sim_fail_no_err"


# --- _should_adaptive_abort ---

def test_no_abort_when_env_off(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "0")
    cands = [_fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1")]
    assert _should_adaptive_abort(cands, "COMPLEX", 8) is False


def test_no_abort_for_simple_tier(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    cands = [_fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1")]
    assert _should_adaptive_abort(cands, "SIMPLE", 2) is False


def test_no_abort_for_standard_tier(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    cands = [_fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1")]
    assert _should_adaptive_abort(cands, "STANDARD", 4) is False


def test_no_abort_with_pass_in_history(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    cands = [_pass_cand(), _fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1")]
    assert _should_adaptive_abort(cands, "COMPLEX", 8) is False


def test_no_abort_below_min_cands(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    # n_total=8, min = max(3, 4) = 4; only 3 done → no abort
    cands = [_fail_cand("E1"), _fail_cand("E1"), _fail_cand("E1")]
    assert _should_adaptive_abort(cands, "COMPLEX", 8) is False


def test_no_abort_when_last_two_differ(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    cands = [
        _fail_cand("E1"), _fail_cand("E1"),
        _fail_cand("E1"), _fail_cand("E2")  # different last bucket
    ]
    assert _should_adaptive_abort(cands, "COMPLEX", 8) is False


def test_abort_fires_on_repeated_failure(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    cands = [
        _fail_cand("UnboundLocalError: 'x'"),
        _fail_cand("UnboundLocalError: 'y'"),
        _fail_cand("UnboundLocalError: 'z'"),
        _fail_cand("UnboundLocalError: 'w'"),  # same class bucket
    ]
    assert _should_adaptive_abort(cands, "COMPLEX", 8) is True


def test_abort_with_none_results_in_list(monkeypatch):
    """Parallel path passes a list with None placeholders for in-flight cands."""
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAND", "1")
    results = [
        _fail_cand("ValueError: bad x"), None,
        _fail_cand("ValueError: bad y"),
        _fail_cand("ValueError: bad z"),
        _fail_cand("ValueError: bad w"),
        None, None, None
    ]
    # done count = 4 (≥ 4 = 8//2), last two completed = ValueError (same class)
    assert _should_adaptive_abort(results, "COMPLEX", 8) is True
