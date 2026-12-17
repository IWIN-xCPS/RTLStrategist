"""Fractional sim_pass_rate for dense GRPO reward."""
from __future__ import annotations

import math

from src.workers.simulator import _scan_pass_fail


def test_zero_mismatches_remains_one() -> None:
    pr, _ = _scan_pass_fail("Mismatches: 0 in 100 samples\n", 0)
    assert pr == 1.0


def test_fractional_credit_for_partial_correctness() -> None:
    """1 mismatch in 100 samples → 0.99, not 0.0."""
    pr, _ = _scan_pass_fail("Mismatches: 1 in 100 samples\n", 0)
    assert math.isclose(pr, 0.99)


def test_mostly_wrong_gets_low_credit() -> None:
    """90 of 100 mismatched → 0.10."""
    pr, _ = _scan_pass_fail("Mismatches: 90 in 100 samples\n", 0)
    assert math.isclose(pr, 0.10)


def test_all_mismatch_returns_zero() -> None:
    pr, _ = _scan_pass_fail("Mismatches: 100 in 100 samples\n", 0)
    assert pr == 0.0


def test_strict_pass_gate_unchanged() -> None:
    """The eval-time gate is reward.sim >= 1.0 — fractional values fail it."""
    pr, _ = _scan_pass_fail("Mismatches: 1 in 1000 samples\n", 0)
    assert pr >= 0.999
    assert pr < 1.0  # strict still rejects


def test_first_mismatch_without_summary_stays_binary_fail() -> None:
    """When the TB aborts mid-run (no Mismatches: summary line), no count is
    available so we fall back to 0.0 — can't fabricate a fraction."""
    stdout = "First mismatch occurred at time 47\n"
    pr, _ = _scan_pass_fail(stdout, 0)
    assert pr == 0.0


def test_chipbench_no_mismatched_samples_is_pass() -> None:
    """ChipBench cpu_ip Prob008/Prob009 pass marker lacks the canonical line."""
    stdout = ("Hint: Output 'new_pc' has no mismatches.\n"
              "Hint: No mismatched samples.\n")
    pr, _ = _scan_pass_fail(stdout, 0)
    assert pr == 1.0


def test_chipbench_total_mismatched_samples_is_fractional() -> None:
    stdout = ("Hint: Output 'new_pc' has 8 mismatches. First mismatch occurred at time 75.\n"
              "Hint: Total mismatched samples is 8 out of 223 samples.\n")
    pr, _ = _scan_pass_fail(stdout, 0)
    assert abs(pr - (223 - 8) / 223) < 1e-9
    assert pr < 1.0


def test_rtllm_v1_design_passed_marker() -> None:
    pr, _ = _scan_pass_fail("===========Your Design Passed===========\n", 0)
    assert pr == 1.0


def test_rtllm_v1_error_marker_is_fail() -> None:
    pr, _ = _scan_pass_fail("===========Error===========\n", 0)
    assert pr == 0.0


def test_rtllm_bare_error_word_not_false_fail() -> None:
    """A stray 'Error' in logs (no === delimiters) must NOT trigger the RTLLM fail
    rule; with a passing verdict present the run should still read as pass."""
    pr, _ = _scan_pass_fail(
        "WARNING: Error in timescale\n===========Your Design Passed===========\n", 0)
    assert pr == 1.0
