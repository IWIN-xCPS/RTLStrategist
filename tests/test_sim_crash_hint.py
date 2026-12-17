"""_scan_pass_fail distinguishes sim_crash from generic no-markers fail."""
from __future__ import annotations

from pathlib import Path

from src.workers.simulator import _scan_pass_fail


def test_no_markers_returncode_zero() -> None:
    pr, failed = _scan_pass_fail("just some random output\n", 0)
    assert pr == 0.0
    assert any("no PASS/FAIL markers" in m for m in failed)


def test_sim_crash_returncode_signal() -> None:
    """returncode 134 = SIGABRT-killed (128 + 6); 139 = SEGV (128 + 11)."""
    pr, failed = _scan_pass_fail("partial output before crash\n", 134)
    assert pr == 0.0
    assert any("RTL caused simulator crash" in m for m in failed)
    pr, failed = _scan_pass_fail("", 139)
    assert any("RTL caused simulator crash" in m for m in failed)


def test_sim_crash_negative_returncode_signal() -> None:
    """subprocess returns negative codes when the child died from a signal."""
    pr, failed = _scan_pass_fail("", -11)
    assert pr == 0.0
    assert any("RTL caused simulator crash" in m and "signal 11" in m for m in failed)


def test_mismatches_marker_wins_over_crash() -> None:
    """Even if returncode is crashy, prefer mismatches-based diagnosis if present.

    Note (post-fractional reward): K=5 of N=100 → pass_rate=0.95 (NOT 0.0).
    Strict eval still treats this as fail (requires pass_rate >= 1.0)."""
    pr, failed = _scan_pass_fail("Mismatches: 5 in 100 samples\n", 134)
    assert pr == 0.95
    assert pr < 1.0  # strict-fail gate
    assert any("Mismatches: 5" in m for m in failed)


def test_pass_unchanged() -> None:
    pr, _ = _scan_pass_fail("Mismatches: 0 in 100 samples\n", 0)
    assert pr == 1.0


def test_auxiliary_verdict_markers_are_strictly_parsed() -> None:
    passed, passed_diag = _scan_pass_fail(
        "AUX_PASS: auxiliary diagnostics passed\n", 0,
    )
    failed, failed_diag = _scan_pass_fail(
        "AUX_FAIL: 2 auxiliary diagnostics failed\n", 0,
    )

    assert passed == 1.0
    assert passed_diag == []
    assert failed == 0.0
    assert failed_diag == ["AUX_FAIL: 2 auxiliary diagnostics failed"]


def test_auxiliary_failure_wins_if_both_markers_exist() -> None:
    rate, failed = _scan_pass_fail(
        "AUX_PASS: intermediate check passed\nAUX_FAIL: 1 final check failed\n", 0,
    )

    assert rate == 0.0
    assert failed == ["AUX_FAIL: 1 final check failed"]


def test_verilator_can_disable_trace_for_official_judge(monkeypatch, tmp_path) -> None:
    """Official pass/fail should be able to run without Verilator VCD tracing."""
    from types import SimpleNamespace

    from src.workers.simulator import SimulatorAgent

    calls = []

    def fake_run(cmd, *, cwd=None, env=None, timeout=None, text=True):
        calls.append(list(cmd))
        if cmd[0] == "verilator":
            obj = Path(cwd) / "obj_dir"
            obj.mkdir()
            (obj / "tb_v").write_text("#!/bin/sh\n", encoding="utf-8")
            (obj / "tb_v").chmod(0o755)
        return SimpleNamespace(returncode=0, stdout="Mismatches: 0 in 1 samples\n", stderr="")

    monkeypatch.setattr("src.workers.simulator.shutil.which", lambda _: "/usr/bin/verilator")
    monkeypatch.setattr("src.workers.simulator.run_process_group", fake_run)

    res = SimulatorAgent("verilator", trace=False).run(
        "module TopModule; endmodule",
        "module tb; initial $finish; endmodule",
        timeout_sec=5,
    )

    verilator_cmd = calls[0]
    assert res.pass_rate == 1.0
    assert "--trace" not in verilator_cmd
