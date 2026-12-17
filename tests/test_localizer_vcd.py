"""WaveformLocalizerAgent.from_vcd_diff: zero-LLM path on structured reports."""
from __future__ import annotations

from src.eda.vcd_diff import DivergenceReport, PortDivergence
from src.workers.waveform_localizer import WaveformLocalizerAgent


def _agent() -> WaveformLocalizerAgent:
    # base_url unreachable; we won't make an actual call on the zero-LLM path
    return WaveformLocalizerAgent(model="dummy-local", base_url="http://127.0.0.1:1/v1")


def test_no_divergence_returns_clean_hint() -> None:
    rep = DivergenceReport(diverged=False)
    hint = _agent().from_vcd_diff(rep, rtl="module m; endmodule")
    assert "no divergence" in hint.natural_language_hint.lower()


def test_bitwise_path_no_llm() -> None:
    rep = DivergenceReport(
        diverged=True,
        ports=[PortDivergence(port="out", first_diverge_time=20, first_diverge_cycle=2,
                              expected="0010", got="0011", sample_count=4, width=4)],
        pattern={"type": "bitwise", "details": "≤1 bit(s) differ per port"},
        edit_primitive="check bit-level operators",
    )
    hint = _agent().from_vcd_diff(rep, rtl="module m; endmodule")
    assert hint.suspect_signals == ["out"]
    assert hint.suspect_cycles == [2]
    assert "bitwise" in hint.natural_language_hint.lower() or \
           "bit" in hint.natural_language_hint.lower()


def test_reset_path_no_llm() -> None:
    rep = DivergenceReport(
        diverged=True,
        ports=[PortDivergence(port="q", first_diverge_time=0, first_diverge_cycle=0,
                              expected="0000", got="1111", sample_count=3, width=4)],
        pattern={"type": "reset_or_init", "details": "divergence at cycle 0"},
        edit_primitive="check reset polarity",
    )
    hint = _agent().from_vcd_diff(rep, rtl="module m; endmodule")
    assert hint.suspect_signals == ["q"]
    assert hint.suspect_cycles == [0]


def test_general_uses_llm_false_falls_back() -> None:
    rep = DivergenceReport(
        diverged=True,
        ports=[PortDivergence(port="x", first_diverge_time=50, first_diverge_cycle=5,
                              expected="0011", got="1100", sample_count=20, width=4)],
        pattern={"type": "general", "details": "1 port diverged"},
        edit_primitive="re-read spec",
    )
    # use_llm_for_general=False → no network call
    hint = _agent().from_vcd_diff(rep, rtl="m", use_llm_for_general=False)
    assert hint.suspect_signals == ["x"]
    assert hint.suspect_cycles == [5]


def test_from_sim_failure_zero_llm_when_vcd_section_present() -> None:
    from src.workers.simulator import SimResult
    log = (
        "Mismatches: 394 in 1083 samples\n"
        "\n"
        "--- VCD diff vs reference ---\n"
        "divergence on 2 port(s):\n"
        "  - predict_history: first diff at cycle 55 (t=555); "
        "expected=0000000, got=1011001; 207 sample(s) differ\n"
        "  - predict_taken: first diff at cycle 97 (t=975); "
        "expected=0, got=1; 62 sample(s) differ\n"
        "pattern: general 2 port(s) diverge\n"
        "edit hint: re-read spec carefully\n"
    )
    sim = SimResult(pass_rate=0.636,
                    failed_tests=["Mismatches: 394 in 1083 samples"],
                    error_msg=None, log=log)
    hint = _agent().from_sim_failure(sim, rtl="dummy", testbench="dummy",
                                     prefer_zero_llm=True)
    assert "predict_history" in hint.suspect_signals
    assert "predict_taken" in hint.suspect_signals
    assert 55 in hint.suspect_cycles
    assert 97 in hint.suspect_cycles
    assert "expected `0000000`, got `1011001`" in hint.natural_language_hint
    assert "207 samples differ" in hint.natural_language_hint
    assert "edit hint: re-read spec carefully" in hint.natural_language_hint


def test_from_sim_failure_zero_llm_per_output() -> None:
    from src.workers.simulator import SimResult
    sim = SimResult(
        pass_rate=0.5,
        failed_tests=["Per-output mismatches: done=54, q=10",
                      "Mismatches: 64 in 100 samples"],
        error_msg=None,
        log="(no vcd section)",
    )
    hint = _agent().from_sim_failure(sim, rtl="d", testbench="t",
                                     prefer_zero_llm=True)
    assert "done" in hint.suspect_signals
    assert "q" in hint.suspect_signals
    assert "`done`=54" in hint.natural_language_hint


def test_hybrid_appends_raw_evidence_to_llm_summary() -> None:
    from unittest.mock import MagicMock
    from src.workers.simulator import SimResult
    from src.workers.waveform_localizer import LocalizationHint

    agent = _agent()
    agent._chat = MagicMock(return_value=LocalizationHint(
        suspect_signals=["x"], suspect_cycles=[10],
        natural_language_hint="LLM summary: x is wrong near cycle 10",
    ))
    sim = SimResult(
        pass_rate=0.5,
        failed_tests=["Per-output mismatches: y=20",
                      "Mismatches: 20 in 100 samples"],
        error_msg=None,
        log=(
            "Mismatches: 20 in 100 samples\n"
            "\n"
            "--- VCD diff vs reference ---\n"
            "divergence on 1 port(s):\n"
            "  - y: first diff at cycle 5 (t=50); "
            "expected=00, got=11; 20 sample(s) differ\n"
            "pattern: bitwise — 1 port diverges\n"
        ),
    )
    h = agent.from_sim_failure(sim, "rtl", "tb", hybrid=True)
    # signals + cycles merge from both sources
    assert set(h.suspect_signals) == {"x", "y"}
    assert set(h.suspect_cycles) == {5, 10}
    # prose contains LLM summary + raw section markers
    assert "LLM summary" in h.natural_language_hint
    assert "Raw structured evidence" in h.natural_language_hint
    assert "expected `00`, got `11`" in h.natural_language_hint
    assert "`y`=20" in h.natural_language_hint


def test_scan_pass_fail_emits_per_output() -> None:
    from src.workers.simulator import _scan_pass_fail
    stdout = (
        "Hint: Output 'done' has 54 mismatches. First mismatch occurred at time 100.\n"
        "Hint: Output 'q' has 10 mismatches. First mismatch occurred at time 200.\n"
        "Mismatches: 64 in 200 samples\n"
    )
    pr, failed = _scan_pass_fail(stdout, returncode=0)
    assert 0.6 < pr < 0.8  # (200-64)/200 = 0.68
    joined = " | ".join(failed)
    assert "Per-output mismatches" in joined
    assert "done=54" in joined
    assert "q=10" in joined


def test_from_cex_handles_non_cex_string_gracefully() -> None:
    """Meta-agent workflows sometimes pass a sim-failure STRING to from_cex instead of
    a formal CEX object; from_cex must coerce gracefully, not AttributeError on
    .property_name. Regression for iter2 crashes (11 AttributeError)."""
    from unittest.mock import MagicMock
    ag = _agent()
    ag._chat = MagicMock(return_value="HINT")
    out = ag.from_cex("tc3 mismatch at cycle 5", rtl="module m; endmodule")
    assert out == "HINT"
    assert "tc3" in ag._chat.call_args[0][0]  # the string reached the prompt
