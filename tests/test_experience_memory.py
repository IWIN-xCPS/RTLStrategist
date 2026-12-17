"""Tests for ExperienceMemory — symbolic scoring, persistence, evict, signature."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.meta_agent.experience_memory import (
    ExperienceMemory,
    _extract_design_type,
    _extract_error_signature,
    _extract_keywords,
)


@dataclass
class _FakeCall:
    tool: str
    return_code: int
    stdout: str = ""


def test_extract_design_type_fsm() -> None:
    assert _extract_design_type("Finite state machine for traffic light") == "FSM"
    assert _extract_design_type("4-stage pipeline ALU") == "pipeline"
    assert _extract_design_type("8-bit counter that counts up") == "counter"
    assert _extract_design_type("8-bit shift register") == "shift_register"
    assert _extract_design_type("registered output on posedge clk") == "sequential"
    assert _extract_design_type("2-to-1 mux") == "combinational"


def test_extract_keywords_skips_stopwords() -> None:
    kws = _extract_keywords(
        "module that always outputs the input shifted left by one"
    )
    assert "shifted" in kws or "shifted" in kws
    assert "module" not in kws
    assert "input" not in kws


def test_extract_error_signature_first_failure() -> None:
    trace = [
        _FakeCall("verilator", 0, "OK"),
        _FakeCall("yosys", 1, "ERROR: syntax error near token"),
        _FakeCall("verilator", 1, "MISMATCH at time 100"),
    ]
    sig = _extract_error_signature(trace)
    assert sig == "yosys:1:syntax error"


def test_extract_error_signature_ok_when_no_failure() -> None:
    assert _extract_error_signature([_FakeCall("verilator", 0, "OK")]) == "ok"
    assert _extract_error_signature([]) == "ok"


def test_store_skips_zero_reward() -> None:
    mem = ExperienceMemory()
    mem.store("8-bit counter", "def run(s, r): return ''", reward_total=0.0)
    assert len(mem) == 0
    mem.store("8-bit counter", "def run(s, r): return ''", reward_total=0.5)
    assert len(mem) == 1


def test_retrieve_prefers_same_design_type() -> None:
    mem = ExperienceMemory(top_k=1)
    mem.store("4-stage pipeline ALU", "WF_PIPE", reward_total=2.0)
    mem.store("8-bit counter", "WF_COUNTER", reward_total=2.0)
    out = mem.retrieve("design a 16-bit counter")
    assert len(out) == 1
    assert out[0].workflow_code == "WF_COUNTER"


def test_retrieve_empty_pool() -> None:
    assert ExperienceMemory().retrieve("anything") == []


def test_persistence_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "exp.json"
    mem = ExperienceMemory(path=str(p), persist=True)
    mem.store("8-bit counter", "WF_A", reward_total=1.5)
    mem.store("FSM with 3 states", "WF_B", reward_total=2.0)
    mem2 = ExperienceMemory(path=str(p), persist=True)
    assert len(mem2) == 2
    types = {e.design_type for e in mem2.experiences}
    assert types == {"counter", "FSM"}


def test_render_few_shot_truncates() -> None:
    mem = ExperienceMemory(top_k=3)
    long_code = "x" * 5000
    mem.store("counter", long_code, reward_total=1.0, rtl="module c; endmodule")
    mem.store("counter", long_code, reward_total=1.0, rtl="module d; endmodule")
    out = mem.retrieve("counter design")
    rendered = mem.render_few_shot(out, max_chars=2000)
    assert len(rendered) <= 2200  # some headroom for header
    assert "Past successful RTL examples" in rendered
