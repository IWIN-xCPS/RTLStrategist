"""Worker unit tests."""
from __future__ import annotations

import gc
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from unittest.mock import MagicMock, patch

from src.workers._tempdirs import managed_eda_tempdir
from src.workers.designer import DesignerAgent, _extract_verilog, designer_generation_seed
from src.workers.simulator import SimResult, SimulatorAgent
from src.workers.synthesizer import SynthResult, SynthesizerAgent

ADDER_RTL = """\
module adder4 (
    input  [3:0] a,
    input  [3:0] b,
    output [4:0] s
);
    assign s = a + b;
endmodule
"""

BUGGY_ADDER_RTL = """\
module adder4 (
    input  [3:0] a,
    input  [3:0] b,
    output [4:0] s
);
    assign s = a - b;
endmodule
"""

BROKEN_RTL = """\
module adder4 (
    input  [3:0] a,
    input  [3:0] b,
    output [4:0] s
);
    assign s = a + b
"""

GOOD_TB = """\
module tb;
    reg  [3:0] a, b;
    wire [4:0] s;
    adder4 dut (.a(a), .b(b), .s(s));
    initial begin
        a = 4'd3;  b = 4'd5;  #1;
        if (s === 5'd8)  $display("PASS: 3+5");  else $display("FAIL: 3+5 got %0d", s);
        a = 4'd15; b = 4'd1; #1;
        if (s === 5'd16) $display("PASS: 15+1"); else $display("FAIL: 15+1 got %0d", s);
        $finish;
    end
endmodule
"""

INFINITE_TB = """\
module tb;
    reg clk;
    reg [31:0] x;
    initial begin clk = 1'b0; x = 32'd0; end
    always #1 clk = ~clk;
    always @(posedge clk) x <= x + 32'd1;
endmodule
"""


def _have(backend: str) -> bool:
    if backend == "verilator":
        return bool(shutil.which("verilator"))
    if backend == "iverilog":
        return bool(shutil.which("iverilog")) and bool(shutil.which("vvp"))
    return False


@pytest.fixture(params=["verilator", "iverilog"])
def backend(request) -> str:
    if not _have(request.param):
        pytest.skip(f"{request.param} not installed")
    return request.param


def test_simulator_passes_simple_adder(backend: str) -> None:
    agent = SimulatorAgent(backend)  # type: ignore[arg-type]
    r = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=60)
    assert r.error_msg is None, f"unexpected error: {r.error_msg}\nlog:\n{r.log}"
    assert r.pass_rate == 1.0, f"expected 1.0, got {r.pass_rate}; log:\n{r.log}"
    assert r.failed_tests == []


def test_simulator_detects_buggy_rtl(backend: str) -> None:
    agent = SimulatorAgent(backend)  # type: ignore[arg-type]
    r = agent.run(BUGGY_ADDER_RTL, GOOD_TB, timeout_sec=60)
    assert r.pass_rate < 1.0, f"buggy RTL slipped through; log:\n{r.log}"
    assert len(r.failed_tests) >= 1


def test_simulator_handles_compile_error(backend: str) -> None:
    agent = SimulatorAgent(backend)  # type: ignore[arg-type]
    r = agent.run(BROKEN_RTL, GOOD_TB, timeout_sec=60)
    assert r.error_msg is not None
    assert r.pass_rate == 0.0


def test_simulator_timeout(backend: str) -> None:
    agent = SimulatorAgent(backend)  # type: ignore[arg-type]
    r = agent.run(ADDER_RTL, INFINITE_TB, timeout_sec=15)
    assert r.error_msg is not None
    assert "timeout" in r.error_msg.lower(), f"expected timeout, got: {r.error_msg}"


def test_unsupported_simulator_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        SimulatorAgent("vcs")  # type: ignore[arg-type]


def test_simulator_graceful_when_tool_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Should return error_msg without raising when the simulator tool is absent from PATH."""
    monkeypatch.setattr(shutil, "which", lambda _: None)
    agent = SimulatorAgent("verilator")
    r = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=5)
    assert r.error_msg is not None
    assert "PATH" in r.error_msg
    assert r.pass_rate == 0.0


def test_simulator_removes_workdir_when_no_waveform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed_root = tmp_path / "managed"
    monkeypatch.setenv("RTLSTRATEGIST_EDA_TMPDIR", str(managed_root))
    agent = SimulatorAgent("iverilog", trace=False)

    monkeypatch.setattr(
        agent,
        "_run_iverilog",
        lambda workdir, timeout_sec: SimResult(pass_rate=1.0),
    )

    result = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=5)

    assert result.pass_rate == 1.0
    assert not list(managed_root.glob("rtlstrategist_sim_*"))


def test_simulator_waveform_workdir_lives_with_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed_root = tmp_path / "managed"
    monkeypatch.setenv("RTLSTRATEGIST_EDA_TMPDIR", str(managed_root))
    agent = SimulatorAgent("iverilog")

    def fake_run(workdir: Path, timeout_sec: int) -> SimResult:
        waveform = workdir / "wave.vcd"
        waveform.write_text("$date\n$end\n", encoding="utf-8")
        return SimResult(pass_rate=0.0, waveform_vcd=str(waveform))

    monkeypatch.setattr(agent, "_run_iverilog", fake_run)

    result = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=5)
    waveform = Path(result.waveform_vcd or "")

    assert waveform.exists()
    assert waveform.parent.parent == managed_root

    del result
    gc.collect()

    assert not waveform.parent.exists()


def test_eda_tempdir_rejects_repository_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from src.workers import _tempdirs

    fake_root = tmp_path / "fake_repo"
    fake_root.mkdir()
    monkeypatch.setattr(_tempdirs, "_repo_root", lambda: fake_root)
    monkeypatch.setenv("RTLSTRATEGIST_EDA_TMPDIR", str(fake_root))

    tempdir = managed_eda_tempdir("rtlstrategist_sim_")
    workdir = Path(tempdir.name)
    try:
        assert workdir.parent == fake_root / "runs" / "tmp" / "eda"
    finally:
        tempdir.cleanup()


# ---------- SynthesizerAgent ----------


@pytest.mark.skipif(not shutil.which("yosys"), reason="yosys not installed")
def test_synthesizer_succeeds_simple_rtl() -> None:
    agent = SynthesizerAgent()
    r = agent.synth(ADDER_RTL)
    assert r.success, f"unexpected failure; log:\n{r.log}"
    assert r.error_msg is None
    assert r.cells_count, f"empty cells_count; log:\n{r.log}"
    assert r.estimated_area > 0
    assert r.estimated_wns is None


@pytest.mark.skipif(not shutil.which("yosys"), reason="yosys not installed")
def test_synthesizer_detects_compile_error() -> None:
    agent = SynthesizerAgent()
    r = agent.synth(BROKEN_RTL)
    assert not r.success
    assert r.error_msg is not None


def test_synthesizer_graceful_when_yosys_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    agent = SynthesizerAgent()
    r = agent.synth(ADDER_RTL)
    assert not r.success
    assert r.error_msg is not None
    assert "PATH" in r.error_msg


def test_synthesizer_uses_managed_workdir_and_cleans_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed_root = tmp_path / "managed"
    monkeypatch.setenv("RTLSTRATEGIST_EDA_TMPDIR", str(managed_root))
    agent = SynthesizerAgent()
    seen_workdir: list[Path] = []

    def fake_run(workdir: Path, target_freq_mhz, liberty_file) -> SynthResult:
        seen_workdir.append(workdir)
        return SynthResult(success=True)

    monkeypatch.setattr(agent, "_run_yosys", fake_run)

    result = agent.synth(ADDER_RTL)

    assert result.success
    assert seen_workdir[0].parent == managed_root
    assert not seen_workdir[0].exists()


# ---------- DesignerAgent ----------


def _make_designer_with_mock(content: str) -> tuple[DesignerAgent, MagicMock]:
    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        agent = DesignerAgent(model="test-model")
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=content))]
    agent.client.chat.completions.create = MagicMock(return_value=resp)
    return agent, agent.client.chat.completions.create


def test_designer_retries_on_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """designer should retry on flaky vLLM errors before raising."""
    monkeypatch.setattr("src.workers.designer.time.sleep", lambda *_: None)
    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        agent = DesignerAgent(model="test-model", max_retries=2,
                               retry_base_delay=0.01)
    ok_resp = MagicMock()
    ok_resp.choices = [MagicMock(message=MagicMock(
        content="```verilog\nmodule m; endmodule\n```"))]
    agent.client.chat.completions.create = MagicMock(side_effect=[
        RuntimeError("503 server error"),
        RuntimeError("rate limited"),
        ok_resp,
    ])
    out = agent.generate("spec")
    assert out == "module m; endmodule"
    assert agent.client.chat.completions.create.call_count == 3


def test_designer_raises_after_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.workers.designer.time.sleep", lambda *_: None)
    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        agent = DesignerAgent(model="test-model", max_retries=1,
                               retry_base_delay=0.01)
    agent.client.chat.completions.create = MagicMock(
        side_effect=RuntimeError("persistent")
    )
    with pytest.raises(RuntimeError, match="persistent"):
        agent.generate("spec")
    assert agent.client.chat.completions.create.call_count == 2


def test_designer_extracts_verilog_block() -> None:
    fenced = "Here you go:\n```verilog\nmodule m; endmodule\n```\nthanks"
    agent, _ = _make_designer_with_mock(fenced)
    out = agent.generate("a trivial module")
    assert out == "module m; endmodule"


def test_designer_handles_no_fence() -> None:
    agent, _ = _make_designer_with_mock("module raw; endmodule")
    out = agent.generate("spec")
    assert out == "module raw; endmodule"


def test_designer_fits_completion_to_local_model_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", "1")
    agent, create = _make_designer_with_mock("module m; endmodule")
    agent.max_tokens = 8192
    monkeypatch.setattr(agent, "_tokenize_messages", lambda messages: (8193, 16384))

    agent.generate("spec")

    assert create.call_args.kwargs["max_tokens"] == 8191
    assert "extra_body" not in create.call_args.kwargs


def test_designer_truncates_oversized_local_prompt_for_minimum_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_MIN_COMPLETION_TOKENS", "1024")
    agent, create = _make_designer_with_mock("module m; endmodule")
    agent.max_tokens = 8192
    monkeypatch.setattr(agent, "_tokenize_messages", lambda messages: (16000, 16384))

    agent.generate("spec")

    assert create.call_args.kwargs["max_tokens"] == 1024
    assert create.call_args.kwargs["extra_body"] == {
        "truncate_prompt_tokens": 15360,
    }


def test_designer_enforces_expected_single_top_for_data_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_ENFORCE_EXPECTED_TOP_MODULE", "1")
    agent, _ = _make_designer_with_mock(
        "```verilog\nmodule RefModule(output y, input a); assign y = a; endmodule\n```"
    )

    out = agent.generate(
        "Official interface contract.\n"
        "module Half_Adder(output y, input a);\nendmodule"
    )

    assert "module Half_Adder(" in out
    assert "module RefModule" not in out


def test_designer_top_enforcement_is_off_by_default() -> None:
    agent, _ = _make_designer_with_mock(
        "```verilog\nmodule RefModule(output y, input a); assign y = a; endmodule\n```"
    )

    out = agent.generate("module Half_Adder(output y, input a); endmodule")

    assert "module RefModule" in out


def test_designer_extracts_only_first_block_content() -> None:
    multi = "```verilog\nmodule a; endmodule\n```\nblah\n```verilog\nmodule b; endmodule\n```"
    agent, _ = _make_designer_with_mock(multi)
    out = agent.generate("spec")
    assert out == "module a; endmodule"


def test_designer_generate_includes_spec_and_plan() -> None:
    agent, create = _make_designer_with_mock("```verilog\nmodule x; endmodule\n```")
    agent.generate("build a 4-bit adder", plan="use assign", constraints={"max_lines": 10})
    msgs = create.call_args.kwargs["messages"]
    user_content = msgs[1]["content"]
    assert "build a 4-bit adder" in user_content
    assert "use assign" in user_content
    assert "max_lines" in user_content


def test_designer_refine_includes_feedback_and_rtl() -> None:
    agent, create = _make_designer_with_mock("```verilog\nmodule fixed; endmodule\n```")
    agent.refine("module bad; endmodule", "signal s should be 5 bits")
    user_content = create.call_args.kwargs["messages"][1]["content"]
    assert "module bad; endmodule" in user_content
    assert "signal s should be 5 bits" in user_content


def test_designer_refine_with_cex_hint() -> None:
    agent, create = _make_designer_with_mock("```verilog\nmodule fixed; endmodule\n```")
    cex = MagicMock()
    cex.property_name = "p_overflow"
    cex.cycle = 7
    cex.signal_values = {"a": [0, 1], "b": [1, 1]}
    bmc = MagicMock(counterexamples=[cex])
    agent.refine("module bad; endmodule", "fix overflow", cex_hint=bmc)
    user_content = create.call_args.kwargs["messages"][1]["content"]
    assert "p_overflow" in user_content
    assert "cycle 7" in user_content


def test_extract_verilog_helper_handles_systemverilog_fence() -> None:
    assert _extract_verilog("```systemverilog\nmodule m; endmodule\n```") == "module m; endmodule"


# ---------- FormalVerifierAgent ----------

from src.workers.formal_verifier import FormalVerifierAgent, _parse_log

SAFE_RTL = """\
module dut (input clk, input [3:0] a, output reg [3:0] b);
    always @(posedge clk) b <= a;
`ifdef FORMAL
    always @(posedge clk) assert (b <= 4'd15);
`endif
endmodule
"""

UNSAFE_RTL = """\
module dut (input clk, input [3:0] a, output reg [4:0] b);
    always @(posedge clk) b <= a + 5'd20;
`ifdef FORMAL
    always @(posedge clk) assert (b <= 5'd15);
`endif
endmodule
"""


def test_formal_graceful_when_sby_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    r = FormalVerifierAgent().bmc("module m; endmodule", "")
    assert not r.proven
    assert r.error_msg is not None
    assert "PATH" in r.error_msg


def test_parse_log_pass() -> None:
    proven, cexs, timed = _parse_log("DONE (PASS, rc=0)\n", None)
    assert proven and not cexs and not timed


def test_parse_log_fail_extracts_property_name() -> None:
    log = "engine_0: Assert failed in dut: my_safety_prop\nDONE (FAIL, rc=2)\n"
    proven, cexs, timed = _parse_log(log, None)
    assert not proven
    assert any("my_safety_prop" in c.property_name for c in cexs)


def test_parse_log_timeout() -> None:
    proven, cexs, timed = _parse_log("Status: TIMEOUT\n", None)
    assert not proven and timed


def test_formal_reports_unrecognized_sby_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/sby")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="Traceback (most recent call last):\nTypeError: 'type' object is not subscriptable\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    r = FormalVerifierAgent().bmc("module m; endmodule", "", depth=1, timeout_sec=1)

    assert not r.proven
    assert r.error_msg is not None
    assert "sby failed" in r.error_msg
    assert "TypeError" in r.log


def test_formal_runs_sby_with_current_python_first_in_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/sby")
    seen = {}

    def fake_run(*args, **kwargs):
        seen["env"] = kwargs.get("env") or {}
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="DONE (PASS, rc=0)\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    r = FormalVerifierAgent().bmc("module m; endmodule", "", depth=1, timeout_sec=1)

    import os

    assert r.proven is True
    path_head = seen["env"]["PATH"].split(os.pathsep)[0]
    assert path_head == str(Path(sys.executable).parent)


def test_formal_uses_managed_workdir_and_cleans_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed_root = tmp_path / "managed"
    monkeypatch.setenv("RTLSTRATEGIST_EDA_TMPDIR", str(managed_root))
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/sby")
    seen_workdir: list[Path] = []

    def fake_run(*args, **kwargs):
        seen_workdir.append(Path(kwargs["cwd"]))
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="DONE (PASS, rc=0)\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = FormalVerifierAgent().bmc("module m; endmodule", "", depth=1, timeout_sec=1)

    assert result.proven
    assert seen_workdir[0].parent == managed_root
    assert not seen_workdir[0].exists()


def test_formal_counterexample_workdir_lives_with_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed_root = tmp_path / "managed"
    monkeypatch.setenv("RTLSTRATEGIST_EDA_TMPDIR", str(managed_root))
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/sby")

    def fake_run(*args, **kwargs):
        workdir = Path(kwargs["cwd"])
        engine = workdir / "job" / "engine_0"
        engine.mkdir(parents=True)
        (engine / "trace.vcd").write_text("$date\n$end\n", encoding="utf-8")
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="engine_0: Assert failed in dut: p_bad\nDONE (FAIL, rc=2)\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = FormalVerifierAgent().bmc("module m; endmodule", "", depth=1, timeout_sec=1)
    waveform = Path(result.counterexamples[0].waveform_vcd)

    assert waveform.exists()
    assert waveform.parents[3] == managed_root

    del result
    gc.collect()

    assert not waveform.parents[2].exists()


@pytest.mark.skipif(not shutil.which("sby"), reason="sby not installed")
def test_formal_proves_safe_rtl() -> None:
    r = FormalVerifierAgent().bmc(SAFE_RTL, "", depth=5, timeout_sec=60)
    assert r.proven, f"expected PASS; log:\n{r.log}"


@pytest.mark.skipif(not shutil.which("sby"), reason="sby not installed")
def test_formal_finds_cex_for_unsafe_rtl() -> None:
    r = FormalVerifierAgent().bmc(UNSAFE_RTL, "", depth=5, timeout_sec=60)
    assert not r.proven
    assert len(r.counterexamples) >= 1


# ---------- SVAWriterAgent ----------

from src.workers.sva_writer import SVAWriterAgent, _extract_properties


def _mock_llm_agent(cls, content: str):
    with patch(f"src.workers.{cls.__module__.rsplit('.', 1)[1]}.OpenAI") as mock_cls:
        mock_client = MagicMock()
        mock_client.with_options.return_value = mock_client
        mock_cls.return_value = mock_client
        agent = cls(model="test")
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=content))]
    agent.client.chat.completions.create = MagicMock(return_value=resp)
    return agent


def test_sva_writer_extracts_properties_from_blocks() -> None:
    content = (
        "1. ```systemverilog\nassert property (@(posedge clk) a |-> b);\n```\n"
        "2. ```systemverilog\nassert property (@(posedge clk) c == d);\n```\n"
    )
    agent = _mock_llm_agent(SVAWriterAgent, content)
    props = agent.from_spec("spec", "module m; endmodule", n_properties=5)
    assert len(props) == 2
    assert "a |-> b" in props[0]


def test_sva_writer_respects_n_properties() -> None:
    content = "\n".join(f"```sv\nassert property(p{i});\n```" for i in range(8))
    agent = _mock_llm_agent(SVAWriterAgent, content)
    props = agent.from_spec("spec", "sig", n_properties=3)
    assert len(props) == 3


def test_sva_writer_uses_matched_generation_seed() -> None:
    agent = _mock_llm_agent(SVAWriterAgent, "1. assert property(a);")

    with designer_generation_seed(2718):
        agent.from_spec("spec", "sig")

    assert agent.client.chat.completions.create.call_args.kwargs["seed"] == 2718


def test_extract_properties_fallback_numbered() -> None:
    content = "1. assert property(a);\n2. assert property(b);\n"
    out = _extract_properties(content, 5)
    assert out == ["assert property(a);", "assert property(b);"]


# ---------- WaveformLocalizerAgent ----------

from src.workers.waveform_localizer import WaveformLocalizerAgent, _parse_hint


def test_waveform_localizer_parses_json() -> None:
    content = (
        'Here:\n{"suspect_signals": ["s_count"], "suspect_lines": [12, 15], '
        '"suspect_cycles": [3], "natural_language_hint": "off-by-one in counter"}'
    )
    agent = _mock_llm_agent(WaveformLocalizerAgent, content)
    cex = MagicMock(property_name="p", cycle=3, signal_values={"a": [0, 1]})
    hint = agent.from_cex(cex, "module m; endmodule")
    assert hint.suspect_signals == ["s_count"]
    assert hint.suspect_lines == [12, 15]
    assert "off-by-one" in hint.natural_language_hint


def test_waveform_localizer_uses_matched_generation_seed() -> None:
    agent = _mock_llm_agent(
        WaveformLocalizerAgent,
        '{"suspect_signals": [], "suspect_lines": [], "suspect_cycles": [], '
        '"natural_language_hint": "matched"}',
    )
    cex = MagicMock(property_name="p", cycle=1, signal_values={})

    with designer_generation_seed(1618):
        agent.from_cex(cex, "module m; endmodule")

    assert agent.client.chat.completions.create.call_args.kwargs["seed"] == 1618


def test_waveform_localizer_handles_non_json() -> None:
    h = _parse_hint("Looks like the counter wraps too early.")
    assert "wraps too early" in h.natural_language_hint
    assert h.suspect_signals == []


def test_waveform_localizer_from_sim_failure() -> None:
    content = '{"suspect_signals": ["sum"], "suspect_lines": [], "suspect_cycles": [], "natural_language_hint": "wrong op"}'
    agent = _mock_llm_agent(WaveformLocalizerAgent, content)
    sim = MagicMock(failed_tests=["FAIL: 3+5"], log="some log")
    hint = agent.from_sim_failure(sim, "rtl", "tb")
    assert hint.suspect_signals == ["sum"]


# ---------- DesignDecomposerAgent ----------

from src.workers.planner import DesignDecomposerAgent, PlannerAgent, _parse_plan


def test_design_decomposer_parses_json() -> None:
    content = (
        '{"submodules": [{"name": "alu", "description": "arith", '
        '"inputs": ["a", "b"], "outputs": ["y"], "estimated_complexity": "medium"}, '
        '{"name": "ctrl", "description": "fsm", "inputs": ["clk"], "outputs": ["en"], '
        '"estimated_complexity": "simple"}], '
        '"integration_strategy": "alu output drives ctrl"}'
    )
    agent = _mock_llm_agent(DesignDecomposerAgent, content)
    plan = agent.decompose("build a CPU core", max_submodules=5)
    assert len(plan.submodules) == 2
    assert plan.submodules[0].name == "alu"
    assert plan.submodules[0].estimated_complexity == "medium"
    assert "alu output" in plan.integration_strategy


def test_design_decomposer_uses_matched_generation_seed() -> None:
    agent = _mock_llm_agent(
        DesignDecomposerAgent,
        '{"submodules": [], "integration_strategy": "direct"}',
    )

    with designer_generation_seed(314159):
        agent.decompose("matched spec")

    assert agent.client.chat.completions.create.call_args.kwargs["seed"] == 314159


def test_planner_caps_max_submodules() -> None:
    subs = ",".join(
        f'{{"name":"m{i}","description":"d","inputs":[],"outputs":[],"estimated_complexity":"simple"}}'
        for i in range(7)
    )
    content = f'{{"submodules":[{subs}],"integration_strategy":"x"}}'
    agent = _mock_llm_agent(DesignDecomposerAgent, content)
    plan = agent.decompose("spec", max_submodules=3)
    assert len(plan.submodules) == 3


def test_planner_agent_is_legacy_alias() -> None:
    assert PlannerAgent is DesignDecomposerAgent


def test_planner_handles_invalid_complexity() -> None:
    content = (
        '{"submodules": [{"name": "x", "description": "y", "inputs": [], '
        '"outputs": [], "estimated_complexity": "trivial"}], '
        '"integration_strategy": "z"}'
    )
    plan = _parse_plan(content)
    assert plan.submodules[0].estimated_complexity == "medium"


def test_planner_handles_non_json() -> None:
    plan = _parse_plan("the plan is unclear")
    assert plan.submodules == []
    assert "unclear" in plan.integration_strategy


def test_extract_verilog_ignores_think_draft_snippet_and_selects_top_module() -> None:
    # Regression for Prob030_popcount255 s44: fenced helper snippet inside <think>
    # must not shadow the final TopModule after </think>.
    raw = (
        "Thinking...\n"
        "```verilog\nfunction [7:0] popcount;\n  input [2:0] a;\nendfunction\n```\n"
        "</think>\n\n"
        "```verilog\nmodule TopModule(input [254:0] in, output [7:0] out);\n"
        "  assign out = 8'd0;\nendmodule\n```"
    )
    out = _extract_verilog(raw, expected_module="TopModule")
    assert out.startswith("module TopModule")
    assert "function [7:0] popcount" not in out


def test_extract_verilog_prefers_post_think_bugfix_module() -> None:
    # Regression for Prob123_bugs_addsubz / Prob132_always_if2: buggy spec module quoted inside <think>.
    raw = (
        "Let's check the buggy code:\n"
        "```verilog\nmodule TopModule(input a, output b);\n  assign b = 1'b0;\nendmodule\n```\n"
        "Found the bug!\n</think>\n\n"
        "```verilog\nmodule TopModule(input a, output b);\n  assign b = a;\nendmodule\n```"
    )
    out = _extract_verilog(raw, expected_module="TopModule")
    assert "assign b = a;" in out
    assert "assign b = 1'b0;" not in out


def test_extract_verilog_handles_unclosed_fence_and_bare_prose_module() -> None:
    unclosed = "Done</think>\n```verilog\nmodule TopModule(input a, output y); assign y = a; endmodule"
    assert _extract_verilog(unclosed) == "module TopModule(input a, output y); assign y = a; endmodule"

    bare = (
        "Reasoning prose here.\n\n"
        "module TopModule(input a, output y);\n"
        "  assign y = ~a;\n"
        "endmodule\n\n"
        "Hope that helps!"
    )
    out = _extract_verilog(bare, expected_module="TopModule")
    assert out.startswith("module TopModule") and out.endswith("endmodule")
    assert "Hope that helps" not in out


def test_designer_enables_thinking_for_loopback_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_MIN_COMPLETION_TOKENS", "1024")
    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=14336)
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="</think>\n```verilog\nmodule m; endmodule\n```"))]
    agent.client.chat.completions.create = MagicMock(return_value=resp)

    seen_tokenize = {}
    def _tok(msgs):
        seen_tokenize["called"] = True
        return (16000, 16384)
    monkeypatch.setattr(agent, "_tokenize_messages", _tok)
    out = agent.generate("spec")
    assert out == "module m; endmodule"
    kw = agent.client.chat.completions.create.call_args.kwargs
    assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert kw["extra_body"]["truncate_prompt_tokens"] == 15360


def test_worker_parsers_strip_thinking_prefix() -> None:
    plan_txt = "</think>\n```json\n{\"submodules\": [{\"name\": \"alu\", \"description\": \"d\", \"inputs\": [], \"outputs\": [], \"estimated_complexity\": \"simple\"}], \"integration_strategy\": \"ok\"}\n```"
    plan = _parse_plan(plan_txt)
    assert len(plan.submodules) == 1 and plan.submodules[0].name == "alu"

    hint_txt = "thinking {\"bad\": 1}\n</think>\n{\"suspect_signals\": [\"q\"], \"suspect_lines\": [5], \"suspect_cycles\": [2], \"natural_language_hint\": \"fix q\"}"
    hint = _parse_hint(hint_txt)
    assert hint.suspect_signals == ["q"] and hint.natural_language_hint == "fix q"

    sva_txt = "1. draft inside think\n</think>\n```systemverilog\nassert property(real_prop);\n```"
    assert _extract_properties(sva_txt, 5) == ["assert property(real_prop);"]


def test_simulator_retries_with_vo0_on_verilator_signal_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_VERILATOR_CRASH_RETRY", "1")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/verilator" if cmd == "verilator" else None)
    agent = SimulatorAgent("verilator", trace=False)
    calls = []

    def fake_spawn(cmd, cwd, deadline):
        calls.append(cmd)
        if cmd[0] == "verilator":
            mdir = cwd / "obj_dir_vo0" if "obj_dir_vo0" in str(cmd) else cwd / "obj_dir"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "tb_v").write_text("#!/bin/sh\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "obj_dir_vo0" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, "Mismatches: 0 in 10 samples\n", "")
        return subprocess.CompletedProcess(cmd, -11, "", "Segmentation fault")

    monkeypatch.setattr(agent, "_spawn", fake_spawn)
    r = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=60)
    assert r.error_msg is None
    assert r.pass_rate == 1.0
    assert any("obj_dir_vo0" in str(c) and "-O0" in c for c in calls if c[0] == "verilator")


def test_simulator_retries_with_vo0_on_zero_sample_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_VERILATOR_CRASH_RETRY", "1")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/verilator" if cmd == "verilator" else None)
    agent = SimulatorAgent("verilator", trace=False)

    def fake_spawn(cmd, cwd, deadline):
        if cmd[0] == "verilator":
            mdir = cwd / "obj_dir_vo0" if "obj_dir_vo0" in str(cmd) else cwd / "obj_dir"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "tb_v").write_text("#!/bin/sh\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "obj_dir_vo0" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, "Mismatches: 0 in 1138 samples\n", "")
        return subprocess.CompletedProcess(cmd, 0, "Mismatches: 0 in 0 samples\n", "")

    monkeypatch.setattr(agent, "_spawn", fake_spawn)
    r = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=60)
    assert r.error_msg is None
    assert r.pass_rate == 1.0


def test_extract_verilog_drops_short_and_inline_prose_without_valid_module_header() -> None:
    # Short (<1200 chars) English prose containing Verilog-2001 reserved words ('design', 'use').
    short_prose = (
        "To fix this design, we should use non-blocking assignments and initialize the counter."
    )
    assert len(short_prose) < 1200
    assert _extract_verilog(short_prose) == ""

    # Stray unclosed backtick in long prose without module declaration (Prob149-style).
    stray_fence_prose = ("We need to design the controller carefully.\n" * 40) + "```verilog\n// unfinished"
    assert _extract_verilog(stray_fence_prose) == ""

    # Mid-sentence prose mentioning module signature without line-start declaration (Prob116-style).
    inline_module_prose = (
        "Follow the contract. So we must use module TopModule(input [3:0] x, output f). "
        "Now let us derive the K-map minterms."
    )
    assert _extract_verilog(inline_module_prose, expected_module="TopModule") == ""

    # Prose followed by truncated line-start module header strips leading prose (Prob156-style).
    prose_then_trunc = (
        "We need to implement TopModule and use a counter.\n\n"
        "module TopModule(\n  input clk,\n  input reset,"
    )
    extracted = _extract_verilog(prose_then_trunc, expected_module="TopModule")
    assert extracted.startswith("module TopModule(")
    assert "We need to implement" not in extracted


def test_designer_prose_poison_dropped_and_trunc_fallback_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _extract_verilog("We need to design an LFSR. " * 80) == ""

    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_REFINE_MAX_TOKENS", "6144")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_TOP_P", "0.95")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_PRESENCE_PENALTY", "0.2")
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=10240)

    r1 = MagicMock(
        choices=[MagicMock(message=MagicMock(content="truncated thinking prose " * 80))],
        usage=MagicMock(prompt_tokens=500, completion_tokens=6144),
    )
    r2 = MagicMock(
        choices=[MagicMock(message=MagicMock(content="```verilog\nmodule m(output y); assign y = 1'b0; endmodule\n```"))],
        usage=MagicMock(prompt_tokens=520, completion_tokens=40),
    )
    agent.client.chat.completions.create = MagicMock(side_effect=[r1, r2])
    with designer_generation_seed(7):
        out = agent.refine("module m(output y); assign y = 1'b1; endmodule", "mismatch")
    assert "assign y = 1'b0;" in out
    assert agent._last_usage == {
        "model": "Qwen/Qwen2.5-Coder-14B-Instruct",
        "prompt_tokens": 1020,
        "completion_tokens": 6184,
        "usage_status": "known",
        "calls": 2,
    }
    first_kw = agent.client.chat.completions.create.call_args_list[0].kwargs
    second_kw = agent.client.chat.completions.create.call_args_list[1].kwargs
    assert first_kw["max_tokens"] == 6144
    assert first_kw["top_p"] == pytest.approx(0.95)
    assert first_kw["presence_penalty"] == pytest.approx(0.2)
    assert first_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert second_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert second_kw["max_tokens"] == 4096
    assert second_kw["seed"] != first_kw["seed"]


def test_aux_worker_generation_kwargs_caps_and_fits_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from src.workers.designer import _aux_worker_generation_kwargs

    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_MAX_TOKENS", "4096")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", "1")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_MIN_COMPLETION_TOKENS", "256")
    monkeypatch.setenv("RTLSTRATEGIST_CONTEXT_WINDOW_TOKENS", "15872")

    msgs = [{"role": "user", "content": "x" * 200}]

    class FakeResp:
        def __init__(self, count: int, max_len: int = 16384):
            self._count = count
            self._max_len = max_len

        def raise_for_status(self):
            return None

        def json(self):
            return {"count": self._count, "max_model_len": self._max_len}

    seen = {}

    def fake_post(url, json, headers, timeout):
        seen["url"] = url
        seen["chat_template_kwargs"] = json.get("chat_template_kwargs")
        return FakeResp(count=3000)

    monkeypatch.setattr(httpx, "post", fake_post)
    kw = _aux_worker_generation_kwargs(
        "http://127.0.0.1:18813/v1", "EMPTY", "Qwen/Qwen2.5-Coder-14B-Instruct", msgs, 12288,
    )
    assert seen["url"] == "http://127.0.0.1:18813/tokenize"
    assert seen["chat_template_kwargs"] == {"enable_thinking": True}
    assert kw["max_tokens"] == 4096
    assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "truncate_prompt_tokens" not in kw["extra_body"]

    # Tight context triggers truncate_prompt_tokens
    monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResp(count=15800))
    kw_tight = _aux_worker_generation_kwargs(
        "http://127.0.0.1:18813/v1", "EMPTY", "Qwen/Qwen2.5-Coder-14B-Instruct", msgs, 12288,
    )
    assert kw_tight["max_tokens"] == 256
    assert kw_tight["extra_body"]["truncate_prompt_tokens"] == 15872 - 256

    # Network failure falls back safely via conservative char estimate
    def fail_post(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", fail_post)
    long_msgs = [{"role": "user", "content": "a" * 30000}]
    kw_fb = _aux_worker_generation_kwargs(
        "http://127.0.0.1:18813/v1", "EMPTY", "Qwen/Qwen2.5-Coder-14B-Instruct", long_msgs, 12288,
    )
    assert kw_fb["max_tokens"] <= 15872 - (30000 // 2 + 128)
    assert kw_fb["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_aux_workers_use_capped_max_tokens_and_context_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from src.workers.planner import DesignDecomposerAgent
    from src.workers.waveform_localizer import WaveformLocalizerAgent
    from src.workers.sva_writer import SVAWriterAgent

    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_MAX_TOKENS", "4096")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", "1")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CONTEXT_WINDOW_TOKENS", "15872")

    tok_resp = MagicMock()
    tok_resp.json.return_value = {"count": 13000, "max_model_len": 16384}
    monkeypatch.setattr(httpx, "post", MagicMock(return_value=tok_resp))

    plan_resp = MagicMock(choices=[MagicMock(message=MagicMock(content='{"submodules":[],"integration_strategy":"ok"}'))], usage=None)
    hint_resp = MagicMock(choices=[MagicMock(message=MagicMock(content='{"suspect_signals":[],"suspect_lines":[],"suspect_cycles":[],"natural_language_hint":"ok"}'))], usage=None)
    sva_resp = MagicMock(choices=[MagicMock(message=MagicMock(content="```systemverilog\nassert property (1);\n```"))], usage=None)

    for cls, resp, call in (
        (DesignDecomposerAgent, plan_resp, lambda a: a.decompose("spec")),
        (WaveformLocalizerAgent, hint_resp, lambda a: a._chat("bug")),
        (SVAWriterAgent, sva_resp, lambda a: a.from_spec("spec", "module TopModule; endmodule")),
    ):
        with patch(f"{cls.__module__}.OpenAI") as mock_openai:
            client = MagicMock()
            client.with_options.return_value = client
            client.chat.completions.create.return_value = resp
            mock_openai.return_value = client
            agent = cls(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=14336)
            call(agent)
            kw = client.chat.completions.create.call_args.kwargs
            assert kw["max_tokens"] == 15872 - 13000
            assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_aux_worker_generation_kwargs_can_disable_thinking_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.workers.designer import _aux_worker_generation_kwargs

    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_MAX_TOKENS", "1536")
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    msgs = [{"role": "user", "content": "localize mismatch"}]

    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_ENABLE_THINKING", "0")
    kw_off = _aux_worker_generation_kwargs(
        "http://127.0.0.1:18813/v1", "EMPTY", "Qwen/Qwen2.5-Coder-14B-Instruct", msgs, 12288,
    )
    assert kw_off["max_tokens"] == 1536
    assert kw_off["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}

    monkeypatch.delenv("RTLSTRATEGIST_AUX_WORKER_ENABLE_THINKING", raising=False)
    kw_on = _aux_worker_generation_kwargs(
        "http://127.0.0.1:18813/v1", "EMPTY", "Qwen/Qwen2.5-Coder-14B-Instruct", msgs, 12288,
    )
    assert kw_on["max_tokens"] == 1536
    assert kw_on["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


def test_non_loopback_remote_skips_tokenize_chat_template_and_local_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from src.utils.operation_ledger import OperationLedger
    from src.workers.designer import DesignerAgent, _aux_worker_generation_kwargs

    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", "1")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_ENABLE_THINKING", "0")
    monkeypatch.setenv("RTLSTRATEGIST_ALLOW_LOCAL_LEDGER_RETRY", "1")
    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_MAX_TOKENS", "1536")
    monkeypatch.setenv("RTLSTRATEGIST_CONTEXT_WINDOW_TOKENS", "15872")

    def forbid_tokenize(*_a, **_k):
        raise AssertionError("non-loopback endpoint must never call /tokenize")

    monkeypatch.setattr(httpx, "post", forbid_tokenize)

    url = "https://api.openai.com/v1"
    msgs = [{"role": "user", "content": "module TopModule(input a, output y);"}]
    aux_kw = _aux_worker_generation_kwargs(url, "sk-test", "gpt-4o-mini", msgs, 10240)
    assert aux_kw["max_tokens"] == 1536
    assert "extra_body" not in aux_kw

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        agent = DesignerAgent(
            model="gpt-4o-mini",
            base_url=url,
            api_key="sk-test",
            max_tokens=10240,
        )

    gen_kw = agent._generation_kwargs(msgs)
    assert "extra_body" not in gen_kw
    assert "top_p" not in gen_kw
    assert "presence_penalty" not in gen_kw
    assert gen_kw["max_tokens"] == 10240

    ledger = OperationLedger(tmp_path / "ops.jsonl")
    mock_client.chat.completions.create.side_effect = httpx.ReadTimeout("timeout")
    with ledger.scope():
        with pytest.raises(httpx.ReadTimeout):
            agent.generate("module TopModule(input a, output y);")
        from src.utils.operation_ledger import UnknownOperationError
        with pytest.raises(UnknownOperationError):
            agent.generate("module TopModule(input a, output y);")


def test_designer_generate_max_tokens_env_caps_only_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_REFINE_MAX_TOKENS", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_GENERATE_MAX_TOKENS", "4096")

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=10240)
    resp = MagicMock(choices=[MagicMock(message=MagicMock(content="```verilog\nmodule m; endmodule\n```"))], usage=None)
    agent.client.chat.completions.create = MagicMock(return_value=resp)

    agent.generate("spec")
    gen_kw = agent.client.chat.completions.create.call_args.kwargs
    assert gen_kw["max_tokens"] == 4096

    agent.refine("module m; endmodule", "fix")
    ref_kw = agent.client.chat.completions.create.call_args.kwargs
    assert ref_kw["max_tokens"] == 10240

    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_GENERATE_MAX_TOKENS", raising=False)
    agent.generate("spec")
    default_kw = agent.client.chat.completions.create.call_args.kwargs
    assert default_kw["max_tokens"] == 10240


@pytest.mark.parametrize("disabled_value", ["0", "false", "no", "off", " False "])
def test_designer_refine_disable_thinking_orthogonal_to_generate(
    monkeypatch: pytest.MonkeyPatch,
    disabled_value: str,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_TOP_P", "0.95")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_PRESENCE_PENALTY", "0.2")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_GENERATE_MAX_TOKENS", "4096")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_REFINE_MAX_TOKENS", "4096")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_REFINE_ENABLE_THINKING", disabled_value)
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK", "1")

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=10240)
    resp = MagicMock(choices=[MagicMock(message=MagicMock(content="```verilog\nmodule m; endmodule\n```"))], usage=None)
    agent.client.chat.completions.create = MagicMock(return_value=resp)

    agent.generate("spec")
    gen_kw = agent.client.chat.completions.create.call_args.kwargs
    assert gen_kw["max_tokens"] == 4096
    assert gen_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert gen_kw["top_p"] == pytest.approx(0.95)
    assert gen_kw["presence_penalty"] == pytest.approx(0.2)

    agent.refine("module m; endmodule", "fix")
    ref_kw = agent.client.chat.completions.create.call_args.kwargs
    assert ref_kw["max_tokens"] == 4096
    assert ref_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "top_p" not in ref_kw
    assert "presence_penalty" not in ref_kw


def test_designer_chat_explicit_disable_thinking_and_nothink_skip_trunc_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_REFINE_ENABLE_THINKING", "0")

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=4096)

    prose_only = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Only explanation, no module block."))],
        usage=MagicMock(prompt_tokens=100, completion_tokens=50),
    )
    agent.client.chat.completions.create = MagicMock(return_value=prose_only)

    # Explicit disable_thinking=True via _chat() must keep thinking off and skip trunc fallback.
    agent._chat(["spec"], disable_thinking=True)
    assert agent.client.chat.completions.create.call_count == 1
    assert agent.client.chat.completions.create.call_args.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # refine() with RTLSTRATEGIST_DESIGNER_REFINE_ENABLE_THINKING=0 also skips trunc fallback.
    agent.client.chat.completions.create.reset_mock()
    agent.refine("module m; endmodule", "fix")
    assert agent.client.chat.completions.create.call_count == 1

    # When RTLSTRATEGIST_WORKER_ENABLE_THINKING=0, thinking stays off and trunc fallback never fires.
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "0")
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_REFINE_ENABLE_THINKING", raising=False)
    agent.client.chat.completions.create.reset_mock()
    agent.generate("spec")
    assert agent.client.chat.completions.create.call_count == 1
    assert "extra_body" not in agent.client.chat.completions.create.call_args.kwargs


def test_designer_submodule_cap_and_concise_mode_env_controlled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_ENFORCE_EXPECTED_TOP_MODULE", "1")
    monkeypatch.delenv("RTLSTRATEGIST_DECOMP_SUBMODULE_MAX_TOKENS", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_DECOMP_SUBMODULE_ENABLE_THINKING", raising=False)

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=10240)

    sub_resp = MagicMock(choices=[MagicMock(message=MagicMock(content="```verilog\nmodule sub_a(input a, output b); assign b = a; endmodule\n```"))], usage=None)
    top_resp = MagicMock(choices=[MagicMock(message=MagicMock(content="```verilog\nmodule TopModule(input a, output b); assign b = a; endmodule\n```"))], usage=None)
    agent.client.chat.completions.create = MagicMock(side_effect=[sub_resp, top_resp, sub_resp])

    # Default submodule generation uses 2048 cap + concise enable_thinking=False without poisoning _expected_top_module
    sub_out = agent.generate("Submodule-only contract.\nDo NOT emit the public top module here.\nDesign ONLY helper submodule sub_a.")
    assert "module sub_a(" in sub_out
    assert agent._expected_top_module is None
    sub_kw = agent.client.chat.completions.create.call_args_list[0].kwargs
    assert sub_kw["max_tokens"] == 2048
    assert sub_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

    # Top module generation still uses full 10240 max_tokens and enable_thinking=True
    top_out = agent.generate("Official interface contract.\nmodule TopModule(input a, output b); endmodule")
    assert "module TopModule(" in top_out
    assert agent._expected_top_module == "TopModule"
    top_kw = agent.client.chat.completions.create.call_args_list[1].kwargs
    assert top_kw["max_tokens"] == 10240
    assert top_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}

    # Env overrides work for submodule cap and thinking
    monkeypatch.setenv("RTLSTRATEGIST_DECOMP_SUBMODULE_MAX_TOKENS", "1536")
    monkeypatch.setenv("RTLSTRATEGIST_DECOMP_SUBMODULE_ENABLE_THINKING", "1")
    agent.generate("Design ONLY helper submodule sub_b.\nDo NOT emit the public top module here.")
    ov_kw = agent.client.chat.completions.create.call_args_list[2].kwargs
    assert ov_kw["max_tokens"] == 1536
    assert ov_kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_designer_trunc_fallback_recovers_truncated_mid_module_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_DESIGNER_FIT_CONTEXT", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_ENABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK", "1")

    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18813/v1", max_tokens=10240)

    r1 = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Thinking draft:\nmodule normalizer(input a, output y);\n// truncated without endmodule"))],
        usage=MagicMock(prompt_tokens=300, completion_tokens=10240),
    )
    r2 = MagicMock(
        choices=[MagicMock(message=MagicMock(content="```verilog\nmodule normalizer(input a, output y); assign y = a; endmodule\n```"))],
        usage=MagicMock(prompt_tokens=320, completion_tokens=30),
    )
    agent.client.chat.completions.create = MagicMock(side_effect=[r1, r2])
    out = agent.generate("Official interface contract.\nmodule normalizer(input a, output y); endmodule")
    assert "endmodule" in out
    assert agent.client.chat.completions.create.call_count == 2


def test_verilator_bypasses_ccache_via_objcache_makeflag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_VERILATOR_ALLOW_CCACHE", raising=False)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/verilator" if cmd == "verilator" else None)
    agent = SimulatorAgent("verilator", trace=False)
    calls = []

    def fake_spawn(cmd, cwd, deadline):
        calls.append(list(cmd))
        if cmd[0] == "verilator":
            mdir = cwd / "obj_dir_vo0" if "obj_dir_vo0" in str(cmd) else cwd / "obj_dir"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "tb_v").write_text("#!/bin/sh\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "obj_dir_vo0" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, "Mismatches: 0 in 10 samples\n", "")
        return subprocess.CompletedProcess(cmd, -6, "", "Aborted")

    monkeypatch.setattr(agent, "_spawn", fake_spawn)
    r = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=60)
    assert r.pass_rate == 1.0
    verilator_calls = [c for c in calls if c[0] == "verilator"]
    assert len(verilator_calls) == 2
    for cmd in verilator_calls:
        idx = cmd.index("-MAKEFLAGS")
        assert cmd[idx + 1] == "OBJCACHE="
        assert cmd[-4:] == ["-o", "tb_v", "design.v", "tb.v"]


def test_verilator_allow_ccache_env_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_VERILATOR_ALLOW_CCACHE", "1")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/verilator" if cmd == "verilator" else None)
    agent = SimulatorAgent("verilator", trace=False)
    calls = []

    def fake_spawn(cmd, cwd, deadline):
        calls.append(list(cmd))
        if cmd[0] == "verilator":
            mdir = cwd / "obj_dir"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "tb_v").write_text("#!/bin/sh\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "Mismatches: 0 in 10 samples\n", "")

    monkeypatch.setattr(agent, "_spawn", fake_spawn)
    r = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=60)
    assert r.pass_rate == 1.0
    assert "-MAKEFLAGS" not in calls[0]


def test_verilator_repeated_distinct_tb_modules_deterministic() -> None:
    if not _have("verilator"):
        pytest.skip("verilator not installed")
    wide_rtl = """module TopModule(input clk, input [255:0] d, output reg [255:0] q);
  always @(posedge clk) q <= d ^ {128{2'b01}};
endmodule
"""
    wide_tb = """`timescale 1ns/1ps
module tb;
  reg clk = 0;
  reg [255:0] d = 0;
  wire [255:0] q;
  integer i, errs = 0;
  TopModule dut(.clk(clk), .d(d), .q(q));
  always #5 clk = ~clk;
  initial begin
    for (i = 0; i < 8; i = i + 1) begin
      d = {8{32'h12345678 + i}};
      @(posedge clk);
      #1;
      if (q !== (d ^ {128{2'b01}})) errs = errs + 1;
    end
    $display("Mismatches: %0d in %0d samples", errs, 8);
    $finish;
  end
endmodule
"""
    agent = SimulatorAgent("verilator", trace=False)
    for _ in range(3):
        r1 = agent.run(ADDER_RTL, GOOD_TB, timeout_sec=60)
        r2 = agent.run(wide_rtl, wide_tb, timeout_sec=60)
        assert r1.error_msg is None and r1.pass_rate == 1.0
        assert r2.error_msg is None and r2.pass_rate == 1.0


def test_designer_trunc_fallback_recovers_remote_empty_or_length_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.utils.operation_ledger import OperationLedger
    from src.workflow_runtime.runtime import _RecordingState

    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK", "1")
    with patch("src.workers.designer.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        agent = DesignerAgent(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
            max_tokens=10240,
        )

    r1 = MagicMock(
        choices=[MagicMock(message=MagicMock(content=""), finish_reason="length")],
        usage=MagicMock(prompt_tokens=400, completion_tokens=10240),
    )
    r2 = MagicMock(
        choices=[MagicMock(message=MagicMock(content="```verilog\nmodule TopModule(input a, output y); assign y = a; endmodule\n```"), finish_reason="stop")],
        usage=MagicMock(prompt_tokens=430, completion_tokens=40),
    )
    agent.client.chat.completions.create = MagicMock(side_effect=[r1, r2])
    ledger = OperationLedger()
    with ledger.scope():
        out = agent.generate("Official interface contract.\nmodule TopModule(input a, output y); endmodule")
    assert "module TopModule(" in out and "endmodule" in out
    assert agent.client.chat.completions.create.call_count == 2
    second_kw = agent.client.chat.completions.create.call_args_list[1].kwargs
    assert second_kw["max_tokens"] == 16384
    assert "extra_body" not in second_kw
    assert agent._last_usage["calls"] == 2
    records = ledger.records()
    assert len(records) == 2
    assert all(r["cost_status"] == "estimated_published_rate" for r in records.values())

    # _RecordingState.absorb_usage must preserve multi-call counts from trunc_fallback.
    state = _RecordingState()
    state.absorb_usage(dict(agent._last_usage))
    assert state.token_usage["by_model"]["gpt-4o-mini"]["calls"] == 2
