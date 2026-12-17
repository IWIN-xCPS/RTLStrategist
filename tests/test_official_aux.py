from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


def _process_is_live(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        stat = stat_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return stat.split()[2] != "Z"


def test_process_group_timeout_kills_descendants(tmp_path: Path) -> None:
    from src.eval import official_aux

    run_process_group = getattr(official_aux, "_run_process_group", None)
    assert run_process_group is not None
    pid_path = tmp_path / "child.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time; "
        "child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid)); "
        "time.sleep(30)"
    )

    with pytest.raises(subprocess.TimeoutExpired):
        run_process_group(
            [sys.executable, "-c", parent_script],
            cwd=tmp_path,
            env=os.environ.copy(),
            timeout_sec=0.5,
        )

    deadline = time.time() + 3
    while time.time() < deadline and (not pid_path.exists() or _process_is_live(int(pid_path.read_text()))):
        time.sleep(0.05)
    assert pid_path.exists()
    assert not _process_is_live(int(pid_path.read_text()))


def test_pytest_summary_pass_rate_preserves_partial_feedback() -> None:
    from src.eval.official_aux import parse_pytest_summary

    summary = parse_pytest_summary(
        "================ 17 passed, 3 failed, 2 errors in 4.2s ================\n"
    )

    assert summary == {"passed": 17, "failed": 3, "errors": 2, "total": 22, "pass_rate": 17 / 22}


def test_cvdp_harness_can_use_isolated_judge_python(tmp_path: Path, monkeypatch) -> None:
    from src.eval.official_aux import run_cvdp_harness

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout="1 passed in 0.1s\n")

    monkeypatch.setattr("src.eval.official_aux._run_process_group", fake_run)
    verdict = run_cvdp_harness(
        "module top; endmodule\n",
        {
            "cvdp_harness": {"files": {"src/test_runner.py": "def test_ok(): pass\n"}},
            "cvdp_target_files": ["rtl/top.sv"],
        },
        tmp_path,
        python_executable="/verified/rtlstrategist/python",
    )

    assert captured["cmd"][0] == "/verified/rtlstrategist/python"
    assert captured["env"]["PYTHONHASHSEED"] == "75031"
    assert captured["env"]["RANDOM_SEED"] == "75031"
    assert captured["env"]["COCOTB_RANDOM_SEED"] == "75031"
    assert verdict["passed"] is True


def test_cvdp_harness_seeds_python_random_before_pytest_collection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.official_aux import run_cvdp_harness

    monkeypatch.setenv("RTLSTRATEGIST_CVDP_HARNESS_SEED", "75031")
    expected = __import__("random").Random(75031).random()
    verdict = run_cvdp_harness(
        "module top; endmodule\n",
        {
            "cvdp_harness": {
                "files": {
                    "src/test_runner.py": (
                        "import random\n"
                        "def test_seeded_before_collection():\n"
                        f"    assert random.random() == {expected!r}\n"
                    )
                }
            },
            "cvdp_target_files": ["rtl/top.sv"],
        },
        tmp_path,
        python_executable=sys.executable,
    )

    assert verdict["passed"] is True
    assert verdict["cvdp_harness_seed"] == 75031


def test_cvdp_libpython_failure_is_infrastructure(tmp_path: Path, monkeypatch) -> None:
    from src.eval.official_aux import run_cvdp_harness

    monkeypatch.setattr(
        "src.eval.official_aux._run_process_group",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="ValueError: Unable to find libpython\n10 failed in 0.5s\n",
        ),
    )
    verdict = run_cvdp_harness(
        "module top; endmodule\n",
        {
            "cvdp_harness": {"files": {"src/test_runner.py": "def test_ok(): pass\n"}},
            "cvdp_target_files": ["rtl/top.sv"],
        },
        tmp_path,
    )

    assert verdict["infra_failure_reason"] == "cvdp_pytest_runtime_environment_failed"


def test_cvdp_missing_pytest_is_infrastructure(tmp_path: Path, monkeypatch) -> None:
    from src.eval.official_aux import run_cvdp_harness

    monkeypatch.setattr(
        "src.eval.official_aux._run_process_group",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="/baseline/python: No module named pytest\n",
        ),
    )
    verdict = run_cvdp_harness(
        "module top; endmodule\n",
        {
            "cvdp_harness": {"files": {"src/test_runner.py": "def test_ok(): pass\n"}},
            "cvdp_target_files": ["rtl/top.sv"],
        },
        tmp_path,
    )

    assert verdict["infra_failure_reason"] == "cvdp_pytest_runtime_environment_failed"


def test_cvdp_timeout_is_a_candidate_failure_with_feedback(tmp_path: Path, monkeypatch) -> None:
    from src.eval.official_aux import run_cvdp_harness

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1)

    monkeypatch.setattr("src.eval.official_aux._run_process_group", timeout)
    verdict = run_cvdp_harness(
        "module top; endmodule\n",
        {
            "cvdp_harness": {"files": {"src/test_runner.py": "def test_ok(): pass\n"}},
            "cvdp_target_files": ["rtl/top.sv"],
        },
        tmp_path,
        timeout_sec=1,
    )

    assert verdict["passed"] is False
    assert verdict["timed_out"] is True
    assert verdict["failure_reason"] == "cvdp_harness_timeout"
    assert "infra_failure" not in verdict
    assert "infra_failure_reason" not in verdict


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups required")
def test_process_group_timeout_kills_descendant_after_parent_exits(tmp_path: Path) -> None:
    from src.eval.official_aux import _run_process_group

    child_pid_path = tmp_path / "child.pid"
    ready_path = tmp_path / "child.ready"
    child_code = (
        "import pathlib,signal,time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(ready_path)!r}).write_text('ready'); "
        "time.sleep(30)"
    )
    parent_code = (
        "import pathlib,subprocess,sys,time; "
        f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"ready=pathlib.Path({str(ready_path)!r}); "
        "deadline=time.time()+3; "
        "exec(\"while not ready.exists() and time.time() < deadline:\\n time.sleep(0.01)\"); "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(p.pid)); "
        "time.sleep(30)"
    )
    child_pid = None
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            _run_process_group(
                [sys.executable, "-c", parent_code],
                cwd=tmp_path,
                env=os.environ.copy(),
                timeout_sec=0.5,
            )
        child_pid = int(child_pid_path.read_text())
        for _ in range(30):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("process-group descendant survived timeout cleanup")
    finally:
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_golden_tb_manager_only_adds_dump_block(tmp_path: Path) -> None:
    from src.eval.official_aux import GoldenTBManager, sha256_text

    tb = """
module tb;
  integer errors = 0;
  initial begin
    if (1'b0) errors = errors + 1;
    $display("Mismatches: %0d in %0d samples", errors, 1);
  end
endmodule
""".lstrip()

    rec = GoldenTBManager(tmp_path).prepare(tb, task_id="Prob001")

    assert rec.patch_report.safe is True
    assert rec.patch_report.patched is True
    assert rec.patch_report.original_sha256 == sha256_text(tb)
    assert "$dumpfile" in rec.safe_tb
    assert (tmp_path / "Prob001" / "official_tb.original.sv").read_text() == tb
    assert rec.safe_tb.replace(
        "\n  initial begin\n"
        "    $dumpfile(\"official_trace.vcd\");\n"
        "    $dumpvars(0, tb);\n"
        "  end\n",
        "",
        1,
    ) == tb


def test_golden_tb_manager_does_not_rewrite_existing_dump_logic() -> None:
    from src.eval.official_aux import GoldenTBManager

    tb = """
module tb;
  initial begin
    $dumpfile("wave.vcd");
    $dumpvars(0, tb);
  end
endmodule
""".lstrip()

    rec = GoldenTBManager().prepare(tb, task_id="has-dump")

    assert rec.safe_tb == tb
    assert rec.patch_report.safe is True
    assert rec.patch_report.patched is False


def test_golden_tb_manager_uses_actual_testbench_scope_for_dumpvars() -> None:
    from src.eval.official_aux import GoldenTBManager

    tb = """
module golden_tb;
  initial $finish;
endmodule
""".lstrip()

    rec = GoldenTBManager().prepare(tb, task_id="scope")

    assert "$dumpvars(0, golden_tb);" in rec.safe_tb
    assert "$dumpvars(0, tb);" not in rec.safe_tb


def test_parse_contract_and_aux_tb_smoke_with_iverilog() -> None:
    import shutil

    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("iverilog/vvp not on PATH")
    from src.eval.official_aux import AuxTBGenerator, parse_module_contract
    from src.workers.simulator import SimulatorAgent

    signature = """
module top_module(
  input clk,
  input reset,
  input [3:0] a,
  output [3:0] y
);
endmodule
""".strip()
    rtl = """
module top_module(
  input clk,
  input reset,
  input [3:0] a,
  output [3:0] y
);
  assign y = reset ? 4'd0 : a;
endmodule
""".strip()
    contract = parse_module_contract(
        module_signature=signature,
        description="reset arithmetic boundary combinational sanity",
        official_tb="module tb; endmodule\n",
    )
    aux_tb = AuxTBGenerator().generate(contract)

    assert contract.module_name == "top_module"
    assert contract.clock == "clk"
    assert contract.reset == "reset"
    assert "x_unknown_output" in contract.aux_checks
    assert "module aux_tb" in aux_tb
    assert "AUX_PASS" in aux_tb

    sim = SimulatorAgent("iverilog").run(rtl, aux_tb, timeout_sec=30)
    assert sim.error_msg is None
    assert "AUX_PASS" in sim.log


def test_aux_tb_generator_prefers_golden_derived_tb_when_available() -> None:
    from src.eval.official_aux import AuxTBGenerator, parse_module_contract

    golden_tb = """
module tb;
  initial begin
    $display("Mismatches: 0 in 3 samples");
    $finish;
  end
endmodule
""".lstrip()
    contract = parse_module_contract(
        module_signature="module TopModule(input a, output y); endmodule",
        description="wire through",
        official_tb=golden_tb,
    )

    aux_tb = AuxTBGenerator().generate(contract, golden_tb=golden_tb)

    assert aux_tb == golden_tb


def test_parse_contract_prefers_official_dut_instantiation_over_stimulus_gen() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
I would like you to implement a module named FP16_multiplier with the following interface:
input [15:0] a
input [15:0] b
output [15:0] result
""".strip()
    official_tb = """
module stimulus_gen(input clk, output logic [15:0] a, output logic [15:0] b);
endmodule
module tb;
  logic [15:0] a;
  logic [15:0] b;
  logic [15:0] result_ref;
  logic [15:0] result_dut;
  stimulus_gen stim1(.clk(clk), .a(a), .b(b));
  RefModule good1(.a(a), .b(b), .result(result_ref));
  TopModule top_module1(.a(a), .b(b), .result(result_dut));
endmodule
""".strip()

    contract = parse_module_contract(
        module_signature="",
        description=description,
        official_tb=official_tb,
    )

    assert contract.module_name == "TopModule"
    assert [(p.direction, p.width, p.name) for p in contract.ports] == [
        ("input", 16, "a"),
        ("input", 16, "b"),
        ("output", 16, "result"),
    ]


def test_parse_contract_reads_parenthesized_description_widths() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
I would like you to implement a module named TopModule with the following
interface. All input and output ports are one bit unless otherwise
specified.

 - input  clk
 - input  reset
 - input  in (8 bits)
 - output out_bytes (24 bits)
 - output done
""".strip()
    official_tb = """
module tb;
  logic clk;
  logic reset;
  logic [7:0] in;
  logic [23:0] out_bytes_dut;
  logic done_dut;
  TopModule top_module1(.clk, .in, .reset, .out_bytes(out_bytes_dut), .done(done_dut));
endmodule
""".strip()

    contract = parse_module_contract(
        module_signature="",
        description=description,
        official_tb=official_tb,
    )

    assert contract.module_name == "TopModule"
    assert [(p.direction, p.width, p.name) for p in contract.ports] == [
        ("input", 1, "clk"),
        ("input", 8, "in"),
        ("input", 1, "reset"),
        ("output", 24, "out_bytes"),
        ("output", 1, "done"),
    ]


def test_aux_sva_generator_binds_private_unknown_output_assertions() -> None:
    from src.eval.official_aux import AuxSVAGenerator, parse_module_contract

    contract = parse_module_contract(
        module_signature="""
module top_module(
  input clk,
  input reset_n,
  input a,
  output y
);
endmodule
""".strip(),
        description="sequential reset unknown output check",
        official_tb="module tb; endmodule\n",
    )

    sva = AuxSVAGenerator().generate(contract)

    assert "module AuxVerifier" in sva
    assert "assert property (@(posedge clk) disable iff (!reset_n) !$isunknown(y));" in sva
    assert "bind top_module AuxVerifier aux_verifier_inst (.*);" in sva


def test_official_first_ranker_never_prefers_aux_over_official_near_miss() -> None:
    from src.eval.official_aux import rank_candidates_official_first

    candidates = [
        {
            "official_verdict": {
                "passed": False,
                "pass_rate": 0.99,
                "mismatches": 1,
                "first_mismatch_time": 500,
            },
            "aux_verdict": {"passed": False, "pass_rate": 0.0, "diagnostic_quality": 1.0},
            "reward": {"syntax": 1.0, "synth": 1.0, "sim": 0.99},
        },
        {
            "official_verdict": {
                "passed": False,
                "pass_rate": 0.50,
                "mismatches": 100,
                "first_mismatch_time": 10,
            },
            "aux_verdict": {"passed": True, "pass_rate": 1.0, "diagnostic_quality": 1.0},
            "reward": {"syntax": 1.0, "synth": 1.0, "sim": 0.50},
        },
    ]

    ranked = rank_candidates_official_first(candidates)

    assert ranked[0]["official_verdict"]["pass_rate"] == 0.99
    assert ranked[0]["selected"] is True


def test_official_first_ranker_selects_official_pass() -> None:
    from src.eval.official_aux import rank_candidates_official_first

    candidates = [
        {
            "official_verdict": {"passed": False, "pass_rate": 0.999, "mismatches": 1},
            "aux_verdict": {"passed": True, "pass_rate": 1.0},
            "reward": {"syntax": 1.0, "synth": 1.0, "sim": 0.999},
        },
        {
            "official_verdict": {"passed": True, "pass_rate": 1.0, "mismatches": 0},
            "aux_verdict": {"passed": False, "pass_rate": 0.0},
            "reward": {"syntax": 1.0, "synth": 1.0, "sim": 1.0},
        },
    ]

    ranked = rank_candidates_official_first(candidates)

    assert ranked[0]["official_verdict"]["passed"] is True
    assert ranked[0]["selected"] is True
    assert ranked[0]["original_candidate_index"] == 1


def test_official_trace_report_extracts_fail_outputs_and_suspect_blocks() -> None:
    from src.eval.official_aux import VerificationVerdict, build_official_trace_report

    rtl = """
module top_module(input a, output y);
  wire inner;
  assign inner = a;
  assign y = ~inner;
endmodule
""".strip()
    verdict = VerificationVerdict(
        passed=False,
        pass_rate=0.5,
        mismatches=3,
        first_mismatch_time=20,
        per_output_mismatches={"y": 3},
        failed_tests=["Per-output mismatches: y=3"],
    )

    report = build_official_trace_report(rtl, verdict)

    assert report["source"] == "official_tb"
    assert report["fail_outputs"] == [{"signal": "y", "mismatches": 3}]
    assert report["suspect_signals"] == ["y"]
    assert report["suspect_blocks"]
    assert "assign y" in report["suspect_blocks"][0]["code_snippet"]
    assert report["repair_policy"]["must_rerun"] == "official_tb"


def test_cvdp_harness_runner_writes_target_rtl_and_runs_pytest(tmp_path: Path) -> None:
    from src.eval.official_aux import run_cvdp_harness

    metadata = {
        "benchmark": "cvdp",
        "cvdp_target_files": ["rtl/fifo_core.sv"],
        "cvdp_harness": {
            "files": {
                "src/.env": "VERILOG_SOURCES = /code/rtl/fifo_core.sv\nTOPLEVEL = fifo_core\n",
                "src/test_runner.py": (
                    "from pathlib import Path\n"
                    "def test_candidate_rtl_written():\n"
                    "    text = Path('../rtl/fifo_core.sv').read_text()\n"
                    "    assert 'module fifo_core' in text\n"
                ),
            }
        },
    }

    verdict = run_cvdp_harness(
        "module fifo_core; endmodule",
        metadata,
        tmp_path,
        timeout_sec=30,
    )

    assert verdict["passed"] is True
    assert verdict["pass_rate"] == 1.0
    assert verdict["simulator"] == "cvdp-pytest"
    assert (tmp_path / "cvdp_harness" / "rtl" / "fifo_core.sv").exists()


def test_public_contract_prefers_embedded_verilog_interface() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
Consider this buggy implementation:
  module TopModule (
      input        sel,
      input  [7:0] a,
      input  [7:0] b,
      output [7:0] out
  );
Implement a corrected version.
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert contract.module_name == "TopModule"
    assert [(p.name, p.direction, p.width) for p in contract.ports] == [
        ("sel", "input", 1),
        ("a", "input", 8),
        ("b", "input", 8),
        ("out", "output", 8),
    ]


def test_public_contract_only_treats_bulleted_interface_lines_as_ports() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
Implement a module named TopModule with this interface:
 - input clk
 - input data
 - output done

input sequence is sampled on each rising edge.
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert contract.module_name == "TopModule"
    assert [p.name for p in contract.ports] == ["clk", "data", "done"]


def test_public_contract_expands_comma_separated_ports() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
Implement a module named TopModule with this interface:
 - input [7:0] p00, p01, p02
 - output signed [10:0] gx
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert [(p.name, p.width) for p in contract.ports] == [
        ("p00", 8), ("p01", 8), ("p02", 8), ("gx", 11),
    ]


def test_public_contract_ignores_later_behavior_bullets() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
Implement a module named TopModule with this interface:
 - input clk
 - output [5:0] change

Behavior:
 - output change = updated_credit - 30
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert [(p.name, p.width) for p in contract.ports] == [("clk", 1), ("change", 6)]


def test_public_target_interface_beats_embedded_example_module() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
Implement a module named TopModule with this interface:
 - input clk
 - input q_in
 - output Q

Consider this example:
module full_module(input [2:0] r, output [2:0] q);
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert contract.module_name == "TopModule"
    assert [p.name for p in contract.ports] == ["clk", "q_in", "Q"]


def test_public_contract_keeps_port_groups_separated_by_blank_lines() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
Implement a module named TopModule with this interface:
 - input clk

 - input [6:0] predict_pc
 - output predict_taken

 - input train_valid
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert [p.name for p in contract.ports] == [
        "clk", "predict_pc", "predict_taken", "train_valid",
    ]


def test_matching_embedded_target_header_beats_behavior_labels() -> None:
    from src.eval.official_aux import parse_module_contract

    description = """
module TopModule(input clk, output done);

- Output behavior: assert done for one cycle.
Deliver a module named TopModule.
"""
    contract = parse_module_contract(module_signature="", description=description)

    assert contract.module_name == "TopModule"
    assert [p.name for p in contract.ports] == ["clk", "done"]
