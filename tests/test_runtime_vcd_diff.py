"""Integration tests: _RecordingSimulator augments sim log with vcd_diff hint.

Uses a v2-style TB with both RefModule and TopModule instances, runs a buggy
gen RTL through SimulatorAgent + the runtime wrapper, asserts the structured
divergence summary lands in res.log and trace artifacts."""
from __future__ import annotations

import shutil

import pytest

from src.workers.simulator import SimulatorAgent
from src.workflow_runtime.runtime import _RecordingSimulator, _RecordingState


pytestmark = pytest.mark.skipif(
    not shutil.which("verilator"), reason="verilator not on PATH"
)


_REF = """
module RefModule(input clk, input rst, output reg [3:0] cnt);
  always @(posedge clk or posedge rst)
    if (rst) cnt <= 0;
    else cnt <= cnt + 1;
endmodule
"""

_GEN_BUGGY = """
module TopModule(input clk, input rst, output reg [3:0] cnt);
  always @(posedge clk or posedge rst)
    if (rst) cnt <= 0;
    else cnt <= cnt + 2;
endmodule
"""

_TB = """
module tb;
  reg clk = 0; reg rst = 1;
  wire [3:0] ref_cnt, gen_cnt;
  RefModule good1 (.clk(clk), .rst(rst), .cnt(ref_cnt));
  TopModule top_module1 (.clk(clk), .rst(rst), .cnt(gen_cnt));
  always #5 clk = ~clk;
  initial begin
    #12 rst = 0;
    #200 $finish;
  end
endmodule
"""


def test_recording_simulator_adds_vcd_diff_on_failure() -> None:
    state = _RecordingState()
    sim = _RecordingSimulator(SimulatorAgent("verilator"), state, reference_rtl=_REF)
    res = sim.run(_GEN_BUGGY, _TB, timeout_sec=30)
    # log augmented
    assert "VCD diff vs reference" in res.log, f"log missing diff: {res.log[-500:]}"
    assert "cnt" in res.log
    # trace artifacts updated
    last = state.trace[-1]
    assert "vcd_divergence" in last.artifacts
    div = last.artifacts["vcd_divergence"]
    assert div["ports"], f"empty ports: {div}"
    assert div["ports"][0]["port"] == "cnt"
