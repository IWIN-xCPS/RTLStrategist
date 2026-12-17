"""Verify SimulatorAgent now produces a VCD even when TB lacks $dumpvars."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.workers.simulator import SimulatorAgent, _inject_dumpvars


pytestmark = pytest.mark.skipif(
    not shutil.which("verilator"), reason="verilator not on PATH"
)


_RTL = """
module dut(input clk, input rst, output reg [3:0] cnt);
  always @(posedge clk or posedge rst)
    if (rst) cnt <= 0;
    else cnt <= cnt + 1;
endmodule
"""

_TB_NO_DUMP = """
module tb;
  reg clk = 0;
  reg rst = 1;
  wire [3:0] cnt;
  dut u(.clk(clk), .rst(rst), .cnt(cnt));
  always #5 clk = ~clk;
  initial begin
    #12 rst = 0;
    #200 $finish;
  end
endmodule
"""


def test_inject_dumpvars_idempotent() -> None:
    tb_with = "module tb; initial $dumpvars(0); endmodule"
    assert _inject_dumpvars(tb_with, "tb") == tb_with


def test_inject_dumpvars_adds_block() -> None:
    out = _inject_dumpvars(_TB_NO_DUMP, "tb")
    assert "$dumpfile" in out
    assert "$dumpvars(0, tb)" in out
    assert out.endswith("endmodule\n") or out.count("endmodule") == 1


def test_verilator_produces_vcd() -> None:
    sim = SimulatorAgent("verilator")
    res = sim.run(_RTL, _TB_NO_DUMP, timeout_sec=30)
    # we don't require pass — TB has no PASS/FAIL markers. Just need VCD file.
    assert res.waveform_vcd is not None, f"no VCD found; err={res.error_msg}"
    assert Path(res.waveform_vcd).exists()
    content = Path(res.waveform_vcd).read_text()
    assert "$dumpvars" in content or "cnt" in content
