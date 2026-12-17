"""End-to-end: real verilator → real VCD → vcd_diff finds known bug."""
from __future__ import annotations

import shutil

import pytest

from src.workers.simulator import SimulatorAgent
from src.eda.vcd_diff import diff_vcds


pytestmark = pytest.mark.skipif(
    not shutil.which("verilator"), reason="verilator not on PATH"
)


_RTL_GOOD = """
module dut(input clk, input rst, output reg [3:0] cnt);
  always @(posedge clk or posedge rst)
    if (rst) cnt <= 0;
    else cnt <= cnt + 1;
endmodule
"""

_RTL_BUGGY = """
module dut(input clk, input rst, output reg [3:0] cnt);
  always @(posedge clk or posedge rst)
    if (rst) cnt <= 0;
    else cnt <= cnt + 2;     // bug: increments by 2 instead of 1
endmodule
"""

_TB = """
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


def test_diff_detects_off_by_one_bug() -> None:
    sim = SimulatorAgent("verilator")
    good = sim.run(_RTL_GOOD, _TB, timeout_sec=30)
    bad = sim.run(_RTL_BUGGY, _TB, timeout_sec=30)
    assert good.waveform_vcd and bad.waveform_vcd

    rep = diff_vcds(bad.waveform_vcd, good.waveform_vcd, clock_period=10)
    assert rep.diverged, f"expected divergence but got: {rep.summary()}"
    # Expect divergence on `cnt` port at some early cycle (≥ ~2)
    cnt_div = [p for p in rep.ports if p.port == "cnt"]
    assert cnt_div, f"expected `cnt` to diverge; got ports={[p.port for p in rep.ports]}"
    p = cnt_div[0]
    # Counter +2 vs +1 → first diff at cycle 2 or 3 (post-reset, after first count)
    assert 1 <= p.first_diverge_cycle <= 5, f"cycle={p.first_diverge_cycle}"
    # Pattern: likely 'bitwise' (LSB always 0 in buggy) or 'general'
    assert rep.pattern is not None
