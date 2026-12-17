"""Reference-RTL prepend gate in _RecordingSimulator.

The runtime injects the golden `reference_rtl` ahead of the DUT ONLY for
testbenches that instantiate `RefModule` but do not themselves define it
(VerilogEval-v2 / v2-ext convention). Self-contained testbenches that already
embed the golden (ChipBench's test.sv+ref.sv, RTLLM) must NOT get the prepend —
otherwise RefModule (and its submodules / macros) double-define, breaking the
compile. This is the per-benchmark isolation contract.
"""
from __future__ import annotations

from src.workers.simulator import SimResult
from src.workflow_runtime.runtime import _RecordingSimulator, _RecordingState


class _FakeInner:
    """Captures the rtl string handed to the real simulator backend."""

    simulator = "verilator"

    def __init__(self) -> None:
        self.seen_rtl: str | None = None

    def run(self, rtl: str, testbench: str, timeout_sec: int = 60) -> SimResult:
        self.seen_rtl = rtl
        return SimResult(pass_rate=1.0)


def _run(reference_rtl: str, testbench: str, dut: str = "module TopModule(); endmodule") -> str:
    inner = _FakeInner()
    rec = _RecordingSimulator(inner, _RecordingState(), reference_rtl=reference_rtl)
    rec.run(dut, testbench)
    return inner.seen_rtl or ""


def test_prepend_when_tb_references_but_not_defines_refmodule() -> None:
    # VerilogEval-v2-ext: TB instantiates `RefModule good1 (...)`, never defines it.
    tb = "module tb; RefModule good1(.x(x)); TopModule top_module1(.x(x)); endmodule"
    golden = "module RefModule(input x); endmodule"
    seen = _run(golden, tb)
    assert "module RefModule" in seen, "golden must be prepended for v2-ext-style TB"


def test_no_prepend_when_tb_already_defines_refmodule() -> None:
    # ChipBench: testbench = test.sv + ref.sv already CONTAINS `module RefModule`.
    tb = ("module tb; RefModule good1(.x(x)); TopModule top_module1(.x(x)); endmodule\n"
          "module RefModule(input x); endmodule")
    golden = "module RefModule(input x); endmodule"
    seen = _run(golden, tb)
    assert "module RefModule" not in seen, (
        "must NOT prepend golden when the TB already defines RefModule "
        "(would double-define and break compile)")


def test_no_prepend_when_tb_has_no_refmodule() -> None:
    # RTLLM: self-contained TB, no RefModule at all.
    tb = "module testbench; my_design uut(.x(x)); endmodule"
    golden = "module my_design(input x); endmodule"
    seen = _run(golden, tb)
    assert seen.strip() == "module TopModule(); endmodule", "no prepend for RTLLM-style TB"


def test_no_prepend_when_reference_rtl_empty() -> None:
    tb = "module tb; RefModule good1(.x(x)); endmodule"
    seen = _run("", tb)
    assert seen.strip() == "module TopModule(); endmodule"
