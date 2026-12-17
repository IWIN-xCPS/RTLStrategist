"""Unit tests for reference-equivalence reward helpers: signature parsing, TB generation, and pass rate.

Requires iverilog/vvp on PATH (matching other simulation unit tests).
"""
import shutil

import pytest

from src.reward.equiv_tb import (
    build_equiv_tb,
    equiv_pass_rate,
    first_module_name,
    parse_signature,
    rename_module,
)

_HAS_IVERILOG = bool(shutil.which("iverilog") and shutil.which("vvp"))
_need_sim = pytest.mark.skipif(not _HAS_IVERILOG, reason="iverilog/vvp not on PATH")

ADD_SIG = ("module ripple_adder_4b (input [3:0] a, input [3:0] b, input cin, "
           "output [3:0] s, output cout);")
ADD_GOLD = ("module ripple_adder_4b(input [3:0] a,input [3:0] b,input cin,"
            "output [3:0] s,output cout);\n assign {cout,s}=a+b+cin;\nendmodule")
ADD_BAD = ("module ripple_adder_4b(input [3:0] a,input [3:0] b,input cin,"
           "output [3:0] s,output cout);\n assign {cout,s}=a+b;\nendmodule")

CNT_SIG = "module counter4 (input clk, input rst_n, output [3:0] q);"
CNT_GOLD = ("module counter4(input clk,input rst_n,output reg [3:0] q);\n"
            " always @(posedge clk) if(!rst_n) q<=0; else q<=q+1;\nendmodule")
CNT_BAD = ("module counter4(input clk,input rst_n,output reg [3:0] q);\n"
           " always @(posedge clk) if(!rst_n) q<=0; else q<=q+2;\nendmodule")


# ----------------------------- Signature parsing -----------------------------

def test_parse_basic_ports():
    si = parse_signature(ADD_SIG)
    assert si is not None
    assert si.module_name == "ripple_adder_4b"
    names = [(p.direction, p.width, p.name) for p in si.ports]
    assert names == [
        ("input", "[3:0]", "a"), ("input", "[3:0]", "b"), ("input", "", "cin"),
        ("output", "[3:0]", "s"), ("output", "", "cout"),
    ]
    assert [p.name for p in si.inputs] == ["a", "b", "cin"]
    assert [p.name for p in si.outputs] == ["s", "cout"]


def test_parse_multiname_carry_forward():
    si = parse_signature("module m (input [3:0] a, b, input c, output [7:0] y);")
    assert [(p.direction, p.width, p.name) for p in si.ports] == [
        ("input", "[3:0]", "a"), ("input", "[3:0]", "b"),
        ("input", "", "c"), ("output", "[7:0]", "y"),
    ]


def test_parse_param_width_kept_literal():
    si = parse_signature("module m (input [WIDTH-1:0] a, output [WIDTH-1:0] y);")
    assert si.ports[0].width == "[WIDTH-1:0]"
    assert si.ports[0].name == "a"
    assert si.ports[1].name == "y"


def test_parse_failure_returns_none():
    assert parse_signature("not a module decl") is None


def test_rename_module():
    out = rename_module("module foo(input a); endmodule", "RefModule")
    assert "module RefModule(" in out
    assert first_module_name(out) == "RefModule"


def test_build_tb_none_when_no_outputs():
    si = parse_signature("module m (input a, input b);")
    assert build_equiv_tb(si, dut_name="m") is None


def test_build_tb_targets_mismatch_format():
    si = parse_signature(ADD_SIG)
    tb = build_equiv_tb(si, dut_name="ripple_adder_4b")
    assert 'if (i == 63) $display("Mismatches: %0d in 64 samples", mism);' in tb
    assert tb.index('if (i == 63) $display') < tb.index("    end\n    $finish;")
    assert "RefModule ref_i" in tb
    assert "ripple_adder_4b dut_i" in tb


# ----------------------------- End-to-end -----------------------------

@_need_sim
def test_equiv_comb_correct_is_one():
    pr, _ = equiv_pass_rate(ADD_GOLD, ADD_GOLD, ADD_SIG)
    assert pr == 1.0


@_need_sim
def test_equiv_comb_buggy_is_dense_below_one():
    pr, diag = equiv_pass_rate(ADD_BAD, ADD_GOLD, ADD_SIG)
    assert 0.0 < pr < 1.0          # dense simulation feedback, not binary 0
    assert any("Mismatches" in d for d in diag)


@_need_sim
def test_equiv_seq_correct_is_one():
    pr, _ = equiv_pass_rate(CNT_GOLD, CNT_GOLD, CNT_SIG)
    assert pr == 1.0


@_need_sim
def test_equiv_seq_buggy_below_one():
    pr, _ = equiv_pass_rate(CNT_BAD, CNT_GOLD, CNT_SIG)
    assert pr < 1.0


@_need_sim
def test_equiv_compile_fail_returns_zero():
    pr, diag = equiv_pass_rate("module ripple_adder_4b(; garbage",
                               ADD_GOLD, ADD_SIG)
    assert pr == 0.0
    assert diag
