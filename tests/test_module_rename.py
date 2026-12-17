"""Auto-rename top module decl to match TB expectations (v2 vs v2-ext)."""
from __future__ import annotations

from src.workers.simulator import _expected_gen_type, _rename_top_module_decl


def test_detect_topmodule_v2ext() -> None:
    tb = "RefModule good1 (.x(a)); TopModule top_module1 (.x(a));"
    assert _expected_gen_type(tb) == "TopModule"


def test_detect_top_module_v2() -> None:
    tb = "reference_module good1 (.x(a)); top_module top_module1 (.x(a));"
    assert _expected_gen_type(tb) == "top_module"


def test_no_instance_returns_none() -> None:
    tb = "module foo; endmodule"
    assert _expected_gen_type(tb) is None


def test_rename_mismatch() -> None:
    rtl = "module top_module(input a); endmodule"
    out = _rename_top_module_decl(rtl, "TopModule")
    assert "module TopModule(input a)" in out
    assert "module top_module" not in out


def test_no_rename_when_match() -> None:
    rtl = "module TopModule(input a); endmodule"
    out = _rename_top_module_decl(rtl, "TopModule")
    assert out == rtl


def test_no_rename_when_multiple_candidates() -> None:
    """If gen declares BOTH a top_module and a TopModule (e.g. wrapper), don't touch — ambiguous."""
    rtl = "module top_module(); endmodule\nmodule TopModule(); endmodule"
    out = _rename_top_module_decl(rtl, "TopModule")
    assert out == rtl


def test_rename_only_top_decl_preserves_inner() -> None:
    """If a submodule is named TopModule_helper, don't catch it."""
    rtl = "module top_module(input a); helper h(.x(a)); endmodule\nmodule helper(input x); endmodule"
    out = _rename_top_module_decl(rtl, "TopModule")
    assert "module TopModule(input a)" in out
    assert "module helper" in out
