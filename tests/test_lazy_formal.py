"""Lazy formal — sva_writer + formal short-circuit when sim has failed.

Verifies the gate fires only when `state.last_sim_pass is False`, and that
counters get surfaced in WorkflowResult.token_usage["lazy_skipped"].
"""
from unittest.mock import MagicMock

from src.workflow_runtime.runtime import (
    _LazyFormalProxy,
    _LazySVAProxy,
    _RecordingState,
)


def _state(last_pass, rtl="m"):
    s = _RecordingState()
    s.last_sim_pass = last_pass
    s.last_sim_rtl = rtl if last_pass is not None else None
    return s


def test_sva_passes_through_when_no_sim_yet(monkeypatch):
    """last_sim_pass=None means no sim ran — must call real inner."""
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(None)
    inner = MagicMock()
    inner.write.return_value = "assert property (foo);"
    proxy = _LazySVAProxy(inner, s)
    out = proxy.write({"task_id": "x"}, rtl="module x; endmodule")
    assert out == "assert property (foo);"
    inner.write.assert_called_once()
    assert s.lazy_skipped["sva"] == 0


def test_sva_passes_through_when_sim_passed(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(True)
    inner = MagicMock()
    inner.write.return_value = "good_sva"
    proxy = _LazySVAProxy(inner, s)
    out = proxy.write({}, rtl="m")
    assert out == "good_sva"
    inner.write.assert_called_once()
    assert s.lazy_skipped["sva"] == 0


def test_sva_short_circuits_when_sim_failed(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(False)
    inner = MagicMock()
    proxy = _LazySVAProxy(inner, s)
    out = proxy.write({}, rtl="m")
    assert out == ""
    inner.write.assert_not_called()
    assert s.lazy_skipped["sva"] == 1


def test_sva_from_spec_short_circuits_when_sim_failed(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(False)
    inner = MagicMock()
    proxy = _LazySVAProxy(inner, s)
    out = proxy.from_spec("desc", "module top;")
    assert out == []
    inner.from_spec.assert_not_called()
    assert s.lazy_skipped["sva"] == 1


def test_sva_from_spec_passes_through_when_sim_passed(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(True)
    inner = MagicMock()
    inner.from_spec.return_value = ["assert property(foo);"]
    proxy = _LazySVAProxy(inner, s)
    out = proxy.from_spec("desc", "module top;", n_properties=3)
    assert out == ["assert property(foo);"]
    inner.from_spec.assert_called_once_with("desc", "module top;", n_properties=3)
    assert s.lazy_skipped["sva"] == 0


def test_sva_disabled_via_env_passes_through(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "0")
    s = _state(False)  # would normally skip
    inner = MagicMock()
    inner.write.return_value = "x"
    proxy = _LazySVAProxy(inner, s)
    out = proxy.write({}, rtl="m")
    assert out == "x"
    inner.write.assert_called_once()
    assert s.lazy_skipped["sva"] == 0


def test_formal_bmc_passes_through_when_sim_passed(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(True)
    inner = MagicMock()
    inner.bmc.return_value = MagicMock(proven=True, log="ok")
    proxy = _LazyFormalProxy(inner, s)
    res = proxy.bmc("module x;", "p", depth=20)
    assert res.proven is True
    inner.bmc.assert_called_once()
    assert s.lazy_skipped["formal"] == 0


def test_formal_bmc_short_circuits_when_sim_failed(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(False, "module x;")
    inner = MagicMock()
    proxy = _LazyFormalProxy(inner, s)
    res = proxy.bmc("module x;", "p", depth=20)
    assert res.proven is False
    assert "lazy_formal" in (res.log or "")
    inner.bmc.assert_not_called()
    assert s.lazy_skipped["formal"] == 1


def test_formal_induction_also_gated(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(False)
    inner = MagicMock()
    proxy = _LazyFormalProxy(inner, s)
    res = proxy.induction("m", "p")
    assert res.proven is False
    inner.induction.assert_not_called()
    assert s.lazy_skipped["formal"] == 1


def test_no_sim_yet_allows_formal(monkeypatch):
    """If workflow calls formal before sim, default behavior preserved."""
    monkeypatch.setenv("RTLSTRATEGIST_LAZY_FORMAL", "1")
    s = _state(None)
    inner = MagicMock()
    inner.bmc.return_value = MagicMock(proven=True, log="ok")
    proxy = _LazyFormalProxy(inner, s)
    res = proxy.bmc("m", "p")
    assert res.proven is True
    inner.bmc.assert_called_once()


def test_state_initial_lazy_skipped_zero():
    s = _RecordingState()
    assert s.lazy_skipped == {"sva": 0, "formal": 0}
    assert s.last_sim_pass is None
