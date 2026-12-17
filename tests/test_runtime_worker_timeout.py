from __future__ import annotations

import time

from src.workflow_runtime.runtime import _CountingWorker, _DesignerProxy


def test_designer_proxy_timeout_returns_to_caller():
    def _hang():
        time.sleep(2)
        return "late"

    t0 = time.time()
    try:
        _DesignerProxy._call_with_timeout(_hang, timeout_sec=1)
    except TimeoutError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected TimeoutError")

    assert time.time() - t0 < 1.8


def test_counting_worker_timeout_returns_to_caller(monkeypatch):
    class _Inner:
        def from_spec(self):
            time.sleep(2)
            return "late"

    class _State:
        trace = []

        def bump(self):
            pass

        def absorb_usage(self, _usage):
            pass

        def next_llm_ordinal(self, _tool_name, _method_name):
            return 0

    monkeypatch.setenv("RTLSTRATEGIST_WORKER_TIMEOUT_SEC", "1")
    worker = _CountingWorker(_Inner(), _State(), "sva_writer")

    t0 = time.time()
    try:
        worker.from_spec()
    except TimeoutError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected TimeoutError")

    assert time.time() - t0 < 1.8
