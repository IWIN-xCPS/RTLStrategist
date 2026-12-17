"""Hang safety: cand-level wall timeout + httpx hard read timeout.

These guards prevent silent LLM hangs (upstream HTTP relays sometimes hold
TCP connections open indefinitely) from blocking entire eval shards.
"""
from __future__ import annotations
import time
from unittest.mock import MagicMock


# ---------- httpx timeout exposure on workers ----------

def test_designer_uses_httpx_timeout_from_env(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "42")
    from src.workers.designer import DesignerAgent
    a = DesignerAgent(model="dummy")
    t = a.client.timeout
    assert t.read == 42.0
    assert t.connect == 10.0


def test_localizer_uses_httpx_timeout_from_env(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "99")
    from src.workers.waveform_localizer import WaveformLocalizerAgent
    a = WaveformLocalizerAgent(model="dummy")
    assert a.client.timeout.read == 99.0


def test_sva_writer_uses_httpx_timeout_from_env(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "55")
    from src.workers.sva_writer import SVAWriterAgent
    a = SVAWriterAgent(model="dummy")
    assert a.client.timeout.read == 55.0


def test_default_httpx_timeout_is_180(monkeypatch):
    """The timeout defaults to 180 seconds when the environment variable is unset."""
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", raising=False)
    from src.workers.designer import DesignerAgent
    a = DesignerAgent(model="dummy")
    assert a.client.timeout.read == 180.0


# ---------- dead-connection reuse guard (relay CLOSE-WAIT churn) ----------

def test_designer_disables_http_keepalive():
    """Disable keep-alive so half-closed relay sockets (CLOSE-WAIT) are never reused."""
    from src.workers.designer import _httpx_limits
    assert _httpx_limits().max_keepalive_connections == 0


def test_localizer_disables_http_keepalive():
    """Localizer also uses the HTTP endpoint unstubbed in rollout -> disable keep-alive."""
    from src.workers.waveform_localizer import _httpx_limits
    assert _httpx_limits().max_keepalive_connections == 0


# ---------- runner cand-level wall timeout ----------

def test_runner_cand_timeout_records_failure_does_not_block(monkeypatch):
    """A worker that blocks forever must not stall the whole eval.

    Simulate this with a generate_workflow that returns a workflow which calls
    a fake designer that hangs. With RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC=2 (and parallel),
    the cand should be marked timed_out and other cands continue.
    """
    monkeypatch.setenv("RTLSTRATEGIST_CAND_PARALLEL", "2")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "2")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "2")

    from src.eval.runner import EvalRunner, EvalConfig
    from src.meta_agent.workflow_types import GeneratedWorkflow

    # The mock designer delays the first call without importing code in the sandbox.
    hang_wf2 = GeneratedWorkflow(
        reasoning="",
        workflow_code=(
            "def run(spec, runtime):\n"
            "    return runtime.designer.generate(spec['description'])\n"
        ),
    )
    fast_wf = GeneratedWorkflow(
        reasoning="",
        workflow_code=(
            "def run(spec, runtime):\n"
            "    return runtime.designer.generate(spec['description'])\n"
        ),
    )

    meta = MagicMock()
    meta.experience_memory = None
    meta.generate_workflow.return_value = [hang_wf2, fast_wf]
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

    runtime = MagicMock()
    call_count = {"n": 0}

    def _execute(code, spec, **kw):
        call_count["n"] += 1
        if call_count["n"] == 1:
            time.sleep(10)  # block this cand
        wf = MagicMock()
        wf.success = True
        wf.rtl = "module ok(); endmodule"
        wf.trace = []
        wf.intermediate_rtls = []
        wf.error = None
        wf.wall_time_sec = 0.1
        wf.token_usage = {}
        return wf

    runtime.execute_workflow.side_effect = _execute
    reward = MagicMock()
    reward.compute.return_value = {"total": 4.0, "sim": 1.0, "syntax": 1.0,
                                    "synth": 1.0, "formal": 0.0}

    runner = EvalRunner(
        workflow_generator=meta, runtime=runtime, reward_computer=reward,
        config=EvalConfig(n_candidates=2, timeout_sec=60),
    )
    spec = {"task_id": "t", "description": "test",
            "module_signature": "module foo();", "testbench": "tb",
            "metadata": {}}
    t0 = time.time()
    sr = runner.run_one(spec)
    elapsed = time.time() - t0
    # Should not have blocked for the full 10s sleep (timeout=2s)
    assert elapsed < 8, f"runner did not respect cand timeout (took {elapsed:.1f}s)"
    assert all(not c.get("timed_out") for c in sr.candidates)
    assert any(c.get("infra_retries", 0) >= 1 for c in sr.candidates)
    assert sr.pass_at_k[1] is True


def test_runner_inline_single_cand_timeout_does_not_block(monkeypatch):
    """n_candidates=1 uses the inline sequential branch (RTLSTRATEGIST_CAND_PARALLEL defaults to 1).
    A stalled HTTP stream can block execute_workflow indefinitely; inline execution must still
    enforce the hard wall timeout."""
    monkeypatch.delenv("RTLSTRATEGIST_CAND_PARALLEL", raising=False)  # -> n_workers=1 inline
    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "2")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "2")

    from src.eval.runner import EvalRunner, EvalConfig
    from src.meta_agent.workflow_types import GeneratedWorkflow

    hang_wf = GeneratedWorkflow(
        reasoning="",
        workflow_code=(
            "def run(spec, runtime):\n"
            "    return runtime.designer.generate(spec['description'])\n"
        ),
    )
    meta = MagicMock()
    meta.experience_memory = None
    meta.generate_workflow.return_value = [hang_wf]   # single candidate
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

    runtime = MagicMock()

    def _execute(code, spec, **kw):
        time.sleep(10)  # simulate stalled socket far exceeding 2s wall limit
        raise AssertionError("should have been abandoned by wall timeout")

    runtime.execute_workflow.side_effect = _execute
    reward = MagicMock()
    reward.compute.return_value = {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                                    "synth": 0.0, "formal": 0.0}

    runner = EvalRunner(
        workflow_generator=meta, runtime=runtime, reward_computer=reward,
        config=EvalConfig(
            n_candidates=1,
            timeout_sec=60,
            n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
        ),
    )
    spec = {"task_id": "t", "description": "test",
            "module_signature": "module foo();", "testbench": "tb",
            "metadata": {}}
    t0 = time.time()
    sr = runner.run_one(spec)
    elapsed = time.time() - t0
    assert elapsed < 8, f"inline branch failed to abort stalled call (took {elapsed:.1f}s)"
    assert sr.candidates, "expected at least one timed-out candidate"
    assert sr.candidates[0].get("infra_unresolved")
    assert sr.candidates[0].get("failure_class") == "infra_unresolved"


def test_runner_candidate_deadline_survives_nested_alarm_resets(monkeypatch):
    """HTTP calls must see the absolute candidate deadline even if nested code
    repeatedly replaces and restores SIGALRM with a stale remaining value."""
    import signal

    monkeypatch.delenv("RTLSTRATEGIST_CAND_PARALLEL", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "1")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "0")

    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.workers.designer import _httpx_timeout

    wf = GeneratedWorkflow(
        reasoning="",
        workflow_code="def run(spec, runtime):\n    return ''\n",
    )
    meta = MagicMock()
    meta.experience_memory = None
    meta.generate_workflow.return_value = [wf]
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

    runtime = MagicMock()

    def _execute(*args, **kwargs):
        for _ in range(10):
            if _httpx_timeout().read < 0.3:
                raise TimeoutError("candidate deadline reached")
            remaining = signal.alarm(0)
            time.sleep(0.25)
            if remaining:
                signal.alarm(remaining)
        raise AssertionError("nested alarms extended the candidate past its deadline")

    runtime.execute_workflow.side_effect = _execute
    reward = MagicMock()
    reward.compute.return_value = {
        "total": 0.0, "sim": 0.0, "syntax": 0.0, "synth": 0.0,
        "formal": 0.0, "cost_penalty": 0.0, "complexity_bonus": 0.0,
    }
    runner = EvalRunner(
        workflow_generator=meta,
        runtime=runtime,
        reward_computer=reward,
        config=EvalConfig(n_candidates=1, timeout_sec=60),
    )
    spec = {
        "task_id": "nested-alarm",
        "description": "test",
        "module_signature": "module foo();",
        "testbench": "tb",
        "metadata": {},
    }

    started = time.time()
    runner.run_one(spec)

    assert time.time() - started < 2.0


def test_runner_parallel_total_timeout_not_scaled_by_candidate_budget(monkeypatch):
    """Parallel candidate mode should not wait cand_timeout * n_candidates.

    Hard StrategySketches can request 12+ candidates. If every pending future
    waits for `cand_timeout * len(gens)`, a 30min single-candidate wall turns
    into a 6h per-spec wall and shards look frozen. The explicit total wall
    keeps the eval moving while leaving the per-candidate wall configurable.
    """
    monkeypatch.setenv("RTLSTRATEGIST_CAND_PARALLEL", "2")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_SEC", "2")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "0")

    from src.eval.runner import EvalRunner, EvalConfig
    from src.meta_agent.workflow_types import GeneratedWorkflow

    wf = GeneratedWorkflow(
        reasoning="",
        workflow_code=(
            "def run(spec, runtime):\n"
            "    return runtime.designer.generate(spec['description'])\n"
        ),
    )
    meta = MagicMock()
    meta.experience_memory = None
    meta.generate_workflow.return_value = [wf for _ in range(5)]
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

    runtime = MagicMock()

    def _execute(code, spec, **kw):
        time.sleep(10)
        raise AssertionError("should have been abandoned by total timeout")

    runtime.execute_workflow.side_effect = _execute
    reward = MagicMock()
    reward.compute.return_value = {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                                    "synth": 0.0, "formal": 0.0}

    runner = EvalRunner(
        workflow_generator=meta, runtime=runtime, reward_computer=reward,
        config=EvalConfig(n_candidates=5, timeout_sec=60),
    )
    spec = {"task_id": "t", "description": "test",
            "module_signature": "module foo();", "testbench": "tb",
            "metadata": {}}
    t0 = time.time()
    sr = runner.run_one(spec)
    elapsed = time.time() - t0

    assert elapsed < 4, f"parallel candidates waited too long ({elapsed:.1f}s)"
    assert len(sr.candidates) == 5
    assert all(c.get("infra_unresolved") for c in sr.candidates)


def test_infra_replacement_generation_shares_total_timeout(monkeypatch):
    """Replacement workflow generation must not outlive the candidate total wall."""
    monkeypatch.setenv("RTLSTRATEGIST_CAND_PARALLEL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_SEC", "2")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "2")

    from src.eval.runner import EvalRunner, EvalConfig
    from src.meta_agent.workflow_types import GeneratedWorkflow

    wf = GeneratedWorkflow(
        reasoning="",
        workflow_code=(
            "def run(spec, runtime):\n"
            "    return runtime.designer.generate(spec['description'])\n"
        ),
    )
    call_count = {"n": 0}

    def _generate(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return [wf]
        time.sleep(10)
        return [wf]

    meta = MagicMock()
    meta.experience_memory = None
    meta.generate_workflow.side_effect = _generate
    meta.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

    runtime = MagicMock()

    def _execute(code, spec, **kw):
        time.sleep(10)
        raise AssertionError("should have been abandoned by wall timeout")

    runtime.execute_workflow.side_effect = _execute
    reward = MagicMock()
    reward.compute.return_value = {"total": 0.0, "sim": 0.0, "syntax": 0.0,
                                    "synth": 0.0, "formal": 0.0}

    runner = EvalRunner(
        workflow_generator=meta, runtime=runtime, reward_computer=reward,
        config=EvalConfig(n_candidates=1, timeout_sec=60),
    )
    spec = {"task_id": "t", "description": "test",
            "module_signature": "module foo();", "testbench": "tb",
            "metadata": {}}
    t0 = time.time()
    sr = runner.run_one(spec)
    elapsed = time.time() - t0

    assert elapsed < 5, f"replacement generation ignored total wall ({elapsed:.1f}s)"
    assert call_count["n"] >= 2
    assert sr.eval_status == "incomplete_infra"
    assert sr.candidates[0].get("infra_unresolved")
