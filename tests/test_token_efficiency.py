from __future__ import annotations

import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.eval.runner import EvalConfig, EvalRunner
from src.workers.designer import (
    DesignerAgent,
    designer_adaptive_context,
)
from src.workflow_runtime.runtime import _DesignerProxy, _RecordingState


def test_defaults_unchanged_when_opt_in_unset(monkeypatch):
    for var in (
        "RTLSTRATEGIST_ADAPTIVE_REASONING",
        "RTLSTRATEGIST_WORKER_REASONING_EFFORT",
        "RTLSTRATEGIST_CAND_TOKEN_CAP",
        "RTLSTRATEGIST_CAND_HARD_TOKEN_CAP",
        "RTLSTRATEGIST_CAND_CAP_REQUIRE_STAGNATION",
        "RTLSTRATEGIST_REUSE_INITIAL_WORKFLOW",
        "RTLSTRATEGIST_EARLY_STOP_REQUIRE_SYNTH",
        "RTLSTRATEGIST_TASK_TOKEN_CAP",
        "RTLSTRATEGIST_TASK_HARD_TOKEN_CAP",
        "RTLSTRATEGIST_STAGNANT_FAIL_CANDS",
    ):
        monkeypatch.delenv(var, raising=False)

    agent = DesignerAgent(
        model="test-worker",
        base_url="https://api.example.invalid/v1",
        api_key="dummy",
        max_tokens=8192,
    )
    kw = agent._generation_kwargs([{"role": "user", "content": "spec"}])
    assert "reasoning_effort" not in kw
    assert kw["max_tokens"] == 8192

    orig_rtl = "module TopModule(input a, output y); assign y = a; endmodule"
    state = _RecordingState()
    state.token_usage["prompt"] = 100000
    state.token_usage["completion"] = 100000
    inner = MagicMock()
    inner.refine.return_value = orig_rtl + " // refined"
    proxy = _DesignerProxy(inner, state, spec={}, tier="COMPLEX")
    out = proxy._refine(orig_rtl, "feedback")
    assert out == orig_rtl + " // refined"
    inner.refine.assert_called_once()


def test_adaptive_reasoning_rules(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_REASONING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAP_LOW", "4096")
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAP_MEDIUM", "8192")
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAP_COMPLEX_GEN", "8192")
    monkeypatch.setenv("RTLSTRATEGIST_ADAPTIVE_CAP_HIGH", "16384")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_REASONING_EFFORT", "high")

    agent = DesignerAgent(
        model="test-worker",
        base_url="https://api.example.invalid/v1",
        api_key="dummy",
        max_tokens=32768,
    )
    msgs = [{"role": "user", "content": "spec"}]

    with designer_adaptive_context(tier="SIMPLE", stage="generate", refine_round=0):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "low"
        assert kw["max_tokens"] <= 4096

    with designer_adaptive_context(tier="STANDARD", stage="generate", refine_round=0):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "medium"
        assert kw["max_tokens"] <= 8192

    with designer_adaptive_context(tier="STANDARD", stage="refine", refine_round=1):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "medium"
        assert kw["max_tokens"] <= 8192

    with designer_adaptive_context(tier="STANDARD", stage="refine", refine_round=2):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "high"
        assert kw["max_tokens"] <= 16384

    with designer_adaptive_context(tier="STANDARD", stage="generate", refine_round=0, is_replan=True):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "high"
        assert kw["max_tokens"] <= 16384

    with designer_adaptive_context(tier="COMPLEX", stage="generate", refine_round=0):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "medium"
        assert kw["max_tokens"] <= 8192

    with designer_adaptive_context(tier="COMPLEX", stage="refine", refine_round=0):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "high"
        assert kw["max_tokens"] <= 16384

    with designer_adaptive_context(tier="COMPLEX", stage="generate", refine_round=0, is_replan=True):
        kw = agent._generation_kwargs(msgs)
        assert kw["reasoning_effort"] == "high"
        assert kw["max_tokens"] <= 16384


def test_cand_token_cap_skips_refine(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_CAND_TOKEN_CAP", "5000")
    monkeypatch.delenv("RTLSTRATEGIST_CAND_CAP_REQUIRE_STAGNATION", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_CAND_HARD_TOKEN_CAP", raising=False)
    state = _RecordingState()
    state.token_usage["prompt"] = 2000
    state.token_usage["completion"] = 3500
    inner = MagicMock()
    proxy = _DesignerProxy(inner, state, spec={}, tier="STANDARD")
    orig_rtl = "module TopModule(input a, output y); assign y = a; endmodule"
    out = proxy._refine(orig_rtl, "some feedback")
    assert out == orig_rtl
    inner.refine.assert_not_called()
    assert state.lazy_skipped.get("cand_token_cap") == 1


def test_cand_token_cap_progress_gated(monkeypatch):
    monkeypatch.setenv("RTLSTRATEGIST_CAND_TOKEN_CAP", "10000")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_HARD_TOKEN_CAP", "50000")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_CAP_REQUIRE_STAGNATION", "1")
    orig_rtl = "module TopModule(input a, output y); assign y = a; endmodule"

    def _make_proxy(sim_artifacts_list, cur_prompt=5000, cur_comp=10000):
        state = _RecordingState()
        state.token_usage["prompt"] = cur_prompt
        state.token_usage["completion"] = cur_comp
        for arts in sim_artifacts_list:
            state.trace.append(SimpleNamespace(tool="iverilog", stderr="", artifacts=arts))
        inner = MagicMock()
        inner.refine.return_value = orig_rtl + " // refined"
        return _DesignerProxy(inner, state, spec={}, tier="COMPLEX"), inner, state

    # Compile error -> do not skip
    proxy, inner, _ = _make_proxy([
        {"compiled": True, "pass_rate": 0.4},
        {"compiled": False, "pass_rate": 0.0, "error_msg": "iverilog compile failed"},
    ])
    proxy._refine(orig_rtl, "fb")
    inner.refine.assert_called_once()

    # Improving pass_rate -> do not skip
    proxy, inner, _ = _make_proxy([
        {"compiled": True, "pass_rate": 0.4},
        {"compiled": True, "pass_rate": 0.7},
    ])
    proxy._refine(orig_rtl, "fb")
    inner.refine.assert_called_once()

    # High pass_rate -> do not skip
    proxy, inner, _ = _make_proxy([
        {"compiled": True, "pass_rate": 0.94},
        {"compiled": True, "pass_rate": 0.94},
    ])
    proxy._refine(orig_rtl, "fb")
    inner.refine.assert_called_once()

    # Stagnated below 0.85 -> skip
    proxy, inner, state = _make_proxy([
        {"compiled": True, "pass_rate": 0.5},
        {"compiled": True, "pass_rate": 0.5},
    ])
    assert proxy._refine(orig_rtl, "fb") == orig_rtl
    inner.refine.assert_not_called()
    assert state.lazy_skipped.get("cand_token_cap") == 1

    # Hard cap exceeded -> skip even if improving
    proxy, inner, state = _make_proxy([
        {"compiled": True, "pass_rate": 0.4},
        {"compiled": True, "pass_rate": 0.7},
    ], cur_prompt=20000, cur_comp=35000)
    assert proxy._refine(orig_rtl, "fb") == orig_rtl
    inner.refine.assert_not_called()
    assert state.lazy_skipped.get("cand_token_cap") == 1


def test_reuse_initial_workflow_calls_realizer_once(monkeypatch, tmp_path):
    monkeypatch.setenv("RTLSTRATEGIST_REUSE_INITIAL_WORKFLOW", "1")
    monkeypatch.setenv("RTLSTRATEGIST_EARLY_STOP_REQUIRE_SYNTH", "0")

    calls = {"generate": 0}
    wf_code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate(spec['description'])\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )

    class FakeMeta:
        realization_mode = "typed"
        model_path = "fake-realizer"
        base_url = "https://api.example.invalid/v1"
        usage_total = {"prompt": 0, "completion": 0, "calls": 0}

        def generate_workflow(self, spec, reasoning_budget=4096, n_candidates=1, replan_state=None, strategy_sketch=None, **kw):
            calls["generate"] += 1
            return [
                SimpleNamespace(
                    workflow_code=wf_code,
                    metadata={"workflow_spec": None, "fallback": False, "operation_receipts": []},
                )
                for _ in range(n_candidates)
            ]

    class FakeRuntime:
        workdir = tmp_path
        _live_event_local = SimpleNamespace()
        _early_stop_probe_local = SimpleNamespace()
        synthesizer = MagicMock()

        def execute_workflow(self, code, spec, **kw):
            rtl = "module TopModule(input a, output y); assign y = a; endmodule"
            return SimpleNamespace(
                rtl=rtl,
                success=True,
                trace=[],
                intermediate_rtls=[rtl],
                error=None,
                wall_time_sec=0.1,
                token_usage={"prompt": 100, "completion": 200, "by_model": {}, "unknown_usage_calls": 0},
            )

    runner = EvalRunner(
        FakeMeta(),
        FakeRuntime(),
        config=EvalConfig(
            n_candidates=3,
            early_stop_on_pass=False,
            use_official_aux_verifier=False,
        ),
        artifacts_dir=tmp_path / "art",
    )
    sr = runner.run_one({
        "task_id": "t_reuse",
        "description": "wire",
        "module_signature": "module TopModule(input a, output y);",
    })
    assert calls["generate"] == 1
    assert len(sr.candidates) == 3


def test_early_stop_synth_gate(monkeypatch, tmp_path):
    monkeypatch.setenv("RTLSTRATEGIST_EARLY_STOP_REQUIRE_SYNTH", "1")
    monkeypatch.setattr("src.eval.runner.shutil.which", lambda name: "/fake/yosys" if name == "yosys" else None)

    synth_outcomes = [False, True]
    rtl = "module TopModule(input a, output y); assign y = a; endmodule"
    rtl_sha = hashlib.sha256(rtl.encode("utf-8")).hexdigest()
    wf_code = f"def run(spec, runtime):\n    return {rtl!r}\n"

    class FakeMeta:
        realization_mode = "typed"
        model_path = "fake"
        base_url = "https://api.example.invalid/v1"
        usage_total = {"prompt": 0, "completion": 0, "calls": 0}

        def generate_workflow(self, spec, n_candidates=1, **kw):
            return [
                SimpleNamespace(workflow_code=wf_code, metadata={"workflow_spec": None})
                for _ in range(n_candidates)
            ]

    class FakeSynth:
        def synth(self, code):
            ok = synth_outcomes.pop(0)
            return SimpleNamespace(success=ok, error_msg="" if ok else "latch", log="")

    class FakeRuntime:
        workdir = tmp_path
        _live_event_local = SimpleNamespace()
        _early_stop_probe_local = SimpleNamespace()
        synthesizer = FakeSynth()

        def execute_workflow(self, code, spec, **kw):
            return SimpleNamespace(
                rtl=rtl,
                success=True,
                trace=[SimpleNamespace(tool="iverilog", return_code=0, duration_sec=0.1, artifacts={"pass_rate": 1.0, "rtl_sha256": rtl_sha, "compiled": True})],
                intermediate_rtls=[rtl],
                error=None,
                wall_time_sec=0.1,
                token_usage={"prompt": 100, "completion": 100, "by_model": {}, "unknown_usage_calls": 0},
            )

    runner = EvalRunner(
        FakeMeta(),
        FakeRuntime(),
        config=EvalConfig(
            n_candidates=3,
            early_stop_on_pass=True,
            use_official_aux_verifier=False,
        ),
        artifacts_dir=tmp_path / "art2",
    )
    sr = runner.run_one({
        "task_id": "t_synth_gate",
        "description": "wire",
        "module_signature": "module TopModule(input a, output y);",
    })
    assert len(sr.candidates) == 2
    assert sr.candidates[0]["early_stop_synth_ok"] is False
    assert sr.candidates[1]["early_stop_synth_ok"] is True


def test_task_token_budget_abort(monkeypatch, tmp_path):
    monkeypatch.setenv("RTLSTRATEGIST_TASK_TOKEN_CAP", "90000")
    monkeypatch.setenv("RTLSTRATEGIST_TASK_HARD_TOKEN_CAP", "140000")
    monkeypatch.setenv("RTLSTRATEGIST_STAGNANT_FAIL_CANDS", "2")
    monkeypatch.setenv("RTLSTRATEGIST_REUSE_INITIAL_WORKFLOW", "1")
    rtl = "module TopModule(input a, output y); assign y = 0; endmodule"
    wf_code = f"def run(spec, runtime):\n    return {rtl!r}\n"

    class FakeMeta:
        realization_mode = "typed"
        model_path = "fake"
        base_url = "https://api.example.invalid/v1"
        usage_total = {"prompt": 0, "completion": 0, "calls": 0}

        def generate_workflow(self, spec, n_candidates=1, **kw):
            return [
                SimpleNamespace(workflow_code=wf_code, metadata={"workflow_spec": None})
                for _ in range(n_candidates)
            ]

    class FakeRuntime:
        workdir = tmp_path
        _live_event_local = SimpleNamespace()
        _early_stop_probe_local = SimpleNamespace()
        synthesizer = MagicMock()

        def execute_workflow(self, code, spec, **kw):
            return SimpleNamespace(
                rtl=rtl,
                success=False,
                trace=[SimpleNamespace(tool="iverilog", return_code=1, duration_sec=0.1, artifacts={"error_msg": "fsm transition mismatch"})],
                intermediate_rtls=[rtl],
                error="fsm transition mismatch",
                wall_time_sec=0.1,
                token_usage={"prompt": 10000, "completion": 40000, "by_model": {}, "unknown_usage_calls": 0},
            )

    runner = EvalRunner(
        FakeMeta(),
        FakeRuntime(),
        config=EvalConfig(
            n_candidates=4,
            early_stop_on_pass=True,
            use_official_aux_verifier=False,
        ),
        artifacts_dir=tmp_path / "art3",
    )
    sr = runner.run_one({
        "task_id": "t_abort",
        "description": "fsm",
        "module_signature": "module TopModule(input a, output y);",
    })
    assert len(sr.candidates) == 2
    assert sr.adaptive_aborted is True
    assert sr.adaptive_aborted_after == 2
