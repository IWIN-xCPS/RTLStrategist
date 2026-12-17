"""Unit tests for WorkflowRuntime, sandbox, and trace_logger."""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.eval.trace_logger import TraceLogger
from src.types import RewardBreakdown, RTLSpec, ToolCall, WorkflowResult
from src.workflow_runtime.sandbox import SandboxError, load_workflow, static_check


# ---------- sandbox ----------


def test_sandbox_rejects_import() -> None:
    with pytest.raises(SandboxError, match="import"):
        static_check("import os\ndef run(spec, runtime): return ''")


def test_sandbox_rejects_open() -> None:
    with pytest.raises(SandboxError, match="forbidden"):
        static_check("def run(spec, runtime):\n    open('/etc/passwd')\n    return ''")


def test_sandbox_rejects_dunder() -> None:
    with pytest.raises(SandboxError, match="dunder"):
        static_check("def run(spec, runtime):\n    return spec.__class__\n")


def test_sandbox_requires_run_function() -> None:
    with pytest.raises(SandboxError, match="run"):
        static_check("x = 1")


def test_sandbox_rejects_syntax_error() -> None:
    with pytest.raises(SandboxError, match="syntax"):
        static_check("def run(:")


def test_sandbox_loads_simple_workflow() -> None:
    code = "def run(spec, runtime):\n    return 'module m; endmodule'\n"
    fn = load_workflow(code)
    assert fn(None, None) == "module m; endmodule"


def test_sandbox_supports_inplacevar() -> None:
    code = (
        "def run(spec, runtime):\n"
        "    n = 0\n"
        "    for i in range(3):\n"
        "        n += i\n"
        "    return str(n)\n"
    )
    fn = load_workflow(code)
    assert fn(None, None) == "3"


def test_sandbox_supports_print() -> None:
    code = (
        "def run(spec, runtime):\n"
        "    print('hello')\n"
        "    return 'ok'\n"
    )
    fn = load_workflow(code)
    assert fn(None, None) == "ok"


def test_sandbox_workflow_can_call_runtime() -> None:
    code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate(spec)\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )
    fn = load_workflow(code)
    rt = MagicMock()
    rt.designer.generate.return_value = "module x; endmodule"
    out = fn({"description": "test"}, rt)
    assert out == "module x; endmodule"
    rt.record_rtl.assert_called_once_with("module x; endmodule")


# ---------- runtime ----------


def _make_runtime(tmp_path: Path):
    with patch("src.workers.designer.OpenAI"), \
         patch("src.workers.sva_writer.OpenAI"), \
         patch("src.workers.waveform_localizer.OpenAI"), \
         patch("src.workers.planner.OpenAI"):
        from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime
        cfg = LLMConfig(backend="vllm-local", model="test-model")
        return WorkflowRuntime(cfg, workdir=tmp_path)


def test_runtime_executes_trivial_workflow(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    spec: RTLSpec = {
        "task_id": "t1", "description": "trivial", "module_signature": "module m;",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = "def run(spec, runtime):\n    return 'module m; endmodule'\n"
    res = rt.execute_workflow(code, spec)
    assert res.success
    assert res.rtl == "module m; endmodule"
    assert res.error is None


def test_cfa_runtime_uses_same_worker_seed_for_matched_pair_and_new_seed_per_repeat(
    tmp_path: Path,
) -> None:
    rt = _make_runtime(tmp_path)
    response = MagicMock()
    response.usage = None
    response.choices = [MagicMock(message=MagicMock(
        content="```verilog\nmodule m; endmodule\n```"
    ))]
    create = rt.designer.client.chat.completions.create
    create.return_value = response
    code = (
        "def run(spec, runtime):\n"
        "    return runtime.designer.generate('identical prompt')\n"
    )

    def _seed(variant: str, repeat: int) -> int:
        spec: RTLSpec = {
            "task_id": variant,
            "description": "matched",
            "module_signature": "module m;",
            "testbench": None,
            "reference_rtl": None,
            "metadata": {
                "grpo_cfa_original_task_id": "original-task",
                "grpo_cfa_repeat_index": repeat,
            },
        }
        assert rt.execute_workflow(code, spec).success
        return int(create.call_args.kwargs["seed"])

    baseline_seed = _seed("baseline-variant", 0)
    candidate_seed = _seed("candidate-variant", 0)
    next_repeat_seed = _seed("baseline-repeat-1", 1)

    assert baseline_seed == candidate_seed
    assert next_repeat_seed != baseline_seed


def test_eval_seed_is_reproducible_and_separates_candidate_and_worker_calls(
    tmp_path: Path,
) -> None:
    rt = _make_runtime(tmp_path)
    response = MagicMock()
    response.usage = None
    response.choices = [MagicMock(message=MagicMock(
        content="```verilog\nmodule m; endmodule\n```"
    ))]
    create = rt.designer.client.chat.completions.create
    create.return_value = response
    code = (
        "def run(spec, runtime):\n"
        "    first = runtime.designer.generate('first')\n"
        "    return runtime.designer.refine(first, 'second')\n"
    )

    def _seeds(candidate: int) -> list[int]:
        create.reset_mock()
        spec: RTLSpec = {
            "task_id": "eval-task",
            "description": "seeded",
            "module_signature": "module m;",
            "testbench": None,
            "reference_rtl": None,
            "metadata": {
                "eval_seed": 42,
                "eval_candidate_index": candidate,
                "eval_replan_round": 0,
            },
        }
        assert rt.execute_workflow(code, spec).success
        return [int(call.kwargs["seed"]) for call in create.call_args_list]

    candidate0 = _seeds(0)
    assert candidate0 == _seeds(0)
    assert len(set(candidate0)) == 2
    assert candidate0 != _seeds(1)


def test_worker_seed_ordinal_is_independent_of_non_llm_tool_calls(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    response = MagicMock()
    response.usage = None
    response.choices = [MagicMock(message=MagicMock(
        content="```verilog\nmodule m; endmodule\n```"
    ))]
    create = rt.designer.client.chat.completions.create
    create.return_value = response
    spec: RTLSpec = {
        "task_id": "matched-tool-path",
        "description": "seeded",
        "module_signature": "module m;",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {"eval_seed": 42, "eval_candidate_index": 0},
    }

    direct = "def run(spec, runtime):\n    return runtime.designer.generate('x')\n"
    with_synth = (
        "def run(spec, runtime):\n"
        "    runtime.synthesizer.synth('module m; endmodule')\n"
        "    return runtime.designer.generate('x')\n"
    )
    assert rt.execute_workflow(direct, spec).success
    direct_seed = int(create.call_args.kwargs["seed"])
    assert rt.execute_workflow(with_synth, spec).success
    synth_seed = int(create.call_args.kwargs["seed"])

    assert synth_seed == direct_seed


def test_cfa_fixed_action_field_reuses_baseline_initial_rtl_but_still_calls_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path)
    cache_dir = tmp_path / "cfa_initial_rtl"
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(cache_dir))
    rt.designer.generate = MagicMock(side_effect=[
        "module baseline; endmodule",
        "module contaminated_candidate; endmodule",
        "module family_candidate; endmodule",
    ])
    code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate('variant-specific prompt')\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )

    def _spec(task_id: str, variant: str) -> RTLSpec:
        return {
            "task_id": task_id,
            "description": "matched",
            "module_signature": "module m;",
            "testbench": None,
            "reference_rtl": None,
            "metadata": {
                "grpo_cfa_original_task_id": "original-task",
                "grpo_cfa_repeat_index": 0,
                "grpo_cfa_variant": variant,
            },
        }

    baseline = rt.execute_workflow(code, _spec("baseline", "__baseline__"))
    fixed = rt.execute_workflow(
        code, _spec("fixed", "strategy.use_synthesis"),
    )
    family = rt.execute_workflow(code, _spec("family", "workflow_family"))

    assert baseline.rtl == "module baseline; endmodule"
    assert fixed.rtl == baseline.rtl
    assert fixed.intermediate_rtls == [baseline.rtl]
    assert fixed.token_usage["cfa_initial_rtl"]["mode"] == "candidate_reuse"
    assert family.rtl == "module family_candidate; endmodule"
    assert rt.designer.generate.call_count == 3


def test_cfa_initial_rtl_cache_is_isolated_by_worker_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.workflow_runtime.runtime import _cfa_initial_rtl_policy

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(cache_dir))
    spec: RTLSpec = {
        "task_id": "baseline", "description": "matched", "module_signature": "module m;",
        "testbench": None, "reference_rtl": None,
        "metadata": {
            "grpo_cfa_original_task_id": "original-task",
            "grpo_cfa_repeat_index": 0,
            "grpo_cfa_variant": "__baseline__",
        },
    }
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    _, path_a, identity_a = _cfa_initial_rtl_policy(spec)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-b")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "b" * 64)
    _, path_b, identity_b = _cfa_initial_rtl_policy(spec)

    assert path_a != path_b
    assert identity_a["cache_key"] != identity_b["cache_key"]
    assert identity_a["worker_model"] == "worker-a"
    assert identity_b["worker_model"] == "worker-b"
    assert identity_a["worker_config_sha256"] == "a" * 64
    assert identity_b["worker_config_sha256"] == "b" * 64


def test_cfa_initial_rtl_cache_requires_worker_config_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.workflow_runtime.runtime import _cfa_initial_rtl_policy

    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.delenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", raising=False)
    spec: RTLSpec = {
        "task_id": "baseline", "description": "matched", "module_signature": "module m;",
        "testbench": None, "reference_rtl": None,
        "metadata": {
            "grpo_cfa_original_task_id": "original-task",
            "grpo_cfa_repeat_index": 0,
            "grpo_cfa_variant": "__baseline__",
        },
    }

    with pytest.raises(RuntimeError, match="requires RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256"):
        _cfa_initial_rtl_policy(spec)


def test_cfa_fixed_action_field_fails_closed_without_baseline_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "empty"))
    rt.designer.generate = MagicMock(return_value="module candidate; endmodule")
    spec: RTLSpec = {
        "task_id": "candidate-first",
        "description": "matched",
        "module_signature": "module m;",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {
            "grpo_cfa_original_task_id": "original-task",
            "grpo_cfa_repeat_index": 0,
            "grpo_cfa_variant": "strategy.max_refine_rounds",
        },
    }
    code = "def run(spec, runtime):\n    return runtime.designer.generate('prompt')\n"

    result = rt.execute_workflow(code, spec)

    assert not result.success
    assert "CFA initial RTL cache missing" in (result.error or "")
    rt.designer.generate.assert_not_called()


def test_cfa_fixed_action_field_reuses_complete_multi_generate_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "cache"))
    rt.designer.generate = MagicMock(side_effect=[
        "module base_helper; endmodule",
        "module base_top; endmodule",
        "module candidate_helper; endmodule",
        "module candidate_top; endmodule",
    ])
    code = (
        "def run(spec, runtime):\n"
        "    helper = runtime.designer.generate('helper prompt')\n"
        "    runtime.record_rtl(helper)\n"
        "    top = runtime.designer.generate('variant top prompt')\n"
        "    runtime.record_rtl(top)\n"
        "    return helper + '\\n' + top\n"
    )

    def _spec(task_id: str, variant: str) -> RTLSpec:
        return {
            "task_id": task_id,
            "description": "decomposed",
            "module_signature": "module m;",
            "testbench": None,
            "reference_rtl": None,
            "metadata": {
                "grpo_cfa_original_task_id": "decomposed-task",
                "grpo_cfa_repeat_index": 0,
                "grpo_cfa_variant": variant,
            },
        }

    baseline = rt.execute_workflow(code, _spec("baseline", "__baseline__"))
    candidate = rt.execute_workflow(
        code, _spec("candidate", "strategy.use_formal"),
    )

    assert baseline.success and candidate.success
    assert candidate.rtl == baseline.rtl
    assert candidate.intermediate_rtls == baseline.intermediate_rtls
    proof = candidate.token_usage["cfa_initial_rtl"]
    assert proof["mode"] == "candidate_reuse"
    assert proof["sequence_length"] == 2
    assert proof["worker_calls"] == 2
    assert proof["sequence_sha256"]
    assert rt.designer.generate.call_count == 4


def test_cfa_fixed_action_field_rejects_generate_sequence_length_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "worker-a")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", str(tmp_path / "cache"))
    rt.designer.generate = MagicMock(side_effect=["base-1", "base-2", "candidate-1"])
    code = (
        "def run(spec, runtime):\n"
        "    first = runtime.designer.generate('first')\n"
        "    if spec.get('task_id') == 'baseline':\n"
        "        runtime.designer.generate('second')\n"
        "    return first\n"
    )
    common = {
        "description": "matched",
        "module_signature": "module m;",
        "testbench": None,
        "reference_rtl": None,
    }
    baseline: RTLSpec = {
        **common,
        "task_id": "baseline",
        "metadata": {
            "grpo_cfa_original_task_id": "length-task",
            "grpo_cfa_repeat_index": 0,
            "grpo_cfa_variant": "__baseline__",
        },
    }
    candidate: RTLSpec = {
        **common,
        "task_id": "candidate",
        "metadata": {
            "grpo_cfa_original_task_id": "length-task",
            "grpo_cfa_repeat_index": 0,
            "grpo_cfa_variant": "strategy.use_synthesis",
        },
    }

    assert rt.execute_workflow(code, baseline).success
    result = rt.execute_workflow(code, candidate)

    assert not result.success
    assert "generate sequence length mismatch" in (result.error or "")


def test_runtime_catches_workflow_exception(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    spec: RTLSpec = {
        "task_id": "t2", "description": "boom", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = "def run(spec, runtime):\n    raise ValueError('boom')\n"
    res = rt.execute_workflow(code, spec)
    assert not res.success
    assert "boom" in (res.error or "")


def test_runtime_rejects_bad_return_type(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    spec: RTLSpec = {
        "task_id": "t3", "description": "", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = "def run(spec, runtime):\n    return 42\n"
    res = rt.execute_workflow(code, spec)
    assert not res.success
    assert "str" in (res.error or "")


def test_runtime_rejects_sandbox_violation(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    spec: RTLSpec = {
        "task_id": "t4", "description": "", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = "import os\ndef run(spec, runtime):\n    return ''\n"
    res = rt.execute_workflow(code, spec)
    assert not res.success
    assert "sandbox" in (res.error or "")


def test_runtime_records_simulator_call_in_trace(tmp_path: Path) -> None:
    """Regression guard: runtime must record sim/synth calls in trace with artifact metrics."""
    from src.workers.simulator import SimResult
    rt = _make_runtime(tmp_path)
    rt.simulator.run = MagicMock(return_value=SimResult(
        pass_rate=1.0, error_msg=None, log="PASS"
    ))
    spec: RTLSpec = {
        "task_id": "t_sim", "description": "", "module_signature": "",
        "testbench": "tb", "reference_rtl": None, "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    sim = runtime.simulator.run('module m; endmodule', spec['testbench'])\n"
        "    return 'module m; endmodule'\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success
    assert len(res.trace) == 1
    tc = res.trace[0]
    assert tc.tool == "verilator"
    assert tc.return_code == 0
    assert tc.artifacts["pass_rate"] == 1.0
    assert tc.artifacts["passed"] is True


def test_runtime_records_synthesizer_call_in_trace(tmp_path: Path) -> None:
    from src.workers.synthesizer import SynthResult
    rt = _make_runtime(tmp_path)
    rt.synthesizer.synth = MagicMock(return_value=SynthResult(
        success=True, cells_count={"AND": 3}, estimated_area=3.0, log="ok"
    ))
    spec: RTLSpec = {
        "task_id": "t_synth", "description": "", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    runtime.synthesizer.synth('module m; endmodule')\n"
        "    return 'module m; endmodule'\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success
    tc = res.trace[0]
    assert tc.tool == "yosys"
    assert tc.artifacts["success"] is True
    assert tc.artifacts["estimated_area"] == 3.0


def test_runtime_records_formal_call_in_trace(tmp_path: Path) -> None:
    from src.workers.formal_verifier import BMCResult
    rt = _make_runtime(tmp_path)
    rt.formal.bmc = MagicMock(return_value=BMCResult(
        proven=True, log="DONE (PASS, rc=0)"
    ))
    spec: RTLSpec = {
        "task_id": "t_formal", "description": "", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    runtime.formal.bmc('module m; endmodule', 'assert(1);', depth=10)\n"
        "    return 'module m; endmodule'\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success
    tc = res.trace[0]
    assert tc.tool == "sby"
    assert tc.artifacts["proven"] is True


def test_runtime_records_intermediate_rtl(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    spec: RTLSpec = {
        "task_id": "t5", "description": "", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    runtime.record_rtl('v1')\n"
        "    runtime.record_rtl('v2')\n"
        "    return 'v2'\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success
    assert res.intermediate_rtls == ["v1", "v2"]


def test_runtime_exposes_decomposer_and_planner_alias(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    spec: RTLSpec = {
        "task_id": "t_decomp", "description": "split datapath", "module_signature": "",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    plan = runtime.decomposer.decompose(spec['description'])\n"
        "    legacy = runtime.planner.decompose(spec['description'])\n"
        "    if len(plan.submodules) != len(legacy.submodules):\n"
        "        raise ValueError('alias mismatch')\n"
        "    return 'module m; endmodule'\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success
    decomposer_calls = [call for call in res.trace if call.tool == "decomposer"]
    assert len(decomposer_calls) == 2
    assert all(call.inputs["method"] == "decompose" for call in decomposer_calls)


def test_localizer_proxy_honors_timeout(monkeypatch) -> None:
    from src.workflow_runtime.runtime import _LocalizerProxy, _RecordingState
    from src.workers.waveform_localizer import LocalizationHint

    class _SlowLocalizer:
        def from_sim_failure(self, *_args, **_kwargs) -> LocalizationHint:
            time.sleep(5)
            return LocalizationHint(natural_language_hint="late")

    state = _RecordingState()
    proxy = _LocalizerProxy(_SlowLocalizer(), state)
    monkeypatch.setenv("RTLSTRATEGIST_LOCALIZER_TIMEOUT_SEC", "0.2")
    t0 = time.time()
    hint = proxy.from_sim_failure(
        sim_result=type("S", (), {"log": "", "failed_tests": []})(),
        rtl="module x(); endmodule",
        testbench="module tb(); endmodule",
    )
    elapsed = time.time() - t0
    assert elapsed < 1.5
    assert "localizer_timeout" in hint.natural_language_hint
    assert state.trace[-1].tool == "localizer"
    assert state.trace[-1].return_code == 1


def test_localizer_proxy_fallbacks_on_exception() -> None:
    from src.workflow_runtime.runtime import _LocalizerProxy, _RecordingState
    from src.workers.waveform_localizer import LocalizationHint

    class _BadLocalizer:
        def from_sim_failure(self, *_args, **_kwargs) -> LocalizationHint:
            raise RuntimeError("relay reset")

    state = _RecordingState()
    proxy = _LocalizerProxy(_BadLocalizer(), state)
    hint = proxy.from_sim_failure(
        sim_result=type("S", (), {"log": "", "failed_tests": []})(),
        rtl="module x(); endmodule",
        testbench="module tb(); endmodule",
    )
    assert "localizer_error(RuntimeError)" in hint.natural_language_hint
    assert state.trace[-1].tool == "localizer"
    assert state.trace[-1].return_code == 1


# ---------- trace_logger ----------


def _dummy_spec() -> RTLSpec:
    return {
        "task_id": "ep_test", "description": "x", "module_signature": "module m;",
        "testbench": None, "reference_rtl": None, "metadata": {},
    }


def _dummy_reward() -> RewardBreakdown:
    return {
        "syntax": 1.0, "sim": 1.0, "synth": 1.0, "formal": 0.0,
        "cost_penalty": -0.01, "complexity_bonus": 0.1, "total": 3.09,
    }


def test_trace_logger_writes_episode_file(tmp_path: Path) -> None:
    logger = TraceLogger(tmp_path)
    eid = logger.start_episode(_dummy_spec(), "def run(s,r): return ''")
    logger.log_tool_call(eid, ToolCall(
        tool="yosys", inputs={"k": "v"}, stdout="ok", stderr="",
        return_code=0, duration_sec=1.2,
    ))
    logger.log_intermediate_rtl(eid, "module m; endmodule", "after_synth")
    res = WorkflowResult(
        rtl="module m; endmodule", success=True, trace=[],
        intermediate_rtls=[], error=None, wall_time_sec=2.3,
        token_usage={"prompt": 100, "completion": 50},
    )
    logger.end_episode(eid, res, _dummy_reward())

    ep_file = tmp_path / "episodes" / f"{eid}.json"
    assert ep_file.exists()
    data = json.loads(ep_file.read_text())
    assert data["episode_id"] == eid
    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["tool"] == "yosys"
    assert data["intermediate_rtls"][0]["label"] == "after_synth"
    assert data["reward"]["total"] == pytest.approx(3.09)


def test_trace_logger_appends_to_jsonl(tmp_path: Path) -> None:
    logger = TraceLogger(tmp_path)
    for i in range(3):
        eid = logger.start_episode(_dummy_spec(), f"# ep {i}")
        res = WorkflowResult(
            rtl="", success=False, trace=[], intermediate_rtls=[],
            error=None, wall_time_sec=0.1, token_usage={},
        )
        logger.end_episode(eid, res, _dummy_reward())
    lines = (tmp_path / "trace.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3


def test_trace_logger_export_grpo(tmp_path: Path) -> None:
    logger = TraceLogger(tmp_path)
    eid = logger.start_episode(_dummy_spec(), "def run(s,r): return 'x'")
    res = WorkflowResult(
        rtl="x", success=True, trace=[], intermediate_rtls=[],
        error=None, wall_time_sec=0.1, token_usage={},
    )
    logger.end_episode(eid, res, _dummy_reward())
    out = tmp_path / "grpo.jsonl"
    logger.export_grpo_jsonl(out)
    rec = json.loads(out.read_text().strip())
    assert rec["episode_id"] == eid
    assert "Module: module m;" in rec["prompt"]
    assert rec["reward"] == pytest.approx(3.09)


def test_merge_rtl_parts_deduplicates_modules_and_strips_prose() -> None:
    from src.workflow_runtime.runtime import _merge_rtl_parts

    helper_v1 = "module sub_a(input a, output b); assign b = a; endmodule"
    prose_trunc = "We need to implement sub_b..."
    top_redecl = (
        "module sub_a(input a, output b); assign b = ~a; endmodule\n\n"
        "module TopModule(input a, output b); sub_a u(.a(a), .b(b)); endmodule"
    )
    merged = _merge_rtl_parts([helper_v1, prose_trunc, top_redecl])
    assert merged.count("module sub_a") == 1
    assert "assign b = ~a;" in merged
    assert "assign b = a;" not in merged
    assert "We need to implement" not in merged
    assert merged.index("module sub_a") < merged.index("module TopModule")


def test_execute_workflow_retains_best_compiling_rtl_on_runtime_exception(tmp_path: Path) -> None:
    from src.types import RTLSpec
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    good_rtl = "module TopModule(input a, output y); assign y = a; endmodule"
    rt.designer.generate = MagicMock(return_value=good_rtl)
    rt.designer.refine = MagicMock(side_effect=RuntimeError("APITimeoutError"))
    rt.simulator.run = MagicMock(return_value=SimResult(pass_rate=0.45, failed_tests=["m"]))
    spec: RTLSpec = {
        "task_id": "t_timeout", "description": "d", "module_signature": "module TopModule;",
        "testbench": "module tb; TopModule u(); endmodule", "reference_rtl": None, "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate('d')\n"
        "    runtime.simulator.run(rtl, spec['testbench'])\n"
        "    return runtime.designer.refine(rtl, 'fix')\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success is False
    assert "APITimeoutError" in (res.error or "")
    assert res.rtl == good_rtl


def test_runtime_skips_public_interface_lock_for_submodule_prompts(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    seen_specs = []

    def fake_gen(spec_text, **_kw):
        seen_specs.append(spec_text)
        if "Design ONLY helper submodule" in spec_text:
            return "module sub_a(input a, output b); assign b = a; endmodule"
        return "module TopModule(input a, output b); assign b = a; endmodule"

    rt.designer.generate = MagicMock(side_effect=fake_gen)
    spec: RTLSpec = {
        "task_id": "t_sub_lock",
        "description": "d",
        "module_signature": "module TopModule(input a, output b); endmodule",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {},
    }
    code = (
        "def run(spec, runtime):\n"
        "    sub = runtime.designer.generate('Design ONLY helper submodule sub_a. Do NOT emit the public top module here.')\n"
        "    top = runtime.designer.generate('Official interface contract.\\n' + spec['module_signature'])\n"
        "    return runtime.merge_rtl_parts([sub, top])\n"
    )
    res = rt.execute_workflow(code, spec)
    assert res.success is True
    assert len(seen_specs) == 2
    assert "REQUIRED PUBLIC DUT INTERFACE" not in seen_specs[0]
    assert "REQUIRED PUBLIC DUT INTERFACE" in seen_specs[1]


def test_runtime_tight_budget_gracefully_falls_back_to_single_module_and_reaches_sim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_spec import render_workflow, workflow_spec_from_sketch
    from src.workers.designer import candidate_http_deadline
    from src.workers.planner import DesignPlan, SubmoduleSpec
    from src.workers.simulator import SimResult

    rt = _make_runtime(tmp_path)
    rt.decomposer.decompose = MagicMock(return_value=DesignPlan(
        submodules=[
            SubmoduleSpec(name="s0", description="d0"),
            SubmoduleSpec(name="s1", description="d1"),
        ],
        integration_strategy="wire",
    ))
    rt.designer.generate = MagicMock(return_value="module TopModule(input clk, input rst, output out); assign out = 1'b0; endmodule")
    rt.simulator.run = MagicMock(return_value=SimResult(pass_rate=1.0, error_msg=None, log="PASS"))

    sketch = heuristic_strategy_sketch({
        "task_id": "t_budget",
        "description": "multi module async fifo",
        "module_signature": "module TopModule(input clk, input rst, output out);",
        "metadata": {"difficulty": "Hard"},
    }).to_dict()
    sketch["strategy"].update({
        "use_planner": True,
        "use_localizer": False,
        "use_formal": False,
        "use_synthesis": False,
        "max_refine_rounds": 0,
    })
    code = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    spec: RTLSpec = {
        "task_id": "t_budget",
        "description": "multi module async fifo",
        "module_signature": "module TopModule(input clk, input rst, output out);",
        "testbench": "module tb; endmodule",
        "reference_rtl": None,
        "metadata": {},
    }

    # Case A: tight max_calls=4 -> decomposer skipped without BudgetExceeded, 1 generate + 1 sim succeeds
    res_calls = rt.execute_workflow(code, spec, max_calls=4)
    assert res_calls.success is True
    assert rt.decomposer.decompose.call_count == 0
    assert rt.designer.generate.call_count == 1
    assert rt.simulator.run.call_count == 1

    # Case B: tight candidate deadline (< RTLSTRATEGIST_DECOMP_MIN_REMAINING_SEC) -> fallback single module + sim
    rt.decomposer.decompose.reset_mock()
    rt.designer.generate.reset_mock()
    rt.simulator.run.reset_mock()
    monkeypatch.setenv("RTLSTRATEGIST_DECOMP_MIN_REMAINING_SEC", "240")
    with candidate_http_deadline(60.0):
        res_time = rt.execute_workflow(code, spec, max_calls=12)
    assert res_time.success is True
    assert rt.decomposer.decompose.call_count == 0
    assert rt.designer.generate.call_count == 1
    assert rt.simulator.run.call_count == 1
