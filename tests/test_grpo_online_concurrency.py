from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.eval.runner import EvalRunner
from src.meta_agent.strategy_sketch import StrategySketch, normalize_strategy_sketch
from src.train import paper_training_harness as harness
from src.train import strategy_grpo
from src.train.strategy_grpo import StrategyGRPOConfig, _CounterfactualFieldReward
from src.utils.operation_ledger import guarded_call


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_counterfactual_field_reward_parallel_online_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_GRPO_ONLINE_CONCURRENCY", "4")
    barrier = threading.Barrier(4, timeout=3.0)
    calls: list[dict] = []
    calls_lock = threading.Lock()

    sketches = []
    completions = []
    for k in (1, 2, 3, 4):
        s = normalize_strategy_sketch(StrategySketch().to_dict()).to_dict()
        s["strategy"]["num_candidates"] = k
        sketches.append(s)
        completions.append(json.dumps(s))

    def fake_online_executor(*, planner_output, example_type, spec, previous_sketch,
                             execution_state, task_id, artifact_id):
        barrier.wait()
        parsed = json.loads(planner_output)
        num_cands = int(parsed["strategy"]["num_candidates"])
        passed = num_cands % 2 == 1
        with calls_lock:
            calls.append({"artifact_id": artifact_id, "num_cands": num_cands})
        return {
            "passed": passed,
            "pass_rate": 1.0 if passed else 0.25 * num_cands,
            "progress": 1.0 if passed else 0.5,
            "eda_calls": num_cands,
            "latency_sec": float(num_cands),
            "model_tokens": 100 * num_cands,
            "cost_usd": 0.001 * num_cands,
            "execution_receipt": f"/tmp/{artifact_id}/receipt.json",
            "execution_receipt_sha256": f"{num_cands:064x}",
            "operation_ledger": f"/tmp/{artifact_id}/worker.operations.jsonl",
            "operation_ledger_sha256": f"{num_cands + 10:064x}",
            "operation_count": 2,
        }

    monkeypatch.setattr(strategy_grpo, "_load_online_executor", lambda _cfg: fake_online_executor)
    monkeypatch.setattr(
        strategy_grpo,
        "_gather_reward_payload",
        lambda comp, rew, diag: (list(comp), list(rew), list(diag)),
    )
    monkeypatch.setattr(strategy_grpo, "_append_completion_sample", lambda *a, **kw: None)
    monkeypatch.setattr(strategy_grpo, "_append_reward_metrics", lambda *a, **kw: None)

    cfg = StrategyGRPOConfig(
        require_online_execution=True,
        online_executor_factory="dummy:factory",
        num_generations=4,
    )
    reward_fn = _CounterfactualFieldReward(cfg)
    attrs = json.dumps([{
        "field": "workflow_family",
        "intervention_group": "workflow_family",
        "baseline_value": "fsm_state_table",
        "candidate_value": "generic_rtl",
        "field_effect": 0.15,
        "execution_provenance": {"protocol": "grpo_cfa_rollout_v3_matched_initial"},
    }])
    spec = json.dumps({
        "task_id": "verimm:test:concurrent",
        "description": "Design a module.",
        "module_signature": "module top_module(input a, output b);",
    })
    rewards = reward_fn(
        prompts=["p"] * 4,
        completions=completions,
        example_type=["initial"] * 4,
        task_id=["verimm:test:concurrent"] * 4,
        sampling_group=["workflow_family"] * 4,
        atomic_field=["workflow_family"] * 4,
        counterfactual_field_attribution=[attrs] * 4,
        incumbent_sketch=["null"] * 4,
        spec_json=[spec] * 4,
        execution_state_json=["{}"] * 4,
    )

    assert len(calls) == 4
    assert len(rewards) == 4
    # Distinct completions preserve exact input ordering (i=0 -> passed=True, i=1 -> passed=False)
    assert rewards[0] > rewards[1]
    assert len(reward_fn.last_texts) == 4
    assert [json.loads(t)["strategy"]["num_candidates"] for t in reward_fn.last_texts] == [1, 2, 3, 4]


def test_concurrent_harness_and_eval_runner_isolate_ledgers_per_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_ids = {
        "thread-a": "verimm:unit:a",
        "thread-b": "verimm:unit:b",
    }
    desc = "Design a 1-bit wire."
    sig = "module top_module(input a, output b);"
    sketch = normalize_strategy_sketch(StrategySketch().to_dict()).to_dict()

    harness_path = tmp_path / "harness.jsonl"
    harness_rows = [
        {
            "task_id": tid,
            "partition": "cfa_train",
            "description": desc,
            "module_signature": sig,
            "testbench": "module tb; endmodule",
            "reference_rtl": "module top_module(input a, output b); assign b = a; endmodule",
        }
        for tid in task_ids.values()
    ]
    harness_bytes = "".join(json.dumps(r) + "\n" for r in harness_rows).encode("utf-8")
    harness_path.write_bytes(harness_bytes)
    harness_sha = _sha256_bytes(harness_bytes)

    preflight_path = tmp_path / "preflight.json"
    preflight_bytes = b'{"status":"verified"}\n'
    preflight_path.write_bytes(preflight_bytes)
    preflight_sha = _sha256_bytes(preflight_bytes)

    worker_model_dir = tmp_path / "worker_model"
    worker_model_dir.mkdir()
    worker_cfg_bytes = b'{"model_type":"qwen3_5"}\n'
    (worker_model_dir / "config.json").write_bytes(worker_cfg_bytes)
    worker_cfg_sha = _sha256_bytes(worker_cfg_bytes)

    artifacts_root = tmp_path / "cfa_artifacts"
    prior_ledger = str(tmp_path / "prior-unrelated-ledger.jsonl")

    monkeypatch.setenv("RTLSTRATEGIST_CFA_TRAINING_HARNESS", str(harness_path))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_TRAINING_HARNESS_SHA256", harness_sha)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT", str(preflight_path))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256", preflight_sha)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL_PATH", str(worker_model_dir))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", worker_cfg_sha)
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_BASE_URL", "http://127.0.0.1:18813/v1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_MODEL", "reference-realizer")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_API_KEY_ENV", "OPENAI_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS", str(artifacts_root))
    monkeypatch.setenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH", prior_ledger)

    barrier = threading.Barrier(2, timeout=3.0)

    class FakeResponse:
        def __init__(self, prompt_t: int, comp_t: int, tag: str) -> None:
            self.tag = tag
            self.usage = SimpleNamespace(
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=prompt_t + comp_t,
            )

        def model_dump(self) -> dict:
            return {"ok": True, "tag": self.tag}

    class FakeMeta:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def generate_workflow(self, *_args, **_kwargs):
            return guarded_call(
                lambda: FakeResponse(100, 20, f"realizer-{self.tag}"),
                provider="openai-compatible",
                model="reference-realizer",
                request={"role": "realizer", "tag": self.tag},
            )

    class FakeEvalRunner:
        def __init__(self, _realizer, _runtime, artifacts_dir, _config=None, config=None) -> None:
            self.artifacts_dir = Path(artifacts_dir)

        def run_one(self, spec: dict):
            barrier.wait()
            aid = spec["task_id"]
            self.meta = FakeMeta(aid)
            # Calls EvalRunner._generate_workflow which must reuse current_operation_ledger()
            EvalRunner._generate_workflow(self)
            guarded_call(
                lambda: FakeResponse(200, 40, f"worker-{aid}"),
                provider="openai-compatible",
                model="Qwen/Qwen2.5-Coder-14B-Instruct",
                request={"role": "worker", "tag": aid},
            )

            tdir = self.artifacts_dir / aid
            tdir.mkdir(parents=True, exist_ok=True)
            verdict = {"passed": True}
            verdict_bytes = (json.dumps(verdict) + "\n").encode("utf-8")
            (tdir / "sealed_official_verdict.json").write_bytes(verdict_bytes)
            sealed_receipt = {
                "schema_version": "rtlstrategist.sealed_judge_receipt.v1",
                "status": "succeeded",
                "verdict": verdict,
                "verdict_sha256": _sha256_bytes(verdict_bytes),
            }
            (tdir / "sealed_official_receipt.json").write_text(
                json.dumps(sealed_receipt) + "\n", encoding="utf-8",
            )
            rtl_bytes = b"module top_module(input a, output b); assign b = a; endmodule\n"
            (tdir / "final_selected_rtl.sv").write_bytes(rtl_bytes)
            (tdir / "final_selected_rtl.sha256").write_text(
                _sha256_bytes(rtl_bytes) + "\n", encoding="utf-8",
            )
            result_payload = {
                "task_id": aid,
                "pass_at_k": {"1": True},
                "eval_status": "pass",
                "candidates": [{
                    "success": True,
                    "infra_unresolved": False,
                    "generator_metadata": {"model": "reference-realizer", "fallback": False},
                    "trace_summary": {
                        "total_calls": 1, "successful_calls": 1, "failed_calls": 0, "success_rate": 1.0,
                    },
                    "sea": {"alignment": 0.5},
                    "reward": {"sim": 1.0},
                    "token_usage": {
                        "prompt": 200,
                        "completion": 40,
                        "calls": 1,
                        "by_model": {"Qwen/Qwen2.5-Coder-14B-Instruct": {"prompt": 200, "completion": 40, "calls": 1}},
                    },
                    "strategy_sketch": sketch,
                }],
            }
            (tdir / "result.json").write_text(json.dumps(result_payload) + "\n", encoding="utf-8")

            @dataclass
            class FakeResult:
                task_id: str
                pass_at_k: dict
                eval_status: str
                candidates: list

            return FakeResult(
                task_id=aid,
                pass_at_k={1: True},
                eval_status="pass",
                candidates=result_payload["candidates"],
            )

    monkeypatch.setattr(harness, "WorkflowRealizer", lambda **kw: object())
    monkeypatch.setattr(harness, "WorkflowRuntime", lambda *a, **kw: object())
    monkeypatch.setattr(harness, "EvalRunner", FakeEvalRunner)
    monkeypatch.setattr(harness, "_attach_sea_diagnostics", lambda result: None)

    execute = harness.build_executor(None)

    def _run_one(aid: str):
        tid = task_ids[aid]
        return execute(
            planner_output=json.dumps(sketch),
            example_type="initial",
            spec={"task_id": tid, "description": desc, "module_signature": sig},
            previous_sketch=None,
            execution_state={},
            task_id=tid,
            repeat_index=0,
            artifact_id=aid,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_run_one, "thread-a")
        fut_b = pool.submit(_run_one, "thread-b")
        out_a = fut_a.result()
        out_b = fut_b.result()

    # Neither prior ledger nor main-thread env var is touched by worker threads
    assert not Path(prior_ledger).exists()
    assert os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH") == prior_ledger

    for aid, out in (("thread-a", out_a), ("thread-b", out_b)):
        tid = task_ids[aid]
        receipt = harness.validate_execution_receipt(
            out["execution_receipt"],
            expected_source_task=tid,
            expected_artifact_id=aid,
            expected_sketch=sketch,
            expected_harness_sha256=harness_sha,
            expected_worker_model="Qwen/Qwen2.5-Coder-14B-Instruct",
            expected_realizer_model="reference-realizer",
        )
        assert len(receipt["operations"]) == 2
        assert receipt["usage"]["realizer"]["total_tokens"] == 120
        assert receipt["usage"]["worker"]["total_tokens"] == 240


def test_grpo_trainer_attaches_warnings_issued_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    import sys
    from types import ModuleType

    # Minimal dummy Qwen/Peft-like model lacking warnings_issued (transformers 5.2.0)
    class DummyModel:
        def __init__(self) -> None:
            self.warnings_issued_pre = False

        def parameters(self):
            return []

    seen_models: list[tuple[object, dict]] = []

    class FakeTrlGRPOTrainer:
        def __init__(self, *, model, args, train_dataset, processing_class, reward_funcs, peft_config) -> None:
            model.warnings_issued["estimate_tokens"] = True
            seen_models.append((model, dict(model.warnings_issued)))
            raise RuntimeError("stop_after_init_check")

    data_file = tmp_path / "data.jsonl"
    record = {
        "task_id": "t1",
        "example_type": "initial",
        "spec": {"task_id": "t1", "description": "d", "module_signature": "module m;"},
        "strategy_sketch": normalize_strategy_sketch(StrategySketch().to_dict()).to_dict(),
        "counterfactual_field_attribution": [{
            "field": "workflow_family",
            "intervention_group": "workflow_family",
            "baseline_value": "a",
            "candidate_value": "b",
            "baseline_outcome": {"passed": False, "pass_rate": 0.0, "progress": 0.0, "eda_calls": 1},
            "candidate_outcome": {"passed": True, "pass_rate": 1.0, "progress": 1.0, "eda_calls": 1},
            "field_effect": 0.2,
            "causal_audit": {
                "infra_clean": True,
                "treatment_compliant": True,
                "repeat_requirement_met": True,
                "matched_repeat_count": 6,
                "matched_worker_count": 1,
                "directional_support_count": 6,
            },
            "execution_provenance": {"matched_repeats": [{"worker_id": "Qwen/Qwen2.5-Coder-14B-Instruct"}]},
        }],
        "selection_audit": {"status": "executed"},
    }
    data_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

    # 1. Verify existing dict is preserved & new dict is attached when missing
    model_without = DummyModel()
    assert not hasattr(model_without, "warnings_issued")

    existing_dict = {"kept": True}
    model_with = DummyModel()
    model_with.warnings_issued = existing_dict

    for test_model in (model_without, model_with):
        fake_tok = SimpleNamespace(
            pad_token=None, eos_token="<eos>", pad_token_id=0, eos_token_id=0,
            apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=True: "prompt",
        )
        fake_transformers = ModuleType("transformers")
        fake_transformers.PreTrainedTokenizerBase = type("PreTrainedTokenizerBase", (), {})
        fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: fake_tok)
        fake_transformers.AutoModelForCausalLM = SimpleNamespace()
        fake_transformers.GenerationConfig = lambda **kw: SimpleNamespace(**kw)

        fake_peft = ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: SimpleNamespace(**kw)
        fake_peft.PeftModel = SimpleNamespace()

        fake_trl = ModuleType("trl")
        fake_trl.GRPOConfig = lambda **kw: SimpleNamespace(**kw)
        fake_trl.GRPOTrainer = FakeTrlGRPOTrainer

        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)
        monkeypatch.setitem(sys.modules, "trl", fake_trl)
        monkeypatch.setattr(
            strategy_grpo, "_load_policy_and_reference", lambda *a, **kw: (test_model, None, None),
        )
        monkeypatch.setattr(strategy_grpo, "_make_reward_fn", lambda _cfg: lambda *a, **kw: [0.0])

        cfg = StrategyGRPOConfig(
            require_counterfactual=True,
            require_causal_audit=False,
            require_online_execution=False,
            required_causal_groups=[],
        )
        with pytest.raises(RuntimeError, match="stop_after_init_check"):
            strategy_grpo.StrategyGRPOTrainer(cfg).train(data_file)

    assert len(seen_models) == 2
    assert seen_models[0][1] == {"estimate_tokens": True}
    assert seen_models[1][1] == {"kept": True, "estimate_tokens": True}
    assert existing_dict == {"kept": True, "estimate_tokens": True}


def test_eval_runner_inner_wall_timer_preserves_operation_ledger_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch
    from src.eval import runner as runner_mod
    from src.eval.runner import EvalConfig, _run_with_futures_timeout
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.utils.operation_ledger import OperationLedger, current_operation_ledger

    # 1. _run_with_futures_timeout propagates current_operation_ledger via copy_context()
    probe_ledger = OperationLedger(tmp_path / "futures_timeout.operations.jsonl", run_id="fut-check")
    with probe_ledger.scope():
        observed = _run_with_futures_timeout(lambda: current_operation_ledger(), 5.0)
    assert observed is probe_ledger

    # 2. Real EvalRunner.run_one() off main_thread triggers _run_with_wall_timer inner pool
    barrier = threading.Barrier(2, timeout=5.0)
    sketch = normalize_strategy_sketch(StrategySketch().to_dict())
    workflow_spec = {
        "family": "comb_mux",
        "agent_roles": ["designer", "simulator", "reviewer"],
        "tool_schedule": ["interface_contract", "design", "simulation"],
        "evidence_schema": [
            {"kind": "interface", "producer": "interface_contract", "consumers": ["design", "repair"], "detail": "iface"},
            {"kind": "candidate_rtl", "producer": "design", "consumers": ["simulation"], "detail": "rtl"},
            {"kind": "simulation_verdict", "producer": "simulation", "consumers": ["stop"], "detail": "verdict"},
        ],
        "repair_policy": {"max_refine_rounds": 0, "target": "fix", "preserve_ports": True, "check_reset": False, "check_width": True},
        "stop_condition": "simulation_pass",
        "fallback": {"online_replan": False, "do_not_repeat_family": "comb_mux"},
        "limits": {"num_candidates": 1, "max_refine_rounds": 0},
    }
    wf_code = (
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate('wire')\n"
        "    runtime.record_rtl(rtl)\n"
        "    return rtl\n"
    )

    class FakeResp:
        def __init__(self, p: int, c: int, tag: str) -> None:
            self.tag = tag
            self.usage = SimpleNamespace(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)

        def model_dump(self) -> dict:
            return {"ok": True, "tag": self.tag}

    class FakeMeta:
        def __init__(self, aid: str) -> None:
            self.aid = aid
            self.experience_memory = None
            self.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

        def generate_workflow(self, *_a, **_kw):
            guarded_call(
                lambda: FakeResp(100, 20, f"realizer-{self.aid}"),
                provider="openai-compatible",
                model="reference-realizer",
                request={"role": "realizer", "aid": self.aid},
                ledger=current_operation_ledger(),
            )
            return [GeneratedWorkflow(
                reasoning="ok",
                workflow_code=wf_code,
                metadata={"model": "reference-realizer", "workflow_ir": True, "workflow_spec": workflow_spec, "fallback": False},
            )]

    class FakePlanner:
        def plan(self, _spec):
            return sketch

    def fake_sealed_judge(_rtl, *, testbench, reference_rtl, simulator, timeout_sec, output_path, receipt_path, aux_files=None):
        verdict = {"passed": True, "pass_rate": 1.0}
        vbytes = (json.dumps(verdict) + "\n").encode("utf-8")
        Path(output_path).write_bytes(vbytes)
        Path(receipt_path).write_text(json.dumps({
            "schema_version": "rtlstrategist.sealed_judge_receipt.v1",
            "status": "succeeded",
            "verdict": verdict,
            "verdict_sha256": _sha256_bytes(vbytes),
        }) + "\n", encoding="utf-8")
        return verdict

    monkeypatch.setattr(runner_mod, "run_sealed_official_judge", fake_sealed_judge)
    monkeypatch.delenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH", raising=False)

    from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime

    def _run_thread(aid: str):
        workdir = tmp_path / aid
        rt = WorkflowRuntime(LLMConfig(backend="vllm-local", model="Qwen/Qwen2.5-Coder-14B-Instruct"), workdir=workdir / "work")

        def _designer_generate(prompt, **_kw):
            barrier.wait()
            guarded_call(
                lambda: FakeResp(200, 40, f"worker-{aid}"),
                provider="openai-compatible",
                model="Qwen/Qwen2.5-Coder-14B-Instruct",
                request={"role": "worker", "aid": aid},
                ledger=current_operation_ledger(),
            )
            rt.designer._last_usage = {"model": "Qwen/Qwen2.5-Coder-14B-Instruct", "prompt_tokens": 200, "completion_tokens": 40}
            return "module top_module(input a, output b); assign b = a; endmodule"

        rt.designer.generate = _designer_generate
        runner = EvalRunner(
            FakeMeta(aid),
            rt,
            artifacts_dir=workdir / "artifacts",
            config=EvalConfig(
                n_candidates=1,
                candidate_budget_cap=1,
                pass_k=(1,),
                timeout_sec=30,
                strategy_planner=FakePlanner(),
                preserve_strategy_resources=True,
                oracle_isolation=True,
                golden_tb_feedback=False,
                use_official_aux_verifier=False,
                official_repair_top_k=0,
            ),
        )
        ledger_path = workdir / "worker.operations.jsonl"
        ledger = OperationLedger(ledger_path, run_id=aid)
        with ledger.scope():
            res = runner.run_one({
                "task_id": aid,
                "description": "Design wire",
                "module_signature": "module top_module(input a, output b);",
                "testbench": "module tb; endmodule",
                "reference_rtl": "module top_module(input a, output b); assign b = a; endmodule",
                "metadata": {},
            })
        return ledger_path, workdir, res

    with patch("src.workers.designer.OpenAI"), \
         patch("src.workers.sva_writer.OpenAI"), \
         patch("src.workers.waveform_localizer.OpenAI"), \
         patch("src.workers.planner.OpenAI"), \
         ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(_run_thread, "real-runner-a")
        fb = pool.submit(_run_thread, "real-runner-b")
        out_a = fa.result()
        out_b = fb.result()

    for aid, (ledger_path, workdir, res) in (("real-runner-a", out_a), ("real-runner-b", out_b)):
        # Inner wall-timer pool must NEVER fall back to foundation/operations.jsonl
        fallback_ledger = workdir / "artifacts" / aid / "foundation" / "operations.jsonl"
        assert not fallback_ledger.exists()
        reloaded = OperationLedger(ledger_path).records()
        models = sorted(op["model"] for op in reloaded.values())
        assert models == ["Qwen/Qwen2.5-Coder-14B-Instruct", "reference-realizer"]
        binding = res.candidates[0]["operation_binding"]
        assert binding is not None
        assert binding["operation_ledger_sha256"] == _sha256_bytes(ledger_path.read_bytes())
        assert sorted(op["model"] for op in binding["operations"]) == ["Qwen/Qwen2.5-Coder-14B-Instruct", "reference-realizer"]
