"""Regression tests covering sandbox isolation, evaluation protocol, training pipeline, and metric invariants."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.eval.official_aux import _parse_cvdp_env, format_contract_module_signature, parse_module_contract
from src.eval.public_testbench import PublicVerilogTestbench
from src.eval.rtl_gate import gate_rtl_interface
from src.eval.sea import (
    _public_workflow_family,
    _text_risk,
    cluster_bootstrap_rase,
    public_execution_receipt,
    revision_target_vector,
    risk_targeted_revision,
)
from src.eval.sealed_judge import _judge_files, _minimal_verdict, candidate_rtl_is_disallowed
from src.train.strategy_data import _normalized_outcome, normalize_counterfactual_attribution
from src.utils.operation_ledger import OperationLedger
from src.workers._tempdirs import managed_eda_tempdir
from src.workers.designer import DesignerAgent, _is_loopback_base_url
from src.workers.formal_verifier import _inject_sva_into_rtl, _sby_env
from src.workers.simulator import SimResult, _scan_pass_fail
from src.workers.synthesizer import SynthesizerAgent
from src.workflow_runtime.policy import ActionGuard, ExecutionPolicy, PolicyDenied
from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime, _interface_lock_text
from src.workflow_runtime.sandbox import SandboxError, dry_run_with_mock, load_workflow, static_check
from src.workflow_runtime.workspace import WorkspacePolicy


REPO = Path(__file__).resolve().parents[1]


def test_sandbox_blocks_private_attrs_format_and_fail_closed(monkeypatch) -> None:
    with pytest.raises(SandboxError, match="private"):
        static_check("def run(spec, runtime):\n    return runtime._inner\n")
    with pytest.raises(SandboxError, match="formatting"):
        static_check("def run(spec, runtime):\n    return '{0._inner}'.format(runtime)\n")
    with pytest.raises(SandboxError, match="forbidden"):
        fn = load_workflow("def run(spec, runtime):\n    runtime.x = 1\n    return ''\n")
        fn({}, SimpleNamespace())

    import src.workflow_runtime.sandbox as sb
    monkeypatch.setattr(sb, "_HAS_RESTRICTED", False)
    with pytest.raises(SandboxError, match="RestrictedPython"):
        load_workflow("def run(spec, runtime):\n    return ''\n")


def test_action_guard_and_runtime_proxies_block_credentials_and_client(tmp_path: Path) -> None:
    rt = WorkflowRuntime(
        LLMConfig(backend="openai", model="m", base_url="https://api.openai.com/v1", api_key="secret-key"),
        workdir=tmp_path,
        stub_unused_workers=False,
        stub_planner=False,
    )
    policy = ExecutionPolicy.from_workflow_spec({"tool_schedule": ["design", "simulation"]}, max_calls=10)
    guarded = ActionGuard(rt.designer, action="design", policy=policy, name="designer", allowed_methods={"generate", "refine"})
    for attr in ("api_key", "base_url", "client", "_inner"):
        with pytest.raises(AttributeError):
            getattr(guarded, attr)

    res = rt.execute_workflow(
        "def run(spec, runtime):\n    return runtime.designer.api_key\n",
        spec={"task_id": "leak", "description": "d", "module_signature": "module top(input a, output y);"},
        strict_policy=True,
        workflow_spec={"tool_schedule": ["design"], "limits": {"num_candidates": 1, "max_refine_rounds": 0}},
    )
    assert res.success is False
    assert "AttributeError" in (res.error or "")

    assert dry_run_with_mock(
        "def run(spec, runtime):\n"
        "    plan = runtime.decomposer.decompose(spec, max_submodules=3)\n"
        "    rtl = runtime.designer.generate('x', plan=plan)\n"
        "    sva = runtime.sva_writer.from_spec('x', 'module t();', n_properties=2)\n"
        "    b = runtime.formal.induction(rtl, '', timeout_sec=10)\n"
        "    runtime.synthesizer.synth(rtl, target_freq_mhz=100)\n"
        "    return rtl\n"
    ) is None


def test_parameterized_contract_preserves_width_expressions_and_params() -> None:
    sig = "module fifo #(parameter WIDTH=8, parameter DEPTH=16) (input clk, input [WIDTH-1:0] wdata, output [WIDTH-1:0] rdata);"
    contract = parse_module_contract(module_signature=sig, description="")
    assert contract.has_parameters is True
    formatted = format_contract_module_signature(contract)
    assert "parameter WIDTH=8" in formatted
    assert "[WIDTH-1:0]" in formatted
    assert "[1:0]" not in formatted
    lock = _interface_lock_text({"module_signature": sig, "description": ""})
    assert "parameter WIDTH=8" in lock
    assert "[WIDTH-1:0]" in lock
    assert "[1:0]" not in lock


def test_serve_planner_help_exits_zero_without_heavy_imports() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.serve_planner", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "--model-path" in proc.stdout
    assert "--no-trust-remote-code" in proc.stdout


def test_build_rtllm_v2_scans_nested_categories_and_rejects_empty(tmp_path: Path) -> None:
    from scripts.build_rtllm_v2 import build

    with pytest.raises(ValueError, match="no RTLLM designs found"):
        build(tmp_path / "empty_src", tmp_path / "out.jsonl")

    nested = tmp_path / "RTLLM_v2.0" / "Arithmetic" / "accu"
    nested.mkdir(parents=True)
    (nested / "design_description.txt").write_text("Accumulator", encoding="utf-8")
    (nested / "testbench.v").write_text("module tb; initial $display(\"===========Your Design Passed===========\"); endmodule", encoding="utf-8")
    (nested / "verified_accu.v").write_text("module verified_accu(input clk, output reg [7:0] out); endmodule", encoding="utf-8")

    out = tmp_path / "rtllm.jsonl"
    assert build(tmp_path / "RTLLM_v2.0", out) == 1
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["task_id"] == "accu"
    assert "module accu (" in row["module_signature"]


def test_parse_cvdp_env_single_pass_code_and_src(tmp_path: Path) -> None:
    root = tmp_path / "src" / "work"
    env = _parse_cvdp_env("VERILOG_SOURCES=/code/src/dut.sv /code/rtl/top.sv\nOTHER=/src/tb.py\n", root)
    assert env["VERILOG_SOURCES"] == f"{root.as_posix()}/src/dut.sv {root.as_posix()}/rtl/top.sv"
    assert Path(env["OTHER"]) == root / "src" / "tb.py"


def test_sea_line_slice_word_boundaries_six_families_and_procasswire() -> None:
    vec = revision_target_vector("module t; assign a = 0; endmodule\n", "module t; assign a = rst_n; endmodule\n")
    assert vec["reset"] > 0.0
    assert _text_risk("First mismatch occurred at time 10")["reset"] == 0.0
    assert _text_risk("Parameter feedback path")["protocol"] == 0.0
    assert _text_risk("combinational wire assign error")["combinational"] > 0.0
    assert _public_workflow_family({"task_id": "lfsr5", "description": "5-bit LFSR recurrence"}, "5-bit lfsr") == "cycle_timing_sequential"

    # Worked example Eq. (26): PROCASSWIRE failure + assign fix yields combinational=0.55 and RTR=0.777778
    target = revision_target_vector(
        "module top(input a, output wire y); always @* y = a; endmodule\n",
        "module top(input a, output wire y); reg y_r; always @* y_r = a; assign y = y_r; endmodule\n",
    )
    assert target["combinational"] == pytest.approx(0.55)
    assert risk_targeted_revision({"combinational": 0.35}, target) == pytest.approx(0.777778, abs=1e-5)

    res = cluster_bootstrap_rase([
        {"workflow_family": "fsm_state_table", "task_id": "t2", "passed": True, "alignment": 1.0, "aligned_success": 1.0, "raw_model_tokens": 1000},
        {"workflow_family": "boolean_truth_table", "task_id": "t1", "passed": True, "alignment": 1.0, "aligned_success": 1.0, "raw_model_tokens": 1000},
    ], n_resamples=5, seed=7)
    assert res["n_resamples"] == 5


def test_sealed_judge_rejects_error_msg_and_spoofing_but_allows_benign_display(tmp_path: Path) -> None:
    assert _minimal_verdict(SimResult(pass_rate=1.0, error_msg="vvp returncode=1"), "iverilog") == {"passed": False}

    for spoof in (
        'module TopModule; initial $display("mismatches: 0 in 1 samples"); endmodule\n',
        'module TopModule; initial $display("Total mismatched samples is 0 out of 1"); endmodule\n',
        'module TopModule; RefModule u(); endmodule\n',
        'module TopModule; wire x = tb.out_ref; endmodule\n',
        'module TopModule; initial $finish; endmodule\n',
    ):
        assert candidate_rtl_is_disallowed(spoof) is True
        (tmp_path / "candidate.sv").write_text(spoof, encoding="utf-8")
        (tmp_path / "official_tb.sv").write_text("module tb; endmodule\n", encoding="utf-8")
        (tmp_path / "reference.sv").write_text("", encoding="utf-8")
        assert _judge_files(tmp_path, "iverilog", 30) == {"passed": False}

    benign = 'module TopModule(input a, output y); assign y = a; initial $display("debug a=%b", a); endmodule\n'
    assert candidate_rtl_is_disallowed(benign) is False

    pub = PublicVerilogTestbench({
        "task_id": "rt1",
        "description": "",
        "module_signature": "module TopModule(input a, output y);",
        "testbench": "module tb; initial $display(\"SIMULATION PASSED\"); endmodule",
    })
    res, _ = pub.simulate('module TopModule; initial $display("SIMULATION PASSED"); endmodule\n', simulator="iverilog", timeout_sec=10)
    assert res.error_msg == "candidate_rtl_rejected"

    rate, _ = _scan_pass_fail("Mismatches: 0 in 1 samples\nMismatches: 2 in 4 samples\n", 0)
    assert rate == pytest.approx(0.5)


def test_formal_sva_injection_and_synthesizer_validation(tmp_path: Path) -> None:
    combined = _inject_sva_into_rtl("module top(input a, output y); assign y = a; endmodule\n", "always @* assert(y == a);")
    assert combined.index("`ifdef FORMAL") < combined.rindex("endmodule")
    assert os.pathsep in _sby_env()["PATH"]

    if os.name != "nt":
        with patch("src.workers.synthesizer.shutil.which", return_value="/usr/bin/yosys"):
            res = SynthesizerAgent().synth("module top; endmodule", liberty_file="/nonexistent/bad;cmd.lib")
            assert not res.success
            assert "invalid liberty_file" in (res.error_msg or "")


def test_execution_policy_allows_unbounded_max_calls() -> None:
    spec = {"tool_schedule": ["design", "simulation"]}
    pol = ExecutionPolicy.from_workflow_spec(spec, max_calls=None)
    assert pol.max_calls is None
    with pytest.raises(PolicyDenied):
        ExecutionPolicy.from_workflow_spec(spec, max_calls=0)


def test_rtl_gate_handles_comments_grouped_ports_and_symbolic_widths() -> None:
    sig = "module top #(parameter W=8) (input [W-1:0] a, b, output logic [7:0] y);"
    rtl = (
        "module top #(parameter W=8) (\n"
        "  // grouped input\n"
        "  input [W-1:0] a, b,\n"
        "  output logic [7:0] y\n"
        ");\n"
        "  assign y = a[7:0] + b[7:0];\n"
        "endmodule\n"
    )
    gate = gate_rtl_interface(rtl, sig)
    assert gate.ok, gate.reason


def test_audit_counterfactuals_and_eval_resume_merge(tmp_path: Path) -> None:
    from scripts.build_strategy_counterfactual_rollouts import audit_counterfactuals
    from scripts.eval_run import _merge_artifact_results_into_report, _partition_then_resume

    raw_rows = []
    # Two-level worker mean check: w0 mean=0.5, w1 mean=0.1 -> macro=0.3
    for wid, eff in (("w0", 0.5), ("w1", 0.1)):
        for ridx in range(3):
            raw_rows.append({
                "source": "s1",
                "task_id": "t1",
                "field": "workflow_family",
                "intervention_group": "workflow_family",
                "baseline_value": "boolean_truth_table",
                "candidate_value": "datapath_arithmetic",
                "baseline_outcome": {"passed": False},
                "candidate_outcome": {"passed": True},
                "field_effect": eff,
                "execution_provenance": {"worker_id": wid, "repeat_index": ridx, "seed": ridx, "treatment_compliant": True},
            })
    # Also inject a failed infra group that must be filtered out of audited output
    raw_rows.append({
        "source": "s1",
        "task_id": "t_bad",
        "field": "workflow_family",
        "intervention_group": "workflow_family",
        "baseline_value": "boolean_truth_table",
        "candidate_value": "datapath_arithmetic",
        "baseline_outcome": {"passed": False},
        "candidate_outcome": {"passed": False},
        "field_effect": 0.4,
        "execution_provenance": {"worker_id": "w0", "repeat_index": 0, "seed": 0, "infra_clean": False},
    })
    in_p = tmp_path / "merged.jsonl"
    out_p = tmp_path / "audited.jsonl"
    in_p.write_bytes("".join(json.dumps(r) + "\n" for r in raw_rows).encode("utf-8"))
    summary = audit_counterfactuals(in_p, out_p, min_repeats=6, min_workers=2, min_support=5)
    assert summary["rows"] == 1
    assert summary["rejected_rows"] == 1
    rec = json.loads(out_p.read_text(encoding="utf-8").strip())
    assert rec["causal_audit"]["aggregation"] == "worker_seed_mean_clip_v1"
    assert rec["causal_audit"]["schema_version"] == "worker_seed_mean_clip_v1"
    assert rec["field_effect"] == pytest.approx(0.3)
    norm = normalize_counterfactual_attribution([rec])
    assert norm[0]["field_effect"] == pytest.approx(0.3)

    art = tmp_path / "arts"
    (art / "t1").mkdir(parents=True)
    (art / "t1" / "result.json").write_text(json.dumps({
        "task_id": "t1",
        "eval_status": "pass",
        "pass_at_k": {"1": True},
        "intrinsic_difficulty": "Easy",
        "strategy_sketch": {"workflow_family": "boolean_truth_table"},
        "rase": {"passed": True, "alignment": 1.0, "aligned_success": 1.0, "raw_model_tokens": 1000},
        "candidates": [{"selected": True, "reward": {"sim": 1.0}, "token_usage": {"prompt": 600, "completion": 400, "by_model": {"gpt-4o-mini": {"prompt": 600, "completion": 400, "calls": 1}}}}],
    }), encoding="utf-8")
    (art / "t2").mkdir(parents=True)
    (art / "t2" / "result.json").write_text(json.dumps({
        "task_id": "t2",
        "eval_status": "incomplete_infra",
        "pass_at_k": {"1": False},
        "intrinsic_difficulty": "Easy",
        "strategy_sketch": {"workflow_family": "fsm_state_table"},
        "rase": {"passed": False, "alignment": 0.5, "aligned_success": 0.0, "raw_model_tokens": 500},
        "candidates": [{"selected": True, "reward": {"sim": 0.0}, "token_usage": {"prompt": 300, "completion": 200, "by_model": {"gpt-4o-mini": {"prompt": 300, "completion": 200, "calls": 1}}}}],
    }), encoding="utf-8")
    rem, _, skipped = _partition_then_resume(
        [{"task_id": "t1"}, {"task_id": "t2"}],
        shard_id=0, num_shards=1, artifacts_dir=art, resume=True,
    )
    assert skipped == 1 and [r["task_id"] for r in rem] == ["t2"]
    merged_out = tmp_path / "report.json"
    merged = _merge_artifact_results_into_report([{"task_id": "t1"}, {"task_id": "t2"}], art, None, merged_out)
    assert merged["n_specs"] == 2
    assert merged["pass_at_k"]["1"] == pytest.approx(0.5)
    assert merged["token_usage"]["worker_prompt"] == 900
    assert merged["token_usage"]["worker_completion"] == 600
    assert merged["summary"]["overall"]["status_counts"]["incomplete_infra"] == 1
    assert merged["summary"]["rase_at_1m"]["rase_at_1m"] is not None
    assert merged["incomplete_infra_tasks"] == ["t2"]


def test_runtime_designer_timeout_tokens_rtl_step_and_simulator_backend(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_DESIGNER_TIMEOUT_SEC", "5")
    rt = WorkflowRuntime(
        LLMConfig(backend="vllm-local", model="local-m"),
        workdir=tmp_path,
        simulator_backend="iverilog",
        stub_unused_workers=False,
        stub_planner=False,
    )
    assert rt.simulator.simulator == "iverilog"

    def fake_gen(spec_text, **kwargs):
        rt.designer._last_usage = {"model": "local-m", "prompt_tokens": 120, "completion_tokens": 30, "calls": 1}
        return "module TopModule(input a, output y); assign y = a; endmodule"

    rt.designer.generate = fake_gen  # type: ignore[method-assign]
    rt.localizer.from_sim_failure = lambda *a, **k: SimpleNamespace(natural_language_hint="hint")  # type: ignore[method-assign]
    rt.sva_writer.from_spec = lambda *a, **k: []  # type: ignore[method-assign]

    wf_res = rt.execute_workflow(
        "def run(spec, runtime):\n"
        "    rtl = runtime.designer.generate('d')\n"
        "    runtime.record_rtl(rtl)\n"
        "    runtime.sva_writer.from_spec('d', 'module TopModule();')\n"
        "    runtime.localizer.from_sim_failure({}, rtl, '')\n"
        "    return rtl\n",
        spec={"task_id": "m1_m8", "description": "d", "module_signature": "module TopModule(input a, output y);"},
    )
    assert wf_res.token_usage["prompt"] == 120
    assert wf_res.token_usage["completion"] == 30
    assert any(c.tool == "sva_writer" and c.inputs.get("rtl_step") == 0 for c in wf_res.trace)
    assert any(c.tool == "localizer" and c.inputs.get("rtl_step") == 0 for c in wf_res.trace)
    receipt = public_execution_receipt([wf_res])
    modalities = {ev["modality"] for ev in receipt["events"]}
    assert "llm_hint" in modalities


def test_designer_expected_top_module_context_isolation() -> None:
    with patch("src.workers.designer.OpenAI"):
        agent = DesignerAgent(model="m")
    seen = []

    def child_ctx(name: str):
        agent._expected_top_module = name
        seen.append(agent._expected_top_module)

    agent._expected_top_module = "OuterTop"
    copy_context().run(child_ctx, "InnerTop")
    assert seen == ["InnerTop"]
    assert agent._expected_top_module == "OuterTop"


def test_operation_ledger_crash_recovery_and_stall_cost(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ops.jsonl"
    ledger_path.write_text("\n\n", encoding="utf-8")
    ledger = OperationLedger(ledger_path)
    req = {"model": "local-m", "messages": [{"role": "user", "content": "hi"}]}
    row = ledger.begin(
        provider="openai-compatible",
        model="local-m",
        request=req,
        allow_local_retry=True,
        cost_status="not_applicable_local",
        quota_preflight="local_model_no_provider_quota",
    )
    ledger.mark(
        row["operation_id"],
        "sent",
        cost_status="not_applicable_local",
        quota_preflight="local_model_no_provider_quota",
    )
    reloaded = OperationLedger(ledger_path)
    retried = reloaded.begin(
        provider="openai-compatible",
        model="local-m",
        request=req,
        allow_local_retry=True,
        cost_status="not_applicable_local",
        quota_preflight="local_model_no_provider_quota",
    )
    assert retried["operation_id"] != row["operation_id"]

    out_explicit = _normalized_outcome({"passed": False, "stall_cost": 0.15})
    assert out_explicit["stall_cost"] == pytest.approx(0.15)
    out_scaled = _normalized_outcome({"passed": False, "non_improving_attempts": 1, "max_iters": 4})
    assert out_scaled["stall_cost"] == pytest.approx(1.0)


def test_direct_untyped_prompt_has_no_json_template(monkeypatch) -> None:
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.meta_agent.workflow_realizer import WorkflowRealizer

    with patch("src.meta_agent.workflow_realizer.OpenAI"):
        realizer = WorkflowRealizer("gpt-4o-mini", realization_mode="direct_untyped", paper_contract=True)
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="```python\ndef run(spec, runtime):\n    return ''\n```"), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20),
    )
    realizer.client.chat.completions.create = MagicMock(return_value=resp)
    spec = {"task_id": "u1", "description": "d", "module_signature": "module top(input a, output y);"}
    realizer.generate_workflow(spec, strategy_sketch=heuristic_strategy_sketch(spec).to_dict(), n_candidates=1)
    user_prompt = realizer.client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "Use this JSON shape" not in user_prompt


def test_cross_platform_loopback_workspace_and_tempdir(tmp_path: Path, monkeypatch) -> None:
    assert _is_loopback_base_url("http://127.0.0.1:8000/v1") is True
    assert _is_loopback_base_url("http://[::1]:8000/v1") is True
    assert _is_loopback_base_url("https://[2001:db8::1]/v1") is False
    assert _is_loopback_base_url("https://localhost.proxy.example.com/v1") is False

    ws = tmp_path / "ws"
    wp = WorkspacePolicy(ws)
    target = ws / "design.v"
    target.write_text("module t; endmodule", encoding="utf-8")
    assert wp.resolve(target, write=True) == target.resolve()

    import tempfile as _tempfile
    monkeypatch.delenv("RTLSTRATEGIST_EDA_TMPDIR", raising=False)
    with managed_eda_tempdir("test_r2_") as td:
        assert Path(td).parent == (Path(_tempfile.gettempdir()) / "rtlstrategist_eda").resolve()
        assert Path(td).exists()


def test_serve_planner_schema_enforces_lowercase_json_booleans() -> None:
    jsp_mod = pytest.importorskip("lmformatenforcer.jsonschemaparser")
    from src.meta_agent.strategy_sketch import StrategySketch, strategy_sketch_json_schema

    parser = jsp_mod.JsonSchemaParser(strategy_sketch_json_schema())
    payload = StrategySketch().to_json()
    assert '"use_simulator": true' in payload
    for ch in payload:
        assert ch in parser.get_allowed_characters(), f"char {ch!r} rejected in StrategySketch JSON"
        parser = parser.add_character(ch)
    assert parser.can_end()

    # Capital Python bool literal must be rejected before "True" is emitted.
    bad_prefix = payload.split('"use_simulator": true', 1)[0] + '"use_simulator": '
    p2 = jsp_mod.JsonSchemaParser(strategy_sketch_json_schema())
    for ch in bad_prefix:
        p2 = p2.add_character(ch)
    allowed = p2.get_allowed_characters()
    assert "t" in allowed and "T" not in allowed


def test_timed_out_candidate_does_not_leak_submission_rtl_without_workflow(
    tmp_path: Path, monkeypatch
) -> None:
    import time as _time
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow

    monkeypatch.setenv("RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC", "0.05")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_SEC", "0.05")
    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "0")

    wf_code = "def run(spec, runtime):\n    return ''\n"
    meta = SimpleNamespace(
        require_validated_response=True,
        paper_contract=True,
        realization_mode="typed",
        sampling={},
        usage_total={"prompt": 0, "completion": 0, "calls": 0},
        generate_workflow=lambda *a, **kw: [
            GeneratedWorkflow(
                reasoning="stub",
                workflow_code=wf_code,
                metadata={
                    "family": "boolean_truth_table",
                    "fallback": False,
                    "operation_receipts": [{"validated": True, "response_sha256": "deadbeef"}],
                    "_provider_payloads": [b"{}"],
                },
            )
        ],
    )

    def _slow_exec(*args, **kwargs):
        _time.sleep(0.20)
        return SimpleNamespace(
            success=True,
            rtl="module top(input a, output y); assign y = a; endmodule",
            trace=[],
            intermediate_rtls=[],
            error=None,
            wall_time_sec=0.20,
            token_usage={},
        )

    runtime = SimpleNamespace(
        llm_cfg=SimpleNamespace(model="stub", base_url="", reasoning_effort=None),
        usage_total={"prompt": 0, "completion": 0, "calls": 0},
        _live_event_local=SimpleNamespace(),
        execute_code=_slow_exec,
    )
    cfg = EvalConfig(
        paper_protocol=False,
        oracle_isolation=False,
        golden_tb_feedback=False,
        use_official_aux_verifier=False,
        official_repair_top_k=0,
        online_replan=False,
        n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
        strategy_planner=SimpleNamespace(mode="heuristic", model=None),
        timeout_sec=1,
    )
    runner = EvalRunner(
        workflow_generator=meta,
        runtime=runtime,
        config=cfg,
        artifacts_dir=tmp_path / "artifacts",
    )
    sr = runner.run_one(
        {
            "task_id": "t_timeout_race",
            "description": "comb",
            "module_signature": "module top(input a, output y);",
            "intrinsic_difficulty": "SIMPLE",
            "difficulty_tier": "SIMPLE",
        }
    )
    assert sr.candidates and sr.candidates[0].get("timed_out") is True
    assert sr.candidates[0].get("workflow_artifact") is None


def test_remote_worker_thinking_and_reasoning_effort_controls(monkeypatch) -> None:
    from src.workers.designer import _aux_worker_generation_kwargs

    monkeypatch.delenv("RTLSTRATEGIST_AUX_WORKER_ENABLE_THINKING", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_JSON_DISABLE_THINKING", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_WORKER_REASONING_EFFORT", raising=False)

    with patch("src.workers.designer.OpenAI"):
        designer = DesignerAgent(model="stub", base_url="https://api.example.com/v1", api_key="k")
    msgs = [{"role": "user", "content": "design a mux"}]

    aux_default = _aux_worker_generation_kwargs("https://api.example.com/v1", "k", "stub", msgs, 1024)
    gen_default = designer._generation_kwargs(msgs, disable_thinking=False)
    gen_dis_default = designer._generation_kwargs(msgs, disable_thinking=True)
    assert "extra_body" not in aux_default
    assert "reasoning_effort" not in gen_default and "extra_body" not in gen_default
    assert "extra_body" not in gen_dis_default

    monkeypatch.setenv("RTLSTRATEGIST_AUX_WORKER_ENABLE_THINKING", "0")
    monkeypatch.setenv("RTLSTRATEGIST_JSON_DISABLE_THINKING", "1")
    monkeypatch.setenv("RTLSTRATEGIST_WORKER_REASONING_EFFORT", "low")

    aux_enabled = _aux_worker_generation_kwargs("https://api.example.com/v1", "k", "stub", msgs, 1024)
    gen_effort = designer._generation_kwargs(msgs, disable_thinking=False)
    gen_dis = designer._generation_kwargs(msgs, disable_thinking=True)
    assert aux_enabled.get("extra_body") == {"thinking": {"type": "disabled"}}
    assert gen_effort.get("reasoning_effort") == "low"
    assert gen_dis.get("extra_body") == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in gen_dis


def test_cvdp_pyproject_and_run_repeats_toolchain_preflight(monkeypatch) -> None:
    import tomllib
    from scripts import run_repeats

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["optional-dependencies"]["cvdp"] == ["cocotb>=2.0,<3", "pytest>=8,<10"]

    monkeypatch.setattr(run_repeats.importlib.util, "find_spec", lambda name: None if name == "cocotb_tools.runner" else object())
    monkeypatch.setattr(run_repeats.shutil, "which", lambda exe: f"/usr/bin/{exe}")
    with pytest.raises(RuntimeError, match="cocotb>=2.0"):
        run_repeats.check_toolchain(("cvdp",))

    monkeypatch.setattr(run_repeats.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(run_repeats.shutil, "which", lambda exe: None if exe == "vvp" else f"/usr/bin/{exe}")
    with pytest.raises(RuntimeError, match="vvp"):
        run_repeats.check_toolchain(("cvdp",))


def test_oneshot_pass_alignment_and_formal_and_rtr_receipts() -> None:
    from scripts.build_strategy_counterfactual_rollouts import _outcome
    from src.eval.sea import (
        aggregate_coverage,
        evidence_events_from_candidate,
        public_task_risk_profile,
        score_candidate,
    )
    from src.types import ToolCall, WorkflowResult

    spec = {
        "task_id": "oneshot_reg",
        "description": "Implement a clocked register with synchronous reset.",
        "module_signature": "module top(input clk, input rst, input [7:0] d, output reg [7:0] q);",
    }
    profile = public_task_risk_profile(spec)
    rtl = "module top(input clk, input rst, input [7:0] d, output reg [7:0] q); endmodule"
    wf_pass = WorkflowResult(
        rtl=rtl,
        success=True,
        trace=[ToolCall("verilator", {"rtl_step": 0}, "", "", 0, 0.1, artifacts={"passed": True, "pass_rate": 1.0})],
        intermediate_rtls=[rtl],
        error=None,
        wall_time_sec=0.1,
        token_usage={"prompt": 100, "completion": 50},
    )
    receipt = public_execution_receipt([wf_pass])
    sea = score_candidate({"public_execution": receipt}, task_risk=profile["risk_vector"])
    assert sea["alignment"] > 0.0
    out = _outcome({
        "pass_at_k": {"1": True},
        "candidates": [{"selected": True, "reward": {"sim": 1.0}, "sea": sea, "token_usage": {"prompt": 100, "completion": 50}, "public_eda_calls": 1}],
    })
    assert out["risk_alignment"] == pytest.approx(sea["alignment"])

    # Formal error/timeout/unknown do not credit formal coverage; proven=True does.
    for artifact in (
        {"proven": False, "n_counterexamples": 0, "timed_out": [], "error_msg": "sby not on PATH"},
        {"proven": False, "n_counterexamples": 0, "timed_out": ["bmc"], "error_msg": None},
        {"proven": False, "n_counterexamples": 0, "timed_out": [], "error_msg": None},
    ):
        wf_f = WorkflowResult(
            rtl=rtl,
            success=False,
            trace=[ToolCall("sby", {"rtl_step": 0}, "", "", 1, 0.1, artifacts=artifact)],
            intermediate_rtls=[rtl],
            error=None,
            wall_time_sec=0.1,
            token_usage={},
        )
        cov = aggregate_coverage(evidence_events_from_candidate({"public_execution": public_execution_receipt([wf_f])}))
        assert cov["protocol"] == 0.0

    wf_proven = WorkflowResult(
        rtl=rtl,
        success=True,
        trace=[ToolCall("sby", {"rtl_step": 0}, "", "", 0, 0.1, artifacts={"proven": True, "n_counterexamples": 0, "timed_out": [], "error_msg": None})],
        intermediate_rtls=[rtl],
        error=None,
        wall_time_sec=0.1,
        token_usage={},
    )
    cov_proven = aggregate_coverage(evidence_events_from_candidate({"public_execution": public_execution_receipt([wf_proven])}))
    assert cov_proven["protocol"] == pytest.approx(0.8075)

    # 1 sim failure + 1 normal localizer yields exactly 1 revision_opportunity.
    rtl_fixed = "module top(input clk, input rst, input [7:0] d, output reg [7:0] q); always @(posedge clk) q <= d; endmodule"
    wf_loc = WorkflowResult(
        rtl=rtl_fixed,
        success=True,
        trace=[
            ToolCall("iverilog", {"rtl_step": 0}, "reset mismatch", "", 1, 0.1, artifacts={"passed": False, "pass_rate": 0.0}),
            ToolCall("localizer", {"method": "from_sim_failure", "rtl_step": 0}, "", "", 0, 0.1, artifacts={"worker_class": "WaveformLocalizerAgent"}),
        ],
        intermediate_rtls=[rtl, rtl_fixed],
        error=None,
        wall_time_sec=0.2,
        token_usage={},
    )
    loc_receipt = public_execution_receipt([wf_loc])
    assert len(loc_receipt["revision_opportunities"]) == 1


@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("first_tokens", [45, 100, 200])
def test_runner_accumulates_tokens_across_infra_retries(tmp_path: Path, monkeypatch, n_workers: int, first_tokens: int) -> None:
    from src.eval.runner import EvalConfig, EvalRunner
    from src.meta_agent.workflow_types import GeneratedWorkflow
    from src.types import WorkflowResult

    monkeypatch.setenv("RTLSTRATEGIST_INFRA_RETRY_MAX", "2")
    monkeypatch.setenv("RTLSTRATEGIST_CAND_PARALLEL", str(n_workers))
    good_rtl = "module top(input a, output y); assign y = a; endmodule"
    meta = SimpleNamespace(
        realization_mode="typed",
        generate_workflow=MagicMock(return_value=[GeneratedWorkflow(
            reasoning="r",
            workflow_code="def run(spec, runtime):\n    return runtime.designer.generate('')\n",
            metadata={},
        )]),
    )
    rt = SimpleNamespace(
        workdir=tmp_path,
        simulator=SimpleNamespace(simulator="verilator"),
        designer=SimpleNamespace(model="stub"),
        _live_event_local=SimpleNamespace(),
        _early_stop_probe_local=SimpleNamespace(),
        execute_workflow=MagicMock(side_effect=[
            WorkflowResult(
                rtl="", success=False, trace=[], intermediate_rtls=[],
                error="InternalServerError: Error code: 503", wall_time_sec=0.1,
                token_usage={"prompt": first_tokens, "completion": 0, "calls": 1, "by_model": {"m": {"prompt": first_tokens, "completion": 0, "calls": 1}}},
            ),
            WorkflowResult(
                rtl=good_rtl, success=True, trace=[], intermediate_rtls=[good_rtl],
                error=None, wall_time_sec=0.1,
                token_usage={"prompt": 20, "completion": 0, "calls": 1, "by_model": {"m": {"prompt": 20, "completion": 0, "calls": 1}}},
            ),
        ]),
    )
    runner = EvalRunner(
        workflow_generator=meta,
        runtime=rt,
        config=EvalConfig(
            pass_k=(1,), n_candidates=1, n_candidates_by_tier={"SIMPLE": 1, "STANDARD": 1, "COMPLEX": 1},
            oracle_isolation=True, golden_tb_feedback=False, use_official_aux_verifier=False,
            official_repair_top_k=0, online_replan=False,
            strategy_planner=SimpleNamespace(mode="heuristic", model=None),
        ),
        artifacts_dir=tmp_path / "art",
    )
    with patch("src.eval.runner.run_sealed_official_judge", return_value={"passed": True}):
        sr = runner.run_one({
            "task_id": "t_retry_tokens", "description": "d",
            "module_signature": "module top(input a, output y);",
            "testbench": "module tb; endmodule", "reference_rtl": good_rtl,
            "intrinsic_difficulty": "SIMPLE", "difficulty_tier": "SIMPLE",
        })
    tu = sr.candidates[0]["token_usage"]
    assert tu["prompt"] == first_tokens + 20
    assert tu["by_model"]["m"]["prompt"] == first_tokens + 20
    assert sr.model_token_usage["worker"] == first_tokens + 20


def test_run_identity_cvdp_check_panel_and_grpo_output_guard(tmp_path: Path, monkeypatch) -> None:
    from argparse import Namespace
    from scripts.eval_run import _compute_run_identities
    from src.eval.artifact_integrity import check_panel, panel_digest
    import src.eval.artifact_integrity as ai

    base_args = Namespace(benchmark="verilogeval-v2-ext", subset=None, seed=42, num_shards=1, shard_id=0, output=str(tmp_path / "a.json"))
    id1, _ = _compute_run_identities(base_args)
    shard_args = Namespace(benchmark="verilogeval-v2-ext", subset=None, seed=42, num_shards=4, shard_id=2, output=str(tmp_path / "b.json"))
    id_shard, _ = _compute_run_identities(shard_args)
    assert id1 == id_shard

    monkeypatch.setenv("RTLSTRATEGIST_BEST_RTL_ROLLBACK", "0")
    id2, _ = _compute_run_identities(base_args)
    assert id2 != id1

    monkeypatch.delenv("RTLSTRATEGIST_BEST_RTL_ROLLBACK", raising=False)
    monkeypatch.setenv("RTLSTRATEGIST_FORCE_STUB_WORKFLOW_AUX", "1")
    id3, _ = _compute_run_identities(base_args)
    assert id3 != id1

    cvdp_spec = {
        "task_id": "cvdp_1",
        "description": "d",
        "module_signature": "module dut(input clk);",
        "reference_rtl": None,
        "testbench": None,
        "metadata": {
            "cvdp_top_module": "wrong_top",
            "cvdp_harness": {"files": {"src/.env": "TOPLEVEL = dut\n"}},
            "cvdp_target_files": ["rtl/dut.sv"],
        },
    }
    manifest = {"cvdp": {"size": 1, "digest": panel_digest([cvdp_spec])}}
    fake_root = tmp_path / "repo"
    (fake_root / "configs").mkdir(parents=True)
    (fake_root / "src" / "eval").mkdir(parents=True)
    (fake_root / "configs" / "benchmark_panels.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(ai, "__file__", str(fake_root / "src" / "eval" / "artifact_integrity.py"))
    with pytest.raises(ValueError, match="cvdp_top_module"):
        check_panel("cvdp", [cvdp_spec])

    bad_grpo = subprocess.run(
        [
            sys.executable, "-B", "-m", "scripts.train_strategy_grpo",
            "--config", "configs/planner_grpo_global.yaml",
            "--data", "missing.jsonl",
            "--output", "models/planner-grpo-cfa",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert bad_grpo.returncode == 2
    assert "distinct --output" in bad_grpo.stderr


def test_dotenv_port_extraction_serve_validation_and_batch2_scripts(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    from scripts import build_rtllm_v2, import_verilogeval, run_repeats, select_strategy_targets, serve_planner, summarize_repeats
    from scripts.build_strategy_counterfactual_rollouts import audit_counterfactuals
    from src.meta_agent.sketch_planner import heuristic_strategy_sketch
    from src.train.paper_training_harness import build_executor
    from src.train.strategy_sft import StrategySFTConfig, StrategySFTTrainer

    assert getattr(run_repeats, "load_dotenv", None) is not None
    assert getattr(summarize_repeats, "load_dotenv", None) is not None
    assert getattr(select_strategy_targets, "load_dotenv", None) is not None

    rtllm_sig = build_rtllm_v2.module_sig_from_ref(
        "module dut(a, y); input a; output y; function integer helper; input bad; helper = bad; endfunction endmodule",
        "dut",
    )
    assert "input bad;" not in rtllm_sig and "input a;" in rtllm_sig and "output y;" in rtllm_sig

    ve_sig = import_verilogeval._extract_module_signature(
        "",
        "module RefModule(a, y); parameter W = 8; input [W-1:0] a; output y; assign y = a[0]; endmodule",
    )
    assert ve_sig is not None and "parameter W = 8;" in ve_sig and "input [W-1:0] a;" in ve_sig and "assign" not in ve_sig

    with pytest.raises(ValueError, match="messages"):
        serve_planner._validate_completion_request({"model": "m", "messages": []}, "m")
    with pytest.raises(ValueError, match="temperature"):
        serve_planner._validate_completion_request(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.1}, "m"
        )
    valid = serve_planner._validate_completion_request(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128}, "m"
    )
    assert valid["max_tokens"] == 128

    rtr_summary = summarize_repeats._task_rtr_stats([
        {"candidates": [{"selected": True, "public_execution": {"revision_opportunities": [{"rtr": 0.5}, {"rtr": 1.0}]}}]},
        {"candidates": [{"selected": True, "public_execution": {"revision_opportunities": []}}]},
    ])
    assert rtr_summary == {"mean": pytest.approx(0.75), "n_tasks_with_opportunities": 1, "n_opportunities": 2}

    sft_spec = {"task_id": "t1", "description": "mux", "module_signature": "module top(input a, output y);"}
    bad_sft = tmp_path / "sft.jsonl"
    bad_sft.write_text(json.dumps({
        "task_id": "t1",
        "spec": sft_spec,
        "strategy_sketch": heuristic_strategy_sketch(sft_spec).to_dict(),
        "selection_audit": {"selection_rule": "correctness_first_pareto_v1", "selected": "x", "panel": ["y"]},
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="executed selection provenance"):
        StrategySFTTrainer(StrategySFTConfig(base_model="m", output_dir=str(tmp_path / "out"), require_executed_selection=True)).train(bad_sft)

    valid_row = {
        "task_id": "v1",
        "split": "valid",
        "decontamination_audit_id": "audit-1",
        "spec": {"task_id": "v1", "description": "mux", "module_signature": "module top(input a, output y);"},
    }
    teacher = SimpleNamespace(plan=lambda _s: heuristic_strategy_sketch(valid_row["spec"]))
    with pytest.raises(ValueError, match="decontamination"):
        list(select_strategy_targets.construct({**valid_row, "split": "train"}, teacher, lambda **_k: {}, 1, allowed_splits=("valid",)))
    assert list(select_strategy_targets.construct(valid_row, teacher, lambda **_k: (_ for _ in ()), 0, allowed_splits=("valid",))) == []

    harness = tmp_path / "harness.jsonl"
    harness.write_bytes(b'{"task_id":"t","partition":"cfa_train","description":"d","module_signature":"m","testbench":"tb","reference_rtl":"ref"}\n')
    preflight = tmp_path / "preflight.json"
    preflight.write_bytes(b'{"status":"succeeded"}')
    model_dir = tmp_path / "worker"
    model_dir.mkdir()
    (model_dir / "config.json").write_bytes(b"{}")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_TRAINING_HARNESS", str(harness))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_TRAINING_HARNESS_SHA256", hashlib.sha256(harness.read_bytes()).hexdigest())
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT", str(preflight))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256", hashlib.sha256(preflight.read_bytes()).hexdigest())
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", hashlib.sha256(b"{}").hexdigest())
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "w")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_BASE_URL", "http://127.0.0.1:8001/v1")
    monkeypatch.setenv("RTLSTRATEGIST_CFA_REALIZER_MODEL", "r")
    custom_out = tmp_path / "custom_cfa_out"
    ex = build_executor(None, output_root=custom_out)
    assert ex.output_root == custom_out.resolve()

    cfa_in = tmp_path / "cfa.jsonl"
    cfa_in.write_text(json.dumps({
        "task_id": "t", "field": "workflow_family", "candidate_value": "a", "field_effect": 0.001,
        "execution_provenance": {"worker_id": "w0", "repeat_index": 0, "seed": 0, "treatment_compliant": True},
    }) + "\n", encoding="utf-8")
    audit_rep = audit_counterfactuals(cfa_in, tmp_path / "audit.jsonl")
    assert audit_rep["total_groups"] == audit_rep["rows"] + audit_rep["rejected_rows"] == 1


def test_final_security_and_bug_regressions(tmp_path: Path, monkeypatch) -> None:
    import tomllib
    from scripts import summarize_repeats
    from scripts.eval_run import _merge_artifact_results_into_report
    from src.eda.vcd_diff import _filter_map_by_instance
    from src.eval.loader import BenchmarkLoader
    from src.eval.public_testbench import _TRACE_DIAGNOSTIC
    from src.workers.formal_verifier import FormalVerifierAgent
    from src.workers.simulator import SimulatorAgent
    from src.workflow_runtime.sandbox import SandboxError, load_workflow

    # B1: sby parameter injection blocked even without sby on PATH.
    fv = FormalVerifierAgent()
    with pytest.raises(ValueError, match="invalid formal depth"):
        fv.bmc("module top; endmodule", "", depth="20\n--pycode-begin--\n")  # type: ignore[arg-type]

    # B2: TryStar syntax blocked statically.
    with pytest.raises(SandboxError, match="TryStar"):
        load_workflow("def run(spec, runtime):\n    try:\n        return 'm'\n    except* ValueError:\n        return 'm'\n")

    # B3/B4/B5: sibling hierarchy, force, macro directives, Verilator $c/DPI-C, and strict trace regex.
    for cheat in (
        "module top(output y); assign y = ref_dut.y; endmodule",
        "module top(output y); assign y = good1.y; endmodule",
        "module top; initial force testbench.err = 0; endmodule",
        "`define T tb\nmodule top; endmodule",
        '`include "tb.v"\nmodule top; endmodule',
        'module top; initial $c("system(\\"id\\");"); endmodule',
        'module top; import "DPI-C" function void f(); endmodule',
    ):
        assert candidate_rtl_is_disallowed(cheat, scoring=True), cheat
    assert _TRACE_DIAGNOSTIC.match("PublicTB trace sample=1 time=10 clk=1 y_exp=0 y_act=1")
    assert not _TRACE_DIAGNOSTIC.match("PublicTB trace sample=1 time=10 leaked arbitrary text")

    # P2: task-level pooling across seeds and candidates, excluding rtr=None.
    rtr_res = summarize_repeats._task_rtr_stats([
        {
            "task_id": "t1",
            "candidates": [
                {"selected": True, "public_execution": {"revision_opportunities": [{"rtr": 1.0}]}},
                {"selected": False, "public_execution": {"revision_opportunities": [{"rtr": 0.5}, {"rtr": None}]}},
            ],
        },
        {
            "task_id": "t1",
            "candidates": [{"selected": True, "public_execution": {"revision_opportunities": [{"rtr": 0.0}]}}],
        },
    ])
    assert rtr_res == {"mean": pytest.approx(0.5), "n_tasks_with_opportunities": 1, "n_opportunities": 3}

    # R4: _filter_map_by_instance picks shallowest hierarchical signal.
    fake_vcd = SimpleNamespace(references_to_ids={
        "tb.dut.u_sub.q": "a",
        "tb.dut.q": "b",
    })
    assert _filter_map_by_instance(fake_vcd, "dut") == {"q": "tb.dut.q"}

    # R5: transient tempdir cleanup OSError does not clobber SimResult.
    class _BrokenCleanupDir:
        def __init__(self, d: Path) -> None:
            self.name = str(d)
        def cleanup(self) -> None:
            raise OSError("busy lock")

    tmp_work = tmp_path / "sim_work"
    tmp_work.mkdir()
    monkeypatch.setattr("src.workers.simulator.managed_eda_tempdir", lambda _p: _BrokenCleanupDir(tmp_work))
    sim = SimulatorAgent("iverilog", trace=False)
    monkeypatch.setattr(sim, "_run_iverilog", lambda _w, _t: SimResult(pass_rate=1.0))
    sim_out = sim.run("module top; endmodule", "module tb; endmodule")
    assert sim_out.pass_rate == 1.0 and sim_out.error_msg is None

    # R6a: rtllm-v2 prefers rtllm_v2 directory.
    monkeypatch.setenv("RTLSTRATEGIST_DATA_ROOT", str(tmp_path / "data"))
    rtllm_file = tmp_path / "data" / "rtllm_v2" / "test.jsonl"
    rtllm_file.parent.mkdir(parents=True)
    rtllm_file.write_text(json.dumps({"task_id": "a1", "description": "d", "module_signature": "module a1;"}) + "\n", encoding="utf-8")
    loaded = BenchmarkLoader.load("rtllm-v2", "test")
    assert len(loaded) == 1 and loaded[0]["task_id"] == "a1"

    # R1: merge preserves protocol, sums unknown usage, and uses full-panel wall_time_sec.
    art = tmp_path / "merge_art"
    (art / "a1").mkdir(parents=True)
    (art / "a1" / "result.json").write_text(json.dumps({
        "task_id": "a1",
        "eval_status": "pass",
        "pass_at_k": {"1": True},
        "candidates": [{"selected": True, "wall_time_sec": 4.5, "reward": {"sim": 1.0}, "token_usage": {"prompt": 10, "completion": 5}}],
        "model_token_usage": {"workflow_realizer": {"prompt": 1, "completion": 1, "calls": 1, "unknown": 2}},
    }), encoding="utf-8")
    merged = _merge_artifact_results_into_report(
        [{"task_id": "a1"}],
        art,
        {"wall_time_sec": 0.1},
        tmp_path / "merged_report.json",
        protocol={"paper_protocol": True},
    )
    assert merged["protocol"] == {"paper_protocol": True}
    assert merged["wall_time_sec"] == pytest.approx(4.5)
    assert merged["token_usage"]["meta_agent"]["unknown"] == 2

    # R6e: ablations/*.py included in package data.
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert "ablations/*.py" in pyproject["tool"]["setuptools"]["package-data"]["configs"]


def test_failed_worker_http_calls_do_not_poison_unknown_usage_calls(monkeypatch) -> None:
    """Failed worker HTTP calls must not increment unknown_usage_calls, while missing usage on ok=True still does."""
    from contextvars import ContextVar
    from types import SimpleNamespace
    from src.eda.vcd_diff import DivergenceReport, PortDivergence
    from src.workers.waveform_localizer import WaveformLocalizerAgent
    from src.workflow_runtime.runtime import (
        _CountingWorker,
        _DesignerProxy,
        _LocalizerProxy,
        _RecordingState,
    )

    # 1. _DesignerProxy._generate & _refine + _LocalizerProxy._from_sim_failure + _CountingWorker raising without usage
    class _FailingDesigner:
        def __init__(self) -> None:
            self._usage_slot: ContextVar[list | None] = ContextVar("d_slot", default=None)

        def generate(self, *_args, **_kwargs):
            raise RuntimeError("APITimeoutError")

        def refine(self, *_args, **_kwargs):
            raise RuntimeError("APIConnectionError")

        def extra_tool(self):
            raise RuntimeError("transient error")

    class _FailingLocalizer:
        def __init__(self) -> None:
            self._usage_slot: ContextVar[list | None] = ContextVar("l_slot", default=None)

        def from_sim_failure(self, *_args, **_kwargs):
            raise RuntimeError("APITimeoutError")

    class _FailingWorker:
        def __init__(self) -> None:
            self._usage_slot: ContextVar[list | None] = ContextVar("w_slot", default=None)

        def write(self, *_args, **_kwargs):
            raise RuntimeError("APITimeoutError")

    state = _RecordingState()
    d_proxy = _DesignerProxy(_FailingDesigner(), state)
    l_proxy = _LocalizerProxy(_FailingLocalizer(), state)
    w_proxy = _CountingWorker(_FailingWorker(), state, "sva_writer")
    monkeypatch.setattr(_DesignerProxy, "_ALLOWED_METHODS", frozenset({"generate", "refine", "extra_tool"}))
    for call in (
        lambda: d_proxy.generate("spec"),
        lambda: d_proxy.refine("module m; endmodule", "fb"),
        lambda: d_proxy.extra_tool(),
        lambda: w_proxy.write("spec"),
    ):
        with pytest.raises(RuntimeError):
            call()
    hint = l_proxy.from_sim_failure(SimpleNamespace(log="err", failed_tests=[]), "rtl", "tb")
    assert "localizer_error" in hint.natural_language_hint
    assert state.token_usage["unknown_usage_calls"] == 0

    # 2. Exception AFTER partial usage recorded in _usage_slot still absorbs partial usage with unknown_usage_calls == 0.
    class _PartialDesigner:
        def __init__(self) -> None:
            self._usage_slot: ContextVar[list | None] = ContextVar("pd_slot", default=None)

        def generate(self, *_args, **_kwargs):
            slot = self._usage_slot.get()
            if slot is not None:
                slot[0] = {"model": "m", "prompt_tokens": 11, "completion_tokens": 7, "calls": 1}
            raise RuntimeError("fallback failed")

    state_partial = _RecordingState()
    pd_proxy = _DesignerProxy(_PartialDesigner(), state_partial)
    with pytest.raises(RuntimeError, match="fallback failed"):
        pd_proxy.generate("spec")
    assert state_partial.token_usage["prompt"] == 11
    assert state_partial.token_usage["completion"] == 7
    assert state_partial.token_usage["unknown_usage_calls"] == 0

    # 3. Normal return (ok=True) with usage=None STILL increments unknown_usage_calls == 1.
    class _OkNoUsageDesigner:
        def __init__(self) -> None:
            self._usage_slot: ContextVar[list | None] = ContextVar("ok_slot", default=None)

        def generate(self, *_args, **_kwargs):
            return "module TopModule; endmodule"

    state_ok_missing = _RecordingState()
    ok_proxy = _DesignerProxy(_OkNoUsageDesigner(), state_ok_missing)
    assert ok_proxy.generate("spec") == "module TopModule; endmodule"
    assert state_ok_missing.token_usage["unknown_usage_calls"] == 1

    # 4. WaveformLocalizerAgent.from_vcd_diff zero-LLM early returns set calls=0 and keep unknown_usage_calls == 0.
    loc = WaveformLocalizerAgent(model="dummy", base_url="http://127.0.0.1:8000/v1")
    monkeypatch.setattr(loc, "_chat", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("_chat should not run")))
    state_loc = _RecordingState()
    loc_proxy = _LocalizerProxy(loc, state_loc)
    rep_div = DivergenceReport(
        diverged=True,
        ports=[PortDivergence(port="q", first_diverge_time=10, first_diverge_cycle=1, expected="0", got="1")],
        pattern={"type": "bitwise"},
    )
    h = loc_proxy.from_vcd_diff(rep_div, "module TopModule; endmodule")
    assert "q" in (h.suspect_signals or [])
    assert loc._last_usage == {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    assert state_loc.token_usage["unknown_usage_calls"] == 0


def test_rtllm_aux_files_build_and_validation(tmp_path: Path) -> None:
    import json as _json
    from scripts.build_rtllm_v2 import build as build_rtllm
    from src.eval.public_testbench import PublicVerilogTestbench
    from src.eval.sealed_judge import run_sealed_official_judge
    from src.workers.simulator import SimulatorAgent

    src_dir = tmp_path / "RTLLM_v2.0"
    alu_dir = src_dir / "Arithmetic" / "alu"
    alu_dir.mkdir(parents=True)
    (alu_dir / "design_description.txt").write_text("Build alu.", encoding="utf-8")
    (alu_dir / "testbench.v").write_text(
        'module tb; alu uut(); initial begin $readmemh("reference.dat", ref); $display("===========Your Design Passed==========="); end endmodule',
        encoding="utf-8",
    )
    (alu_dir / "verified_alu.v").write_text("module verified_alu(input a, output b); assign b = a; endmodule", encoding="utf-8")
    (alu_dir / "reference.dat").write_text("00000001\n00000002\n", encoding="utf-8")
    out_jsonl = tmp_path / "rtllm.jsonl"
    assert build_rtllm(src_dir, out_jsonl) == 1
    row = _json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert row["metadata"]["testbench_files"] == {"reference.dat": "00000001\n00000002\n"}
    assert "design_description.txt" not in row["metadata"]["testbench_files"]

    # Reject path traversal and reserved names across simulator, public TB, and sealed judge.
    for bad in ({"../x.dat": "0"}, {"a/b.dat": "0"}, {"a\\b.dat": "0"}, {"design.v": "x"}, {"aux_files.json": "{}"}):
        with pytest.raises(ValueError, match="invalid auxiliary"):
            SimulatorAgent("iverilog").run("module m; endmodule", "module tb; endmodule", aux_files=bad)
        with pytest.raises(ValueError, match="invalid auxiliary"):
            PublicVerilogTestbench({**row, "metadata": {"testbench_files": bad}})
        with pytest.raises(ValueError, match="invalid auxiliary"):
            run_sealed_official_judge(
                "module m; endmodule",
                testbench="module tb; endmodule",
                reference_rtl="",
                simulator="iverilog",
                aux_files=bad,
            )

    # Canonical SHA folds aux file contents for PublicVerilogTestbench.
    pub_a = PublicVerilogTestbench(row)
    row_b = {**row, "metadata": {**row["metadata"], "testbench_files": {"reference.dat": "FFFFFFFF\n"}}}
    pub_b = PublicVerilogTestbench(row_b)
    assert pub_a.original_sha != pub_b.original_sha



