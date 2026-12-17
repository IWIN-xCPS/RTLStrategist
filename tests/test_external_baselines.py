from __future__ import annotations

import json
from pathlib import Path

from src.types import RTLSpec
from src.workers.simulator import SimResult


def _spec(task_id: str = "task/a") -> RTLSpec:
    return {
        "task_id": task_id,
        "description": "simple combinational task",
        "module_signature": "module top(input a, output y);",
        "testbench": "module tb; initial begin $display(\"SIMULATION PASSED\"); $finish; end endmodule",
        "reference_rtl": "module RefModule(input a, output y); assign y = a; endmodule",
        "metadata": {"benchmark": "verilogeval", "difficulty": "Easy"},
    }


def test_external_baseline_rejudges_rtl_and_writes_metrics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import (
        ExternalBaselineConfig,
        evaluate_external_baseline,
        safe_task_id,
    )

    source_dir = tmp_path / "external" / safe_task_id("task/a")
    source_dir.mkdir(parents=True)
    (source_dir / "intermediate_cand0_step0.sv").write_text("module top; endmodule\n")
    (source_dir / "rtl_cand0.sv").write_text("module top(input a, output y); assign y = a; endmodule\n")
    (source_dir / "token_usage.json").write_text(json.dumps({
        "model": "gpt-4o-mini",
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "calls": 2,
    }))

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {
            "passed": True,
            "pass_rate": 1.0,
            "error_msg": None,
            "verdict_path": str(task_dir / f"official_verdict_cand{cand_index}.json"),
            "trace_report_path": str(task_dir / f"trace_report_cand{cand_index}.json"),
        }
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({
            "passed": True,
            "pass_rate": 1.0,
        }))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    report = evaluate_external_baseline(
        [_spec("task/a")],
        ExternalBaselineConfig(
            method="toy-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
            output_path=tmp_path / "report.json",
        ),
    )

    task_dir = tmp_path / "artifacts" / safe_task_id("task/a")
    assert report["pass_at_k"]["1"] == 1.0
    assert report["tokens"]["total"] == 1500
    assert report["cost_usd"] > 0
    assert "rtr" in report and "rdr" in report
    assert (task_dir / "result.json").exists()
    assert (task_dir / "training_artifacts_manifest.json").exists()
    result = json.loads((task_dir / "result.json").read_text())
    assert result["candidates"][0]["official_verdict"]["passed"] is True


def test_external_baseline_official_infra_failure_is_not_rtl_fail(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import (
        ExternalBaselineConfig,
        evaluate_external_baseline,
        safe_task_id,
    )

    source_dir = tmp_path / "external" / safe_task_id("task/a")
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text("module top(input a, output y); assign y = a; endmodule\n")
    (source_dir / "token_usage.json").write_text(json.dumps({
        "model": "gemini-3.1-pro-preview",
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "calls": 1,
    }))

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {
            "passed": False,
            "pass_rate": 0.0,
            "error_msg": "cvdp pytest failed returncode=2",
            "infra_failure": True,
            "infra_failure_reason": "cvdp_pytest_collection_failed",
            "verdict_path": str(task_dir / f"official_verdict_cand{cand_index}.json"),
            "trace_report_path": str(task_dir / f"trace_report_cand{cand_index}.json"),
        }
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({
            "passed": False,
            "pass_rate": 0.0,
        }))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    evaluate_external_baseline(
        [_spec("task/a")],
        ExternalBaselineConfig(
            method="toy-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
            output_path=tmp_path / "report.json",
        ),
    )

    result = json.loads((tmp_path / "artifacts" / safe_task_id("task/a") / "result.json").read_text())
    assert result["eval_status"] == "incomplete_infra"


def test_candidate_sim_timeout_becomes_repair_feedback_when_reference_finishes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, _official_verdict

    calls: list[str] = []
    results = iter([
        SimResult(pass_rate=0.0, error_msg="verilator sim timeout (>120s)"),
        SimResult(pass_rate=1.0, log="PASS: reference"),
    ])

    def fake_sim(rtl, testbench, reference_rtl, simulator, timeout_sec):
        calls.append(rtl)
        return next(results), {"simulator": "verilator"}

    monkeypatch.setattr(
        "src.eval.external_baselines._official_sim_with_sv_fallback",
        fake_sim,
    )
    verdict = _official_verdict(
        "module TopModule(input a, output y); assign y = a; endmodule",
        _spec(),
        tmp_path,
        0,
        ExternalBaselineConfig(
            method="autoverifix",
            source_root=tmp_path / "source",
            artifacts_dir=tmp_path,
        ),
    )

    assert len(calls) == 2
    assert verdict is not None
    assert verdict.get("infra_failure") is not True
    assert verdict.get("infra_failure_reason") is None
    assert verdict["candidate_induced_timeout"] is True


def test_candidate_sim_timeout_stays_infra_when_reference_also_times_out(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, _official_verdict

    timeout = SimResult(pass_rate=0.0, error_msg="verilator sim timeout (>120s)")
    monkeypatch.setattr(
        "src.eval.external_baselines._official_sim_with_sv_fallback",
        lambda *args: (timeout, {"simulator": "verilator"}),
    )
    verdict = _official_verdict(
        "module TopModule(input a, output y); assign y = a; endmodule",
        _spec(),
        tmp_path,
        0,
        ExternalBaselineConfig(
            method="autoverifix",
            source_root=tmp_path / "source",
            artifacts_dir=tmp_path,
        ),
    )

    assert verdict is not None
    assert verdict["infra_failure"] is True
    assert verdict["infra_failure_reason"] == "verilator_timeout"


def test_candidate_sim_crash_is_rtl_fail_when_reference_finishes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, _official_verdict

    results = iter([
        SimResult(pass_rate=0.0, error_msg="verilator sim returncode=-6"),
        SimResult(pass_rate=1.0, log="PASS: reference"),
    ])

    monkeypatch.setattr(
        "src.eval.external_baselines._official_sim_with_sv_fallback",
        lambda *args: (next(results), {"simulator": "verilator"}),
    )
    verdict = _official_verdict(
        "module TopModule(input a, output y); assign y = a; endmodule",
        _spec(),
        tmp_path,
        0,
        ExternalBaselineConfig(
            method="direct-llm",
            source_root=tmp_path / "source",
            artifacts_dir=tmp_path,
        ),
    )

    assert verdict is not None
    assert verdict.get("infra_failure") is not True
    assert verdict.get("infra_failure_reason") is None
    assert verdict["candidate_induced_sim_failure"] == "verilator_crash"


def test_reference_control_renames_single_rtllm_top_module() -> None:
    from src.eval.external_baselines import _reference_candidate_rtl

    reference = "module verified_adder_64bit(input clk); endmodule\n"
    normalized = _reference_candidate_rtl(
        reference,
        "module tb; adder_pipe_64bit dut(.clk(clk)); endmodule",
        expected_module="adder_pipe_64bit",
    )

    assert "module adder_pipe_64bit(" in normalized
    assert "verified_adder_64bit" not in normalized


def test_reference_control_does_not_guess_among_multiple_modules() -> None:
    from src.eval.external_baselines import _reference_candidate_rtl

    reference = "module helper; endmodule\nmodule verified_top; endmodule\n"
    normalized = _reference_candidate_rtl(
        reference,
        "module tb; expected_top dut(); endmodule",
        expected_module="expected_top",
    )

    assert normalized == reference


def test_external_baseline_missing_rtl_is_incomplete_generation(tmp_path: Path) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline

    report = evaluate_external_baseline(
        [_spec("missing")],
        ExternalBaselineConfig(
            method="empty-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["n_specs"] == 1
    assert report["pass_at_k"]["1"] == 0.0
    assert report["summary"]["overall"]["status_counts"]["incomplete_generation"] == 1
    assert report["valid_for_comparison"] is False
    assert report["per_spec"][0]["candidates"][0]["candidate_shortfall"] is True


def test_external_baseline_partial_coverage_is_not_comparable(tmp_path: Path, monkeypatch) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    source_dir = tmp_path / "external" / safe_task_id("only-one")
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text("module top; endmodule\n", encoding="utf-8")

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        return {"passed": False, "pass_rate": 0.0, "error_msg": "functional failure"}

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)
    report = evaluate_external_baseline(
        [_spec("only-one")],
        ExternalBaselineConfig(
            method="partial",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
            expected_n_specs=78,
        ),
    )

    assert report["completion_coverage"] == 1 / 78
    result = json.loads(
        (tmp_path / "artifacts" / safe_task_id("only-one") / "result.json").read_text()
    )
    assert result["candidates"][0]["selected"] is True
    assert report["valid_for_comparison"] is False


def test_cvdp_prompt_only_provenance_is_rejected(tmp_path: Path, monkeypatch) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    spec = _spec("cvdp/task")
    spec["testbench"] = None
    spec["reference_rtl"] = None
    spec["metadata"] = {
        "benchmark": "cvdp",
        "subset": "cid003",
        "cvdp_harness": {"files": {"src/test_runner.py": "def test_placeholder(): pass\n"}},
        "cvdp_target_files": ["rtl/top.sv"],
        "cvdp_top_module": "top",
    }
    source_dir = tmp_path / "external" / safe_task_id(spec["task_id"])
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text("module top; endmodule\n", encoding="utf-8")
    (source_dir / "token_usage.json").write_text(json.dumps({
        "by_model": {"gemini-3.1-pro-preview": {"prompt": 10, "completion": 10, "calls": 1}},
        "cvdp_mode": "prompt_only_no_native_testbench",
        "method_label": "mage",
    }))

    def forbidden_official(*args, **kwargs):
        raise AssertionError("forbidden prompt-only candidate must not reach the official judge")

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", forbidden_official)
    report = evaluate_external_baseline(
        [spec],
        ExternalBaselineConfig(
            method="mage",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    row = report["per_spec"][0]
    assert row["eval_status"] == "incomplete_generation"
    assert row["candidates"][0]["forbidden_fallback"] is True
    assert report["valid_for_comparison"] is False


def test_cvdp_candidate_without_native_method_provenance_is_rejected(tmp_path: Path, monkeypatch) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    spec = _spec("cvdp/no-provenance")
    spec["testbench"] = None
    spec["reference_rtl"] = None
    spec["metadata"] = {
        "benchmark": "cvdp",
        "subset": "cid003",
        "cvdp_harness": {"files": {"src/test_runner.py": "def test_placeholder(): pass\n"}},
        "cvdp_target_files": ["rtl/top.sv"],
        "cvdp_top_module": "top",
    }
    source_dir = tmp_path / "external" / safe_task_id(spec["task_id"])
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text("module top; endmodule\n", encoding="utf-8")

    def forbidden_official(*args, **kwargs):
        raise AssertionError("unprovenanced CVDP candidate must not reach the official judge")

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", forbidden_official)
    report = evaluate_external_baseline(
        [spec],
        ExternalBaselineConfig(
            method="unknown",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["per_spec"][0]["eval_status"] == "incomplete_generation"
    assert report["per_spec"][0]["candidates"][0]["forbidden_fallback"] is True


def test_only_autoverifix_may_use_method_reimplementation_provenance(tmp_path: Path) -> None:
    from src.eval.external_baselines import _forbidden_cvdp_fallback

    spec = _spec("cvdp/reimplementation")
    spec["metadata"] = {"benchmark": "cvdp"}
    source = tmp_path / "source"
    source.mkdir()
    (source / "generation_status.json").write_text(json.dumps({
        "mode": "method_preserving_reimplementation",
    }))

    assert _forbidden_cvdp_fallback(spec, source, "autoverifix") is None
    assert _forbidden_cvdp_fallback(spec, source, "mage") == "method_preserving_reimplementation"


def test_external_baseline_without_revision_trace_leaves_rtr_undefined(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    source_dir = tmp_path / "external" / safe_task_id("task/no-trace")
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text(
        "module top(input a, output y); assign y = a; endmodule\n",
        encoding="utf-8",
    )

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {
            "passed": True,
            "pass_rate": 1.0,
            "error_msg": None,
            "verdict_path": str(task_dir / f"official_verdict_cand{cand_index}.json"),
            "trace_report_path": str(task_dir / f"trace_report_cand{cand_index}.json"),
        }
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({"passed": True}))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    report = evaluate_external_baseline(
        [_spec("task/no-trace")],
        ExternalBaselineConfig(
            method="final-only-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["pass_at_k"]["1"] == 1.0
    assert report["rtr"] is None
    assert report["rdr"] is None


def test_external_baseline_prices_multiple_public_models(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    source_dir = tmp_path / "external" / safe_task_id("task/priced")
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text(
        "module top(input a, output y); assign y = a; endmodule\n",
        encoding="utf-8",
    )
    (source_dir / "token_usage.json").write_text(json.dumps({
        "by_model": {
            "gpt-4o-mini": {"prompt": 1000, "completion": 500, "calls": 1},
            "gemini-3-flash-preview": {"prompt": 1000, "completion": 500, "calls": 1},
        }
    }))

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {"passed": True, "pass_rate": 1.0, "error_msg": None}
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({"passed": True}))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    report = evaluate_external_baseline(
        [_spec("task/priced")],
        ExternalBaselineConfig(
            method="priced-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["tokens"]["total"] == 3000
    assert report["cost_usd"] > 0


def test_external_baseline_accepts_by_model_token_synonyms(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    source_dir = tmp_path / "external" / safe_task_id("task/synonyms")
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text(
        "module top(input a, output y); assign y = a; endmodule\n",
        encoding="utf-8",
    )
    (source_dir / "token_usage.json").write_text(json.dumps({
        "by_model": {
            "gpt-4o-mini": {"prompt_tokens": 123, "completion_tokens": 45, "calls": 2},
        }
    }))

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {"passed": True, "pass_rate": 1.0, "error_msg": None}
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({"passed": True}))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    report = evaluate_external_baseline(
        [_spec("task/synonyms")],
        ExternalBaselineConfig(
            method="synonym-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["token_usage"]["worker_by_model"]["gpt-4o-mini"]["prompt"] == 123
    assert report["tokens"]["total"] == 168


def test_external_baseline_runs_rtllm_display_pass_marker(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id
    from src.eval.runner import _official_tb_is_runnable_or_scored

    source_dir = tmp_path / "external" / safe_task_id("task/rtllm")
    source_dir.mkdir(parents=True)
    (source_dir / "rtl_cand0.sv").write_text(
        "module top(input a, output y); assign y = a; endmodule\n",
        encoding="utf-8",
    )
    (source_dir / "token_usage.json").write_text(json.dumps({
        "model": "gpt-4o-mini",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "calls": 1,
    }))
    spec = _spec("task/rtllm")
    spec["testbench"] = (
        "module tb; initial begin $display(\"PASS: rtllm\"); end endmodule"
    )
    assert _official_tb_is_runnable_or_scored(spec["testbench"])

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {
            "passed": True,
            "pass_rate": 1.0,
            "error_msg": None,
            "verdict_path": str(task_dir / f"official_verdict_cand{cand_index}.json"),
            "trace_report_path": str(task_dir / f"trace_report_cand{cand_index}.json"),
        }
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({"passed": True}))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    report = evaluate_external_baseline(
        [spec],
        ExternalBaselineConfig(
            method="rtllm-marker-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["pass_at_k"]["1"] == 1.0
    assert report["per_spec"][0]["candidates"][0]["official_verdict"]["passed"] is True


def test_external_baseline_counts_rtr_for_eventually_passing_revision_trace(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline, safe_task_id

    source_dir = tmp_path / "external" / safe_task_id("task/repaired")
    source_dir.mkdir(parents=True)
    (source_dir / "intermediate_cand0_step0.sv").write_text(
        "module top(input [3:0] a, output y); assign y = a[0]; endmodule\n",
        encoding="utf-8",
    )
    (source_dir / "rtl_cand0.sv").write_text(
        "module top(input [3:0] a, output [3:0] y); assign y = a; endmodule\n",
        encoding="utf-8",
    )

    def fake_official(rtl, spec, task_dir, cand_index, cfg):
        verdict = {
            "passed": True,
            "pass_rate": 1.0,
            "error_msg": None,
            "verdict_path": str(task_dir / f"official_verdict_cand{cand_index}.json"),
            "trace_report_path": str(task_dir / f"trace_report_cand{cand_index}.json"),
        }
        (task_dir / f"official_verdict_cand{cand_index}.json").write_text(json.dumps(verdict))
        (task_dir / f"trace_report_cand{cand_index}.json").write_text(json.dumps({
            "passed": True,
            "risk_vector": {"width": 1.0},
        }))
        return verdict

    monkeypatch.setattr("src.eval.external_baselines._official_verdict", fake_official)

    report = evaluate_external_baseline(
        [_spec("task/repaired")],
        ExternalBaselineConfig(
            method="repaired-baseline",
            source_root=tmp_path / "external",
            artifacts_dir=tmp_path / "artifacts",
        ),
    )

    assert report["pass_at_k"]["1"] == 1.0
    assert report["rtr"] is not None
    assert report["rtr"] > 0.0
