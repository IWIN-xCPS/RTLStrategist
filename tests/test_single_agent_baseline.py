from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.types import RTLSpec


def _spec(task_id: str = "prob/simple") -> RTLSpec:
    return {
        "task_id": task_id,
        "description": "Implement a wire-through module.",
        "module_signature": "module top(input a, output y);",
        "testbench": "module tb; initial begin $display(\"SIMULATION PASSED\"); $finish; end endmodule",
        "reference_rtl": "module RefModule(input a, output y); assign y = a; endmodule",
        "metadata": {"benchmark": "toy", "difficulty": "Easy"},
    }


class _FakeDesigner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self._last_usage = None

    def generate(self, spec: str, plan=None, constraints=None, in_context_rtls=None) -> str:
        self.calls.append(("generate", spec))
        self._last_usage = {
            "model": "gpt-4o-mini",
            "prompt_tokens": 11,
            "completion_tokens": 7,
        }
        return "module top(input a, output y); assign y = 1'b0; endmodule"

    def refine(self, rtl: str, feedback: str, cex_hint=None) -> str:
        self.calls.append(("refine", feedback))
        self._last_usage = {
            "model": "gpt-4o-mini",
            "prompt_tokens": 13,
            "completion_tokens": 9,
        }
        return "module top(input a, output y); assign y = a; endmodule"


def test_single_agent_writes_revision_trace_and_token_usage(tmp_path: Path) -> None:
    from src.eval.external_baselines import safe_task_id
    from src.eval.single_agent_baseline import SingleAgentBaselineConfig, SingleAgentBaselineRunner

    designer = _FakeDesigner()
    verdicts = [
        {"passed": False, "pass_rate": 0.0, "failed_tests": ["y mismatch"], "error_msg": "mismatch"},
        {"passed": True, "pass_rate": 1.0, "failed_tests": [], "error_msg": None},
    ]

    def judge(rtl: str, spec: RTLSpec, task_dir: Path, step: int) -> dict:
        verdict = dict(verdicts[step])
        verdict["trace_report"] = {
            "passed": verdict["passed"],
            "pass_rate": verdict["pass_rate"],
            "risk_vector": {"combinational": 1.0},
        }
        return verdict

    report = SingleAgentBaselineRunner(
        SingleAgentBaselineConfig(
            source_root=tmp_path / "source",
            max_repair_rounds=1,
            model="gpt-4o-mini",
        ),
        designer_factory=lambda _cfg: designer,
        judge=judge,
    ).run([_spec()])

    task_dir = tmp_path / "source" / safe_task_id("prob/simple")
    assert report["n_specs"] == 1
    assert report["completed"] == 1
    assert (task_dir / "intermediate_cand0_step0.sv").exists()
    assert (task_dir / "intermediate_cand0_step1.sv").exists()
    assert (task_dir / "rtl_cand0.sv").read_text().count("assign y = a") == 1
    usage = json.loads((task_dir / "token_usage.json").read_text())
    assert usage["by_model"]["gpt-4o-mini"]["prompt"] == 24
    assert usage["by_model"]["gpt-4o-mini"]["completion"] == 16
    assert usage["by_model"]["gpt-4o-mini"]["calls"] == 2
    manifest = json.loads((task_dir / "single_agent_manifest.json").read_text())
    assert [step["action"] for step in manifest["steps"]] == ["generate", "refine"]
    assert designer.calls[1][0] == "refine"
    assert "y mismatch" in designer.calls[1][1]


def test_single_agent_uses_provider_resolved_config(monkeypatch, tmp_path: Path) -> None:
    from src.eval.single_agent_baseline import SingleAgentBaselineConfig
    from src.utils.llm_provider import resolve_provider_config

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    cfg = resolve_provider_config(
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        base_url_env="OPENAI_BASE_URL",
    )
    single_cfg = SingleAgentBaselineConfig(source_root=tmp_path, model=cfg.model)

    assert cfg.api_key == "sk-test"
    assert cfg.base_url == "https://api.openai.com/v1"
    assert single_cfg.model == "gpt-4o-mini"


def test_single_agent_stops_before_refine_on_official_infra(tmp_path: Path) -> None:
    from src.eval.single_agent_baseline import (
        OfficialJudgeInfrastructureError,
        SingleAgentBaselineConfig,
        SingleAgentBaselineRunner,
    )

    designer = _FakeDesigner()

    with pytest.raises(OfficialJudgeInfrastructureError, match="cvdp_harness_timeout"):
        SingleAgentBaselineRunner(
            SingleAgentBaselineConfig(
                source_root=tmp_path / "source",
                max_repair_rounds=1,
                model="gpt-4o-mini",
            ),
            designer_factory=lambda _cfg: designer,
            judge=lambda *args: {
                "passed": False,
                "infra_failure_reason": "cvdp_harness_timeout",
            },
        ).run([_spec()])

    assert [call[0] for call in designer.calls] == ["generate"]
