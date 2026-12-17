from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict

from src.eval.external_baselines import (
    ExternalBaselineConfig,
    safe_task_id,
    _official_verdict,
)
from src.types import RTLSpec
from src.utils.llm_provider import resolve_provider_config
from src.workers.designer import DesignerAgent


@dataclass(frozen=True)
class SingleAgentBaselineConfig:
    source_root: Path
    model: str
    max_repair_rounds: int = 3
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.2
    max_tokens: int = 32768
    official_simulator: str = "verilator"
    official_timeout_sec: int = 120


DesignerFactory = Callable[[SingleAgentBaselineConfig], Any]
StepJudge = Callable[[str, RTLSpec, Path, int], Dict[str, Any]]


class OfficialJudgeInfrastructureError(RuntimeError):
    pass


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _default_designer_factory(cfg: SingleAgentBaselineConfig) -> DesignerAgent:
    llm = resolve_provider_config(
        model=cfg.model,
        api_key_env=cfg.api_key_env,
        base_url_env=cfg.base_url_env,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
    )
    return DesignerAgent(
        model=llm.model,
        base_url=llm.base_url,
        api_key=llm.api_key,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )


def _spec_prompt(spec: RTLSpec) -> str:
    parts = [
        str(spec.get("description") or ""),
        "Required module signature:",
        str(spec.get("module_signature") or ""),
    ]
    return "\n\n".join(p for p in parts if p)


def _verdict_feedback(verdict: dict[str, Any]) -> str:
    trace = verdict.get("trace_report") if isinstance(verdict.get("trace_report"), dict) else {}
    chunks = [
        "The RTL failed the official/golden check. Repair the same module without changing the interface.",
        f"pass_rate={verdict.get('pass_rate', 0.0)}",
    ]
    failed = verdict.get("failed_tests") or trace.get("failed_tests") or []
    if failed:
        chunks.append("failed_tests:\n" + "\n".join(f"- {x}" for x in failed[:12]))
    err = verdict.get("error_msg") or verdict.get("log")
    if err:
        chunks.append("error/log:\n" + str(err)[:6000])
    risk = trace.get("risk_vector") or trace.get("observed_risk")
    if risk:
        chunks.append(f"observed semantic risk: {json.dumps(risk, ensure_ascii=False, default=str)}")
    return "\n\n".join(chunks)


class SingleAgentBaselineRunner:
    method_name = "single-agent-eda"

    def __init__(
        self,
        config: SingleAgentBaselineConfig,
        *,
        designer_factory: DesignerFactory | None = None,
        judge: StepJudge | None = None,
    ) -> None:
        self.config = config
        self.designer_factory = designer_factory or _default_designer_factory
        self.judge = judge

    def run(self, specs: list[RTLSpec]) -> dict[str, Any]:
        self.config.source_root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rows = [self._run_one(spec) for spec in specs]
        report = {
            "method": self.method_name,
            "source_root": str(self.config.source_root),
            "n_specs": len(specs),
            "completed": sum(1 for row in rows if row.get("status") == "complete"),
            "wall_time_sec": time.time() - t0,
            "per_spec": rows,
        }
        _write_json(self.config.source_root / "single_agent_report.json", report)
        return report

    def _run_one(self, spec: RTLSpec) -> dict[str, Any]:
        task_dir = self.config.source_root / safe_task_id(spec["task_id"])
        task_dir.mkdir(parents=True, exist_ok=True)
        _write_json(task_dir / "spec.json", dict(spec))
        if spec.get("testbench"):
            (task_dir / "testbench.sv").write_text(str(spec["testbench"]), encoding="utf-8")
        if spec.get("reference_rtl"):
            (task_dir / "reference.sv").write_text(str(spec["reference_rtl"]), encoding="utf-8")

        designer = self.designer_factory(self.config)
        usage: dict[str, dict[str, int]] = {}
        steps: list[dict[str, Any]] = []
        if hasattr(designer, "_last_usage"):
            designer._last_usage = None
        rtl = designer.generate(self._initial_prompt(spec))
        self._absorb_usage(usage, getattr(designer, "_last_usage", None))

        max_steps = max(0, int(self.config.max_repair_rounds)) + 1
        final_verdict: dict[str, Any] = {}
        for step in range(max_steps):
            action = "generate" if step == 0 else "refine"
            (task_dir / f"intermediate_cand0_step{step}.sv").write_text(rtl, encoding="utf-8")
            verdict = self._judge_step(rtl, spec, task_dir, step)
            final_verdict = verdict
            _write_json(task_dir / f"single_agent_verdict_step{step}.json", verdict)
            infra_reason = verdict.get("infra_failure_reason")
            if verdict.get("infra_failure") or infra_reason:
                _write_json(task_dir / "token_usage.json", {"by_model": usage})
                _write_json(task_dir / "generation_status.json", {
                    "mode": "native_method",
                    "method": self.method_name,
                    "model": self.config.model,
                    "task_id": spec["task_id"],
                    "status": "incomplete_infra",
                })
                _write_json(task_dir / "single_agent_manifest.json", {
                    "schema": "single_agent_eda_v1",
                    "method": self.method_name,
                    "model": self.config.model,
                    "task_id": spec["task_id"],
                    "status": "incomplete_infra",
                    "infra_failure_reason": infra_reason or "unknown",
                    "steps": steps,
                })
                raise OfficialJudgeInfrastructureError(str(infra_reason or "official_judge_infra"))
            steps.append({
                "step": step,
                "action": action,
                "passed": bool(verdict.get("passed")) or float(verdict.get("pass_rate", 0.0) or 0.0) >= 1.0,
                "pass_rate": float(verdict.get("pass_rate", 0.0) or 0.0),
                "feedback": self._feedback_prompt(verdict),
            })
            if steps[-1]["passed"] or step == max_steps - 1:
                break
            if hasattr(designer, "_last_usage"):
                designer._last_usage = None
            rtl = designer.refine(rtl, self._feedback_prompt(verdict))
            self._absorb_usage(usage, getattr(designer, "_last_usage", None))

        (task_dir / "rtl_cand0.sv").write_text(rtl, encoding="utf-8")
        _write_json(task_dir / "token_usage.json", {"by_model": usage})
        _write_json(task_dir / "generation_status.json", {
            "mode": "native_method",
            "method": self.method_name,
            "model": self.config.model,
            "task_id": spec["task_id"],
            "status": "complete",
        })
        _write_json(task_dir / "single_agent_manifest.json", {
            "schema": "single_agent_eda_v1",
            "method": self.method_name,
            "model": self.config.model,
            "task_id": spec["task_id"],
            "steps": steps,
            "final_pass_rate": float(final_verdict.get("pass_rate", 0.0) or 0.0),
        })
        return {
            "task_id": spec["task_id"],
            "status": "complete",
            "passed": bool(final_verdict.get("passed")) or float(final_verdict.get("pass_rate", 0.0) or 0.0) >= 1.0,
            "steps": len(steps),
        }

    def _initial_prompt(self, spec: RTLSpec) -> str:
        return _spec_prompt(spec)

    def _feedback_prompt(self, verdict: dict[str, Any]) -> str:
        return _verdict_feedback(verdict)

    def _judge_step(self, rtl: str, spec: RTLSpec, task_dir: Path, step: int) -> dict[str, Any]:
        if self.judge is not None:
            return self.judge(rtl, spec, task_dir, step)
        cfg = ExternalBaselineConfig(
            method="single-agent-eda-step",
            source_root=self.config.source_root,
            artifacts_dir=task_dir,
            official_simulator=self.config.official_simulator,
            official_timeout_sec=self.config.official_timeout_sec,
        )
        return _official_verdict(rtl, spec, task_dir, step, cfg) or {
            "passed": False,
            "pass_rate": 0.0,
            "error_msg": "official judge unavailable",
        }

    @staticmethod
    def _absorb_usage(bucket: dict[str, dict[str, int]], usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        model = str(usage.get("model") or "unknown")
        row = bucket.setdefault(model, {"prompt": 0, "completion": 0, "calls": 0})
        row["prompt"] += int(usage.get("prompt_tokens", usage.get("prompt", 0)) or 0)
        row["completion"] += int(usage.get("completion_tokens", usage.get("completion", 0)) or 0)
        row["calls"] += 1
