"""External baseline artifact evaluator.

This module keeps third-party baseline code read-only: adapters deposit RTL
artifacts into a RTLStrategist-shaped task directory, then this evaluator runs
the same official judge surface and metrics schema used by our method.
"""
from __future__ import annotations

import json
import re
import time
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from src.eval.official_aux import (
    VerificationVerdict,
    build_official_trace_report,
    run_cvdp_harness,
)
from src.eval.reference_delta import build_reference_delta_diagnosis, official_repair_improved
from src.eval.runner import (
    SpecResult,
    _attach_sim_infra_failure,
    _build_summary,
    _cvdp_harness_ready,
    _candidate_token_total,
    _official_sim_with_sv_fallback,
    _official_tb_is_runnable_or_scored,
    _prepend_reference_for_refmodule_tb,
)
from src.types import RTLSpec
from src.utils.pricing import cost_usd as _cost_usd


def _compute_sea_report(root: Path) -> dict[str, Any]:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "compute_sea.py"
    spec = importlib.util.spec_from_file_location("_rtlstrategist_compute_sea", script_path)
    if spec is None or spec.loader is None:
        return {"summary": {}}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_sea_report(root)


@dataclass(frozen=True)
class ExternalBaselineConfig:
    method: str
    source_root: Path
    artifacts_dir: Path
    output_path: Optional[Path] = None
    pass_k: tuple[int, ...] = (1,)
    official_simulator: str = "verilator"
    official_timeout_sec: int = 120
    reuse_existing: bool = True
    expected_n_specs: int | None = None


_SAFE_TASK_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_REFMODULE_DECL = re.compile(r"(\bmodule\s+)RefModule(\s*[\(#;])")
_MODULE_DECL = re.compile(r"(\bmodule\s+)([A-Za-z_][A-Za-z0-9_$]*)(\s*[\(#;])")
def safe_task_id(task_id: str) -> str:
    return _SAFE_TASK_CHARS.sub("_", str(task_id or ""))[:120] or "task"


def _reference_candidate_rtl(
    reference_rtl: str,
    testbench: str,
    expected_module: str | None = None,
) -> str:
    if "TopModule" in testbench and _REFMODULE_DECL.search(reference_rtl):
        return _REFMODULE_DECL.sub(r"\1TopModule\2", reference_rtl, count=1)
    modules = list(_MODULE_DECL.finditer(reference_rtl))
    if (
        expected_module
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", expected_module)
        and len(modules) == 1
        and modules[0].group(2) != expected_module
    ):
        return _MODULE_DECL.sub(
            lambda match: f"{match.group(1)}{expected_module}{match.group(3)}",
            reference_rtl,
            count=1,
        )
    return reference_rtl


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _normalise_token_usage(source_dir: Path) -> dict[str, Any]:
    usage = {}
    for name in ("token_usage.json", "tokens.json", "usage.json"):
        path = source_dir / name
        if path.exists():
            usage = _read_json(path)
            break
    if not usage:
        return {}
    by_model = usage.get("by_model") or usage.get("worker_by_model")
    if isinstance(by_model, dict):
        out: dict[str, dict[str, int]] = {}
        for model, mv in by_model.items():
            if not isinstance(mv, dict):
                continue
            out[str(model)] = {
                "prompt": int(mv.get("prompt", mv.get("prompt_tokens", 0)) or 0),
                "completion": int(mv.get("completion", mv.get("completion_tokens", 0)) or 0),
                "calls": int(mv.get("calls", 0) or 0),
            }
        return {"by_model": out}
    model = str(usage.get("model") or "unknown")
    prompt = int(usage.get("prompt", usage.get("prompt_tokens", 0)) or 0)
    completion = int(usage.get("completion", usage.get("completion_tokens", 0)) or 0)
    calls = int(usage.get("calls", 1 if prompt or completion else 0) or 0)
    return {"by_model": {model: {"prompt": prompt, "completion": completion, "calls": calls}}}


def _forbidden_cvdp_fallback(spec: RTLSpec, source_dir: Path, method: str) -> str | None:
    if (spec.get("metadata") or {}).get("benchmark") != "cvdp":
        return None
    usage = _read_json(source_dir / "token_usage.json")
    mode = str(usage.get("cvdp_mode") or "")
    if mode.startswith("prompt_only"):
        return mode
    generation_status = _read_json(source_dir / "generation_status.json")
    mode = str(generation_status.get("mode") or generation_status.get("generation_mode") or "")
    allowed_modes = {"native_method"}
    if method == "autoverifix":
        allowed_modes.add("method_preserving_reimplementation")
    if mode not in allowed_modes:
        return mode or "missing_native_method_provenance"
    return None


def _token_totals(token_usage: dict[str, Any]) -> dict[str, Any]:
    by_model = token_usage.get("by_model") or {}
    prompt = sum(int(v.get("prompt", 0) or 0) for v in by_model.values())
    completion = sum(int(v.get("completion", 0) or 0) for v in by_model.values())
    cost = sum(_cost_usd(int(v.get("prompt", 0) or 0), int(v.get("completion", 0) or 0), m)
               for m, v in by_model.items())
    return {"prompt": prompt, "completion": completion, "total": prompt + completion, "cost_usd": cost}


def _candidate_paths(source_dir: Path, cand_index: int) -> tuple[Path | None, list[Path]]:
    intermediates = sorted(
        source_dir.glob(f"intermediate_cand{cand_index}_step*.sv"),
        key=lambda p: p.name,
    )
    rtl = source_dir / f"rtl_cand{cand_index}.sv"
    if rtl.exists():
        return rtl, intermediates
    if intermediates:
        return intermediates[-1], intermediates[:-1]
    return None, []


def _write_external_repair_deltas(
    *,
    task_dir: Path,
    spec: RTLSpec,
    intermediate_paths: list[Path],
    final_rtl_path: Path,
    verdict: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    sequence = [*intermediate_paths, final_rtl_path]
    deduped: list[Path] = []
    seen: set[str] = set()
    for path in sequence:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            text = ""
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(path)
    if len(deduped) < 2:
        return []
    trace_path = task_dir / "trace_report_cand0.json"
    trace = _read_json(trace_path) if trace_path.exists() else {}
    reference_rtl = str(spec.get("reference_rtl") or "")
    deltas: list[dict[str, Any]] = []
    for idx, (before, after) in enumerate(zip(deduped, deduped[1:])):
        after_rtl = after.read_text(encoding="utf-8", errors="ignore")
        diagnosis = build_reference_delta_diagnosis(after_rtl, reference_rtl, trace)
        accepted, reason = official_repair_improved({}, verdict or {})
        if idx < len(deduped) - 2:
            accepted = False
            reason = "superseded_by_later_external_revision"
        delta = {
            "schema": "external_baseline_repair_delta_v1",
            "source": "external_baseline_intermediate_sequence",
            "repair_round": idx + 1,
            "before_rtl": str(before),
            "after_rtl": str(after),
            "trace_report": str(trace_path) if trace_path.exists() else None,
            "official_verdict": verdict or {},
            "reference_delta_diagnosis": diagnosis,
            "accepted": bool(accepted),
            "acceptance_reason": reason,
        }
        path = task_dir / f"repair_delta_cand0_repair{idx}.json"
        _write_json(path, delta)
        delta["repair_delta_path"] = str(path)
        deltas.append(delta)
    return deltas


def _copy_task_inputs(spec: RTLSpec, task_dir: Path) -> None:
    _write_json(task_dir / "spec.json", dict(spec))
    if spec.get("testbench"):
        (task_dir / "testbench.sv").write_text(str(spec["testbench"]), encoding="utf-8")
        (task_dir / "official_tb.original.sv").write_text(str(spec["testbench"]), encoding="utf-8")
    if spec.get("reference_rtl"):
        (task_dir / "reference.sv").write_text(str(spec["reference_rtl"]), encoding="utf-8")


def _cached_spec_result(
    spec: RTLSpec,
    task_dir: Path,
    cfg: ExternalBaselineConfig,
) -> SpecResult | None:
    if not cfg.reuse_existing:
        return None
    result_path = task_dir / "result.json"
    rtl_path = task_dir / "rtl_cand0.sv"
    if not (result_path.exists() and rtl_path.exists()):
        return None
    if not list(task_dir.glob("official_verdict_cand*.json")):
        return None
    data = _read_json(result_path)
    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        return None
    sr = SpecResult(task_id=str(data.get("task_id") or spec["task_id"]))
    sr.intrinsic_difficulty = (spec.get("metadata") or {}).get("difficulty")
    pass_at_k = data.get("pass_at_k") if isinstance(data.get("pass_at_k"), dict) else {}
    for k in cfg.pass_k:
        sr.pass_at_k[k] = bool(pass_at_k.get(str(k), pass_at_k.get(k, False)))
    sr.eval_status = str(data.get("eval_status") or ("pass" if any(sr.pass_at_k.values()) else "rtl_fail"))
    sr.candidates = candidates
    return sr


def _official_verdict(
    rtl: str,
    spec: RTLSpec,
    task_dir: Path,
    cand_index: int,
    cfg: ExternalBaselineConfig,
) -> dict[str, Any] | None:
    meta = spec.get("metadata") or {}
    if _cvdp_harness_ready(meta):
        verdict = run_cvdp_harness(
            rtl,
            meta,
            task_dir,
            timeout_sec=int(cfg.official_timeout_sec),
        )
    else:
        testbench = str(spec.get("testbench") or "")
        if not _official_tb_is_runnable_or_scored(testbench):
            return None
        official_rtl = _prepend_reference_for_refmodule_tb(
            rtl,
            testbench,
            spec.get("reference_rtl"),
        )
        sim_res, sim_meta = _official_sim_with_sv_fallback(
            official_rtl,
            testbench,
            spec.get("reference_rtl"),
            str(cfg.official_simulator),
            int(cfg.official_timeout_sec),
        )
        verdict = VerificationVerdict.from_sim_result(sim_res).to_dict()
        verdict.update(sim_meta)
        _attach_sim_infra_failure(
            verdict,
            verdict.get("simulator") or str(cfg.official_simulator),
            sim_res,
        )
        candidate_infra_reason = str(verdict.get("infra_failure_reason") or "")
        if (
            (
                candidate_infra_reason.endswith("_timeout")
                or candidate_infra_reason == "verilator_crash"
            )
            and spec.get("reference_rtl")
        ):
            reference_candidate = _reference_candidate_rtl(
                str(spec["reference_rtl"]),
                testbench,
                expected_module=str(meta.get("top_module") or "") or None,
            )
            reference_official_rtl = _prepend_reference_for_refmodule_tb(
                reference_candidate,
                testbench,
                spec.get("reference_rtl"),
            )
            reference_res, reference_meta = _official_sim_with_sv_fallback(
                reference_official_rtl,
                testbench,
                spec.get("reference_rtl"),
                str(cfg.official_simulator),
                int(cfg.official_timeout_sec),
            )
            reference_verdict = VerificationVerdict.from_sim_result(reference_res).to_dict()
            reference_verdict.update(reference_meta)
            _attach_sim_infra_failure(
                reference_verdict,
                reference_verdict.get("simulator") or str(cfg.official_simulator),
                reference_res,
            )
            verdict["reference_control"] = reference_verdict
            if (
                float(reference_verdict.get("pass_rate", 0.0) or 0.0) >= 1.0
                and not reference_verdict.get("infra_failure")
            ):
                verdict.pop("infra_failure", None)
                verdict.pop("infra_failure_reason", None)
                verdict["candidate_induced_sim_failure"] = candidate_infra_reason
                if candidate_infra_reason.endswith("_timeout"):
                    verdict["candidate_induced_timeout"] = True
    trace = build_official_trace_report(rtl, verdict)
    official_path = task_dir / f"official_verdict_cand{cand_index}.json"
    trace_path = task_dir / f"trace_report_cand{cand_index}.json"
    log_path = task_dir / f"official_log_cand{cand_index}.txt"
    verdict["verdict_path"] = str(official_path)
    verdict["trace_report_path"] = str(trace_path)
    verdict["log_path"] = str(log_path)
    _write_json(official_path, verdict)
    _write_json(trace_path, trace)
    log_path.write_text(str(verdict.get("log") or verdict.get("error_msg") or ""), encoding="utf-8")
    return verdict


def _spec_from_external_artifacts(
    spec: RTLSpec,
    cfg: ExternalBaselineConfig,
) -> SpecResult:
    sr = SpecResult(task_id=spec["task_id"])
    sr.intrinsic_difficulty = (spec.get("metadata") or {}).get("difficulty")
    source_dir = cfg.source_root / safe_task_id(spec["task_id"])
    task_dir = cfg.artifacts_dir / safe_task_id(spec["task_id"])
    task_dir.mkdir(parents=True, exist_ok=True)
    cached = _cached_spec_result(spec, task_dir, cfg)
    if cached is not None:
        return cached
    _copy_task_inputs(spec, task_dir)
    token_usage = _normalise_token_usage(source_dir)
    rtl_path, intermediate_paths = _candidate_paths(source_dir, 0)
    generation_status = _read_json(source_dir / "generation_status.json")
    forbidden_mode = _forbidden_cvdp_fallback(spec, source_dir, cfg.method)
    if forbidden_mode:
        generation_status = {
            "status": "forbidden_fallback",
            "mode": forbidden_mode,
            "detail": "CVDP evaluation requires the method's native generation path",
        }
        sr.candidates.append({
            "candidate_shortfall": True,
            "forbidden_fallback": True,
            "error": generation_status["detail"],
            "generation_status": generation_status,
            "reward": {"syntax": 0.0, "sim": 0.0, "synth": 0.0, "formal": 0.0, "total": 0.0},
            "token_usage": token_usage,
            "original_candidate_index": 0,
        })
    elif rtl_path is None:
        shortfall_error = f"missing external RTL under {source_dir}"
        if generation_status:
            shortfall_error = str(generation_status.get("detail") or generation_status.get("status") or shortfall_error)
        sr.candidates.append({
            "candidate_shortfall": True,
            "error": shortfall_error,
            "generation_status": generation_status or None,
            "reward": {"syntax": 0.0, "sim": 0.0, "synth": 0.0, "formal": 0.0, "total": 0.0},
            "token_usage": token_usage,
            "original_candidate_index": 0,
        })
    else:
        rtl = rtl_path.read_text(encoding="utf-8", errors="ignore")
        copied_rtl = task_dir / "rtl_cand0.sv"
        copied_rtl.write_text(rtl, encoding="utf-8")
        for i, src_path in enumerate(intermediate_paths):
            (task_dir / f"intermediate_cand0_step{i}.sv").write_text(
                src_path.read_text(encoding="utf-8", errors="ignore"),
                encoding="utf-8",
            )
        verdict = _official_verdict(rtl, spec, task_dir, 0, cfg)
        repair_deltas = _write_external_repair_deltas(
            task_dir=task_dir,
            spec=spec,
            intermediate_paths=[task_dir / p.name for p in intermediate_paths],
            final_rtl_path=copied_rtl,
            verdict=verdict,
        )
        pass_rate = float((verdict or {}).get("pass_rate", 0.0) or 0.0)
        reward = {
            "syntax": 0.0 if (verdict or {}).get("error_msg") else 1.0,
            "sim": pass_rate,
            "synth": 0.0,
            "formal": 0.0,
            "cost_penalty": 0.0,
            "complexity_bonus": 0.0,
            "total": pass_rate,
        }
        sr.candidates.append({
            "success": pass_rate >= 1.0,
            "rtl_preview": rtl[:200],
            "reward": reward,
            "error": (verdict or {}).get("error_msg"),
            "wall_time_sec": 0.0,
            "trace_summary": {"total_calls": 1 if verdict else 0, "tool_calls": {"official": 1 if verdict else 0}},
            "token_usage": token_usage,
            "rtl_artifact": str(copied_rtl),
            "official_verdict": verdict,
            "repair_deltas": [
                str(d["repair_delta_path"])
                for d in repair_deltas
                if d.get("repair_delta_path")
            ],
            "original_candidate_index": 0,
            "selected": True,
        })
    successes = [float((c.get("reward") or {}).get("sim", 0.0) or 0.0) >= 1.0 for c in sr.candidates]
    for k in cfg.pass_k:
        sr.pass_at_k[k] = any(successes[:k])
    if any(successes):
        sr.eval_status = "pass"
    elif any((c.get("official_verdict") or {}).get("infra_failure") for c in sr.candidates):
        sr.eval_status = "incomplete_infra"
    elif any(c.get("candidate_shortfall") for c in sr.candidates):
        sr.eval_status = "incomplete_generation"
    else:
        sr.eval_status = "rtl_fail"
    receipt = _read_json(source_dir / "public_execution.json")
    if receipt and sr.candidates and sr.candidates[0].get("selected"):
        if set(receipt) != {"events", "revision_opportunities"}:
            raise ValueError(f"invalid public execution receipt for {sr.task_id}")
        sr.candidates[0]["public_execution"] = receipt
    result = {
        "task_id": sr.task_id,
        "method": cfg.method,
        "model_token_usage": {
            "raw_model_tokens": _candidate_token_total({"token_usage": token_usage}),
        },
        "pass_at_k": {str(k): bool(v) for k, v in sr.pass_at_k.items()},
        "eval_status": sr.eval_status,
        "candidates": sr.candidates,
    }
    _write_json(task_dir / "result.json", result)
    manifest = {
        "schema": "external_baseline_artifacts_v1",
        "method": cfg.method,
        "source_dir": str(source_dir),
        "candidate_count": len([c for c in sr.candidates if not c.get("candidate_shortfall")]),
        "candidate_artifacts": [{
            "original_candidate_index": 0,
            "rtl": str(task_dir / "rtl_cand0.sv") if (task_dir / "rtl_cand0.sv").exists() else None,
            "official_verdict": str(task_dir / "official_verdict_cand0.json")
            if (task_dir / "official_verdict_cand0.json").exists() else None,
            "trace_report": str(task_dir / "trace_report_cand0.json")
            if (task_dir / "trace_report_cand0.json").exists() else None,
            "repair_deltas": [
                str(p)
                for p in sorted(task_dir.glob("repair_delta_cand0_repair*.json"))
            ],
            "selected": bool(sr.candidates and sr.candidates[0].get("selected")),
        }],
    }
    _write_json(task_dir / "training_artifacts_manifest.json", manifest)
    return sr


def evaluate_external_baseline(specs: list[RTLSpec], cfg: ExternalBaselineConfig) -> dict[str, Any]:
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per_spec = [_spec_from_external_artifacts(spec, cfg) for spec in specs]
    agg = {}
    for k in cfg.pass_k:
        hits = sum(1 for s in per_spec if s.pass_at_k.get(k, False))
        agg[k] = hits / len(per_spec) if per_spec else 0.0
    by_model: dict[str, dict[str, int]] = {}
    for s in per_spec:
        for c in s.candidates:
            for model, mv in ((c.get("token_usage") or {}).get("by_model") or {}).items():
                bucket = by_model.setdefault(model, {"prompt": 0, "completion": 0, "calls": 0})
                bucket["prompt"] += int(mv.get("prompt", mv.get("prompt_tokens", 0)) or 0)
                bucket["completion"] += int(mv.get("completion", mv.get("completion_tokens", 0)) or 0)
                bucket["calls"] += int(mv.get("calls", 0) or 0)
    wall = time.time() - t0
    sea = _compute_sea_report(cfg.artifacts_dir)
    tokens = _token_totals({"by_model": by_model})
    report = {
        "method": cfg.method,
        "source_root": str(cfg.source_root),
        "artifacts_dir": str(cfg.artifacts_dir),
        "n_specs": len(specs),
        "expected_n_specs": cfg.expected_n_specs,
        "completion_coverage": (
            len(specs) / cfg.expected_n_specs
            if cfg.expected_n_specs
            else (1.0 if specs else 0.0)
        ),
        "valid_for_comparison": bool(per_spec)
        and (cfg.expected_n_specs is None or len(specs) == cfg.expected_n_specs)
        and all(s.eval_status in {"pass", "rtl_fail"} for s in per_spec),
        "pass_at_k": {str(k): v for k, v in agg.items()},
        "wall_time_sec": wall,
        "token_usage": {"worker_by_model": by_model},
        "tokens": tokens,
        "cost_usd": tokens["cost_usd"],
        "rtr": sea.get("summary", {}).get("rtr_avg"),
        "rdr": sea.get("summary", {}).get("rdr_avg"),
        "sea_report": sea,
        "summary": _build_summary(
            per_spec,
            agg,
            by_model,
            {"prompt": 0, "completion": 0, "calls": 0},
            {"prompt": 0, "completion": 0, "calls": 0},
            wall,
        ),
        "per_spec": [
            {
                "task_id": s.task_id,
                "pass_at_k": {str(k): v for k, v in s.pass_at_k.items()},
                "eval_status": s.eval_status,
                "intrinsic_difficulty": s.intrinsic_difficulty,
                "candidates": s.candidates,
            }
            for s in per_spec
        ],
    }
    if cfg.output_path is not None:
        cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(cfg.output_path, report)
    return report
