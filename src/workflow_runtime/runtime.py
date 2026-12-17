"""WorkflowRuntime: execute realized RTL workflow scripts in a guarded runtime."""
from __future__ import annotations

import math
import hashlib
import json
import os
import re
import signal
import threading
import time
from contextlib import nullcontext
from contextvars import ContextVar, copy_context
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

from src.types import RTLSpec, ToolCall, WorkflowResult
from src.eval.official_aux import format_contract_module_signature, parse_module_contract
from src.workers.designer import (
    _CANDIDATE_HTTP_DEADLINE,
    DesignerAgent,
    current_generation_seed,
    designer_adaptive_context,
    designer_generation_seed,
)
from src.workers.formal_verifier import FormalVerifierAgent
from src.workers.planner import DesignDecomposerAgent, DesignPlan, SubmoduleSpec
from src.workers.simulator import SimulatorAgent
from src.workers.sva_writer import SVAWriterAgent
from src.workers.synthesizer import SynthesizerAgent
from src.workers.waveform_localizer import LocalizationHint, WaveformLocalizerAgent
from src.workflow_runtime.sandbox import SandboxError, load_workflow
from src.workflow_runtime.policy import ActionGuard, ExecutionPolicy, PolicyDenied
from src.workflow_runtime.workspace import WorkspacePolicy, policy_from_env, workspace_scope
from src.utils.operation_ledger import OperationLedger
from src.eval.run_ledger import RunLedger


@dataclass
class LLMConfig:
    backend: Literal["openai", "vllm-local", "transformers"]
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.6
    max_tokens: int = 4096
    # Optional per-tier overrides — when set, WorkflowRuntime builds 3 sets
    # of LLM workers and routes by SpecBudget.complexity. Keys must be
    # {"SIMPLE","STANDARD","COMPLEX"}; missing keys fall back to `model`.
    tier_models: Optional[dict] = None
    tier_base_url: Optional[str] = None  # all tier models share base_url + key
    tier_api_key: Optional[str] = None


class BudgetExceeded(RuntimeError):
    """Raised when workflow exceeds per-spec call cap (BudgetPlanner)."""


class EarlyOfficialPass(RuntimeError):
    """Raised internally when a recorded complete RTL passes official-golden probe."""

    def __init__(self, rtl: str, verdict: dict | None = None) -> None:
        super().__init__("official_golden_pass")
        self.rtl = rtl
        self.verdict = verdict or {}


class _RecordingState:
    """Accumulates tool traces and intermediate RTL artifacts during workflow execution."""

    def __init__(
        self,
        max_calls: Optional[int] = None,
        event_callback: Optional[Callable[..., None]] = None,
        early_stop_probe: Optional[Callable[[str], dict | None]] = None,
    ) -> None:
        self.trace: list[ToolCall] = []
        self.intermediate_rtls: list[str] = []
        self.event_callback = event_callback
        self.early_stop_probe = early_stop_probe
        self.token_usage: dict = {
            "prompt": 0,
            "completion": 0,
            "by_model": {},  # model -> {"prompt": int, "completion": int, "calls": int}
            "unknown_usage_calls": 0,
        }
        self.call_count: int = 0
        self.llm_call_counts: dict[tuple[str, str], int] = {}
        self.max_calls: Optional[int] = max_calls
        # Lazy-formal gate: None = no sim yet (don't gate), True/False = last sim outcome
        self.last_sim_pass: Optional[bool] = None
        self.last_sim_rtl: Optional[str] = None
        # Counters for reporting (surfaced in trace_summary)
        self.lazy_skipped: dict = {"sva": 0, "formal": 0}
        self.cfa_initial_rtl: dict | None = None
        self.best_sim_rtl: Optional[str] = None
        self.best_sim_pass_rate: float = -1.0
        self.best_sim_compiled: bool = False

    def absorb_usage(self, usage: Optional[dict]) -> None:
        """Accumulate one LLM call's usage into state.token_usage."""
        if not usage:
            self.token_usage["unknown_usage_calls"] += 1
            return
        p = int(usage.get("prompt_tokens", 0) or 0)
        c = int(usage.get("completion_tokens", 0) or 0)
        if usage.get("calls") == 0 and p == 0 and c == 0:
            return
        self.token_usage["prompt"] += p
        self.token_usage["completion"] += c
        m = usage.get("model") or "?"
        bm = self.token_usage["by_model"].setdefault(
            m, {"prompt": 0, "completion": 0, "calls": 0}
        )
        calls = max(1, int(usage.get("calls", 1) or 1))
        bm["prompt"] += p
        bm["completion"] += c
        bm["calls"] += calls

    def bump(self) -> None:
        """Increment per-spec tool-call counter; raise if over cap."""
        self.call_count += 1
        if self.max_calls is not None and self.call_count > self.max_calls:
            if self.event_callback is not None:
                try:
                    self.event_callback(
                        "budget_denied", call_count=self.call_count,
                        max_calls=self.max_calls,
                    )
                except Exception:
                    pass
            raise BudgetExceeded(
                f"workflow exceeded max_calls={self.max_calls} "
                f"(count={self.call_count})"
            )

    def next_llm_ordinal(self, role: str, method: str) -> int:
        key = (role, method)
        ordinal = self.llm_call_counts.get(key, 0)
        self.llm_call_counts[key] = ordinal + 1
        return ordinal

    def record_tool(self, tool: str, inputs: dict, ok: bool, log: str) -> None:
        self.trace.append(
            ToolCall(
                tool=tool,  # type: ignore[arg-type]
                inputs=inputs,
                stdout=log,
                stderr="",
                return_code=0 if ok else 1,
                duration_sec=0.0,
            )
        )

    def rtl_observation_position(self, rtl: str) -> dict[str, int]:
        last = len(self.intermediate_rtls) - 1
        source_step = next(
            (index for index in range(last, -1, -1) if self.intermediate_rtls[index] == rtl),
            -1,
        )
        return {"rtl_step": source_step, "observed_after_step": last}

    def sim_failed_for(self, rtl: str = "") -> bool:
        current = rtl or (self.intermediate_rtls[-1] if self.intermediate_rtls else self.last_sim_rtl)
        return self.last_sim_pass is False and self.last_sim_rtl == current

    def record_rtl(self, rtl: str) -> None:
        self.intermediate_rtls.append(rtl)
        if self.event_callback is not None:
            try:
                self.event_callback(
                    "rtl_recorded",
                    step=len(self.intermediate_rtls) - 1,
                    rtl_len=len(rtl or ""),
                    rtl_sha256=hashlib.sha256(rtl.encode("utf-8")).hexdigest(),
                )
            except Exception:
                pass
        if self.early_stop_probe is not None:
            verdict = self.early_stop_probe(rtl)
            if verdict and bool(verdict.get("passed")):
                raise EarlyOfficialPass(rtl, verdict)


# Two naming conventions cover both VerilogEval-v2 (top_module/reference_module)
# and Veri-Sure v2-ext (TopModule/RefModule). Match anywhere in a Verilog file
# (instances are typically at the end of the TB module body).
class _StubSVAWriter:
    """No-op replacement for SVAWriterAgent — see WorkflowRuntime docstring.

    Returns an empty assertion string and records a stub call with zero model usage.
    """
    _last_usage: dict | None = None

    def write(self, spec, rtl: str = "", **kwargs) -> str:
        return ""

    def from_spec(self, spec_text: str, module_signature: str = "",
                  n_properties: int = 5, **kwargs) -> list[str]:
        return []

    def __getattr__(self, name: str):
        # any other method also returns empty/None — keep workflows running
        def _no_op(*_a, **_k): return ""
        return _no_op


class _StubDesignDecomposer:
    """No-op replacement for DesignDecomposerAgent. Returns a trivial plan."""
    _last_usage: dict | None = None

    def plan(self, spec, **kwargs):
        return {"steps": [{"goal": "implement", "worker": "designer"}]}

    def decompose(self, spec, **kwargs):
        # Honor the DesignPlan contract (workflows access plan.submodules).
        # Returning empty submodules lets the workflow fall back cleanly to direct generation.
        return DesignPlan(submodules=[], integration_strategy="")

    def __getattr__(self, name: str):
        def _no_op(*_a, **_k): return None
        return _no_op


_StubPlanner = _StubDesignDecomposer


_GEN_INST_RE = re.compile(r"\b(?:TopModule|top_module)\s+(\w+)\s*[\(\#]")
_REF_INST_RE = re.compile(r"\b(?:RefModule|reference_module)\s+(\w+)\s*[\(\#]")


def _cfa_worker_seed(spec: RTLSpec) -> int | None:
    metadata = spec.get("metadata") or {}
    original_task_id = str(metadata.get("grpo_cfa_original_task_id") or "")
    if original_task_id and "grpo_cfa_repeat_index" in metadata:
        identity = original_task_id
        repeat_index = int(metadata.get("grpo_cfa_repeat_index", 0) or 0)
        seed_material = f"{identity}\nrepeat={repeat_index}"
    elif "eval_seed" in metadata:
        identity = str(spec.get("task_id") or "")
        seed_material = (
            f"eval_seed={int(metadata['eval_seed'])}\n"
            f"task={identity}\n"
            f"candidate={int(metadata.get('eval_candidate_index', 0) or 0)}\n"
            f"replan={int(metadata.get('eval_replan_round', 0) or 0)}"
        )
    else:
        return None
    digest = hashlib.sha256(
        seed_material.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _worker_call_seed(base_seed: int | None, role: str, method: str, ordinal: int) -> int | None:
    if base_seed is None:
        return None
    digest = hashlib.sha256(
        f"{base_seed}\n{role}\n{method}\n{ordinal}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


_CFA_FIXED_INITIAL_RTL_FIELDS = frozenset({
    "strategy.use_synthesis",
    "strategy.use_formal",
    "strategy.use_localizer",
    "strategy.max_refine_rounds",
})


def _cfa_initial_rtl_policy(spec: RTLSpec) -> tuple[str, Path, dict] | None:
    if os.getenv("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL", "0") != "1":
        return None
    metadata = spec.get("metadata") or {}
    original_task_id = str(metadata.get("grpo_cfa_original_task_id") or "")
    variant = str(metadata.get("grpo_cfa_variant") or "")
    if not original_task_id or "grpo_cfa_repeat_index" not in metadata:
        return None
    if variant == "__baseline__":
        policy = "baseline"
    elif variant in _CFA_FIXED_INITIAL_RTL_FIELDS:
        policy = "candidate"
    else:
        return None
    cache_root = os.getenv("RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR", "").strip()
    if not cache_root:
        raise RuntimeError(
            "RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL=1 requires RTLSTRATEGIST_CFA_INITIAL_RTL_CACHE_DIR"
        )
    worker_model = os.getenv("RTLSTRATEGIST_CFA_WORKER_MODEL", "").strip()
    worker_config_sha256 = os.getenv("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256", "").strip().lower()
    if not worker_model:
        raise RuntimeError("RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL=1 requires RTLSTRATEGIST_CFA_WORKER_MODEL")
    if len(worker_config_sha256) != 64:
        raise RuntimeError(
            "RTLSTRATEGIST_CFA_MATCHED_INITIAL_RTL=1 requires RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256"
        )
    try:
        int(worker_config_sha256, 16)
    except ValueError as exc:
        raise RuntimeError("RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256 must be a SHA-256 digest") from exc
    repeat_index = int(metadata.get("grpo_cfa_repeat_index", 0) or 0)
    cache_key = hashlib.sha256(
        (
            f"{worker_model}\nconfig={worker_config_sha256}\n"
            f"{original_task_id}\nrepeat={repeat_index}"
        ).encode("utf-8")
    ).hexdigest()
    identity = {
        "original_task_id": original_task_id,
        "repeat_index": repeat_index,
        "worker_model": worker_model,
        "worker_config_sha256": worker_config_sha256,
        "cache_key": cache_key,
    }
    return policy, Path(cache_root) / f"{cache_key}.json", identity


def _write_cfa_initial_rtl_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _load_cfa_initial_rtl_payload(
    path: Path,
    identity: dict,
    *,
    require_complete: bool = False,
) -> dict:
    if not path.is_file():
        raise RuntimeError(f"CFA initial RTL cache missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"CFA initial RTL cache unreadable: {path}: {exc}") from exc
    if any(payload.get(key) != value for key, value in identity.items()):
        raise RuntimeError(f"CFA initial RTL cache identity mismatch: {path}")
    if payload.get("schema_version") != "cfa_matched_initial_rtl_v3":
        raise RuntimeError(f"CFA initial RTL cache schema mismatch: {path}")
    sequence = payload.get("rtl_sequence")
    if not isinstance(sequence, list) or not sequence:
        raise RuntimeError(f"CFA initial RTL cache has empty sequence: {path}")
    for index, item in enumerate(sequence):
        if not isinstance(item, dict) or int(item.get("index", -1)) != index:
            raise RuntimeError(f"CFA initial RTL cache sequence index mismatch: {path}")
        rtl = item.get("rtl")
        if not isinstance(rtl, str) or not rtl.strip():
            raise RuntimeError(f"CFA initial RTL cache has empty RTL: {path}")
        expected_sha = hashlib.sha256(rtl.encode("utf-8")).hexdigest()
        if item.get("rtl_sha256") != expected_sha:
            raise RuntimeError(f"CFA initial RTL cache checksum mismatch: {path}")
    if require_complete and payload.get("complete") is not True:
        raise RuntimeError(f"CFA initial RTL cache incomplete: {path}")
    return payload


def _append_cfa_initial_rtl(
    path: Path,
    identity: dict,
    index: int,
    rtl: str,
) -> str:
    if not isinstance(rtl, str) or not rtl.strip():
        raise RuntimeError("refusing to cache empty CFA baseline initial RTL")
    if path.exists():
        payload = _load_cfa_initial_rtl_payload(path, identity)
    else:
        payload = {
            "schema_version": "cfa_matched_initial_rtl_v3",
            **identity,
            "complete": False,
            "rtl_sequence": [],
        }
    sequence = payload["rtl_sequence"]
    if index < len(sequence):
        return str(sequence[index]["rtl"])
    if payload.get("complete") is True or index != len(sequence):
        raise RuntimeError(
            f"CFA initial RTL generate sequence index mismatch: index={index}, "
            f"cached={len(sequence)}"
        )
    sequence.append({
        "index": index,
        "rtl_sha256": hashlib.sha256(rtl.encode("utf-8")).hexdigest(),
        "rtl": rtl,
    })
    _write_cfa_initial_rtl_payload(path, payload)
    return rtl


def _finalize_cfa_initial_rtl(path: Path, identity: dict, calls: int) -> dict:
    payload = _load_cfa_initial_rtl_payload(path, identity)
    sequence = payload["rtl_sequence"]
    if calls != len(sequence):
        raise RuntimeError(
            f"CFA initial RTL generate sequence length mismatch: "
            f"calls={calls}, cached={len(sequence)}"
        )
    if payload.get("complete") is not True:
        payload["complete"] = True
        _write_cfa_initial_rtl_payload(path, payload)
    return _load_cfa_initial_rtl_payload(path, identity, require_complete=True)


def _detect_dut_instances(testbench: str) -> tuple[Optional[str], Optional[str]]:
    """Find (gen_instance, ref_instance) names in a v2-style testbench."""
    g = _GEN_INST_RE.search(testbench)
    r = _REF_INST_RE.search(testbench)
    return (g.group(1) if g else None), (r.group(1) if r else None)


def _try_vcd_diff(res, testbench: str) -> Optional[dict]:
    """Summarize waveform differences for a failed simulation when a VCD is available.

    Append the localization hint to `res.log` for the next designer refinement.
    """
    gen_inst, ref_inst = _detect_dut_instances(testbench)
    if not gen_inst or not ref_inst:
        return None
    try:
        from src.eda.vcd_diff import diff_single_vcd_dual_hier

        rep = diff_single_vcd_dual_hier(
            res.waveform_vcd, gen_inst, ref_inst, clock_period=10
        )
    except Exception:
        return None
    if not rep.diverged:
        return None
    res.log = (res.log or "") + "\n\n--- VCD diff vs reference ---\n" + rep.summary()
    return {
        "pattern": rep.pattern,
        "edit_primitive": rep.edit_primitive,
        "ports": [
            {"port": p.port, "cycle": p.first_diverge_cycle,
             "expected": p.expected, "got": p.got, "n_diff": p.sample_count}
            for p in rep.ports[:5]
        ],
    }


def simulation_input_hashes(rtl: str, testbench: str, effective_rtl: str) -> dict[str, str]:
    return {
        "rtl_sha256": hashlib.sha256(rtl.encode("utf-8")).hexdigest(),
        "testbench_sha256": hashlib.sha256(testbench.encode("utf-8")).hexdigest(),
        "effective_rtl_sha256": hashlib.sha256(effective_rtl.encode("utf-8")).hexdigest(),
    }


class _RecordingSimulator:
    """Simulator proxy recording each .run() ToolCall and ground-truth metrics into state."""

    def __init__(self, inner: SimulatorAgent, state: _RecordingState,
                 reference_rtl: Optional[str] = None, published_testbench=None) -> None:
        self._inner = inner
        self._state = state
        self._reference_rtl = reference_rtl or ""
        self._published_testbench = published_testbench

    def run(self, rtl: str, testbench: str, timeout_sec: int = 60):
        self._state.bump()
        t0 = time.time()
        # Prepend reference_rtl only if the testbench INSTANTIATES RefModule but does
        # not DEFINE it (VerilogEval-v2 / v2-ext convention: `RefModule good (...)`
        # alongside `TopModule`, with no `module RefModule` body in the TB). Skip the
        # prepend for self-contained testbenches that already embed the golden:
        #   - RTLLM: no RefModule at all
        #   - ChipBench: testbench = test.sv + ref.sv, so `module RefModule` is present
        # Prepending there would double-define RefModule (and its submodules / macros),
        # breaking the compile — this gate is the per-benchmark isolation contract.
        has_ref = (bool(self._reference_rtl)
                   and "RefModule" in testbench
                   and "module RefModule" not in testbench)
        if has_ref:
            full_rtl = self._reference_rtl + "\n\n" + rtl
        else:
            full_rtl = rtl
        position = self._state.rtl_observation_position(rtl)
        public_evidence = None
        if self._published_testbench:
            res, public_evidence = self._published_testbench.simulate(
                rtl, simulator=self._inner.simulator, timeout_sec=timeout_sec)
            testbench = self._published_testbench.augmented
        else:
            res = self._inner.run(full_rtl, testbench, timeout_sec=timeout_sec)
        ok = res.error_msg is None and res.pass_rate >= 1.0
        if res.error_msg is None and (
            not self._state.best_sim_compiled
            or float(res.pass_rate) >= self._state.best_sim_pass_rate
        ):
            self._state.best_sim_rtl = rtl
            self._state.best_sim_pass_rate = float(res.pass_rate)
            self._state.best_sim_compiled = True
        # Lazy-formal gate: remember last sim outcome so SVA writer / formal
        # can short-circuit when RTL is known broken.
        self._state.last_sim_pass = bool(ok)
        self._state.last_sim_rtl = rtl
        binding = simulation_input_hashes(rtl, testbench, full_rtl)
        if public_evidence:
            binding["effective_rtl_sha256"] = public_evidence.get(
                "effective_rtl_sha256", binding["effective_rtl_sha256"])
        # VCD diff applies whenever the TB instantiates both gen + ref modules
        # (self-contained TB; split TB requires reference prepend to provide
        # the RefModule definition, but the instance check is the same).
        vcd_diag: Optional[dict] = None
        if (not ok) and res.waveform_vcd:
            vcd_diag = _try_vcd_diff(res, testbench)
        self._state.trace.append(ToolCall(
            tool=self._inner.simulator,  # type: ignore[arg-type]
            inputs={"rtl_len": len(rtl), "tb_len": len(testbench),
                    **position,
                    "timeout_sec": timeout_sec},
            stdout=res.log[-2000:],
            stderr="",
            return_code=0 if (res.error_msg is None) else 1,
            duration_sec=time.time() - t0,
            artifacts={
                **binding,
                **({"unregistered_rtl": rtl} if position["rtl_step"] < 0 else {}),
                "pass_rate": float(res.pass_rate),
                "failed_tests": list(res.failed_tests),
                "error_msg": res.error_msg,
                "passed": ok,
                **({"vcd_divergence": vcd_diag} if vcd_diag else {}),
                **({"public_testbench": public_evidence} if public_evidence else {}),
            },
        ))
        if self._state.event_callback is not None:
            try:
                self._state.event_callback(
                    "sim_done",
                    **binding,
                    tool=self._inner.simulator,
                    pass_rate=float(res.pass_rate),
                    passed=ok,
                    error_msg=res.error_msg,
                    failed_tests=list(res.failed_tests)[:5],
                    duration_sec=time.time() - t0,
                    **({"public_testbench": public_evidence} if public_evidence else {}),
                )
            except Exception:
                pass
        return res


class _RecordingSynthesizer:
    def __init__(self, inner: SynthesizerAgent, state: _RecordingState) -> None:
        self._inner = inner
        self._state = state

    def synth(self, rtl: str, target_freq_mhz=None, liberty_file=None):
        self._state.bump()
        t0 = time.time()
        res = self._inner.synth(rtl, target_freq_mhz=target_freq_mhz,
                                liberty_file=liberty_file)
        self._state.trace.append(ToolCall(
            tool="yosys",
            inputs={"rtl_len": len(rtl), "target_freq_mhz": target_freq_mhz,
                    **self._state.rtl_observation_position(rtl),
                    "liberty_file": liberty_file},
            stdout=res.log[-2000:],
            stderr="",
            return_code=0 if res.success else 1,
            duration_sec=time.time() - t0,
            artifacts={
                "success": bool(res.success),
                "estimated_area": float(res.estimated_area),
                "cells_count": dict(res.cells_count),
                "error_msg": res.error_msg,
            },
        ))
        if self._state.event_callback is not None:
            try:
                self._state.event_callback(
                    "synth_done",
                    success=bool(res.success),
                    error_msg=res.error_msg,
                    duration_sec=time.time() - t0,
                )
            except Exception:
                pass
        return res


class _RecordingFormalVerifier:
    def __init__(self, inner: FormalVerifierAgent, state: _RecordingState) -> None:
        self._inner = inner
        self._state = state

    def bmc(self, rtl: str, sva: str, depth: int = 20, timeout_sec: int = 300):
        self._state.bump()
        t0 = time.time()
        res = self._inner.bmc(rtl, sva, depth=depth, timeout_sec=timeout_sec)
        return self._record(res, rtl=rtl, sva=sva, depth=depth,
                            duration_sec=time.time() - t0)

    def induction(self, rtl: str, sva: str, timeout_sec: int = 300):
        self._state.bump()
        t0 = time.time()
        res = self._inner.induction(rtl, sva, timeout_sec=timeout_sec)
        return self._record(res, rtl=rtl, sva=sva, depth=20,
                            duration_sec=time.time() - t0)

    def _record(self, res, *, rtl: str, sva: str, depth: int, duration_sec: float):
        self._state.trace.append(ToolCall(
            tool="sby",
            inputs={"rtl_len": len(rtl), "sva_len": len(sva), "depth": depth,
                    "rtl_step": len(self._state.intermediate_rtls) - 1},
            stdout=res.log[-2000:] if res.log else "",
            stderr="",
            return_code=0 if res.proven else 1,
            duration_sec=duration_sec,
            artifacts={
                "proven": bool(res.proven),
                "n_counterexamples": len(res.counterexamples),
                "timed_out": list(res.timed_out),
                "error_msg": res.error_msg,
            },
        ))
        if self._state.event_callback is not None:
            try:
                self._state.event_callback(
                    "formal_done",
                    proven=bool(res.proven),
                    n_counterexamples=len(res.counterexamples),
                    error_msg=res.error_msg,
                    duration_sec=duration_sec,
                )
            except Exception:
                pass
        return res


def _align_cfa_candidate_design_plan(
    plan: DesignPlan,
    spec: Optional[dict],
) -> DesignPlan:
    """Match candidate decomposer submodule count to cached baseline sequence length.

    For fixed-initial-RTL candidate arms (`policy == "candidate"`), baseline's
    initial RTL sequence is replayed verbatim even if vLLM batching causes
    `decomposer.decompose()` to vary submodule cardinality under the same seed.
    """
    if (
        os.getenv("RTLSTRATEGIST_CFA_SKIP_REDUNDANT_INITIAL_GENERATE", "0") != "1"
        or os.getenv("RTLSTRATEGIST_CFA_ALIGN_DECOMPOSER_TO_CACHE", "1") != "1"
        or not isinstance(plan, DesignPlan)
        or not isinstance(spec, dict)
        or spec.get("_public_incumbent_rtl")
    ):
        return plan
    initial_policy = _cfa_initial_rtl_policy(spec)
    if initial_policy is None or initial_policy[0] != "candidate":
        return plan
    _, cache_path, identity = initial_policy
    payload = _load_cfa_initial_rtl_payload(
        cache_path, identity, require_complete=True,
    )
    cached_len = len(payload["rtl_sequence"])
    if cached_len == 1:
        plan.submodules = []
    elif cached_len >= 3:
        expected_subs = cached_len - 1
        current = list(plan.submodules or [])
        if len(current) > expected_subs:
            plan.submodules = current[:expected_subs]
        elif len(current) < expected_subs:
            for idx in range(len(current), expected_subs):
                current.append(
                    SubmoduleSpec(
                        name=f"cfa_matched_submodule_{idx}",
                        description="Matched baseline initial RTL submodule",
                    )
                )
            plan.submodules = current
    return plan


class _CountingWorker:
    """Wrap an LLM worker so each public method call bumps the budget counter.

    LLM workers (designer / sva_writer / localizer / planner) don't go through
    Recording proxies; this proxy delegates attribute access but increments
    state.call_count on every callable invocation, so BudgetExceeded fires
    even when the workflow only chains LLM calls.
    """

    def __init__(
        self,
        inner,
        state: "_RecordingState",
        tool_name: str,
        spec: Optional[dict] = None,
    ) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_tool_name", tool_name)
        object.__setattr__(self, "_spec", spec)

    @staticmethod
    def _call_with_timeout(callable_fn, timeout_sec: float = 0.0):
        if timeout_sec <= 0:
            return callable_fn()
        ex = ThreadPoolExecutor(max_workers=1)
        context = copy_context()
        fut = ex.submit(context.run, callable_fn)
        prev_handler = None
        prev_alarm = 0
        use_alarm = (threading.current_thread() is threading.main_thread()
                     and hasattr(signal, "SIGALRM") and hasattr(signal, "alarm"))
        if use_alarm:
            def _on_timeout(_signum, _frame):
                raise TimeoutError(f"llm worker exceeded timeout_sec={timeout_sec}")

            prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
            prev_alarm = signal.alarm(max(1, int(math.ceil(timeout_sec))))
            alarm_started = time.monotonic()
        try:
            return fut.result(timeout=timeout_sec)
        except FuturesTimeoutError as e:
            fut.cancel()
            raise TimeoutError(str(e))
        finally:
            if use_alarm:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
                if prev_alarm:
                    rem = prev_alarm - (time.monotonic() - alarm_started)
                    if rem > 0:
                        signal.alarm(max(1, int(math.ceil(rem))))
            ex.shutdown(wait=False)

    _ALLOWED_METHODS_BY_TOOL = {
        "sva_writer": frozenset({"write", "from_spec"}),
        "decomposer": frozenset({"decompose"}),
    }

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(f"{self._tool_name} does not expose private attribute {name!r}")
        allowed = self._ALLOWED_METHODS_BY_TOOL.get(self._tool_name)
        if allowed is not None and name not in allowed:
            raise AttributeError(f"{self._tool_name} does not expose attribute {name!r}")
        attr = getattr(self._inner, name)
        if not callable(attr):
            raise AttributeError(f"{self._tool_name} does not expose non-callable attribute {name!r}")
        state = self._state

        inner = self._inner

        def _wrapped(*args, **kwargs):
            import os as _os
            try:
                timeout_sec = float(
                    _os.getenv("RTLSTRATEGIST_WORKER_TIMEOUT_SEC")
                    or _os.getenv("RTLSTRATEGIST_DESIGNER_TIMEOUT_SEC", "0")
                    or 0
                )
            except (TypeError, ValueError):
                timeout_sec = 0.0
            is_cfa_mode = _cfa_initial_rtl_policy(self._spec or {}) is not None
            if self._tool_name == "decomposer" and name == "decompose" and not is_cfa_mode:
                if state.max_calls is not None and (state.max_calls - state.call_count) < 5:
                    return DesignPlan(
                        submodules=[],
                        integration_strategy="insufficient_call_budget_single_module",
                    )
                deadline = _CANDIDATE_HTTP_DEADLINE.get()
                try:
                    min_rem = float(_os.getenv("RTLSTRATEGIST_DECOMP_MIN_REMAINING_SEC", "240") or "240")
                except (TypeError, ValueError):
                    min_rem = 240.0
                if deadline is not None and min_rem > 0 and (deadline - time.monotonic()) < min_rem:
                    return DesignPlan(
                        submodules=[],
                        integration_strategy="insufficient_time_budget_single_module",
                    )
            state.bump()
            call_seed = _worker_call_seed(
                current_generation_seed(), self._tool_name, name,
                state.next_llm_ordinal(self._tool_name, name),
            )
            started = time.time()
            ok = False
            error = ""
            slot: list | None = None
            slot_token = None
            slot_var = getattr(inner, "_usage_slot", None)
            if isinstance(slot_var, ContextVar):
                slot = [None]
                slot_token = slot_var.set(slot)
            elif hasattr(inner, "_last_usage"):
                inner._last_usage = None
            try:
                with designer_generation_seed(call_seed):
                    result = self._call_with_timeout(
                        lambda: attr(*args, **kwargs),
                        timeout_sec=timeout_sec,
                    )
                if self._tool_name == "decomposer" and name == "decompose":
                    result = _align_cfa_candidate_design_plan(result, self._spec)
                    if (
                        not is_cfa_mode
                        and isinstance(result, DesignPlan)
                        and state.max_calls is not None
                    ):
                        needed = min(len(result.submodules or []), 3) + 2
                        if len(result.submodules or []) >= 2 and (state.max_calls - state.call_count) < needed:
                            result = DesignPlan(
                                submodules=[],
                                integration_strategy="insufficient_call_budget_single_module",
                            )
                ok = True
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                used = slot[0] if slot is not None else getattr(inner, "_last_usage", None)
                if slot_token is not None and slot_var is not None:
                    slot_var.reset(slot_token)
                if used is not None or ok:
                    state.absorb_usage(used)
                step_idx = max(0, len(getattr(state, "intermediate_rtls", ()) or ()) - 1)
                state.trace.append(ToolCall(
                    tool=self._tool_name,  # type: ignore[arg-type]
                    inputs={"method": name, "rtl_step": step_idx},
                    stdout="",
                    stderr=error[-2000:],
                    return_code=0 if ok else 1,
                    duration_sec=time.time() - started,
                    artifacts={
                        "worker_class": type(inner).__name__,
                        **({"error_msg": error[-500:]} if error else {}),
                    },
                ))

        return _wrapped


class _LocalizerProxy:
    """A7: intercept `from_sim_failure` to auto-inject spec + prior RTL when
    env `RTLSTRATEGIST_HINT_TRAJECTORY=1`. All other methods delegate transparently."""

    def __init__(self, inner_worker, state: "_RecordingState",
                 spec: Optional[dict] = None) -> None:
        object.__setattr__(self, "_inner", inner_worker)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_spec", spec)

    @staticmethod
    def _call_with_timeout(callable_fn, timeout_sec: float = 0.0):
        if timeout_sec <= 0:
            return callable_fn()
        ex = ThreadPoolExecutor(max_workers=1)
        context = copy_context()
        fut = ex.submit(context.run, callable_fn)
        prev_handler = None
        prev_alarm = 0
        use_alarm = (threading.current_thread() is threading.main_thread()
                     and hasattr(signal, "SIGALRM") and hasattr(signal, "alarm"))
        if use_alarm:
            def _on_timeout(_signum, _frame):
                raise TimeoutError(f"localizer exceeded timeout_sec={timeout_sec}")

            prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
            prev_alarm = signal.alarm(max(1, int(math.ceil(timeout_sec))))
            alarm_started = time.monotonic()
        try:
            return fut.result(timeout=timeout_sec)
        except FuturesTimeoutError as e:
            fut.cancel()
            raise TimeoutError(str(e))
        finally:
            if use_alarm:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
                if prev_alarm:
                    rem = prev_alarm - (time.monotonic() - alarm_started)
                    if rem > 0:
                        signal.alarm(max(1, int(math.ceil(rem))))
            ex.shutdown(wait=False)

    _ALLOWED_METHODS = frozenset({"from_sim_failure", "from_cex", "from_vcd_diff"})

    def __getattr__(self, name: str):
        # Special-case from_sim_failure so we can auto-inject when toggle on.
        if name == "from_sim_failure":
            return self._from_sim_failure
        if name.startswith("_") or name not in self._ALLOWED_METHODS:
            raise AttributeError(f"localizer does not expose attribute {name!r}")
        attr = getattr(self._inner, name)
        if not callable(attr):
            raise AttributeError(f"localizer does not expose non-callable attribute {name!r}")
        state = self._state
        inner = self._inner

        def _wrapped(*args, **kwargs):
            state.bump()
            call_seed = _worker_call_seed(
                current_generation_seed(), "localizer", name,
                state.next_llm_ordinal("localizer", name),
            )
            started = time.time()
            ok = False
            error = ""
            slot: list | None = None
            slot_token = None
            slot_var = getattr(inner, "_usage_slot", None)
            if isinstance(slot_var, ContextVar):
                slot = [None]
                slot_token = slot_var.set(slot)
            elif hasattr(inner, "_last_usage"):
                inner._last_usage = None
            try:
                with designer_generation_seed(call_seed):
                    result = attr(*args, **kwargs)
                ok = True
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                used = slot[0] if slot is not None else getattr(inner, "_last_usage", None)
                if slot_token is not None and slot_var is not None:
                    slot_var.reset(slot_token)
                if used is not None or ok:
                    state.absorb_usage(used)
                step_idx = max(0, len(getattr(state, "intermediate_rtls", ()) or ()) - 1)
                state.trace.append(ToolCall(
                    tool="localizer",  # type: ignore[arg-type]
                    inputs={"method": name, "rtl_step": step_idx},
                    stdout="",
                    stderr=error[-2000:],
                    return_code=0 if ok else 1,
                    duration_sec=time.time() - started,
                    artifacts={
                        "worker_class": type(inner).__name__,
                        **({"error_msg": error[-500:]} if error else {}),
                    },
                ))
        return _wrapped

    def _from_sim_failure(self, sim_result, rtl, testbench, **kwargs):
        import os as _os
        traj_on = bool(int(_os.getenv("RTLSTRATEGIST_HINT_TRAJECTORY", "0")))
        inner = self._inner
        state = self._state
        timeout_sec = _os.getenv("RTLSTRATEGIST_LOCALIZER_TIMEOUT_SEC", "0")
        try:
            timeout_sec = float(timeout_sec)
        except (TypeError, ValueError):
            timeout_sec = 0.0
        state.bump()
        call_seed = _worker_call_seed(
            current_generation_seed(), "localizer", "from_sim_failure",
            state.next_llm_ordinal("localizer", "from_sim_failure"),
        )
        started = time.time()
        ok = False
        error = ""
        slot: list | None = None
        slot_token = None
        slot_var = getattr(inner, "_usage_slot", None)
        if slot_var is not None:
            slot = [None]
            slot_token = slot_var.set(slot)
        elif hasattr(inner, "_last_usage"):
            inner._last_usage = None
        try:
            with designer_generation_seed(call_seed):
                if traj_on and hasattr(inner, "from_sim_failure_v2"):
                    prior = None
                    prev_rtls = list(state.intermediate_rtls or [])
                    if len(prev_rtls) >= 2 and prev_rtls[-1] == rtl:
                        prior = prev_rtls[-2]
                    elif len(prev_rtls) >= 1 and prev_rtls[-1] != rtl:
                        prior = prev_rtls[-1]
                    result = self._call_with_timeout(
                        lambda: inner.from_sim_failure_v2(
                            sim_result, rtl, testbench,
                            spec=self._spec, prior_rtl=prior
                        ),
                        timeout_sec=timeout_sec,
                    )
                else:
                    result = self._call_with_timeout(
                        lambda: inner.from_sim_failure(sim_result, rtl, testbench, **kwargs),
                        timeout_sec=timeout_sec,
                    )
            ok = True
            return result
        except TimeoutError:
            error = f"TimeoutError: localizer exceeded {timeout_sec:.0f}s"
            return LocalizationHint(
                natural_language_hint=(
                    f"localizer_timeout({timeout_sec:.0f}s): "
                    "skipped due runtime guard"
                )
            )
        except Exception as e:  # pragma: no cover - hardening against relay/runtime faults
            error = f"{type(e).__name__}: {e}"
            return LocalizationHint(
                natural_language_hint=f"localizer_error({type(e).__name__}): {e}"
            )
        finally:
            used = slot[0] if slot is not None else getattr(inner, "_last_usage", None)
            if slot_token is not None and isinstance(slot_var, ContextVar):
                slot_var.reset(slot_token)
            if used is not None or ok:
                state.absorb_usage(used)
            step_idx = max(0, len(getattr(state, "intermediate_rtls", ()) or ()) - 1)
            state.trace.append(ToolCall(
                tool="localizer",  # type: ignore[arg-type]
                inputs={"method": "from_sim_failure", "rtl_step": step_idx},
                stdout="",
                stderr=error[-2000:],
                return_code=0 if ok else 1,
                duration_sec=time.time() - started,
                artifacts={
                    "worker_class": type(inner).__name__,
                    **({"error_msg": error[-500:]} if error else {}),
                },
            ))


class _DesignerProxy:
    """Intercept `designer.generate` to inject top-k past successful RTL examples
    when `RTLSTRATEGIST_RTL_RAG=1` and experience memory is supplied."""

    def __init__(self, inner_worker, state: "_RecordingState",
                 spec: Optional[dict] = None,
                 memory: Optional[object] = None,
                 k: int = 2,
                 tier: Optional[str] = None,
                 candidate_index: int = 0,
                 replan_round: int = 0) -> None:
        object.__setattr__(self, "_inner", inner_worker)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_memory", memory)
        object.__setattr__(self, "_k", k)
        object.__setattr__(self, "_tier", tier)
        object.__setattr__(self, "_candidate_index", int(candidate_index or 0))
        object.__setattr__(self, "_replan_round", int(replan_round or 0))
        object.__setattr__(self, "_refine_round", 0)
        object.__setattr__(self, "_initial_rtl_policy", _cfa_initial_rtl_policy(spec or {}))
        object.__setattr__(self, "_cfa_generate_calls", 0)
        object.__setattr__(self, "_cfa_skipped_calls", 0)
        object.__setattr__(self, "_cfa_appended", False)
        object.__setattr__(self, "_cfa_generated_hashes", [])
        object.__setattr__(self, "_cfa_returned_hashes", [])

    @staticmethod
    def _call_with_timeout(callable_fn, timeout_sec: float = 0.0):
        if timeout_sec <= 0:
            return callable_fn()
        ex = ThreadPoolExecutor(max_workers=1)
        context = copy_context()
        fut = ex.submit(context.run, callable_fn)
        prev_handler = None
        prev_alarm = 0
        use_alarm = (threading.current_thread() is threading.main_thread()
                     and hasattr(signal, "SIGALRM") and hasattr(signal, "alarm"))
        if use_alarm:
            def _on_timeout(_signum, _frame):
                raise TimeoutError(f"designer exceeded timeout_sec={timeout_sec}")

            prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
            prev_alarm = signal.alarm(max(1, int(math.ceil(timeout_sec))))
            alarm_started = time.monotonic()
        try:
            return fut.result(timeout=timeout_sec)
        except FuturesTimeoutError as e:
            fut.cancel()
            raise TimeoutError(str(e))
        finally:
            if use_alarm:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
                if prev_alarm:
                    rem = prev_alarm - (time.monotonic() - alarm_started)
                    if rem > 0:
                        signal.alarm(max(1, int(math.ceil(rem))))
            ex.shutdown(wait=False)

    _ALLOWED_METHODS = frozenset({"generate", "refine"})

    def __getattr__(self, name: str):
        if name == "generate":
            return self._generate
        if name == "refine":
            return self._refine
        if name.startswith("_") or name not in self._ALLOWED_METHODS:
            raise AttributeError(f"designer does not expose attribute {name!r}")
        attr = getattr(self._inner, name)
        if not callable(attr):
            raise AttributeError(f"designer does not expose non-callable attribute {name!r}")
        state = self._state
        inner = self._inner

        def _wrapped(*args, **kwargs):
            state.bump()
            ok = False
            try:
                result = attr(*args, **kwargs)
                ok = True
                return result
            finally:
                used = getattr(inner, "_last_usage", None)
                if used is not None or ok:
                    state.absorb_usage(used)
        return _wrapped

    def _generate(self, spec_text, plan=None, constraints=None, in_context_rtls=None):
        import os as _os
        rag_on = bool(int(_os.getenv("RTLSTRATEGIST_RTL_RAG", "0")))
        timeout_sec = float(_os.getenv("RTLSTRATEGIST_DESIGNER_TIMEOUT_SEC", "0"))
        state = self._state
        inner = self._inner
        initial_policy = self._initial_rtl_policy
        call_index = self._cfa_generate_calls
        cached_rtl = None
        if initial_policy is not None:
            policy, cache_path, identity = initial_policy
            if policy == "candidate":
                payload = _load_cfa_initial_rtl_payload(
                    cache_path, identity, require_complete=True,
                )
                sequence = payload["rtl_sequence"]
                if call_index >= len(sequence):
                    raise RuntimeError(
                        "CFA initial RTL generate sequence length mismatch: "
                        f"candidate_call={call_index}, cached={len(sequence)}"
                    )
                cached_rtl = str(sequence[call_index]["rtl"])
            elif cache_path.exists():
                payload = _load_cfa_initial_rtl_payload(cache_path, identity)
                sequence = payload["rtl_sequence"]
                if call_index < len(sequence):
                    cached_rtl = str(sequence[call_index]["rtl"])
                elif payload.get("complete") is True:
                    raise RuntimeError(
                        "CFA initial RTL generate sequence length mismatch: "
                        f"baseline_call={call_index}, cached={len(sequence)}"
                    )
        if initial_policy is None and _is_submodule_generate_prompt(spec_text):
            if state.max_calls is not None and (state.max_calls - state.call_count) <= 2:
                return ""
            deadline = _CANDIDATE_HTTP_DEADLINE.get()
            try:
                min_sub_rem = float(_os.getenv("RTLSTRATEGIST_DECOMP_SUBMODULE_MIN_REMAINING_SEC", "180") or "180")
            except (TypeError, ValueError):
                min_sub_rem = 180.0
            if deadline is not None and min_sub_rem > 0 and (deadline - time.monotonic()) < min_sub_rem:
                return ""
        skip_redundant_initial = (
            initial_policy is not None
            and initial_policy[0] == "candidate"
            and cached_rtl is not None
            and _os.getenv("RTLSTRATEGIST_CFA_SKIP_REDUNDANT_INITIAL_GENERATE", "0") == "1"
        )
        state.bump()
        call_seed = _worker_call_seed(
            current_generation_seed(), "designer", "generate",
            state.next_llm_ordinal("designer", "generate"),
        )
        if skip_redundant_initial:
            returned_rtl = str(cached_rtl)
            returned_sha = hashlib.sha256(returned_rtl.encode("utf-8")).hexdigest()
            generated_sha = f"reused_from_baseline:{returned_sha}"
            self._cfa_generated_hashes.append(generated_sha)
            self._cfa_returned_hashes.append(returned_sha)
            object.__setattr__(self, "_cfa_generate_calls", call_index + 1)
            object.__setattr__(self, "_cfa_skipped_calls", int(self._cfa_skipped_calls) + 1)
            return returned_rtl
        ok = False
        slot: list | None = None
        slot_token = None
        slot_var = getattr(inner, "_usage_slot", None)
        if isinstance(slot_var, ContextVar):
            slot = [None]
            slot_token = slot_var.set(slot)
        elif hasattr(inner, "_last_usage"):
            inner._last_usage = None
        try:
            extra_rtls: list[str] = list(in_context_rtls or [])
            if rag_on and self._memory is not None and self._spec is not None:
                try:
                    desc = (self._spec.get("description") or "").strip()
                    sig = (self._spec.get("module_signature") or "").strip()
                    query = f"{desc}\n{sig}".strip()
                    if query and hasattr(self._memory, "retrieve_rtl_examples"):
                        retrieved = self._memory.retrieve_rtl_examples(query, k=self._k)
                        extra_rtls.extend(retrieved or [])
                except Exception:
                    pass
            kwargs = {}
            if plan is not None:
                kwargs["plan"] = plan
            if constraints is not None:
                kwargs["constraints"] = constraints
            if extra_rtls:
                kwargs["in_context_rtls"] = extra_rtls
            with designer_generation_seed(call_seed), designer_adaptive_context(
                tier=self._tier,
                stage="generate",
                refine_round=0,
                is_replan=(self._replan_round > 0),
                candidate_index=self._candidate_index,
            ):
                generated_rtl = self._call_with_timeout(
                    lambda: inner.generate(self._with_interface_lock(spec_text), **kwargs),
                    timeout_sec=timeout_sec,
                )
            ok = True
        finally:
            used = slot[0] if slot is not None else getattr(inner, "_last_usage", None)
            if slot_token is not None and isinstance(slot_var, ContextVar):
                slot_var.reset(slot_token)
            if used is not None or ok:
                state.absorb_usage(used)
        if initial_policy is None:
            return generated_rtl
        policy, cache_path, identity = initial_policy
        generated_sha = hashlib.sha256(str(generated_rtl).encode("utf-8")).hexdigest()
        if cached_rtl is None:
            returned_rtl = _append_cfa_initial_rtl(
                cache_path, identity, call_index, generated_rtl,
            )
            object.__setattr__(self, "_cfa_appended", True)
        else:
            returned_rtl = cached_rtl
        self._cfa_generated_hashes.append(generated_sha)
        self._cfa_returned_hashes.append(
            hashlib.sha256(returned_rtl.encode("utf-8")).hexdigest()
        )
        object.__setattr__(self, "_cfa_generate_calls", call_index + 1)
        return returned_rtl

    def finalize_cfa_match(self) -> None:
        initial_policy = self._initial_rtl_policy
        if initial_policy is None:
            return
        policy, cache_path, identity = initial_policy
        calls = int(self._cfa_generate_calls)
        if calls <= 0:
            raise RuntimeError("CFA matched workflow made no designer.generate calls")
        if policy == "baseline":
            payload = _finalize_cfa_initial_rtl(cache_path, identity, calls)
        else:
            payload = _load_cfa_initial_rtl_payload(
                cache_path, identity, require_complete=True,
            )
            cached_calls = len(payload["rtl_sequence"])
            if calls != cached_calls:
                raise RuntimeError(
                    "CFA initial RTL generate sequence length mismatch: "
                    f"calls={calls}, cached={cached_calls}"
                )
        returned_hashes = list(self._cfa_returned_hashes)
        generated_hashes = list(self._cfa_generated_hashes)
        sequence_sha = hashlib.sha256(
            "\n".join(returned_hashes).encode("utf-8")
        ).hexdigest()
        generated_sequence_sha = hashlib.sha256(
            "\n".join(generated_hashes).encode("utf-8")
        ).hexdigest()
        skipped_calls = int(getattr(self, "_cfa_skipped_calls", 0) or 0)
        cfa_info = {
            "mode": (
                "candidate_reuse" if policy == "candidate"
                else "baseline_write" if self._cfa_appended
                else "baseline_resume_reuse"
            ),
            "variant": (self._spec.get("metadata") or {}).get("grpo_cfa_variant"),
            "cache_key": identity["cache_key"],
            "returned_sha256": returned_hashes[0],
            "generated_sha256": generated_hashes[0],
            "sequence_sha256": sequence_sha,
            "generated_sequence_sha256": generated_sequence_sha,
            "sequence_length": calls,
            "worker_calls": calls - skipped_calls,
        }
        if skipped_calls > 0:
            cfa_info.update({
                "initial_generate_reused_from_cache": True,
                "reused_initial_calls": skipped_calls,
                "cache_path": str(cache_path),
                "cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
            })
        self._state.cfa_initial_rtl = cfa_info

    def _refine(self, rtl, feedback, cex_hint=None):
        import os as _os
        timeout_sec = float(_os.getenv("RTLSTRATEGIST_DESIGNER_TIMEOUT_SEC", "0"))
        state = self._state
        inner = self._inner
        cand_tok_cap = int(_os.getenv("RTLSTRATEGIST_CAND_TOKEN_CAP", "0") or 0)
        cand_hard_cap = int(_os.getenv("RTLSTRATEGIST_CAND_HARD_TOKEN_CAP", "0") or 0)
        require_stagnation = _os.getenv("RTLSTRATEGIST_CAND_CAP_REQUIRE_STAGNATION", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        cur_tok = int(state.token_usage.get("prompt", 0) or 0) + int(
            state.token_usage.get("completion", 0) or 0
        )
        skip_reason = None
        if cand_hard_cap > 0 and cur_tok >= cand_hard_cap:
            skip_reason = "cand_hard_token_cap"
        elif cand_tok_cap > 0 and cur_tok >= cand_tok_cap:
            if not require_stagnation:
                skip_reason = "cand_token_cap"
            else:
                sim_calls = [
                    tc for tc in getattr(state, "trace", ()) or ()
                    if getattr(tc, "tool", None) in ("verilator", "iverilog")
                ]
                if len(sim_calls) >= 2:
                    def _sim_info(tc):
                        arts = getattr(tc, "artifacts", None) or {}
                        compiled = arts.get("compiled")
                        err_s = str(arts.get("error_msg") or getattr(tc, "stderr", "") or "").lower()
                        try:
                            pr = float(arts.get("pass_rate", 0.0) or 0.0)
                        except (TypeError, ValueError):
                            pr = 0.0
                        return compiled, pr, err_s

                    last_compiled, last_pr, last_err = _sim_info(sim_calls[-1])
                    _, prev_pr, _ = _sim_info(sim_calls[-2])
                    is_compile_err = (last_compiled is False) or ("compile failed" in last_err)
                    if (
                        not is_compile_err
                        and last_pr < 0.85
                        and not (last_pr > prev_pr + 1e-6)
                    ):
                        skip_reason = "stagnant_cand_cap"
        if skip_reason is not None:
            state.lazy_skipped["cand_token_cap"] = (
                state.lazy_skipped.get("cand_token_cap", 0) + 1
            )
            if state.event_callback is not None:
                try:
                    state.event_callback(
                        "cand_token_cap_skip",
                        current_tokens=cur_tok,
                        cap=cand_hard_cap if skip_reason == "cand_hard_token_cap" else cand_tok_cap,
                        refine_round=int(self._refine_round),
                        reason=skip_reason,
                    )
                except Exception:
                    pass
            return rtl
        cur_refine_round = int(self._refine_round)
        object.__setattr__(self, "_refine_round", cur_refine_round + 1)
        state.bump()
        call_seed = _worker_call_seed(
            current_generation_seed(), "designer", "refine",
            state.next_llm_ordinal("designer", "refine"),
        )
        ok = False
        slot: list | None = None
        slot_token = None
        slot_var = getattr(inner, "_usage_slot", None)
        if isinstance(slot_var, ContextVar):
            slot = [None]
            slot_token = slot_var.set(slot)
        elif hasattr(inner, "_last_usage"):
            inner._last_usage = None
        try:
            locked_feedback = self._with_interface_lock(feedback)
            with designer_generation_seed(call_seed), designer_adaptive_context(
                tier=self._tier,
                stage="refine",
                refine_round=cur_refine_round,
                is_replan=(self._replan_round > 0),
                candidate_index=self._candidate_index,
            ):
                if cex_hint is not None:
                    refined = self._call_with_timeout(
                        lambda: inner.refine(rtl, locked_feedback, cex_hint=cex_hint),
                        timeout_sec=timeout_sec,
                    )
                else:
                    refined = self._call_with_timeout(
                        lambda: inner.refine(rtl, locked_feedback),
                        timeout_sec=timeout_sec,
                    )
            ok = True
            return refined
        finally:
            used = slot[0] if slot is not None else getattr(inner, "_last_usage", None)
            if slot_token is not None and isinstance(slot_var, ContextVar):
                slot_var.reset(slot_token)
            if used is not None or ok:
                state.absorb_usage(used)

    def _with_interface_lock(self, text: str) -> str:
        if _is_submodule_generate_prompt(text):
            return text
        lock = _interface_lock_text(self._spec)
        if not lock:
            return text
        return f"{text}\n\n{lock}"


def _is_submodule_generate_prompt(text: str) -> bool:
    """Return True when `text` is a helper-submodule generation prompt."""
    t = str(text or "")
    return (
        "Design ONLY helper submodule " in t
        or "Do NOT emit the public top module here" in t
    )


def _interface_lock_text(spec: Optional[dict]) -> str:
    if not spec:
        return ""
    raw_sig = str(spec.get("module_signature") or "").strip()
    try:
        contract = parse_module_contract(
            module_signature=raw_sig,
            description=str(spec.get("description") or ""),
            official_tb=str(spec.get("testbench") or ""),
        )
        if not contract.ports:
            return ""
        has_param_or_symbolic = "#(" in raw_sig or bool(re.search(r"\[[^\]]*[A-Za-z_$][^\]]*\]", raw_sig))
        if has_param_or_symbolic and not (contract.raw_module_header and contract.has_parameters):
            signature = raw_sig
        else:
            signature = format_contract_module_signature(contract)
    except Exception:
        signature = raw_sig
    if not signature:
        return ""
    return (
        "REQUIRED PUBLIC DUT INTERFACE - preserve exactly. "
        "Do not rename the module, drop ports, rename ports, or change widths/directions. "
        "If feedback suggests a rewrite, first restore this exact interface and keep all fixes inside it.\n"
        "```verilog\n"
        f"{signature}\n"
        "```"
    )


def _lazy_formal_enabled() -> bool:
    import os as _os
    if str(_os.getenv("RTLSTRATEGIST_CFA_EXECUTE_DECLARED_ACTIONS", "")).strip().lower() in {
        "1", "true", "yes", "on",
    }:
        return False
    return str(_os.getenv("RTLSTRATEGIST_LAZY_FORMAL", "1")).strip().lower() not in {
        "0", "false", "no", "off",
    }


class _LazySVAProxy:
    """Gate sva_writer calls on state.last_sim_pass.

    When env RTLSTRATEGIST_LAZY_FORMAL=1 (default) AND a sim has already run AND last
    sim failed, short-circuit SVA generation with no LLM call.
    All other methods + the always-allow-when-no-sim-yet semantic preserved.
    """

    def __init__(self, inner, state: "_RecordingState") -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_state", state)

    def write(self, spec, rtl: str = "", **kwargs) -> str:
        if _lazy_formal_enabled():
            if self._state.sim_failed_for(rtl):
                self._state.lazy_skipped["sva"] += 1
                return ""
        return self._inner.write(spec, rtl=rtl, **kwargs)

    def from_spec(self, spec_text: str, module_signature: str = "",
                  n_properties: int = 5, **kwargs) -> list[str]:
        if _lazy_formal_enabled():
            if self._state.sim_failed_for():
                self._state.lazy_skipped["sva"] += 1
                return []
        return self._inner.from_spec(
            spec_text, module_signature, n_properties=n_properties, **kwargs)

    _ALLOWED_METHODS = frozenset({"write", "from_spec"})

    def __getattr__(self, name: str):
        if name.startswith("_") or name not in self._ALLOWED_METHODS:
            raise AttributeError(f"sva_writer does not expose attribute {name!r}")
        return getattr(self._inner, name)


class _LazyFormalProxy:
    """Gate formal.bmc / .induction on state.last_sim_pass.

    Returns an early-fail BMCResult (proven=False, no sby call) when last
    sim failed. Workflows can still inspect the returned shape downstream.
    """

    def __init__(self, inner, state: "_RecordingState") -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_state", state)

    def _gate(self, rtl: str) -> bool:
        if not _lazy_formal_enabled():
            return True
        return not self._state.sim_failed_for(rtl)

    def bmc(self, rtl: str, sva: str, depth: int = 20, timeout_sec: int = 300):
        if not self._gate(rtl):
            self._state.lazy_skipped["formal"] += 1
            from src.workers.formal_verifier import BMCResult
            return BMCResult(proven=False, log="lazy_formal: skipped (sim not passing)")
        return self._inner.bmc(rtl, sva, depth=depth, timeout_sec=timeout_sec)

    def induction(self, rtl: str, sva: str, timeout_sec: int = 300):
        if not self._gate(rtl):
            self._state.lazy_skipped["formal"] += 1
            from src.workers.formal_verifier import BMCResult
            return BMCResult(proven=False, log="lazy_formal: skipped (sim not passing)")
        return self._inner.induction(rtl, sva, timeout_sec=timeout_sec)

    _ALLOWED_METHODS = frozenset({"bmc", "induction"})

    def __getattr__(self, name: str):
        if name.startswith("_") or name not in self._ALLOWED_METHODS:
            raise AttributeError(f"formal does not expose attribute {name!r}")
        return getattr(self._inner, name)


_MERGE_MODULE_RE = re.compile(
    r"(?ms)^\s*module\s+(?P<name>[A-Za-z_]\w*)\s*(?:import\b|\(|#|;).*?\bendmodule(?:\s*:\s*[A-Za-z_]\w*)?\b"
)


def _merge_rtl_parts(parts: list[str]) -> str:
    """Merge decomposition submodules and top module, deduplicating by module name.

    Strips non-Verilog prose parts (parts with no complete module block) and keeps
    the last definition of each module name so a top-module response that also
    re-emits helper modules never causes duplicate-module compile errors.
    """
    modules: dict[str, str] = {}
    order: list[str] = []
    for part in parts or []:
        text = str(part or "")
        for match in _MERGE_MODULE_RE.finditer(text):
            name = match.group("name")
            block = match.group(0).strip()
            if name not in modules:
                order.append(name)
            modules[name] = block
    if modules:
        # Keep non-TopModule helpers before TopModule.
        non_top = [n for n in order if n != "TopModule"]
        ordered = non_top + (["TopModule"] if "TopModule" in modules else [])
        return "\n\n".join(modules[n] for n in ordered)
    return "\n".join(str(p) for p in (parts or []) if str(p or "").strip())


class _RuntimeFacade:
    """Runtime handle exposed to realized workflows.

    Provides guarded proxies for designer / simulator / synthesizer / formal /
    sva_writer / localizer / decomposer plus record_rtl(rtl), recording every call
    into state.trace and storing ground-truth metrics in ToolCall.artifacts.
    """

    def __init__(
        self,
        runtime: "WorkflowRuntime",
        state: _RecordingState,
        tier: Optional[str] = None,
        reference_rtl: Optional[str] = None,
        spec: Optional[dict] = None,
        policy: Optional[ExecutionPolicy] = None,
        published_testbench=None,
    ) -> None:
        self._state = state
        bundle = runtime._select_workers(tier)
        memory = getattr(runtime, "experience_memory", None)
        _md = (spec or {}).get("metadata") or {}
        designer = _DesignerProxy(
            bundle["designer"],
            state,
            spec=spec,
            memory=memory,
            tier=tier,
            candidate_index=int(_md.get("eval_candidate_index", 0) or 0),
            replan_round=int(_md.get("eval_replan_round", 0) or 0),
        )
        simulator = _RecordingSimulator(runtime.simulator, state,
                                        reference_rtl=reference_rtl, published_testbench=published_testbench)
        synthesizer = _RecordingSynthesizer(runtime.synthesizer, state)
        formal = _LazyFormalProxy(
            _RecordingFormalVerifier(runtime.formal, state), state)
        sva_writer = _LazySVAProxy(
            _CountingWorker(bundle["sva_writer"], state, "sva_writer"), state)
        localizer = _LocalizerProxy(bundle["localizer"], state, spec=spec)
        decomposer = _CountingWorker(bundle["decomposer"], state, "decomposer", spec=spec)
        self._designer_raw = designer
        if policy is not None:
            designer = ActionGuard(designer, action="design", policy=policy, name="designer",
                                   allowed_methods={"generate", "refine"})
            simulator = ActionGuard(simulator, action="simulation", policy=policy, name="simulator",
                                    allowed_methods={"run"})
            synthesizer = ActionGuard(synthesizer, action="synthesis_check", policy=policy, name="synthesizer",
                                      allowed_methods={"synth"})
            formal = ActionGuard(formal, action="formal_check", policy=policy, name="formal",
                                 allowed_methods={"bmc", "induction"})
            sva_writer = ActionGuard(sva_writer, action="formal_check", policy=policy, name="sva_writer",
                                     allowed_methods={"write", "from_spec"})
            localizer = ActionGuard(localizer, action="waveform_localize_refine", policy=policy, name="localizer",
                                    allowed_methods={"from_sim_failure", "from_cex", "from_vcd_diff"})
            decomposer = ActionGuard(decomposer, action="decomposition", policy=policy, name="decomposer",
                                     allowed_methods={"decompose"})
        self.designer = designer
        self.simulator = simulator
        self.synthesizer = synthesizer
        self.formal = formal
        self.sva_writer = sva_writer
        self.localizer = localizer
        self.decomposer = decomposer
        self.planner = self.decomposer

    def record_rtl(self, rtl: str) -> None:
        self._state.record_rtl(rtl)

    def merge_rtl_parts(self, parts: list[str]) -> str:
        return _merge_rtl_parts(parts)


class WorkflowRuntime:
    """Worker container and sandboxed workflow executor."""

    def __init__(
        self,
        llm_config: LLMConfig,
        workdir: Path,
        trace_logger: Optional[object] = None,
        stub_unused_workers: bool = True,
        stub_planner: bool = True,
        experience_memory: Optional[object] = None,
        simulator_backend: str = "verilator",
    ) -> None:
        """Optionally replace high-cost auxiliary LLM workers with no-op stubs.

        `stub_unused_workers=True` stubs SVA generation and `stub_planner=True`
        stubs the design decomposer. The CLI enables both workers by default
        so the strategy can schedule them as needed.
        """
        self.llm_config = llm_config
        self.workdir = workdir
        self.trace_logger = trace_logger
        self.stub_unused_workers = stub_unused_workers
        self.stub_planner = stub_planner
        self.experience_memory = experience_memory  # used by _DesignerProxy for RTL retrieval
        self._live_event_local = threading.local()
        self._early_stop_probe_local = threading.local()

        default_kwargs = {
            "model": llm_config.model,
            "base_url": llm_config.base_url or "http://localhost:8000/v1",
            "api_key": llm_config.api_key or "EMPTY",
            "temperature": llm_config.temperature,
            # Forward LLMConfig.max_tokens to workers so small-context local endpoints
            # respect the configured limit.
            "max_tokens": llm_config.max_tokens,
        }
        self.simulator = SimulatorAgent(simulator_backend or "verilator")
        self.synthesizer = SynthesizerAgent()
        self.formal = FormalVerifierAgent()

        self._worker_bundles: dict[str, dict] = {
            "default": self._build_bundle(default_kwargs),
        }
        if llm_config.tier_models:
            tier_base = llm_config.tier_base_url or default_kwargs["base_url"]
            tier_key = llm_config.tier_api_key or default_kwargs["api_key"]
            for tier_name, model_name in llm_config.tier_models.items():
                kw = {
                    "model": model_name,
                    "base_url": tier_base,
                    "api_key": tier_key,
                    "temperature": llm_config.temperature,
                    "max_tokens": llm_config.max_tokens,
                }
                self._worker_bundles[tier_name.upper()] = self._build_bundle(kw)

        default_bundle = self._worker_bundles["default"]
        self.designer = default_bundle["designer"]
        self.sva_writer = default_bundle["sva_writer"]
        self.localizer = default_bundle["localizer"]
        self.decomposer = default_bundle["decomposer"]
        self.planner = self.decomposer

    def _build_bundle(self, kwargs: dict) -> dict:
        decomposer = (
            _StubDesignDecomposer()
            if self.stub_planner
            else DesignDecomposerAgent(**kwargs)
        )
        return {
            "designer": DesignerAgent(**kwargs),
            "sva_writer": _StubSVAWriter() if self.stub_unused_workers else SVAWriterAgent(**kwargs),
            "localizer": WaveformLocalizerAgent(**kwargs),  # keep alive — used by runtime auto-augment
            "decomposer": decomposer,
            "planner": decomposer,
        }

    def _select_workers(self, tier: Optional[str]) -> dict:
        if tier and tier.upper() in self._worker_bundles:
            return self._worker_bundles[tier.upper()]
        return self._worker_bundles["default"]

    def execute_workflow(
        self,
        workflow_code: str,
        spec: RTLSpec,
        timeout_sec: int = 600,
        max_calls: Optional[int] = None,
        tier: Optional[str] = None,
        sandbox_fallback: bool = True,
        workflow_spec: Optional[dict] = None,
        strict_policy: bool = False,
        workspace_root: Optional[str | Path] = None,
        run_id: Optional[str] = None,
        ledger_path: Optional[str | Path] = None,
        published_testbench=None,
    ) -> WorkflowResult:
        t0 = time.time()
        event_callback = (
            getattr(self._live_event_local, "callback", None)
            or getattr(self, "live_event_callback", None)
        )
        policy: ExecutionPolicy | None = None
        if strict_policy:
            try:
                policy = ExecutionPolicy.from_workflow_spec(
                    workflow_spec,
                    max_calls=None if max_calls is None else int(max_calls),
                    decision_callback=event_callback,
                )
            except (TypeError, ValueError, PolicyDenied) as exc:
                return WorkflowResult(
                    rtl="", success=False, trace=[], intermediate_rtls=[],
                    error=f"policy: {exc}", wall_time_sec=time.time() - t0,
                    token_usage={"policy_status": "denied"},
                )
            sandbox_fallback = False
        state = _RecordingState(max_calls=max_calls, event_callback=event_callback)
        probe_local = getattr(self, "_early_stop_probe_local", None)
        state.early_stop_probe = (
            getattr(probe_local, "probe", None)
            if probe_local is not None and hasattr(probe_local, "probe")
            else getattr(self, "_official_early_stop_probe", None)
        )
        sandbox_failed_with: Optional[str] = None
        ledger_target = ledger_path or os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH")
        operation_ledger = (
            OperationLedger(ledger_target, run_id=run_id)
            if (strict_policy or ledger_target)
            else None
        )
        run_target = os.getenv("RTLSTRATEGIST_RUN_LEDGER_PATH")
        run_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_id or "run"))
        run_ledger = (
            RunLedger(
                run_target or str(Path(self.workdir) / "runs" / "foundation" / run_key / "run_ledger.json"),
                run_id=run_id,
                version=os.getenv("RTLSTRATEGIST_EFFECTIVE_VERSION", "unknown"),
            )
            if (strict_policy or run_target)
            else None
        )
        if run_ledger is not None:
            run_ledger.acquire(
                entry="WorkflowRuntime.execute_workflow",
                metadata={"strict_policy": strict_policy, "max_calls": max_calls},
            )
        workspace = WorkspacePolicy(workspace_root or os.getenv("RTLSTRATEGIST_WORKSPACE_ROOT") or self.workdir) if strict_policy else policy_from_env(self.workdir)
        run_status = "unknown"
        try:
            run_fn = load_workflow(workflow_code)
        except SandboxError as e:
            if sandbox_fallback:
                sandbox_failed_with = str(e)
                run_fn = _FALLBACK_WORKFLOW
            else:
                run_status = "failed"
                if run_ledger is not None:
                    run_ledger.close("failed", cursor=0, error=f"sandbox: {e}")
                return WorkflowResult(
                    rtl="",
                    success=False,
                    trace=[],
                    intermediate_rtls=[],
                    error=f"sandbox: {e}",
                    wall_time_sec=time.time() - t0,
                    token_usage=state.token_usage,
                )

        trusted_reference_rtl = getattr(
            self._live_event_local,
            "trusted_reference_rtl",
            spec.get("reference_rtl"),
        )
        facade = _RuntimeFacade(self, state, tier=tier,
                                reference_rtl=trusted_reference_rtl,
                                spec=spec, policy=policy, published_testbench=published_testbench)
        prev_handler = None
        use_alarm = (timeout_sec and timeout_sec > 0
                     and threading.current_thread() is threading.main_thread()
                     and hasattr(signal, "SIGALRM") and hasattr(signal, "alarm"))
        prev_alarm_remaining: float | None = None
        alarm_started_at: float | None = None
        if use_alarm:
            def _on_timeout(signum, frame):
                raise TimeoutError(f"workflow exceeded timeout_sec={timeout_sec}")
            prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
            prev_alarm_remaining = float(signal.alarm(0))
            alarm_started_at = time.time()
            inner_timeout = int(math.ceil(timeout_sec))
            if prev_alarm_remaining and prev_alarm_remaining > 0:
                inner_timeout = min(inner_timeout, int(prev_alarm_remaining))
            signal.alarm(max(1, inner_timeout))
        try:
            ledger_scope = operation_ledger.scope() if operation_ledger is not None else nullcontext()
            with ledger_scope, workspace_scope(workspace), designer_generation_seed(_cfa_worker_seed(spec)):
                rtl = run_fn(spec, facade)
            if not isinstance(rtl, str):
                raise TypeError(f"workflow.run must return str, got {type(rtl).__name__}")
            facade._designer_raw.finalize_cfa_match()
            err = (f"sandbox_fallback({sandbox_failed_with})"
                   if sandbox_failed_with else None)
            # Surface lazy-formal skip counters as side-band in token_usage
            tu = dict(state.token_usage)
            tu["lazy_skipped"] = dict(state.lazy_skipped)
            tu["refinement_calls"] = state.llm_call_counts.get(("designer", "refine"), 0)
            if state.cfa_initial_rtl is not None:
                tu["cfa_initial_rtl"] = dict(state.cfa_initial_rtl)
            run_status = "succeeded"
            if run_ledger is not None:
                run_ledger.close(run_status, cursor=len(state.trace))
            return WorkflowResult(
                rtl=rtl,
                success=True,
                trace=state.trace,
                intermediate_rtls=state.intermediate_rtls,
                error=err,
                wall_time_sec=time.time() - t0,
                token_usage=tu,
            )
        except EarlyOfficialPass as e:
            try:
                facade._designer_raw.finalize_cfa_match()
            except Exception as finalize_error:
                tu = dict(state.token_usage)
                tu["lazy_skipped"] = dict(state.lazy_skipped)
                return WorkflowResult(
                    rtl="",
                    success=False,
                    trace=state.trace,
                    intermediate_rtls=state.intermediate_rtls,
                    error=f"{type(finalize_error).__name__}: {finalize_error}",
                    wall_time_sec=time.time() - t0,
                    token_usage=tu,
                )
            tu = dict(state.token_usage)
            tu["lazy_skipped"] = dict(state.lazy_skipped)
            tu["refinement_calls"] = state.llm_call_counts.get(("designer", "refine"), 0)
            tu["early_official_pass"] = True
            if state.cfa_initial_rtl is not None:
                tu["cfa_initial_rtl"] = dict(state.cfa_initial_rtl)
            run_status = "succeeded"
            if run_ledger is not None:
                run_ledger.close(run_status, cursor=len(state.trace))
            return WorkflowResult(
                rtl=e.rtl,
                success=True,
                trace=state.trace,
                intermediate_rtls=state.intermediate_rtls,
                error=None,
                wall_time_sec=time.time() - t0,
                token_usage=tu,
            )
        except Exception as e:
            prefix = (f"sandbox_fallback({sandbox_failed_with}); "
                      if sandbox_failed_with else "")
            tu = dict(state.token_usage)
            tu["lazy_skipped"] = dict(state.lazy_skipped)
            tu["refinement_calls"] = state.llm_call_counts.get(("designer", "refine"), 0)
            if state.cfa_initial_rtl is not None:
                tu["cfa_initial_rtl"] = dict(state.cfa_initial_rtl)
            run_status = "failed"
            if run_ledger is not None:
                run_ledger.close(run_status, cursor=len(state.trace), error=str(e))
            return WorkflowResult(
                rtl=state.best_sim_rtl or "",
                success=False,
                trace=state.trace,
                intermediate_rtls=state.intermediate_rtls,
                error=f"{prefix}{type(e).__name__}: {e}",
                wall_time_sec=time.time() - t0,
                token_usage=tu,
            )
        finally:
            try:
                if run_status == "unknown":
                    if run_ledger is not None:
                        run_ledger.close("unknown", cursor=len(state.trace))
            except Exception:
                pass
            if use_alarm:
                signal.alarm(0)
                if prev_handler is not None:
                    signal.signal(signal.SIGALRM, prev_handler)
                if prev_alarm_remaining and prev_alarm_remaining > 0 and alarm_started_at is not None:
                    elapsed = max(0.0, time.time() - alarm_started_at)
                    remaining = int(prev_alarm_remaining - elapsed)
                    if remaining > 0:
                        signal.alarm(remaining)

    def replan(self, state: dict) -> str:
        raise NotImplementedError("replan() requires workflow-generator integration")


def _FALLBACK_WORKFLOW(spec, runtime):
    """Generate RTL when the sandbox cannot load the workflow.

    With a testbench, run up to five rounds of simulation and refinement.
    """
    desc = spec.get("description") or ""
    sig = spec.get("module_signature") or ""
    spec_text = f"{desc}\n\n{sig}".strip()
    rtl = runtime.designer.generate(spec_text)
    runtime.record_rtl(rtl)
    tb = spec.get("testbench")
    if tb:
        for _ in range(5):
            sim = runtime.simulator.run(rtl, tb, timeout_sec=60)
            if sim.error_msg is None and sim.pass_rate >= 1.0:
                break
            feedback = sim.error_msg or f"failed_tests={sim.failed_tests[:5]}"
            rtl = runtime.designer.refine(rtl, feedback)
            runtime.record_rtl(rtl)
    return rtl
