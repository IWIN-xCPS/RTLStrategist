"""Strong-model Workflow Realizer backed by deterministic WorkflowSpec rendering."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import threading
import time
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional
from urllib.parse import urlsplit

import httpx
from openai import OpenAI

from src.meta_agent.difficulty import resolve as resolve_difficulty
from src.meta_agent.strategy_sketch import (
    WORKFLOW_FAMILIES,
    normalize_strategy_sketch,
    render_strategy_sketch_for_prompt,
)
from src.meta_agent.sketch_planner import _load_json_object, heuristic_strategy_sketch, structured_json_options
from src.meta_agent.workflow_types import GeneratedWorkflow
from src.meta_agent.workflow_prompting import compile_family_prompt
from src.meta_agent.workflow_spec import (
    normalize_workflow_spec,
    render_workflow,
    validate_workflow_spec_input,
    workflow_spec_from_sketch,
)
from src.types import RTLSpec
from src.utils.context_budget import choose_completion_tokens
from src.utils.operation_ledger import current_operation_ledger, guarded_call, response_bytes


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_REMOTE_PRICE_SOURCE = "published_api_rates"


def _operation_receipts(ledger, before: set[str]) -> list[dict]:
    if ledger is None:
        return []
    receipts = []
    for operation_id, row in ledger.records().items():
        if operation_id in before:
            continue
        receipts.append({
            "operation_id": operation_id,
            "model": row.get("model"),
            "request_hash": row.get("request_hash"),
            "response_sha256": row.get("response_sha256"),
            "status": row.get("status"),
            "usage": row.get("usage"),
        })
    return sorted(receipts, key=lambda row: str(row["operation_id"]))


def _spec_text(spec: RTLSpec) -> str:
    return (
        f"description:\n{spec.get('description') or ''}\n\n"
        f"module_signature:\n{spec.get('module_signature') or ''}\n\n"
        f"testbench: {'provided' if spec.get('testbench') else 'none'}"
    )


def _cfa_realizer_seed(spec: RTLSpec) -> int | None:
    metadata = spec.get("metadata") or {}
    original_task_id = str(metadata.get("grpo_cfa_original_task_id") or "").strip()
    if original_task_id:
        repeat_index = int(metadata.get("grpo_cfa_repeat_index", 0) or 0)
        seed_material = (
            f"workflow-realizer\n{original_task_id}\nrepeat={repeat_index}"
        )
    else:
        configured_seed = os.getenv("RTLSTRATEGIST_EVAL_SEED")
        if configured_seed is None:
            return None
        seed_material = (
            f"workflow-realizer\neval_seed={int(configured_seed)}\n"
            f"task={str(spec.get('task_id') or '')}"
        )
    digest = hashlib.sha256(
        seed_material.encode()
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _parse_json_object(text: str) -> dict:
    raw = (text or "").strip()
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1].strip()
    elif raw.startswith("<think>"):
        raw = raw[len("<think>"):].strip()
    m = _JSON_FENCE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
    elif "```" in raw:
        single = re.search(r"```(?:json)?\s*([^\n`]*\{.*\}[^\n`]*)\s*```", raw, re.DOTALL | re.IGNORECASE)
        if single:
            raw = single.group(1).strip()
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start : end + 1])
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _validated_workflow_spec(data: dict, sketch, *, paper_contract: bool = False):
    """Use deterministic sketch-derived IR when remote IR fails validation."""
    try:
        validate_workflow_spec_input(
            data, sketch,
            require_limits=paper_contract or os.getenv("RTLSTRATEGIST_PAPER_REQUIRE_WORKFLOW_LIMITS", "0") == "1",
            require_typed_evidence=paper_contract,
        )
        return normalize_workflow_spec(data, sketch), None
    except (TypeError, ValueError) as exc:
        return workflow_spec_from_sketch(sketch, typed_evidence=paper_contract), str(exc)


def _extract_python(text: str) -> str:
    text = (text or "").strip()
    match = _PYTHON_FENCE_RE.search(text)
    return (match.group(1) if match else text).strip()


_SYSTEM = """\
You are an RTL Workflow Realizer. Convert the normalized StrategySketch into
one executable contract represented as WorkflowSpec JSON. Use only approved
agent roles and EDA interfaces. Preserve the selected family, module interface,
and all task constraints. Specify agent roles and dependencies, an ordered
conditional tool schedule, typed evidence producers and consumers,
evidence-targeted repair policy, public stopping condition, conservative
fallback, and resource limits. Every evidence consumer must depend on its
producer; tool calls and repair rounds must respect the StrategySketch switches
and bounds. Return JSON only using: family, agent_roles, tool_schedule,
evidence_schema, repair_policy, stop_condition, fallback, and limits. Do not
emit RTL, Python, shell commands, Markdown, or free-form text. agent_roles
and tool_schedule must be nonempty arrays of strings. Follow the evidence
schema shown in the user message.
repair_policy is an object with max_refine_rounds (integer), target (string),
preserve_ports, check_reset, and check_width (booleans). fallback is an object
with online_replan (boolean) and do_not_repeat_family (string).
limits is an object with num_candidates and max_refine_rounds (integers).
Use role identifiers only from: designer, simulator, reviewer, decomposer,
waveform_localizer, sva_writer, formal_verifier, synthesizer.
Use tool actions only from: interface_contract, decomposition, design,
simulation, waveform_localize_refine, formal_check, synthesis_check.
Use evidence_schema kind identifiers ONLY from the closed set: interface,
candidate_rtl, simulation_verdict, module_plan (only if decomposition is
enabled; producer MUST be "decomposition" and consumers MUST be exactly
["design"] — NEVER include "repair" or "simulation"), waveform_diagnostic
(only if waveform_localize_refine is enabled), formal_check_report (only if
formal_check is enabled), synthesis_check_report (only if synthesis_check is
enabled). Never invent custom evidence kinds outside this closed enum; encode
task specifics inside the evidence "detail" string and repair_policy.target.
Use the provided role and action identifiers for this task verbatim. Keep
the three mandatory actions in order: interface_contract, design, simulation.
Preserve each tool switch and constraints from the normalized StrategySketch.
Make each evidence_schema item's detail string and repair_policy.target
specific to the public task while keeping evidence_schema kind, producer, and
consumers exact. Do not invent fields or alternative names.
"""


_USER = """\
Generate a WorkflowSpec JSON for this RTL task.

{spec_text}

{strategy_sketch}

{family_contract}

Rules:
- family must equal the StrategySketch workflow_family.
- interface_contract is mandatory and must remain in tool_schedule.
- waveform_localize_refine and online_replan are mechanisms, not families.
- Choose tools only when useful for the family and resource policy.
- repair_policy must name max_refine_rounds, target, preserve_ports,
  check_reset, and check_width, exactly matching the StrategySketch.
- limits.num_candidates and limits.max_refine_rounds must match the StrategySketch.
- fallback must include online_replan and do_not_repeat_family; the latter must
  equal the current StrategySketch family.
"""


_USER_NO_PLANNER = """\
Generate a WorkflowSpec JSON directly from this RTL task. There is no
separate planner input.

{spec_text}

Rules:
- family must be one of: {workflow_families}.
- interface_contract is mandatory and must remain in tool_schedule.
- Choose only useful roles, tools, evidence, and a bounded repair policy.
- repair_policy must name max_refine_rounds and target.
- fallback may include online_replan and do_not_repeat_family.
"""


_SYSTEM_DIRECT_UNTYPED = """\
You are an RTL Workflow Realizer. Return ONLY executable Python defining
def run(spec, runtime). Do not return JSON or prose. The sandbox permits only
the documented runtime API and safe Python builtins; imports and file/network
access are forbidden.
"""


_USER_DIRECT_UNTYPED = """\
Generate an executable RTL workflow directly as Python, without WorkflowSpec
or a deterministic renderer.

{spec_text}

{strategy_sketch}

{family_contract}

Available runtime API:
- spec is a mapping. Read task text with spec.get("description"),
  spec.get("module_signature"), and spec.get("testbench"); do not use
  attribute access such as spec.description or spec.testbench.
- runtime.designer.generate(spec_text, plan=None, constraints=None,
  in_context_rtls=None) -> str
- runtime.designer.refine(rtl, feedback, cex_hint=None) -> str
- runtime.simulator.run(rtl, testbench, timeout_sec=60) -> SimResult.
  SimResult.pass_rate is a float; SimResult.failed_tests is a list;
  SimResult.error_msg is optional; SimResult.log is a string. A simulation
  passes only when error_msg is None and pass_rate >= 1.0. There is no
  SimResult.passed field.
- runtime.synthesizer.synth(rtl, target_freq_mhz=None, liberty_file=None)
  -> SynthResult with success, error_msg, and log fields.
- runtime.sva_writer.from_spec(spec_text, module_signature,
  n_properties=5) -> list[str]
- runtime.formal.bmc(rtl, sva, depth=20, timeout_sec=300) -> BMCResult
  with proven, counterexamples, error_msg, and log fields.
- runtime.localizer.from_sim_failure(sim_result, rtl, testbench)
  -> LocalizationHint with natural_language_hint.
- runtime.localizer.from_cex(cex, rtl) -> LocalizationHint.
- runtime.decomposer.decompose(spec_text, max_submodules=5) -> DesignPlan.
- runtime.record_rtl(rtl) records the candidate returned by the workflow.

All spec_text, rtl, feedback, and testbench arguments above are strings. Use
only these signatures and result fields; do not invent keyword arguments or
attributes.

Preserve the exact public module interface. Keep all loops statically bounded.
Return only def run(spec, runtime).
"""


@dataclass
class WorkflowRealizer:
    model_path: str
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    sampling: dict | None = field(default_factory=dict)
    realization_mode: str = "typed"
    paper_contract: bool = False
    require_validated_response: bool = False

    def __post_init__(self) -> None:
        if self.sampling is None:
            self.sampling = {}
        if self.realization_mode not in {"typed", "no_planner", "direct_untyped"}:
            raise ValueError(f"unknown realization_mode: {self.realization_mode}")
        timeout = httpx.Timeout(
            float(os.getenv(
                "RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC",
                os.getenv(
                    "RTLSTRATEGIST_HTTPX_OPENAI_TOTAL_TIMEOUT_SEC",
                    os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_READ_TIMEOUT_SEC", os.getenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "180")),
                ),
            )),
            connect=float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_CONNECT_TIMEOUT_SEC", "10")),
            read=float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_READ_TIMEOUT_SEC", os.getenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "180"))),
            write=float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_WRITE_TIMEOUT_SEC", "30")),
            pool=float(os.getenv("RTLSTRATEGIST_HTTPX_OPENAI_POOL_TIMEOUT_SEC", "10")),
        )
        max_retries = 0
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.usage_total: dict = {"prompt": 0, "completion": 0, "calls": 0}
        self._usage_lock = threading.Lock()

    def _create(
        self,
        prompt: str,
        max_tokens: int,
        n: int,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ):
        def _invoke():
            def _request(call_n: int):
                request = dict(
                    model=self.model_path,
                    messages=[
                        {"role": "system", "content": (
                            _SYSTEM_DIRECT_UNTYPED
                            if self.realization_mode == "direct_untyped"
                            else _SYSTEM
                        )},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=(
                        float(self.sampling.get("temperature", 0.2))
                        if temperature is None else temperature
                    ),
                    top_p=(
                        float(self.sampling.get("top_p", 0.95))
                        if top_p is None else top_p
                    ),
                    max_tokens=max_tokens,
                    n=call_n,
                )
                if seed is not None:
                    request["seed"] = seed
                if self.realization_mode != "direct_untyped":
                    json_options = structured_json_options(self.model_path, self.base_url)
                    if json_options:
                        request.pop("n")
                        request.update(json_options)
                messages = request["messages"]
                request["max_tokens"] = choose_completion_tokens(messages, max_tokens).completion_tokens
                return guarded_call(
                    lambda: self.client.chat.completions.create(**request),
                    provider="openai-compatible",
                    model=self.model_path,
                    request=request,
                    ledger=current_operation_ledger(),
                    cost_status="estimated_published_rate",
                    quota_preflight="provider_usage_receipt",
                    price_source=_REMOTE_PRICE_SOURCE,
                )

            hard_timeout = float(os.getenv("RTLSTRATEGIST_WORKFLOW_REALIZER_TIMEOUT_SEC", "0") or 0)
            json_mode_split = (
                self.realization_mode != "direct_untyped"
                and n > 1
                and bool(structured_json_options(self.model_path, self.base_url))
            )

            def _timed_request():
                if not json_mode_split:
                    return _request(n)
                all_choices = []
                prompt_tok = 0
                comp_tok = 0
                for _ in range(n):
                    sub = _request(1)
                    all_choices.extend(list(getattr(sub, "choices", []) or []))
                    su = getattr(sub, "usage", None)
                    if su is not None:
                        prompt_tok += int(getattr(su, "prompt_tokens", 0) or 0)
                        comp_tok += int(getattr(su, "completion_tokens", 0) or 0)
                return SimpleNamespace(
                    choices=all_choices,
                    usage=SimpleNamespace(prompt_tokens=prompt_tok, completion_tokens=comp_tok, total_tokens=prompt_tok + comp_tok),
                )

            if (hard_timeout > 0
                    and threading.current_thread() is threading.main_thread()
                    and hasattr(signal, "SIGALRM")
                    and hasattr(signal, "alarm")):
                def _on_timeout(_signum, _frame):
                    raise TimeoutError(f"workflow realizer exceeded {hard_timeout:.0f}s")

                prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
                prev_alarm = signal.alarm(max(1, int(hard_timeout)))
                alarm_started = time.monotonic()
                try:
                    return _timed_request()
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, prev_handler)
                    if prev_alarm:
                        rem = prev_alarm - (time.monotonic() - alarm_started)
                        if rem > 0:
                            signal.alarm(max(1, int(math.ceil(rem))))
            elif hard_timeout > 0:
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(copy_context().run, _timed_request)
                try:
                    return future.result(timeout=hard_timeout)
                except FuturesTimeoutError as exc:
                    future.cancel()
                    raise TimeoutError(
                        f"workflow realizer exceeded {hard_timeout:.0f}s"
                    ) from exc
                finally:
                    try:
                        executor.shutdown(wait=False, cancel_futures=True)
                    except TypeError:
                        executor.shutdown(wait=False)
            return _timed_request()

        resp = _invoke()
        u = getattr(resp, "usage", None)
        with self._usage_lock:
            self.usage_total["calls"] += 1
            if u is None or any(getattr(u, k, None) is None for k in ("prompt_tokens", "completion_tokens")):
                self.usage_total["unknown"] = self.usage_total.get("unknown", 0) + 1
            self.usage_total["prompt"] += int(getattr(u, "prompt_tokens", 0) or 0)
            self.usage_total["completion"] += int(getattr(u, "completion_tokens", 0) or 0)
        return resp

    @staticmethod
    def _remote_fallback_error(exc: Exception | None) -> str:
        detail = (
            f"{type(exc).__name__}: {exc}"
            if exc is not None
            else "empty response choices"
        )
        if bool(int(os.getenv("RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE", "0") or "0")):
            raise RuntimeError(f"workflow realizer remote call failed: {detail}") from exc
        return detail

    @staticmethod
    def _unplanned_sketch(spec: RTLSpec, data: dict, n_candidates: int = 1) -> object:
        family = str(data.get("family") or "").strip()
        if family not in WORKFLOW_FAMILIES:
            family = "boolean_truth_table"
        schedule = data.get("tool_schedule") if isinstance(data.get("tool_schedule"), list) else []
        repair = data.get("repair_policy") if isinstance(data.get("repair_policy"), dict) else {}
        default_rounds = {"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 3}.get(
            resolve_difficulty(spec), 2
        )
        try:
            refine_rounds = max(0, min(8, int(repair.get("max_refine_rounds", default_rounds))))
        except (TypeError, ValueError):
            refine_rounds = default_rounds
        return normalize_strategy_sketch({
            "workflow_family": family,
            "difficulty": {"tier": resolve_difficulty(spec)},
            "strategy": {
                "max_refine_rounds": refine_rounds,
                "num_candidates": n_candidates,
                "use_planner": "decomposition" in schedule,
                "use_simulator": True,
                "use_synthesis": "synthesis_check" in schedule,
                "use_formal": "formal_check" in schedule,
                "use_localizer": "waveform_localize_refine" in schedule,
            },
            "constraints": {
                "must_preserve_ports": bool(repair.get("preserve_ports", True)),
                "must_check_reset": bool(repair.get("check_reset", False)),
                "must_check_width": bool(repair.get("check_width", False)),
            },
        })

    def _generate_no_planner(
        self,
        spec: RTLSpec,
        reasoning_budget: int,
        n_candidates: int,
        evidence_state: Optional[dict],
    ) -> list[GeneratedWorkflow]:
        prompt = _USER_NO_PLANNER.format(
            spec_text=_spec_text(spec),
            workflow_families=", ".join(WORKFLOW_FAMILIES),
        )
        if self.paper_contract:
            example = workflow_spec_from_sketch(
                self._unplanned_sketch(spec, {}, n_candidates), typed_evidence=True,
            ).to_dict()
            example["fallback"].pop("sea_preflight_gaps", None)
            prompt += (
                "\nUse this JSON shape. Include evidence bindings for each enabled tool. "
                "Keep limits.num_candidates fixed.\n"
                + json.dumps(example, ensure_ascii=False)
            )
        if evidence_state:
            state = dict(evidence_state)
            incumbent = state.pop("incumbent_workflow_spec", None)
            if incumbent:
                prompt += "\n\nIncumbent WorkflowSpec to revise:\n" + json.dumps(
                    incumbent, ensure_ascii=False, separators=(",", ":"),
                )
            prompt += "\n\nReplan state:\n" + json.dumps(
                state, ensure_ascii=False, indent=2, default=str
            )[:3000]
        if self.require_validated_response:
            return self._validated_panel(spec, prompt, reasoning_budget, n_candidates, evidence_state, None)
        fallback_error = None
        try:
            response = self._create(
                prompt, reasoning_budget, n_candidates, seed=_cfa_realizer_seed(spec)
            )
            choices = list(getattr(response, "choices", []) or [])
        except Exception as exc:
            fallback_error = self._remote_fallback_error(exc)
            choices = []
        if not choices:
            if fallback_error is None:
                fallback_error = self._remote_fallback_error(None)
            choices = [None]
        out: list[GeneratedWorkflow] = []
        for choice in choices:
            raw = getattr(getattr(choice, "message", None), "content", "") or ""
            data = _parse_json_object(raw)
            sketch = self._unplanned_sketch(spec, data, n_candidates)
            wf_spec, validation_error = _validated_workflow_spec(data, sketch, paper_contract=self.paper_contract)
            out.append(GeneratedWorkflow(
                reasoning="direct spec-to-WorkflowSpec realization",
                workflow_code=render_workflow(wf_spec, sketch),
                metadata={
                    "model": self.model_path,
                    "workflow_ir": True,
                    "workflow_spec": wf_spec.to_dict(),
                    "realization_mode": "no_planner",
                    "fallback": choice is None or validation_error is not None,
                    "fallback_error": fallback_error,
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "replan": evidence_state is not None,
                    "workflow_spec_validation_error": validation_error,
                },
            ))
        return out

    def _validated_panel(self, spec, prompt, reasoning_budget, n_candidates, evidence_state, sketch):
        """Realize each declared candidate from a validated provider response."""
        out = []
        ledger = current_operation_ledger()
        if ledger is None:
            raise RuntimeError("validated paper realization requires an operation ledger")
        base_seed = _cfa_realizer_seed(spec)
        panel_temp = float(self.sampling.get("temperature", 0.2))
        for index in range(n_candidates):
            seed = None if base_seed is None else (base_seed + index) & 0x7fffffff
            attempts = []
            response_payloads = []
            request_prompt = prompt
            for attempt in range(3):
                before = set(ledger.records())
                response = self._create(request_prompt, reasoning_budget, 1, temperature=panel_temp, seed=seed)
                payload = response_bytes(response)
                digest = hashlib.sha256(payload).hexdigest()
                response_payloads.append(payload)
                receipts = [row for row in _operation_receipts(ledger, before)
                            if row["model"] == self.model_path and row["status"] == "succeeded"
                            and row["response_sha256"] == digest]
                if len(receipts) != 1:
                    raise RuntimeError("Realizer response has no unique successful operation receipt")
                choices = list(getattr(response, "choices", []) or [])
                choice = choices[0] if len(choices) == 1 else None
                raw = getattr(getattr(choice, "message", None), "content", "") or ""
                evidence = {**receipts[0], "temperature": panel_temp, "seed": seed, "validated": False,
                            "content_sha256": hashlib.sha256(raw.encode()).hexdigest()}
                attempts.append(evidence)
                data: dict | None = None
                try:
                    if choice is None or getattr(choice, "finish_reason", None) == "length":
                        raise ValueError("empty or truncated response")
                    data = _load_json_object(raw)
                    card = sketch if sketch is not None else self._unplanned_sketch(spec, data, n_candidates)
                    validate_workflow_spec_input(data, card, require_limits=True, require_typed_evidence=True)
                    wf_spec = normalize_workflow_spec(data, card)
                except (TypeError, ValueError) as exc:
                    evidence["validation_error"] = type(exc).__name__
                    if attempt == 2 and sketch is not None and self.paper_contract:
                        # Three recorded provider responses, all structurally invalid.
                        # Transport and missing-ledger failures still propagate.
                        card = sketch
                        wf_spec = workflow_spec_from_sketch(card, typed_evidence=True)
                        fallback_input = wf_spec.to_dict()
                        fallback_input["fallback"].pop("sea_preflight_gaps", None)
                        validate_workflow_spec_input(fallback_input, card, require_limits=True,
                                                     require_typed_evidence=True)
                        wf_spec = normalize_workflow_spec(fallback_input, card)
                        break
                    if attempt == 2:
                        raise ValueError(
                            f"Realizer produced no valid WorkflowSpec in three T={panel_temp} attempts; "
                            f"operations={[r['operation_id'] for r in attempts]}: {exc}"
                        ) from exc
                    expected_card = sketch if sketch is not None else self._unplanned_sketch(
                        spec, data if isinstance(data, dict) else {}, n_candidates,
                    )
                    expected_template = workflow_spec_from_sketch(
                        expected_card, typed_evidence=True,
                    ).to_dict()
                    expected_template["fallback"].pop("sea_preflight_gaps", None)
                    expected_evidence_json = json.dumps(
                        expected_template["evidence_schema"], ensure_ascii=False, separators=(",", ":"),
                    )
                    expected_roles_json = json.dumps(
                        expected_template["agent_roles"], ensure_ascii=False, separators=(",", ":"),
                    )
                    expected_schedule_json = json.dumps(
                        expected_template["tool_schedule"], ensure_ascii=False, separators=(",", ":"),
                    )
                    allowed_kinds = [item["kind"] for item in expected_template["evidence_schema"]]
                    request_prompt = (
                        prompt
                        + f"\n\nYour previous WorkflowSpec failed validation: {exc}."
                        + f"\nAllowed evidence_schema kinds (closed enum, no duplicates, NEVER invent custom kinds outside this list): {allowed_kinds}."
                        + f"\nUse this exact evidence_schema shape (keep kind, producer, and consumers verbatim; for module_plan, consumers MUST be exactly [\"design\"] with NO \"repair\"; only specialize detail): {expected_evidence_json}"
                        + (
                            f"\nUse these exact strategy-aligned agent_roles and tool_schedule "
                            f"(respecting use_planner={bool(expected_card.strategy.use_planner)}, "
                            f"use_localizer={bool(expected_card.strategy.use_localizer)}, "
                            f"use_formal={bool(expected_card.strategy.use_formal)}, "
                            f"use_synthesis={bool(expected_card.strategy.use_synthesis)}): "
                            f"agent_roles={expected_roles_json}, tool_schedule={expected_schedule_json}."
                        )
                        + "\nPreserve family, repair_policy booleans/rounds, limits, and fallback aligned with the StrategySketch."
                        + "\nPrevious response:\n" + raw[:8000]
                        + "\nCorrect the validation error while preserving the proposed workflow. Return JSON only."
                    )
                    continue
                evidence["validated"] = True
                break
            if evidence_state and evidence_state.get("task_rules"):
                wf_spec.repair_policy["task_rules"] = [
                    str(x).strip() for x in evidence_state["task_rules"] if str(x).strip()
                ][:8]
            code = render_workflow(wf_spec, card)
            out.append(GeneratedWorkflow(
                reasoning=("Validated provider WorkflowSpec" if evidence["validated"] else "Sketch fallback"),
                workflow_code=code,
                metadata={"model": self.model_path, "workflow_ir": True, "workflow_spec": wf_spec.to_dict(),
                          "realization_mode": self.realization_mode, "fallback": not evidence["validated"],
                          "fallback_source": None if evidence["validated"] else "validated_sketch",
                          "replan": evidence_state is not None, "finish_reason": getattr(choice, "finish_reason", None),
                          "workflow_spec_validation_error": None, "operation_receipts": attempts,
                          "_provider_payloads": response_payloads},
            ))
        return out

    def _generate_direct_untyped(
        self,
        spec: RTLSpec,
        sketch,
        reasoning_budget: int,
        n_candidates: int,
        evidence_state: Optional[dict],
        family_switch_metadata: dict,
    ) -> list[GeneratedWorkflow]:
        prompt = _USER_DIRECT_UNTYPED.format(
            spec_text=_spec_text(spec),
            strategy_sketch=render_strategy_sketch_for_prompt(sketch),
            family_contract=compile_family_prompt(sketch, evidence_state=evidence_state),
        )
        if evidence_state:
            prompt += "\n\nReplan state:\n" + json.dumps(
                evidence_state, ensure_ascii=False, indent=2, default=str
            )[:3000]
        fallback_error = None
        try:
            response = self._create(
                prompt, reasoning_budget, n_candidates, seed=_cfa_realizer_seed(spec)
            )
            choices = list(getattr(response, "choices", []) or [])
        except Exception as exc:
            fallback_error = self._remote_fallback_error(exc)
            choices = []
        if not choices:
            if fallback_error is None:
                fallback_error = self._remote_fallback_error(None)
            choices = [None]
        return [GeneratedWorkflow(
            reasoning="direct untyped workflow realization",
            workflow_code=_extract_python(
                getattr(getattr(choice, "message", None), "content", "") or ""
            ),
            metadata={
                "model": self.model_path,
                "workflow_ir": False,
                "realization_mode": "direct_untyped",
                "fallback": choice is None,
                "fallback_error": fallback_error,
                "finish_reason": getattr(choice, "finish_reason", None),
                "replan": evidence_state is not None,
                **family_switch_metadata,
            },
        ) for choice in choices]

    def generate_workflow(
        self,
        spec: RTLSpec,
        reasoning_budget: int = 4096,
        n_candidates: int = 1,
        replan_state: Optional[dict] = None,
        strategy_sketch: Optional[dict] = None,
    ) -> list[GeneratedWorkflow]:
        evidence_state = replan_state if isinstance(replan_state, dict) else None
        if evidence_state and self.paper_contract and urlsplit(self.base_url).hostname not in {
            "localhost", "127.0.0.1", "::1",
        }:
            evidence_state = {
                key: value for key, value in evidence_state.items()
                if key not in {"prev_final_rtl", "prev_workflow_code"}
            }
            replan_state = evidence_state
        if self.realization_mode == "no_planner":
            return self._generate_no_planner(
                spec, reasoning_budget, n_candidates, evidence_state
            )
        sketch = normalize_strategy_sketch(strategy_sketch or heuristic_strategy_sketch(spec))
        # Replan evidence is descriptive only.  The learned Strategy Planner must
        # emit a schema-valid delta before the fixed Realizer may change policy.
        family_switch_from = None
        family_switch_to = None
        family_switch_metadata = {
            "family_switch_from": family_switch_from,
            "family_switch_to": family_switch_to,
        }
        if self.realization_mode == "direct_untyped":
            return self._generate_direct_untyped(
                spec,
                sketch,
                reasoning_budget,
                n_candidates,
                evidence_state,
                family_switch_metadata,
            )
        prompt = _USER.format(
            spec_text=_spec_text(spec),
            strategy_sketch=render_strategy_sketch_for_prompt(sketch),
            family_contract=compile_family_prompt(sketch, evidence_state=evidence_state),
        )
        template = workflow_spec_from_sketch(sketch, typed_evidence=self.paper_contract).to_dict()
        template["fallback"].pop("sea_preflight_gaps", None)
        prompt += "\n\nValid WorkflowSpec shape for these switches and limits:\n" + json.dumps(
            template, ensure_ascii=False, separators=(",", ":"),
        )
        if replan_state:
            prompt += "\n\nReplan state:\n" + json.dumps(
                replan_state, ensure_ascii=False, indent=2, default=str)[:3000]
        if self.require_validated_response:
            return self._validated_panel(spec, prompt, reasoning_budget, n_candidates, evidence_state, sketch)
        out: list[GeneratedWorkflow] = []
        fallback_error = None
        operation_ledger = current_operation_ledger()
        operation_ids_before = set(operation_ledger.records()) if operation_ledger is not None else set()
        try:
            realizer_seed = _cfa_realizer_seed(spec)
            resp = self._create(
                prompt, reasoning_budget, n_candidates, seed=realizer_seed
            )
            choices = list(getattr(resp, "choices", []) or [])
        except Exception as exc:
            fallback_error = self._remote_fallback_error(exc)
            choices = []
        realizer_receipts = _operation_receipts(operation_ledger, operation_ids_before)
        if not choices:
            if fallback_error is None:
                fallback_error = self._remote_fallback_error(None)
            wf_spec = workflow_spec_from_sketch(sketch, typed_evidence=self.paper_contract)
            if evidence_state and evidence_state.get("task_rules"):
                wf_spec.repair_policy["task_rules"] = [
                    str(x).strip()
                    for x in (evidence_state.get("task_rules") or [])
                    if str(x).strip()
                ][:8]
            return [GeneratedWorkflow(
                reasoning="fallback sketch-derived WorkflowSpec",
                workflow_code=render_workflow(wf_spec, sketch),
                metadata={"model": self.model_path, "workflow_ir": True,
                          "workflow_spec": wf_spec.to_dict(), "fallback": True,
                          "fallback_error": fallback_error,
                          "operation_receipts": realizer_receipts,
                          **family_switch_metadata},
            )]
        max_val_retries = max(0, int(os.getenv("RTLSTRATEGIST_WORKFLOW_REALIZER_VALIDATION_RETRIES", "0") or "0"))
        for choice in choices:
            raw = getattr(getattr(choice, "message", None), "content", "") or ""
            data = _parse_json_object(raw)
            wf_spec, validation_error = _validated_workflow_spec(data, sketch, paper_contract=self.paper_contract)
            for retry_idx in range(1, max_val_retries + 1):
                if validation_error is None:
                    break
                prev_evidence_json = json.dumps(
                    data.get("evidence_schema"), ensure_ascii=False, separators=(",", ":"),
                )
                expected_evidence_json = json.dumps(
                    template["evidence_schema"], ensure_ascii=False, separators=(",", ":"),
                )
                allowed_kinds = [
                    item["kind"] for item in template["evidence_schema"] if isinstance(item, dict)
                ]
                retry_prompt = (
                    prompt
                    + f"\n\nPrevious output had error: {validation_error}. "
                    + f"Allowed evidence_schema kinds (closed enum, NEVER invent custom kinds outside this list): {allowed_kinds}. "
                    + f"Previous evidence_schema was: {prev_evidence_json}. "
                    + "Copy this exact evidence_schema verbatim (do NOT omit 'repair' from consumers even when max_refine_rounds=0): "
                    + expected_evidence_json
                    + "\nKeep family, agent_roles, tool_schedule, repair_policy booleans/rounds, limits, and fallback verbatim from:\n"
                    + json.dumps(template, ensure_ascii=False, separators=(",", ":"))
                    + "\nReturn ONLY the corrected valid JSON object."
                )
                retry_seed = None if realizer_seed is None else realizer_seed + retry_idx
                retry_temp = 0.0 if retry_idx == 1 else 0.2
                try:
                    retry_resp = self._create(
                        retry_prompt, reasoning_budget, 1, temperature=retry_temp, seed=retry_seed
                    )
                    retry_choices = list(getattr(retry_resp, "choices", []) or [])
                except Exception as exc:
                    fallback_error = self._remote_fallback_error(exc)
                    break
                realizer_receipts = _operation_receipts(operation_ledger, operation_ids_before)
                if not retry_choices:
                    break
                choice = retry_choices[0]
                raw = getattr(getattr(choice, "message", None), "content", "") or ""
                data = _parse_json_object(raw)
                wf_spec, validation_error = _validated_workflow_spec(data, sketch, paper_contract=self.paper_contract)
            if evidence_state and evidence_state.get("task_rules"):
                wf_spec.repair_policy["task_rules"] = [
                    str(x).strip()
                    for x in (evidence_state.get("task_rules") or [])
                    if str(x).strip()
                ][:8]
            out.append(GeneratedWorkflow(
                reasoning="WorkflowSpec rendered deterministically",
                workflow_code=render_workflow(wf_spec, sketch),
                metadata={
                    "model": self.model_path,
                    "workflow_ir": True,
                    "workflow_spec": wf_spec.to_dict(),
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "replan": replan_state is not None,
                    "workflow_spec_validation_error": validation_error,
                    "fallback": validation_error is not None,
                    "operation_receipts": realizer_receipts,
                    **family_switch_metadata,
                },
            ))
        base_temp = float(self.sampling.get("temperature", 0.2))
        base_top_p = float(self.sampling.get("top_p", 0.95))
        while len(out) < n_candidates:
            idx = len(out)
            temp = base_temp if self.paper_contract else max(0.1, min(1.2, base_temp + 0.05 * (idx % 4)))
            operation_ids_before = set(operation_ledger.records()) if operation_ledger is not None else set()
            try:
                extra = self._create(
                    prompt, reasoning_budget, 1,
                    temperature=temp,
                    top_p=base_top_p,
                    seed=(realizer_seed + idx if realizer_seed is not None else None),
                )
                extra_choices = list(getattr(extra, "choices", []) or [])
            except Exception as exc:
                self._remote_fallback_error(exc)
                break
            if not extra_choices:
                self._remote_fallback_error(None)
                break
            extra_receipts = _operation_receipts(operation_ledger, operation_ids_before)
            choice = extra_choices[0]
            raw = getattr(getattr(choice, "message", None), "content", "") or ""
            data = _parse_json_object(raw)
            wf_spec, validation_error = _validated_workflow_spec(data, sketch, paper_contract=self.paper_contract)
            if evidence_state and evidence_state.get("task_rules"):
                wf_spec.repair_policy["task_rules"] = [
                    str(x).strip()
                    for x in (evidence_state.get("task_rules") or [])
                    if str(x).strip()
                ][:8]
            out.append(GeneratedWorkflow(
                reasoning="WorkflowSpec rendered deterministically",
                workflow_code=render_workflow(wf_spec, sketch),
                metadata={
                    "model": self.model_path,
                    "workflow_ir": True,
                    "workflow_spec": wf_spec.to_dict(),
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "replan": replan_state is not None,
                    "fallback_singleton": True,
                    "fallback_idx": idx,
                    "temperature": temp,
                    "top_p": base_top_p,
                    "workflow_spec_validation_error": validation_error,
                    "fallback": validation_error is not None,
                    "operation_receipts": extra_receipts,
                    **family_switch_metadata,
                },
            ))
        return out
