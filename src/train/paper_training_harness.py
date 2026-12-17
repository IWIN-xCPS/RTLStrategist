"""Execute Planner completions against a separately frozen training judge."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import uuid
from dataclasses import asdict
from urllib.parse import urlparse

from src.eval.runner import EvalConfig, EvalRunner, _attach_sea_diagnostics
from src.meta_agent.workflow_realizer import WorkflowRealizer
from src.train.strategy_data import _normalized_outcome
from src.utils.operation_ledger import OperationLedger, request_hash
from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime
from scripts.build_strategy_counterfactual_rollouts import _outcome

REALIZER_INPUT_COST_PER_1K = 0.0008
REALIZER_OUTPUT_COST_PER_1K = 0.0032
REALIZER_PRICE_SOURCE = "published_api_rates"


class CompletionSketch:
    """Expose the sampled Sketch to EvalRunner's normal candidate path."""

    def __init__(self, sketch):
        self.sketch = sketch

    def plan(self, spec):
        return self.sketch


def _load_judges(path: Path, expected_sha256: str) -> dict:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("training harness does not match its frozen SHA-256")
    judges = {}
    for line in payload.splitlines():
        row = json.loads(line)
        task_id = str(row["task_id"])
        if task_id in judges or row.get("partition") not in {"sft_train", "cfa_train"}:
            raise ValueError(f"duplicate or non-training judge: {task_id}")
        if not row.get("testbench") or not row.get("reference_rtl"):
            raise ValueError(f"locked training testbench/reference missing: {task_id}")
        judges[task_id] = row
    if not judges:
        raise ValueError("frozen training harness is empty")
    return judges


@lru_cache(maxsize=32)
def _verified_file(raw_path: str, expected_sha256: str, label: str) -> Path:
    path = Path(raw_path)
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected_sha256}, found {actual}")
    return path


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_sha256(value, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be a SHA-256 digest") from exc
    return value


def _resolve_receipt_path(raw_path: str, receipt_path: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else receipt_path.parent / path


def _load_operation_rows(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("schema") != OperationLedger.schema:
            raise ValueError(f"invalid operation ledger row: {path}")
        operation_id = str(row.get("operation_id") or "")
        if not operation_id:
            raise ValueError(f"operation ledger row has no operation_id: {path}")
        latest[operation_id] = row
    if not latest:
        raise ValueError(f"operation ledger is empty: {path}")
    return latest


def _verify_matched_initial_rtl_cache(
    cache_proof: dict,
    receipt_path: Path,
    *,
    expected_worker_model: str,
    expected_worker_config_sha256: str,
    expected_source_task: str,
) -> dict:
    if not isinstance(cache_proof, dict):
        raise ValueError(f"matched initial RTL cache proof must be an object: {receipt_path}")
    cache_path = _resolve_receipt_path(str(cache_proof.get("path") or ""), receipt_path)
    expected_sha256 = _require_sha256(
        cache_proof.get("sha256"), "matched initial RTL cache SHA-256",
    )
    if not cache_path.is_file() or _file_sha256(cache_path) != expected_sha256:
        raise ValueError(f"matched initial RTL cache hash mismatch: {receipt_path}")
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "cfa_matched_initial_rtl_v3":
        raise ValueError(f"matched initial RTL cache schema mismatch: {receipt_path}")
    if payload.get("complete") is not True:
        raise ValueError(f"matched initial RTL cache is incomplete: {receipt_path}")
    if str(payload.get("worker_model") or "") != expected_worker_model:
        raise ValueError(f"matched initial RTL cache worker mismatch: {receipt_path}")
    if str(payload.get("worker_config_sha256") or "") != expected_worker_config_sha256:
        raise ValueError(
            f"matched initial RTL cache worker config mismatch: {receipt_path}"
        )
    if str(payload.get("original_task_id") or "") != expected_source_task:
        raise ValueError(f"matched initial RTL cache task mismatch: {receipt_path}")
    cache_key = str(cache_proof.get("cache_key") or "")
    if not cache_key or cache_key != str(payload.get("cache_key") or ""):
        raise ValueError(f"matched initial RTL cache key mismatch: {receipt_path}")
    reused_calls = int(cache_proof.get("reused_initial_calls", 0) or 0)
    sequence = payload.get("rtl_sequence") or []
    if (
        reused_calls <= 0
        or not isinstance(sequence, list)
        or len(sequence) < 1
        or reused_calls > len(sequence)
    ):
        raise ValueError(f"matched initial RTL cache sequence invalid: {receipt_path}")
    return payload


def validate_execution_receipt(
    receipt_path: str | Path,
    *,
    expected_source_task: str | None = None,
    expected_artifact_id: str | None = None,
    expected_sketch: dict | None = None,
    expected_harness_sha256: str | None = None,
    expected_worker_model: str | None = None,
    expected_realizer_model: str | None = None,
) -> dict:
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError(f"execution receipt is not an object: {receipt_path}")
    if receipt.get("schema") != "rtlstrategist.grpo_cfa_execution_receipt.v2":
        raise ValueError(f"unsupported execution receipt schema: {receipt_path}")
    if receipt.get("status") != "succeeded":
        raise ValueError(f"execution receipt is not terminal: {receipt_path}")
    source_task = str(receipt.get("source_task") or "")
    artifact_id = str(receipt.get("artifact_id") or "")
    if not source_task or not artifact_id:
        raise ValueError(f"execution receipt lacks task/artifact identity: {receipt_path}")
    if expected_source_task is not None and source_task != expected_source_task:
        raise ValueError(f"execution receipt source task mismatch: {receipt_path}")
    if expected_artifact_id is not None and artifact_id != expected_artifact_id:
        raise ValueError(f"execution receipt artifact mismatch: {receipt_path}")
    if expected_sketch is not None and receipt.get("sketch") != expected_sketch:
        raise ValueError(f"execution receipt StrategySketch mismatch: {receipt_path}")
    _require_sha256(receipt.get("request_sha256"), "request_sha256")
    _require_sha256(receipt.get("planner_output_sha256"), "planner_output_sha256")

    outcome = receipt.get("outcome")
    if not isinstance(outcome, dict) or not isinstance(outcome.get("passed"), bool):
        raise ValueError(f"execution receipt has no normalized outcome: {receipt_path}")
    if int(outcome.get("eda_calls", 0) or 0) <= 0:
        raise ValueError(f"execution receipt lacks EDA/model evidence: {receipt_path}")

    frozen_harness = receipt.get("frozen_harness") or {}
    preflight = receipt.get("realizer_preflight") or {}
    harness_sha256 = _require_sha256(frozen_harness.get("sha256"), "frozen harness SHA-256")
    preflight_sha256 = _require_sha256(preflight.get("sha256"), "preflight SHA-256")
    if expected_harness_sha256 is not None and harness_sha256 != expected_harness_sha256:
        raise ValueError(f"execution receipt harness mismatch: {receipt_path}")
    _verified_file(str(frozen_harness.get("path") or ""), harness_sha256, "CFA training harness")
    _verified_file(str(preflight.get("path") or ""), preflight_sha256, "CFA Realizer quota preflight")
    worker_config_sha256 = _require_sha256(
        receipt.get("worker_model_config_sha256"), "worker model config SHA-256",
    )

    models = receipt.get("models") or {}
    realizer_model = str(models.get("realizer") or "")
    worker_model = str(models.get("worker") or "")
    if not realizer_model or not worker_model:
        raise ValueError(f"execution receipt lacks model identity: {receipt_path}")
    if expected_realizer_model is not None and realizer_model != expected_realizer_model:
        raise ValueError(f"execution receipt Realizer model mismatch: {receipt_path}")
    if expected_worker_model is not None and worker_model != expected_worker_model:
        raise ValueError(f"execution receipt worker model mismatch: {receipt_path}")
    matched_cache_proof = receipt.get("matched_initial_rtl_cache")
    matched_cache_verified = False
    if matched_cache_proof is not None:
        _verify_matched_initial_rtl_cache(
            matched_cache_proof,
            receipt_path,
            expected_worker_model=worker_model,
            expected_worker_config_sha256=worker_config_sha256,
            expected_source_task=source_task,
        )
        matched_cache_verified = True

    judge_identity = receipt.get("judge_identity") or {}
    if str(judge_identity.get("task_id") or "") != source_task:
        raise ValueError(f"execution receipt judge task mismatch: {receipt_path}")
    for field in (
        "description_sha256", "module_signature_sha256",
        "testbench_sha256", "reference_rtl_sha256",
    ):
        _require_sha256(judge_identity.get(field), field)

    ledger_identity = receipt.get("operation_ledger") or {}
    ledger_path = _resolve_receipt_path(str(ledger_identity.get("path") or ""), receipt_path)
    ledger_sha256 = _require_sha256(ledger_identity.get("sha256"), "operation ledger SHA-256")
    if _file_sha256(ledger_path) != ledger_sha256:
        raise ValueError(f"operation ledger hash mismatch: {receipt_path}")
    ledger_rows = _load_operation_rows(ledger_path)
    operations = receipt.get("operations")
    if not isinstance(operations, list) or not operations:
        raise ValueError(f"execution receipt has no operations: {receipt_path}")
    operation_ids: set[str] = set()
    roles: set[str] = set()
    usage_totals = {
        "realizer": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "worker": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    realizer_cost = 0.0
    for operation in operations:
        if not isinstance(operation, dict):
            raise ValueError(f"invalid execution operation: {receipt_path}")
        operation_id = str(operation.get("operation_id") or "")
        if not operation_id or operation_id in operation_ids or operation_id not in ledger_rows:
            raise ValueError(f"execution operation is absent or duplicated: {receipt_path}")
        operation_ids.add(operation_id)
        role = str(operation.get("role") or "")
        expected_model = realizer_model if role == "realizer" else worker_model if role == "worker" else ""
        if not expected_model:
            raise ValueError(f"execution operation has an invalid role: {receipt_path}")
        roles.add(role)
        ledger_row = ledger_rows[operation_id]
        for field in ("model", "request_hash", "response_sha256", "status", "usage"):
            if operation.get(field) != ledger_row.get(field):
                raise ValueError(f"execution operation {field} mismatch: {operation_id}")
        _require_sha256(operation.get("request_hash"), f"{operation_id} request_hash")
        _require_sha256(operation.get("response_sha256"), f"{operation_id} response_sha256")
        if operation.get("model") != expected_model:
            raise ValueError(f"execution operation model mismatch: {operation_id}")
        if operation.get("status") != "succeeded" or ledger_row.get("usage_status") != "known":
            raise ValueError(f"execution operation is not a known terminal success: {operation_id}")
        usage = operation.get("usage") or {}
        for key in usage_totals[role]:
            usage_totals[role][key] += int(usage.get(key, 0) or 0)
        if role == "realizer":
            estimated_cost = round(
                int(usage.get("prompt_tokens", 0) or 0) / 1000 * REALIZER_INPUT_COST_PER_1K
                + int(usage.get("completion_tokens", 0) or 0) / 1000 * REALIZER_OUTPUT_COST_PER_1K,
                10,
            )
            if operation.get("cost_status") != "estimated_published_rate":
                raise ValueError(f"Realizer operation lacks published-rate cost: {operation_id}")
            if operation.get("price_source") != REALIZER_PRICE_SOURCE:
                raise ValueError(f"Realizer operation price source mismatch: {operation_id}")
            if operation.get("quota_status") != "preflight_verified":
                raise ValueError(f"Realizer operation lacks quota preflight: {operation_id}")
            if operation.get("quota_preflight_sha256") != preflight_sha256:
                raise ValueError(f"Realizer operation preflight hash mismatch: {operation_id}")
            realizer_cost += estimated_cost
        else:
            estimated_cost = 0
            if operation.get("cost_status") != "not_applicable_local":
                raise ValueError(f"worker operation cost is not local: {operation_id}")
            if operation.get("quota_status") != "not_applicable_local":
                raise ValueError(f"worker operation quota is not local: {operation_id}")
        if float(operation.get("estimated_cost_usd", -1) or 0) != estimated_cost:
            raise ValueError(f"execution operation cost mismatch: {operation_id}")
        for field in (
            "cost_status", "estimated_cost_usd", "price_source",
            "quota_status", "quota_preflight_sha256",
        ):
            if operation.get(field) != ledger_row.get(field):
                raise ValueError(f"execution operation {field} mismatch: {operation_id}")
    expected_roles = ({"realizer", "worker"}, {"realizer"}) if matched_cache_verified else ({"realizer", "worker"},)
    if roles not in expected_roles or operation_ids != set(ledger_rows):
        raise ValueError(f"execution receipt operation set mismatch: {receipt_path}")
    if int(outcome.get("model_tokens", 0) or 0) <= 0:
        if not (
            matched_cache_verified
            and roles == {"realizer"}
            and int(usage_totals["realizer"].get("total_tokens", 0) or 0) > 0
        ):
            raise ValueError(f"execution receipt lacks EDA/model evidence: {receipt_path}")
    if receipt.get("usage") != usage_totals:
        raise ValueError(f"execution receipt usage totals mismatch: {receipt_path}")
    costs = receipt.get("costs") or {}
    realizer_costs = costs.get("realizer") or {}
    worker_costs = costs.get("worker") or {}
    if float(realizer_costs.get("estimated_cost_usd", -1) or 0) != round(realizer_cost, 10):
        raise ValueError(f"execution receipt Realizer cost mismatch: {receipt_path}")
    if realizer_costs.get("cost_status") != "estimated_published_rate" or realizer_costs.get("price_source") != REALIZER_PRICE_SOURCE:
        raise ValueError(f"execution receipt Realizer cost provenance mismatch: {receipt_path}")
    if worker_costs.get("estimated_cost_usd") != 0 or worker_costs.get("cost_status") != "not_applicable_local":
        raise ValueError(f"execution receipt worker cost mismatch: {receipt_path}")
    worker_config_sha256 = _require_sha256(
        receipt.get("worker_model_config_sha256"), "worker model config SHA-256",
    )
    worker_config_proof = receipt.get("worker_model_config") or {}
    worker_config_path = _resolve_receipt_path(
        str(worker_config_proof.get("path") or ""), receipt_path,
    )
    if worker_config_proof.get("sha256") != worker_config_sha256:
        raise ValueError(f"execution receipt worker config proof mismatch: {receipt_path}")
    if _file_sha256(worker_config_path) != worker_config_sha256:
        raise ValueError(f"execution receipt worker config hash mismatch: {receipt_path}")

    artifacts = receipt.get("artifacts") or {}
    resolved_artifacts: dict[str, Path] = {}
    for field in ("result", "sealed_verdict", "sealed_receipt", "final_rtl"):
        identity = artifacts.get(field) or {}
        path = _resolve_receipt_path(str(identity.get("path") or ""), receipt_path)
        expected_sha256 = _require_sha256(identity.get("sha256"), f"{field} SHA-256")
        if _file_sha256(path) != expected_sha256:
            raise ValueError(f"execution artifact {field} hash mismatch: {receipt_path}")
        resolved_artifacts[field] = path
    final_rtl_hash_path = resolved_artifacts["final_rtl"].with_suffix(".sha256")
    if final_rtl_hash_path.read_text(encoding="utf-8").strip() != artifacts["final_rtl"]["sha256"]:
        raise ValueError(f"final RTL sidecar hash mismatch: {receipt_path}")
    sealed_receipt = json.loads(resolved_artifacts["sealed_receipt"].read_text(encoding="utf-8"))
    if sealed_receipt.get("schema_version") != "rtlstrategist.sealed_judge_receipt.v1":
        raise ValueError(f"sealed judge receipt schema mismatch: {receipt_path}")
    if sealed_receipt.get("status") != "succeeded":
        raise ValueError(f"sealed judge is not terminal: {receipt_path}")
    verdict_sha256 = _require_sha256(sealed_receipt.get("verdict_sha256"), "sealed verdict SHA-256")
    if verdict_sha256 != artifacts["sealed_verdict"]["sha256"]:
        raise ValueError(f"sealed verdict hash mismatch: {receipt_path}")
    verdict = json.loads(resolved_artifacts["sealed_verdict"].read_text(encoding="utf-8"))
    if not isinstance(verdict.get("passed"), bool) or verdict["passed"] != outcome["passed"]:
        raise ValueError(f"sealed verdict disagrees with execution outcome: {receipt_path}")
    if sealed_receipt.get("verdict") != verdict:
        raise ValueError(f"sealed receipt verdict mismatch: {receipt_path}")
    return receipt


def build_executor(_cfg, *, output_root: Path | None = None):
    """Construct the online reward executor from an explicit, frozen panel."""
    from src.train.strategy_grpo import _parse_planner_output

    harness_sha256 = os.environ["RTLSTRATEGIST_CFA_TRAINING_HARNESS_SHA256"]
    harness_path = _verified_file(
        os.environ["RTLSTRATEGIST_CFA_TRAINING_HARNESS"], harness_sha256, "CFA training harness",
    )
    judges = _load_judges(harness_path, harness_sha256)
    preflight_path = _verified_file(
        os.environ["RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT"],
        os.environ["RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256"],
        "CFA Realizer quota preflight",
    )
    worker_config_sha256 = _require_sha256(
        os.environ["RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256"], "RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256",
    )
    worker_model_path = Path(os.environ["RTLSTRATEGIST_CFA_WORKER_MODEL_PATH"])
    worker_config_path = _verified_file(
        str(worker_model_path / "config.json"), worker_config_sha256,
        "CFA worker model config",
    )
    worker_url = os.environ["RTLSTRATEGIST_CFA_WORKER_BASE_URL"]
    if urlparse(worker_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("CFA worker must use a local loopback endpoint")
    worker_model = os.environ["RTLSTRATEGIST_CFA_WORKER_MODEL"]
    realizer_url = os.environ["RTLSTRATEGIST_CFA_REALIZER_BASE_URL"]
    realizer_model = os.environ["RTLSTRATEGIST_CFA_REALIZER_MODEL"]
    key_env = os.environ.get("RTLSTRATEGIST_CFA_REALIZER_API_KEY_ENV")
    if urlparse(realizer_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        if not key_env or not os.environ.get(key_env):
            raise ValueError(
                "Non-loopback CFA realizer requires RTLSTRATEGIST_CFA_REALIZER_API_KEY_ENV pointing to a set API key"
            )
    root = Path(output_root if output_root is not None else os.environ["RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS"]).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def execute(*, planner_output, example_type, spec, previous_sketch,
                execution_state, task_id, repeat_index=None, artifact_id=None,
                capture_revision_context=False, intervention_field=None):
        if example_type not in {"initial", "adaptive"}:
            raise ValueError(f"unsupported Planner completion type: {example_type}")
        if example_type == "adaptive" and not execution_state:
            raise ValueError("adaptive execution requires the public incumbent state")
        task_id = task_id or spec.get("task_id")
        judge = judges[task_id]
        for field in ("description", "module_signature"):
            if str(judge.get(field) or "").strip() != str(spec.get(field) or "").strip():
                raise ValueError(f"online completion does not match frozen task {task_id}")
        from src.meta_agent.strategy_sketch import normalize_strategy_sketch

        card = normalize_strategy_sketch(
            _parse_planner_output(planner_output, example_type, previous_sketch)
        )
        artifact_id = artifact_id or "online-" + uuid.uuid4().hex
        artifact_path = Path(artifact_id)
        if artifact_path.is_absolute() or ".." in artifact_path.parts:
            raise ValueError("CFA artifact_id must be a safe relative identifier")
        local_spec = {
            "task_id": artifact_id,
            "description": judge["description"],
            "module_signature": judge["module_signature"],
            "testbench": judge["testbench"],
            "public_testbench": judge.get("public_testbench"),
            "reference_rtl": judge.get("reference_rtl"),
            "metadata": {"grpo_cfa_original_task_id": task_id},
        }
        if repeat_index is not None:
            local_spec["metadata"]["grpo_cfa_repeat_index"] = repeat_index
        variant = (spec.get("metadata") or {}).get("grpo_cfa_variant")
        if intervention_field is not None or variant == "__baseline__":
            local_spec["metadata"]["grpo_cfa_variant"] = intervention_field or variant
        request_identity = {
            "planner_output": planner_output,
            "example_type": example_type,
            "spec": spec,
            "previous_sketch": previous_sketch,
            "execution_state": execution_state,
            "task_id": task_id,
            "repeat_index": repeat_index,
            "intervention_field": intervention_field,
        }
        realizer = WorkflowRealizer(
            model_path=realizer_model, base_url=realizer_url,
            api_key=os.environ[key_env] if key_env else "local",
            sampling={"temperature": 0.2}, realization_mode="typed", paper_contract=True,
        )
        workdir = root / artifact_id
        runtime = WorkflowRuntime(
            LLMConfig(backend="openai", model=worker_model, base_url=worker_url,
                      api_key="local", temperature=0.2,
                      max_tokens=int(os.getenv("RTLSTRATEGIST_CFA_WORKER_MAX_TOKENS", "4096"))),
            workdir=workdir / "work", stub_unused_workers=False, stub_planner=False,
        )
        runner = EvalRunner(
            realizer, runtime, artifacts_dir=workdir / "artifacts",
            config=EvalConfig(
                n_candidates=1,
                candidate_budget_cap=1,
                pass_k=(1,),
                reasoning_budget=int(os.getenv("RTLSTRATEGIST_CFA_REALIZER_MAX_TOKENS", "1536")),
                timeout_sec=int(os.getenv("RTLSTRATEGIST_CFA_TASK_TIMEOUT_SEC", "920")),
                strategy_planner=CompletionSketch(card), preserve_strategy_resources=True,
                oracle_isolation=True, golden_tb_feedback=False,
                use_official_aux_verifier=False, official_repair_top_k=0,
                official_simulator="iverilog",
                official_timeout_sec=int(os.getenv("RTLSTRATEGIST_CFA_OFFICIAL_TIMEOUT_SEC", "120")),
                capture_public_replan_state=capture_revision_context,
                replay_public_replan_state=execution_state or None,
            ),
        )
        ledger_path = workdir / "worker.operations.jsonl"
        ledger_run_id = os.getenv("RTLSTRATEGIST_RUN_ID") or "grpo-cfa"
        ledger = OperationLedger(
            ledger_path,
            run_id=ledger_run_id,
        )
        is_main_thread = threading.current_thread() is threading.main_thread()
        previous_ledger_env = os.environ.get("RTLSTRATEGIST_OPERATION_LEDGER_PATH")
        if is_main_thread:
            os.environ["RTLSTRATEGIST_OPERATION_LEDGER_PATH"] = str(ledger_path)
        try:
            with ledger.scope():
                result = runner.run_one(local_spec)
        finally:
            if is_main_thread:
                if previous_ledger_env is None:
                    os.environ.pop("RTLSTRATEGIST_OPERATION_LEDGER_PATH", None)
                else:
                    os.environ["RTLSTRATEGIST_OPERATION_LEDGER_PATH"] = previous_ledger_env
        ledger = OperationLedger(ledger_path, run_id=ledger_run_id)
        if len(result.candidates) != 1:
            raise RuntimeError(f"CFA rollout must execute exactly one candidate: {task_id}")
        candidate = result.candidates[0]
        if candidate.get("infra_unresolved"):
            raise RuntimeError(f"training execution has unresolved infrastructure results: {task_id}")
        generator_metadata = candidate.get("generator_metadata") or {}
        if generator_metadata.get("model") != realizer_model:
            raise RuntimeError(f"CFA rollout Realizer model mismatch: {task_id}")
        if generator_metadata.get("fallback") is not False:
            raise RuntimeError(f"CFA rollout used a Realizer fallback: {task_id}")
        _attach_sea_diagnostics(result)
        row = asdict(result)
        row["pass_at_k"] = {str(k): v for k, v in result.pass_at_k.items()}
        result_path = workdir / "artifacts" / artifact_id / "result.json"
        verdict_path = workdir / "artifacts" / artifact_id / "sealed_official_verdict.json"
        sealed_receipt_path = workdir / "artifacts" / artifact_id / "sealed_official_receipt.json"
        final_rtl_path = workdir / "artifacts" / artifact_id / "final_selected_rtl.sv"
        final_rtl_hash_path = workdir / "artifacts" / artifact_id / "final_selected_rtl.sha256"
        required = (result_path, verdict_path, sealed_receipt_path, final_rtl_path, final_rtl_hash_path)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError(f"CFA rollout missing executed/judged artifacts: {missing}")
        sealed_receipt = json.loads(sealed_receipt_path.read_text(encoding="utf-8"))
        if sealed_receipt.get("status") != "succeeded":
            raise RuntimeError(f"CFA sealed judge is not terminal: {task_id}")
        if sealed_receipt.get("verdict_sha256") != _file_sha256(verdict_path):
            raise RuntimeError(f"CFA sealed verdict hash mismatch: {task_id}")
        final_rtl_sha256 = _file_sha256(final_rtl_path)
        if final_rtl_hash_path.read_text(encoding="utf-8").strip() != final_rtl_sha256:
            raise RuntimeError(f"CFA final RTL hash mismatch: {task_id}")

        operations = []
        usage_totals = {
            "realizer": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "worker": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        for operation_id, operation in sorted(ledger.records().items()):
            model = str(operation.get("model") or "")
            role = "realizer" if model == realizer_model else "worker" if model == worker_model else ""
            if not role:
                raise RuntimeError(f"CFA operation has an unexpected model: {model}")
            if operation.get("status") != "succeeded" or operation.get("usage_status") != "known":
                raise RuntimeError(f"CFA operation is not a known terminal success: {operation_id}")
            if not operation.get("request_hash") or not operation.get("response_sha256"):
                raise RuntimeError(f"CFA operation is missing request/response identity: {operation_id}")
            usage = operation.get("usage") or {}
            for key in usage_totals[role]:
                usage_totals[role][key] += int(usage.get(key, 0) or 0)
            if role == "realizer":
                estimated_cost = round(
                    int(usage.get("prompt_tokens", 0) or 0) / 1000 * REALIZER_INPUT_COST_PER_1K
                    + int(usage.get("completion_tokens", 0) or 0) / 1000 * REALIZER_OUTPUT_COST_PER_1K,
                    10,
                )
                cost_status = "estimated_published_rate"
                price_source = REALIZER_PRICE_SOURCE
            else:
                estimated_cost = 0
                cost_status = "not_applicable_local"
                price_source = None
            ledger.mark(
                operation_id,
                "succeeded",
                cost_status=cost_status,
                estimated_cost_usd=estimated_cost,
                price_source=price_source,
                quota_status="preflight_verified" if role == "realizer" else "not_applicable_local",
                quota_preflight_sha256=(
                    os.environ["RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256"] if role == "realizer" else None
                ),
            )
            operations.append({
                "operation_id": operation_id,
                "role": role,
                "model": model,
                "request_hash": operation.get("request_hash"),
                "response_sha256": operation.get("response_sha256"),
                "status": operation.get("status"),
                "usage": usage,
                "cost_status": cost_status,
                "estimated_cost_usd": estimated_cost,
                "price_source": price_source,
                "quota_status": (
                    "preflight_verified" if role == "realizer"
                    else "not_applicable_local"
                ),
                "quota_preflight_sha256": (
                    os.environ["RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256"]
                    if role == "realizer" else None
                ),
            })
        cfa_initial_rtl = (candidate.get("token_usage") or {}).get("cfa_initial_rtl") or {}
        reused_initial = (
            cfa_initial_rtl.get("mode") == "candidate_reuse"
            and cfa_initial_rtl.get("initial_generate_reused_from_cache") is True
        )
        matched_initial_rtl_cache = None
        if reused_initial:
            matched_initial_rtl_cache = {
                "path": str(cfa_initial_rtl.get("cache_path") or ""),
                "sha256": str(cfa_initial_rtl.get("cache_sha256") or ""),
                "cache_key": str(cfa_initial_rtl.get("cache_key") or ""),
                "reused_initial_calls": int(cfa_initial_rtl.get("reused_initial_calls", 0) or 0),
            }
            _verify_matched_initial_rtl_cache(
                matched_initial_rtl_cache,
                workdir / "receipt.json",
                expected_worker_model=worker_model,
                expected_worker_config_sha256=worker_config_sha256,
                expected_source_task=task_id,
            )
        roles = {operation["role"] for operation in operations}
        if reused_initial:
            if "realizer" not in roles or not roles.issubset({"realizer", "worker"}):
                raise RuntimeError(f"CFA rollout lacks Realizer or worker operations: {task_id}")
        elif roles != {"realizer", "worker"}:
            raise RuntimeError(f"CFA rollout lacks Realizer or worker operations: {task_id}")
        realizer_cost = round(sum(
            float(operation["estimated_cost_usd"]) for operation in operations
            if operation["role"] == "realizer"
        ), 10)
        raw = _outcome(row, result_path)
        outcome = _normalized_outcome(raw)
        receipt_path = workdir / "receipt.json"
        evidence = {
            "schema": "rtlstrategist.grpo_cfa_execution_receipt.v2",
            "status": "succeeded",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_task": task_id,
            "artifact_id": artifact_id,
            "request_sha256": request_hash(request_identity),
            "planner_output_sha256": hashlib.sha256(str(planner_output).encode("utf-8")).hexdigest(),
            "sketch": card.to_dict(),
            "outcome": outcome,
            "frozen_harness": {"path": str(harness_path), "sha256": harness_sha256},
            "realizer_preflight": {
                "path": str(preflight_path),
                "sha256": os.environ["RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256"],
            },
            "worker_model_config_sha256": worker_config_sha256,
            "worker_model_config": {
                "path": str(worker_config_path.resolve()),
                "sha256": worker_config_sha256,
            },
            "models": {"realizer": realizer_model, "worker": worker_model},
            "judge_identity": {
                "task_id": task_id,
                "description_sha256": hashlib.sha256(str(judge["description"]).encode("utf-8")).hexdigest(),
                "module_signature_sha256": hashlib.sha256(str(judge["module_signature"]).encode("utf-8")).hexdigest(),
                "testbench_sha256": hashlib.sha256(str(judge["testbench"]).encode("utf-8")).hexdigest(),
                "reference_rtl_sha256": hashlib.sha256(str(judge["reference_rtl"]).encode("utf-8")).hexdigest(),
            },
            "operation_ledger": {
                "path": str(workdir / "worker.operations.jsonl"),
                "sha256": _file_sha256(workdir / "worker.operations.jsonl"),
            },
            "operations": operations,
            "usage": usage_totals,
            "costs": {
                "realizer": {
                    "estimated_cost_usd": realizer_cost,
                    "cost_status": "estimated_published_rate",
                    "price_source": REALIZER_PRICE_SOURCE,
                },
                "worker": {"estimated_cost_usd": 0, "cost_status": "not_applicable_local"},
            },
            "artifacts": {
                "result": {"path": str(result_path), "sha256": _file_sha256(result_path)},
                "sealed_verdict": {"path": str(verdict_path), "sha256": _file_sha256(verdict_path)},
                "sealed_receipt": {"path": str(sealed_receipt_path), "sha256": _file_sha256(sealed_receipt_path)},
                "final_rtl": {"path": str(final_rtl_path), "sha256": final_rtl_sha256},
            },
        }
        if matched_initial_rtl_cache is not None:
            evidence["matched_initial_rtl_cache"] = matched_initial_rtl_cache
        if capture_revision_context:
            evidence["public_replan_contexts"] = [
                {"candidate": candidate["original_candidate_index"], "state": candidate["public_replan_state"]}
                for candidate in row["candidates"] if candidate.get("public_replan_state")
            ]
        temporary = receipt_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, receipt_path)
        return {
            **outcome,
            "execution_receipt": str(receipt_path),
            "execution_receipt_sha256": _file_sha256(receipt_path),
            "operation_ledger": str(workdir / "worker.operations.jsonl"),
            "operation_ledger_sha256": evidence["operation_ledger"]["sha256"],
            "operation_count": len(operations),
        }

    execute.output_root = root
    return execute
