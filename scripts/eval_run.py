"""Evaluate RTL designs with a Planner, Workflow Realizer, runtime, and sealed judge.

See docs/reproduction.md for model endpoints and benchmark commands.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.env import load_dotenv
from src.utils.openai_usage_capture import patch_openai_usage_capture

load_dotenv()

from src.eval.loader import BenchmarkLoader
from src.eval.artifact_integrity import check_task_ids, digest, load_result
from src.eval.paper_models import PAPER_MODEL_PROFILES, validate_paper_models
from src.eval.runner import EvalConfig, EvalRunner, build_evaluation_report
from src.eval.trace_logger import TraceLogger
from src.eval.ablation_controls import FixedTypedContractRealizer, FixedWorkflowGenerator
from src.meta_agent.budget_planner import BudgetPlanner
from src.meta_agent.experience_memory import ExperienceMemory
from src.meta_agent.skill_library import SkillLibrary
from src.meta_agent.sketch_planner import SketchPlanner
from src.meta_agent.strategy_sketch import (
    WORKFLOW_FAMILIES,
    normalize_strategy_sketch,
    validate_strategy_sketch,
)
from src.meta_agent.workflow_realizer import WorkflowRealizer
from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime


_RUNTIME_IDENTITY_DEFAULTS = {
    "RTLSTRATEGIST_FORCE_STUB_WORKFLOW_AUX": "0",
    "RTLSTRATEGIST_BEST_RTL_ROLLBACK": "1",
    "RTLSTRATEGIST_INFRA_RETRY_MAX": "5",
    "RTLSTRATEGIST_CAND_TIMEOUT_SEC": "",
    "RTLSTRATEGIST_CAND_WALL_TIMEOUT_SEC": "",
    "RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_SEC": "",
    "RTLSTRATEGIST_CAND_TOTAL_TIMEOUT_MAX_SEC": "",
    "RTLSTRATEGIST_CAND_PARALLEL": "",
    "RTLSTRATEGIST_RTL_RAG": "0",
    "RTLSTRATEGIST_HINT_TRAJECTORY": "0",
    "RTLSTRATEGIST_DESIGNER_TIMEOUT_SEC": "0",
    "RTLSTRATEGIST_LOCALIZER_TIMEOUT_SEC": "0",
    "RTLSTRATEGIST_DESIGNER_TRUNC_FALLBACK": "",
    "RTLSTRATEGIST_DESIGNER_ENFORCE_EXPECTED_TOP_MODULE": "",
    "RTLSTRATEGIST_JSON_OBJECT_MODE": "",
}


def _runtime_identity_controls() -> dict[str, str]:
    controls = {
        key: os.getenv(key, default)
        for key, default in _RUNTIME_IDENTITY_DEFAULTS.items()
    }
    for key, value in os.environ.items():
        if key.startswith(("RTLSTRATEGIST_STRATEGY_MIN_", "RTLSTRATEGIST_STRATEGY_MAX_")):
            controls[key] = value
    return controls


def _compute_run_identities(args: argparse.Namespace) -> tuple[str, str]:
    transient = {
        "workdir", "output", "artifacts_dir", "trace_dir", "num_shards", "shard_id",
        "resume_from_artifacts", "merge_artifacts_only", "dataset_jsonl", "limit", "task_id_file",
    }
    settings = {k: v for k, v in vars(args).items() if k not in transient}
    settings["seed"] = os.getenv("RTLSTRATEGIST_EVAL_SEED")
    settings["release"] = "1.0.0"
    settings["runtime_controls"] = _runtime_identity_controls()
    settings["harness_seed"] = os.getenv("RTLSTRATEGIST_CVDP_HARNESS_SEED", "75031")
    for key in ("strategy_manifest", "family_labels_json", "fixed_workflow", "skill_pool_ood", "annotations_jsonl"):
        path = settings.get(key)
        if path and Path(path).is_file():
            settings[key] = Path(path).read_text(encoding="utf-8")
    identity = digest(settings)
    dataset_settings = {"seed", "benchmark", "subset", "public_testbench_dir", "annotations_jsonl"}
    experiment_identity = digest({k: v for k, v in settings.items() if k not in dataset_settings})
    return identity, experiment_identity


def _parse_pass_k(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


def _partition_then_resume(
    specs: list[dict],
    *,
    shard_id: int,
    num_shards: int,
    artifacts_dir: Path | None,
    resume: bool,
    identity: str | None = None,
) -> tuple[list[dict], int, int]:
    check_task_ids(specs)
    shard_specs = [
        row for index, row in enumerate(specs)
        if index % num_shards == shard_id
    ]
    shard_size = len(shard_specs)
    if not resume or artifacts_dir is None:
        return shard_specs, shard_size, 0

    def _done(spec: dict) -> bool:
        try:
            return load_result(artifacts_dir, spec, identity)["eval_status"] in {"pass", "rtl_fail"}
        except (OSError, ValueError, TypeError):
            return False

    remaining = [row for row in shard_specs if not _done(row)]
    return remaining, shard_size, shard_size - len(remaining)


def _merge_artifact_results_into_report(
    target_specs: list[dict],
    artifacts_dir: Path,
    base_report: dict | None,
    output_path: Path,
    *,
    pass_k: tuple[int, ...] = (1,),
    identity: str | None = None,
    protocol: dict | None = None,
    strict_rase: bool = False,
    default_meta_model: str | None = None,
    default_strategy_model: str | None = None,
) -> dict:
    """Rebuild a unified report from per-task result.json artifacts and atomically write output_path."""
    check_task_ids(target_specs)
    if not target_specs:
        raise ValueError("refusing to merge an empty panel")
    per_spec = []
    problems = []
    for row in target_specs:
        try:
            per_spec.append(load_result(artifacts_dir, row, identity))
        except (OSError, ValueError, TypeError) as exc:
            problems.append(f"{row['task_id']}: {exc}")
    if problems:
        raise ValueError("incomplete or stale artifacts: " + "; ".join(problems))

    def _sum_role_usage(role_key: str) -> dict[str, int]:
        out: dict[str, int] = {"prompt": 0, "completion": 0, "calls": 0}
        for item in per_spec:
            mtu = item.get("model_token_usage") or {}
            role = mtu.get(role_key)
            if isinstance(role, dict):
                out["prompt"] += int(role.get("prompt", 0) or 0)
                out["completion"] += int(role.get("completion", 0) or 0)
                out["calls"] += int(role.get("calls", 0) or 0)
                if role.get("unknown"):
                    out["unknown"] = out.get("unknown", 0) + int(role["unknown"])
        return out

    base = dict(base_report or {})
    base_tu = base.get("token_usage") if isinstance(base.get("token_usage"), dict) else {}
    meta_usage = _sum_role_usage("workflow_realizer")
    if not any(meta_usage.values()) and isinstance(base_tu.get("meta_agent"), dict):
        meta_usage = dict(base_tu["meta_agent"])
    strategy_usage = _sum_role_usage("strategy_planner")
    if not any(strategy_usage.values()) and isinstance(base_tu.get("strategy_planner"), dict):
        strategy_usage = dict(base_tu["strategy_planner"])
    budget_usage = _sum_role_usage("budget_judge")
    if not any(budget_usage.values()) and isinstance(base_tu.get("budget_judge"), dict):
        budget_usage = dict(base_tu["budget_judge"])

    first_roles = next(
        (item.get("model_roles") for item in per_spec if isinstance(item.get("model_roles"), dict)),
        {},
    )
    proto_roles = (protocol or {}).get("model_roles") or (base.get("protocol") or {}).get("model_roles") or {}
    meta_model = str(first_roles.get("realizer") or proto_roles.get("realizer") or default_meta_model or "local-workflow-realizer")
    strategy_model = str(first_roles.get("planner") or proto_roles.get("planner") or default_strategy_model or "local")
    cand_wall_sec = sum(
        float(c.get("wall_time_sec", 0.0) or 0.0)
        for item in per_spec
        for c in (item.get("candidates") or [])
        if isinstance(c, dict)
    )
    wall_sec = float(cand_wall_sec if cand_wall_sec > 0.0 else (base.get("wall_time_sec") or 0.0))
    effective_protocol = protocol if protocol is not None else base.get("protocol")
    rebuilt = build_evaluation_report(
        per_spec,
        pass_k=pass_k,
        wall_time_sec=wall_sec,
        meta_usage=meta_usage,
        budget_usage=budget_usage,
        strategy_usage=strategy_usage,
        meta_model=meta_model,
        strategy_model=strategy_model,
        protocol=effective_protocol,
        strict_rase=strict_rase,
    )
    merged = {**base, **rebuilt}
    merged["per_spec"] = per_spec
    merged["incomplete_infra_tasks"] = [
        str(item["task_id"])
        for item in per_spec
        if item.get("eval_status") == "incomplete_infra"
    ]
    merged["merged_from_artifacts"] = True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(merged, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, output_path)
    return merged


class FamilyInterventionPlanner:
    def __init__(self, planner, labels: dict[str, dict], intervention: str) -> None:
        if intervention not in {"frozen_correct", "predeclared_wrong"}:
            raise ValueError(f"unknown family intervention: {intervention}")
        self.planner = planner
        self.labels = labels
        self.intervention = intervention

    @property
    def model(self):
        return getattr(self.planner, "model", None)

    @property
    def usage_total(self):
        return getattr(self.planner, "usage_total", {})

    def plan(self, spec):
        card = self.planner.plan(spec)
        task_id = str(spec.get("task_id") or "")
        if task_id not in self.labels:
            raise ValueError(f"missing frozen family label for {task_id}")
        key = "correct_family" if self.intervention == "frozen_correct" else "wrong_family"
        family = str(self.labels[task_id].get(key) or "")
        if family not in WORKFLOW_FAMILIES:
            raise ValueError(f"invalid {key} for {task_id}: {family}")
        data = card.to_dict()
        data["workflow_family"] = family
        validate_strategy_sketch(data)
        return normalize_strategy_sketch(data)


class ManifestStrategyPlanner:
    """Return a frozen per-task StrategySketch for controlled CFA rollouts."""

    def __init__(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = payload.get("tasks") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError("strategy manifest must contain a non-empty tasks list")
        self.cards = {}
        for row in rows:
            task_id = str(row.get("task_id") or "") if isinstance(row, dict) else ""
            if not task_id or not isinstance(row.get("strategy_sketch"), dict):
                raise ValueError("each strategy manifest row needs task_id and strategy_sketch")
            if task_id in self.cards:
                raise ValueError(f"duplicate task_id in strategy manifest: {task_id}")
            validate_strategy_sketch(row["strategy_sketch"])
            self.cards[task_id] = normalize_strategy_sketch(row["strategy_sketch"])
        self.model = "frozen-strategy-manifest"
        self.usage_total = {"prompt": 0, "completion": 0, "calls": 0}

    def plan(self, spec):
        task_id = str(spec.get("task_id") or "")
        if task_id not in self.cards:
            raise ValueError(f"strategy manifest has no row for {task_id}")
        return self.cards[task_id]


def _load_family_labels(path: str) -> dict[str, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("tasks") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("family label file must contain a non-empty tasks list")
    labels = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get("task_id"):
            raise ValueError("each family label row must contain task_id")
        labels[str(row["task_id"])] = row
    return labels


def main() -> None:
    patch_openai_usage_capture()
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="workflow realizer model path or name")
    p.add_argument("--benchmark", required=True,
                   choices=["cvdp", "chipbench", "cfa", "rtllm-v2",
                            "rtllm-v2.0", "verilogeval-v2", "verilogeval-v2-ext"])
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--dataset-jsonl", default=None,
                   help="path to the benchmark JSONL file")
    p.add_argument("--subset", default=None)
    p.add_argument("--task-id-file", default=None,
                   help="restrict evaluation to task_ids listed in this file (one per line)")
    p.add_argument("--pass-k", default="1,3,5",
                   help="comma-separated, e.g. 1,3,5; pass_at_k requires n_candidates >= k")
    p.add_argument("--n-candidates", type=int, default=1)
    p.add_argument("--reasoning-budget", type=int, default=4096)
    p.add_argument("--timeout-sec", type=int, default=600)
    p.add_argument("--max-workflow-calls", type=int, default=None,
                   help="hard cap on runtime tool calls per workflow execution")
    p.add_argument("--limit", type=int, default=None,
                   help="only run first N specs (debugging)")
    p.add_argument("--output", required=True)
    p.add_argument("--workdir", default="runs/eval")
    p.add_argument("--trace-dir", default=None)
    p.add_argument("--vllm-base-url", default="http://localhost:8000/v1")
    p.add_argument("--worker-model", default=None,
                   help="model used by EDA-helping workers (defaults to policy)")
    p.add_argument("--worker-base-url", default=None,
                   help="separate base_url for workers/designer; "
                        "default = --vllm-base-url (shared with workflow realizer)")
    p.add_argument("--worker-api-key-env", default=None,
                   help="env var holding worker api key (use with --worker-base-url)")
    p.add_argument("--worker-max-tokens", type=int, default=None,
                   help="max_tokens for worker/designer LLM "
                        "(default 32768 for remote OpenAI-compatible endpoints, else 4096)")
    p.add_argument("--worker-temperature", type=float, default=None,
                   help="sampling temperature for worker/designer LLM (default LLMConfig value)")
    p.add_argument("--enable-budget", action="store_true",
                   help="per-spec budget cap via BudgetPlanner (LLM+heuristic)")
    p.add_argument("--budget-judge-model", default="gemini-3-pro",
                   help="model used by BudgetPlanner (default: gemini-3-pro)")
    p.add_argument("--budget-judge-base-url", default=None,
                   help="base_url for judge model (default $OPENAI_BASE_URL)")
    p.add_argument("--budget-judge-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--enable-experience", action="store_true",
                   help="few-shot recall via ExperienceMemory (in-memory by default)")
    p.add_argument("--experience-path", default=None,
                   help="if set, persist ExperienceMemory to/from this JSON file")
    p.add_argument("--enable-tiers", action="store_true",
                   help="route LLM workers to different models by SpecBudget complexity")
    p.add_argument("--tier-simple", default="gpt-4o-mini")
    p.add_argument("--tier-standard", default="gemini-3-pro")
    p.add_argument("--tier-complex", default="gemini-3-pro")
    p.add_argument("--tier-base-url", default=None,
                   help="defaults to $OPENAI_BASE_URL")
    p.add_argument("--tier-api-key-env", default="OPENAI_API_KEY",
                   help="env var holding the API key for tier models")
    p.add_argument("--tier-escalate", action="store_true",
                   help="on workflow failure, retry once with the next-higher tier")
    p.add_argument("--tier-escalate-threshold", type=float, default=0.5,
                   help="reward.total below this triggers escalation (default 0.5)")
    p.add_argument("--tier-escalate-max-steps", type=int, default=1,
                   help="how many tier-upgrade steps to allow (default 1)")
    p.add_argument("--n-candidates-by-tier", default=None,
                   help='per-tier n_candidates override, e.g. "SIMPLE=2,STANDARD=4,COMPLEX=8". '
                        'Unspecified tiers fall back to --n-candidates.')
    p.add_argument("--candidate-budget-cap", type=int, default=None,
                   help="hard cap on executed candidates after tier and StrategySketch budgeting")
    p.add_argument(
        "--preserve-strategy-resources",
        action="store_true",
        help="keep manifest num_candidates/max_refine_rounds exact for controlled interventions",
    )
    p.add_argument("--experience-embedding", action="store_true",
                   help="enable sentence-transformers embedding for ExperienceMemory/SkillLibrary")
    p.add_argument("--skill-mode", default="memory",
                   choices=["off", "memory", "ood_only", "ood_online"],
                   help="off: no recall; memory: ExperienceMemory; "
                        "ood_only: SkillLibrary seeded from OOD pool, no online updates; "
                        "ood_online: SkillLibrary seeded from OOD pool + online evolution")
    p.add_argument("--skill-pool-ood", default=None,
                   help="path to OOD seed JSON (required for --skill-mode ood_*)")
    p.add_argument("--skill-online-reward-thresh", type=float, default=3.5,
                   help="reward.total threshold for registering a new skill (ood_online)")
    p.add_argument("--early-stop-on-pass", action="store_true",
                   help="with n_candidates>1, skip remaining cands after first pass (saves wall)")
    p.add_argument("--meta-temperature", type=float, default=None,
                   help="workflow realizer sampling temperature")
    p.add_argument("--online-replan", action="store_true",
                   help="on sim<1.0, feed execution state back to workflow realizer to "
                        "regenerate a corrected workflow, in-place upgrading the candidate")
    p.add_argument(
        "--paper-protocol", action="store_true",
        help="enforce learned two-level planning, typed realization, one replan, "
             "reference-isolated public testbench feedback, complete token accounting, "
             "and an independent final judge",
    )
    p.add_argument(
        "--public-testbench-dir", type=Path, metavar="RELEASE_DIR",
        help="use released VerilogEval public testbench files for local verification feedback",
    )
    p.add_argument("--replan-max-rounds", type=int, default=1,
                   help="max online re-planning rounds per candidate")
    p.add_argument("--min-refine-rounds", type=int, default=0,
                   help="Optional floor on StrategySketch max_refine_rounds")
    p.add_argument("--zero-budget-replan-rounds", type=int, default=0,
                   help="Optional refine budget unlocked on replan when initial max_refine_rounds == 0")
    p.add_argument("--replan-feedback-mode", default="evidence",
                   choices=["evidence", "blind"],
                   help="evidence: condition retry on failure state; blind: matched retry "
                        "without exposing failure state to the workflow generator")
    p.add_argument("--artifacts-dir", default=None,
                   help="per-task artifact dir: rtl_cand{i}.sv, workflow_cand{i}.py, "
                        "intermediate_*, testbench.sv, reference.sv, result.json")
    p.add_argument("--resume-from-artifacts", action="store_true",
                   help="reuse completed results after verifying the run, task, and terminal evidence")
    p.add_argument("--merge-artifacts-only", action="store_true",
                   help="merge verified task results into --output without running new tasks")
    p.add_argument("--enable-sva-formal", action="store_true",
                   help="enable formal workers (default on, requires sby for formal checks)")
    p.add_argument("--disable-official-aux-verifier", action="store_true",
                   help="disable Official-Golden + Aux-Verifier private diagnostics")
    p.add_argument("--reference-isolated", action="store_true",
                   help="hide reference RTL source from all method/model stages while "
                        "retaining official golden TB feedback, repair, rollback, and re-planning")
    p.add_argument("--official-simulator", default="verilator",
                   help="simulator for final official golden TB judge")
    p.add_argument("--aux-simulator", default="iverilog",
                   help="simulator for private auxiliary TB diagnostics")
    p.add_argument("--official-timeout-sec", type=int, default=120,
                   help="timeout for each official golden TB run")
    p.add_argument("--aux-timeout-sec", type=int, default=60,
                   help="timeout for each auxiliary TB diagnostic run")
    p.add_argument("--official-repair-top-k", type=int, default=0,
                   help="top-k official near-miss candidates to repair after initial ranking")
    p.add_argument("--official-repair-rounds", type=int, default=1,
                   help="max trace-grounded repair rounds per selected near-miss candidate")
    p.add_argument("--run-aux-formal", action="store_true",
                   help="run generated private SVA through FormalVerifierAgent as diagnostics")
    p.add_argument("--aux-formal-depth", type=int, default=20,
                   help="bounded depth for private auxiliary formal diagnostics")
    p.add_argument("--aux-formal-timeout-sec", type=int, default=120,
                   help="timeout for each private auxiliary formal diagnostic run")
    p.add_argument("--enable-decomposer", action="store_true",
                   help="enable design decomposition (default on)")
    p.add_argument("--enable-planner", action="store_true",
                   help="alias for --enable-decomposer")
    p.add_argument("--workflow-realizer-api-key-env", default=None,
                   help="if set, read this env var as workflow realizer api_key")
    p.add_argument("--shard-id", type=int, default=0,
                   help="0-indexed shard for this process; specs[i] kept iff i %% num_shards == shard_id")
    p.add_argument("--num-shards", type=int, default=1,
                   help="total number of parallel eval shards sharing the same artifacts dir")
    p.add_argument("--strategy-mode", default="off",
                   choices=["off", "heuristic", "teacher", "learned", "manifest"],
                   help="difficulty-trait StrategySketch planner mode")
    p.add_argument("--strategy-manifest", default=None,
                   help="frozen per-task StrategySketch JSON for controlled CFA rollouts")
    p.add_argument("--strategy-fields", default="full",
                   choices=["full", "difficulty_only", "traits_only", "resource_only",
                            "utility_only"],
                   help="StrategySketch ablation: which fields are exposed to workflow realizer")
    p.add_argument("--strategy-model", default=None,
                   help="model used by teacher/learned SketchPlanner")
    p.add_argument("--strategy-base-url", default=None,
                   help="defaults to --vllm-base-url for learned, OPENAI_BASE_URL for teacher")
    p.add_argument("--strategy-api-key-env", default=None,
                   help="env var for SketchPlanner API key")
    p.add_argument("--workflow-ir", action="store_true",
                   help="WorkflowSpec rendering is always enabled, so this flag has no effect")
    p.add_argument("--realization-mode", default="typed",
                   choices=["typed", "no_planner", "direct_untyped"],
                   help="typed WorkflowSpec, direct spec-to-WorkflowSpec without planner, "
                        "or direct untyped Python workflow")
    p.add_argument("--family-labels-json", default=None,
                   help="predeclared task family labels for matched family interventions")
    p.add_argument("--family-intervention", default="none",
                   choices=["none", "frozen_correct", "predeclared_wrong"])
    p.add_argument("--fixed-workflow", default=None,
                   help="load one frozen workflow file for every task and candidate; "
                        "requires --strategy-mode off")
    p.add_argument("--paper-ablation", default="none",
                   choices=["none", "without-strategy-sketch", "without-adaptive-workflow",
                            "without-replanning"])
    p.add_argument("--paper-model-profile", choices=PAPER_MODEL_PROFILES, default="same-backbone",
                   help="model assignment profile for paper evaluation (same-backbone or custom)")
    p.add_argument("--full-panel", action="store_true", help="verify pinned dataset content before selecting tasks")
    p.add_argument("--annotations-jsonl", type=Path, help="frozen reporting family and risk vectors by task_id")
    args = p.parse_args()
    if args.public_testbench_dir and (
        not args.paper_protocol or args.benchmark not in {"verilogeval-v2", "verilogeval-v2-ext"}
    ):
        p.error("--public-testbench-dir requires --paper-protocol and verilogeval-v2 or verilogeval-v2-ext")
    if args.paper_ablation != "none" and not args.paper_protocol:
        p.error("--paper-ablation requires --paper-protocol")

    meta_api_key = (
        os.environ.get(args.workflow_realizer_api_key_env) or "EMPTY"
        if args.workflow_realizer_api_key_env
        else "EMPTY"
    )
    args.workflow_ir = True
    if args.paper_protocol:
        use_sketch = args.paper_ablation != "without-strategy-sketch"
        if use_sketch and not args.strategy_model:
            raise SystemExit(
                "--paper-protocol requires --strategy-model pointing to the Strategy Planner"
            )
        if not use_sketch:
            args.strategy_mode = "off"
        elif args.strategy_mode not in ("teacher", "learned"):
            args.strategy_mode = "learned"
        args.pass_k = "1"
        args.realization_mode = "typed" if use_sketch else "no_planner"
        args.online_replan = args.paper_ablation != "without-replanning"
        args.replan_max_rounds = 1
        args.replan_feedback_mode = "evidence"
        args.reference_isolated = False
        args.disable_official_aux_verifier = True
        args.official_repair_top_k = 0
        args.run_aux_formal = False
        args.preserve_strategy_resources = True
        args.candidate_budget_cap = None
        if args.meta_temperature is None:
            args.meta_temperature = 0.2
        if args.worker_temperature is None:
            args.worker_temperature = 0.2
        args.enable_budget = False
        args.enable_experience = False
        args.skill_mode = "off"
        args.tier_escalate = False
        args.enable_tiers = False
        args.family_intervention = "none"
        args.fixed_workflow = None
        if args.n_candidates_by_tier is None:
            args.n_candidates_by_tier = "SIMPLE=1,STANDARD=2,COMPLEX=4"
        # Keep --max-workflow-calls unset under the paper evaluation protocol.
        args.max_workflow_calls = None
        fixed_realizer = args.paper_ablation == "without-adaptive-workflow"
        try:
            validate_paper_models(
                args.paper_model_profile, realizer=args.policy, worker=args.worker_model or args.policy,
                realizer_url=args.vllm_base_url, worker_url=args.worker_base_url,
                planner_url=args.strategy_base_url, use_planner=use_sketch, fixed_realizer=fixed_realizer,
                planner_model=args.strategy_model,
            )
        except ValueError as exc:
            p.error(str(exc))
        os.environ["RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE"] = "1"
        os.environ["RTLSTRATEGIST_WORKFLOW_REALIZER_REQUIRE_REMOTE"] = "1"
    if args.realization_mode == "no_planner" and args.strategy_mode != "off":
        raise SystemExit("--realization-mode no_planner requires --strategy-mode off")
    if args.family_intervention != "none" and (
        args.strategy_mode == "off" or not args.family_labels_json
    ):
        raise SystemExit(
            "family interventions require an active strategy planner and --family-labels-json"
        )
    if args.strategy_mode == "manifest" and not args.strategy_manifest:
        raise SystemExit("--strategy-mode manifest requires --strategy-manifest")
    if args.strategy_mode != "manifest" and args.strategy_manifest:
        raise SystemExit("--strategy-manifest requires --strategy-mode manifest")
    if args.replan_feedback_mode == "blind" and not args.online_replan:
        raise SystemExit("--replan-feedback-mode blind requires --online-replan")
    if args.fixed_workflow and (
        args.strategy_mode != "off" or args.family_intervention != "none"
    ):
        raise SystemExit(
            "--fixed-workflow requires --strategy-mode off and no family intervention"
        )
    if not (0 <= args.shard_id < args.num_shards):
        raise SystemExit(f"--shard-id={args.shard_id} out of range for --num-shards={args.num_shards}")

    # Default per-task artifacts directory is runs/artifacts/<run_name>.
    # <run_name> defaults to the basename of --workdir, falling back to --output stem.
    if not args.artifacts_dir:
        wd_name = Path(args.workdir).name
        run_name = wd_name if wd_name not in ("", "eval", "runs") else Path(args.output).stem
        args.artifacts_dir = str(Path("runs/artifacts") / run_name)

    specs = BenchmarkLoader.load(
        args.benchmark,
        args.split,
        subset=args.subset,
        source_path=Path(args.dataset_jsonl) if args.dataset_jsonl else None,
    )
    if args.full_panel:
        if args.paper_protocol and args.strategy_mode == "teacher":
            p.error("use the learned Planner for the paper panel")
        from src.eval.artifact_integrity import check_panel
        check_panel(args.benchmark, specs)
        if args.paper_protocol and args.benchmark.startswith("verilogeval") and not args.public_testbench_dir:
            p.error("the paper panel requires --public-testbench-dir for VerilogEval")
    if args.annotations_jsonl:
        annotations = [json.loads(s) for s in args.annotations_jsonl.read_text(encoding="utf-8").splitlines() if s.strip()]
        check_task_ids(annotations)
        frozen = {a["task_id"]: a for a in annotations}
        if set(frozen) != {s["task_id"] for s in specs}:
            p.error("annotation IDs must match the complete dataset")
        for spec in specs:
            annotation = frozen[spec["task_id"]]
            for key in ("reporting_family", "reporting_risk_vector"):
                spec["metadata"][key] = annotation[key]
    if args.task_id_file:
        keep = {l.strip() for l in open(args.task_id_file) if l.strip()}
        before = len(specs)
        specs = [s for s in specs if s["task_id"] in keep]
        print(f"[task-id-file] {args.task_id_file}: kept {len(specs)}/{before}")
    if args.limit is not None:
        specs = specs[: args.limit]
    if not specs:
        p.error("empty task selection")
    if args.task_id_file and args.limit is None and keep != {s["task_id"] for s in specs}:
        p.error("requested task IDs are missing")
    target_specs = list(specs)
    identity, experiment_identity = _compute_run_identities(args)
    before = len(specs)
    specs, shard_size, skipped = _partition_then_resume(
        specs,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
        resume=args.resume_from_artifacts,
        identity=identity,
    )
    if args.num_shards > 1:
        print(f"[shard] {args.shard_id+1}/{args.num_shards}: {shard_size}/{before} specs in this shard")
    if args.resume_from_artifacts and args.artifacts_dir:
        print(f"[resume] {skipped} skipped, {len(specs)} remain")
    if args.merge_artifacts_only:
        if not args.artifacts_dir:
            p.error("--merge-artifacts-only requires --artifacts-dir")
        merge_protocol = {
            "paper_protocol": bool(args.paper_protocol),
            "paper_model_profile": args.paper_model_profile,
            "paper_ablation": args.paper_ablation,
            "pass_k": list(_parse_pass_k(args.pass_k)),
            "online_replan": bool(args.online_replan),
            "replan_max_rounds": int(args.replan_max_rounds),
            "oracle_isolation": True,
            "golden_tb_feedback": bool(args.reference_isolated and not args.paper_protocol),
        }
        report = _merge_artifact_results_into_report(
            target_specs,
            Path(args.artifacts_dir),
            {},
            Path(args.output),
            pass_k=_parse_pass_k(args.pass_k),
            identity=identity,
            protocol=merge_protocol,
            strict_rase=bool(args.paper_protocol),
            default_meta_model=args.policy,
            default_strategy_model=args.strategy_model or args.strategy_mode,
        )
        print(f"merged n={report['n_specs']}  pass@k={report['pass_at_k']}  -> {args.output}")
        return

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    tier_models = None
    tier_base_url = None
    tier_api_key = None
    if args.enable_tiers:
        tier_models = {
            "SIMPLE": args.tier_simple,
            "STANDARD": args.tier_standard,
            "COMPLEX": args.tier_complex,
        }
        tier_base_url = args.tier_base_url or os.environ.get("OPENAI_BASE_URL")
        tier_api_key = os.environ.get(args.tier_api_key_env)
        if not tier_base_url or not tier_api_key:
            raise SystemExit(
                f"--enable-tiers requires OPENAI_BASE_URL and {args.tier_api_key_env} "
                f"(got base_url={bool(tier_base_url)}, key={bool(tier_api_key)})"
            )

    memory = None
    if args.skill_mode == "memory":
        if args.enable_experience:
            memory = ExperienceMemory(
                path=args.experience_path,
                persist=args.experience_path is not None,
                use_embedding=args.experience_embedding,
            )
    elif args.skill_mode in ("ood_only", "ood_online"):
        if not args.skill_pool_ood:
            raise SystemExit(f"--skill-mode {args.skill_mode} requires --skill-pool-ood")
        persist = (args.skill_mode == "ood_online") and (args.experience_path is not None)
        memory = SkillLibrary(
            path=args.experience_path if persist else None,
            ood_seed_path=args.skill_pool_ood,
            persist=persist,
            use_embedding=args.experience_embedding,
            online_reward_thresh=args.skill_online_reward_thresh,
        )
        print(f"[skill] mode={args.skill_mode}  stats={memory.stats()}")
    # skill_mode=="off" leaves memory=None
    # Worker/designer backend may differ from the WorkflowRealizer endpoint.
    worker_base_url = args.worker_base_url or args.vllm_base_url
    from src.workers.designer import _is_loopback_base_url
    is_remote_worker = not _is_loopback_base_url(worker_base_url)
    if args.worker_api_key_env:
        raw_worker_key = (
            meta_api_key
            if args.worker_api_key_env == args.workflow_realizer_api_key_env
            else os.environ.get(args.worker_api_key_env)
        )
        worker_key = None if raw_worker_key in (None, "", "EMPTY") else raw_worker_key
    elif not args.worker_base_url or args.worker_base_url.rstrip("/") == args.vllm_base_url.rstrip("/"):
        worker_key = meta_api_key if meta_api_key != "EMPTY" else None
    else:
        worker_key = None
    if is_remote_worker or worker_key is not None:
        worker_backend = "openai"
        worker_max_tokens = args.worker_max_tokens or 32768
    else:
        worker_backend = "vllm-local"
        worker_max_tokens = args.worker_max_tokens or 4096
    force_stub_workflow_aux = bool(int(os.environ.get("RTLSTRATEGIST_FORCE_STUB_WORKFLOW_AUX", "0") or "0"))
    enable_sva_formal = bool(
        (args.enable_sva_formal or args.workflow_ir or args.run_aux_formal)
        and not force_stub_workflow_aux
    )
    enable_decomposer = bool(
        (args.enable_decomposer or args.enable_planner or args.workflow_ir)
        and not force_stub_workflow_aux
    )
    runtime = WorkflowRuntime(
        LLMConfig(
            backend=worker_backend,
            model=args.worker_model or args.policy,
            base_url=worker_base_url,
            api_key=worker_key,
            temperature=(
                args.worker_temperature
                if args.worker_temperature is not None
                else LLMConfig.__dataclass_fields__["temperature"].default
            ),
            max_tokens=worker_max_tokens,
            tier_models=tier_models,
            tier_base_url=tier_base_url,
            tier_api_key=tier_api_key,
        ),
        workdir=workdir,
        stub_unused_workers=not enable_sva_formal,
        stub_planner=not enable_decomposer,
        experience_memory=memory,  # enables _DesignerProxy RTL RAG when RTLSTRATEGIST_RTL_RAG=1
        simulator_backend=args.aux_simulator or args.official_simulator or "verilator",
    )
    meta_sampling = ({"temperature": args.meta_temperature}
                     if args.meta_temperature is not None else {})
    if args.paper_ablation == "without-adaptive-workflow":
        meta = FixedTypedContractRealizer(model_path=args.policy)
    elif args.fixed_workflow:
        meta = FixedWorkflowGenerator.from_path(args.fixed_workflow)
    else:
        meta = WorkflowRealizer(
            model_path=args.policy,
            base_url=args.vllm_base_url,
            api_key=meta_api_key,
            sampling=meta_sampling,
            realization_mode=args.realization_mode,
            paper_contract=args.paper_protocol,
            require_validated_response=bool(args.paper_protocol),
        )

    strategy_planner = None
    if args.strategy_mode != "off":
        if args.strategy_mode == "heuristic":
            strategy_planner = SketchPlanner(mode="heuristic")
        elif args.strategy_mode == "manifest":
            strategy_planner = ManifestStrategyPlanner(args.strategy_manifest)
        else:
            strategy_base = (
                args.strategy_base_url
                or (os.environ.get("OPENAI_BASE_URL") if args.strategy_mode == "teacher"
                    else args.vllm_base_url)
            )
            key_env = args.strategy_api_key_env
            if key_env is None:
                key_env = "OPENAI_API_KEY" if args.strategy_mode == "teacher" else None
            if key_env and key_env == args.workflow_realizer_api_key_env:
                strategy_key = meta_api_key
            elif key_env:
                strategy_key = os.environ.get(key_env) or "EMPTY"
            elif strategy_base == args.vllm_base_url:
                strategy_key = meta_api_key
            else:
                strategy_key = "EMPTY"
            strategy_planner = SketchPlanner(
                mode=args.strategy_mode,
                model=args.strategy_model or args.policy,
                base_url=strategy_base,
                api_key=strategy_key,
            )
    if args.family_intervention != "none":
        strategy_planner = FamilyInterventionPlanner(
            strategy_planner,
            _load_family_labels(args.family_labels_json),
            args.family_intervention,
        )

    tl = TraceLogger(Path(args.trace_dir)) if args.trace_dir else None

    planner = None
    if args.enable_budget:
        judge_base = args.budget_judge_base_url or os.environ.get("OPENAI_BASE_URL")
        judge_key = os.environ.get(args.budget_judge_api_key_env)
        if not judge_base or not judge_key:
            raise SystemExit(
                f"--enable-budget requires OPENAI_BASE_URL + {args.budget_judge_api_key_env} "
                "for judge model (use --budget-judge-base-url to override)"
            )
        planner = BudgetPlanner(
            base_url=judge_base,
            api_key=judge_key,
            model=args.budget_judge_model,
        )

    # Parse per-tier n_candidates override
    n_cand_by_tier: dict | None = None
    if args.n_candidates_by_tier:
        n_cand_by_tier = {}
        for pair in args.n_candidates_by_tier.split(","):
            k, v = pair.split("=")
            n_cand_by_tier[k.strip().upper()] = int(v.strip())

    runner = EvalRunner(
        meta, runtime,
        config=EvalConfig(
            run_identity=identity,
            experiment_identity=experiment_identity,
            paper_protocol=args.paper_protocol,
            published_testbench_dir=args.public_testbench_dir,
            paper_ablation=args.paper_ablation,
            paper_model_profile=args.paper_model_profile,
            pass_k=_parse_pass_k(args.pass_k),
            n_candidates=args.n_candidates,
            reasoning_budget=args.reasoning_budget,
            timeout_sec=args.timeout_sec,
            max_workflow_calls=args.max_workflow_calls,
            budget_planner=planner,
            tier_escalate=args.tier_escalate,
            tier_escalate_threshold=args.tier_escalate_threshold,
            tier_escalate_max_steps=args.tier_escalate_max_steps,
            n_candidates_by_tier=n_cand_by_tier,
            candidate_budget_cap=args.candidate_budget_cap,
            preserve_strategy_resources=args.preserve_strategy_resources,
            early_stop_on_pass=args.early_stop_on_pass,
            online_replan=args.online_replan,
            replan_max_rounds=args.replan_max_rounds,
            replan_feedback_mode=args.replan_feedback_mode,
            strategy_planner=strategy_planner,
            strategy_fields=args.strategy_fields,
            use_official_aux_verifier=not args.disable_official_aux_verifier,
            official_simulator=args.official_simulator,
            aux_simulator=args.aux_simulator,
            official_timeout_sec=args.official_timeout_sec,
            aux_timeout_sec=args.aux_timeout_sec,
            official_repair_top_k=args.official_repair_top_k,
            official_repair_rounds=args.official_repair_rounds,
            run_aux_formal=args.run_aux_formal,
            aux_formal_depth=args.aux_formal_depth,
            aux_formal_timeout_sec=args.aux_formal_timeout_sec,
            oracle_isolation=True,
            golden_tb_feedback=bool(args.reference_isolated and not args.paper_protocol),
            min_refine_rounds=int(args.min_refine_rounds or 0),
            zero_budget_replan_rounds=int(args.zero_budget_replan_rounds or 0),
        ),
        trace_logger=tl,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
    )
    out_path = Path(args.output)
    if args.resume_from_artifacts and args.artifacts_dir:
        target_specs = target_specs[args.shard_id::args.num_shards]
        report = runner.run(specs, output_path=None) if specs else {"wall_time_sec": 0.0}
        resume_protocol = {
            "paper_protocol": bool(args.paper_protocol),
            "paper_model_profile": args.paper_model_profile,
            "paper_ablation": args.paper_ablation,
            "pass_k": list(_parse_pass_k(args.pass_k)),
            "online_replan": bool(args.online_replan),
            "replan_max_rounds": int(args.replan_max_rounds),
            "oracle_isolation": True,
            "golden_tb_feedback": bool(args.reference_isolated and not args.paper_protocol),
        }
        report = _merge_artifact_results_into_report(
            target_specs,
            Path(args.artifacts_dir),
            report,
            out_path,
            pass_k=_parse_pass_k(args.pass_k),
            identity=identity,
            protocol=resume_protocol,
            strict_rase=bool(args.paper_protocol),
            default_meta_model=args.policy,
            default_strategy_model=args.strategy_model or args.strategy_mode,
        )
    else:
        report = runner.run(specs, output_path=out_path)
    print(f"n={report['n_specs']}  pass@k={report['pass_at_k']}  "
          f"wall={report.get('wall_time_sec', 0.0):.1f}s  -> {args.output}")


if __name__ == "__main__":
    main()
