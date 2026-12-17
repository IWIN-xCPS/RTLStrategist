"""Verify repeated paper runs from task artifacts and pool before division (S17)."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.eval.artifact_integrity import check_panel, load_result, task_directory_name
from src.eval.loader import BenchmarkLoader
from src.eval.sea import RASE_REPORTING_FAMILIES, rase_at_1m
from src.utils.env import load_dotenv

load_dotenv()


SEEDS = (42, 43, 44)
DATASETS = ("verilogeval-v2-ext", "rtllm-v2.0", "cvdp")


def stats(values):
    return {"mean": statistics.mean(values), "sample_std": statistics.stdev(values), "runs": values}


def pooled_rase(records):
    if {r["workflow_family"] for r in records} != set(RASE_REPORTING_FAMILIES):
        raise ValueError("RASE needs all six reporting families")
    if any(r["raw_model_tokens"] <= 0 for r in records):
        raise ValueError("missing or zero model usage")
    return rase_at_1m(records)


def _task_rtr_stats(items: list[dict]) -> dict:
    per_task: dict[str, list[float]] = {}
    for idx, item in enumerate(items):
        tid = str(item.get("task_id") or f"__item_{idx}")
        for cand in (item.get("candidates") or []):
            if not isinstance(cand, dict):
                continue
            pub = cand.get("public_execution")
            opps = pub.get("revision_opportunities") if isinstance(pub, dict) else None
            if not opps:
                continue
            for op in opps:
                if not isinstance(op, dict):
                    continue
                val = op.get("rtr")
                if val is None:
                    continue
                per_task.setdefault(tid, []).append(float(val))
    task_means = [statistics.mean(vals) for vals in per_task.values() if vals]
    n_opportunities = sum(len(vals) for vals in per_task.values())
    return {
        "mean": statistics.mean(task_means) if task_means else None,
        "n_tasks_with_opportunities": len(task_means),
        "n_opportunities": n_opportunities,
    }


def summarize(root: Path, *, require_rase=False):
    report = {}
    experiment = None
    for name in DATASETS:
        specs = BenchmarkLoader.load(name, "test")
        check_panel(name, specs)
        scores, pooled, profiles = [], [], {}
        all_items: list[dict] = []
        for seed in SEEDS:
            directory = root / name / str(seed)
            successes = 0
            run = None
            for spec in specs:
                tid = spec["task_id"]
                path = directory / task_directory_name(tid) / "result.json"
                if run is None:
                    run = json.loads(path.read_bytes()).get("run_identity")
                if not run:
                    raise ValueError(f"{path}: missing run identity")
                item = load_result(directory, spec, run)
                expected = item.get("experiment_identity")
                experiment = experiment or expected
                if not expected or expected != experiment or item["eval_seed"] != seed:
                    raise ValueError(f"{path}: different protocol or seed")
                if item.get("paper_model_profile") != "same-backbone" or not item.get("public_tb_feedback_enabled"):
                    raise ValueError(f"{path}: expected same-backbone and public testbench")
                all_items.append(item)
                passed = item["pass_at_k"]["1"]
                successes += int(passed)
                profile = item.get("task_risk_profile")
                rase = item.get("rase")
                if isinstance(profile, dict) and isinstance(rase, dict) and "raw_model_tokens" in item.get("model_token_usage", {}):
                    if profiles.setdefault(tid, profile) != profile:
                        raise ValueError(f"inconsistent risk profile for {tid}")
                    if rase["passed"] != passed or rase["raw_model_tokens"] != item["model_token_usage"]["raw_model_tokens"]:
                        raise ValueError(f"{path}: inconsistent RASE")
                    if (any(isinstance(r, dict) and r.get("unknown") for r in item["model_token_usage"].values())
                            or any((c.get("token_usage") or {}).get("unknown_usage_calls") for c in item["candidates"])):
                        raise ValueError(f"{path}: unknown usage")
                    pooled.append({**rase, "workflow_family": profile["workflow_family"]})
                elif name == DATASETS[0]:
                    raise KeyError("task_risk_profile")
            scores.append(successes / len(specs))
        panel_summary = stats(scores)
        panel_summary["rtr"] = _task_rtr_stats(all_items)
        if profiles:
            panel_summary["annotation_sources"] = sorted({
                str(p.get("source") or "unknown") for p in profiles.values()
            })
        if pooled:
            frozen = bool(profiles) and all(
                p.get("source") == "predeclared_method_independent_annotation"
                for p in profiles.values()
            )
            if require_rase and name == DATASETS[0] and not frozen:
                raise ValueError("require frozen annotations for formal RASE")
            if name == DATASETS[0]:
                if frozen or require_rase:
                    report["rase_at_1m"] = pooled_rase(pooled)
                else:
                    report["diagnostic_rase_at_1m"] = rase_at_1m(pooled)
            if frozen and {r["workflow_family"] for r in pooled} == set(RASE_REPORTING_FAMILIES):
                panel_summary["rase_at_1m"] = pooled_rase(pooled)
            else:
                panel_summary["diagnostic_rase_at_1m"] = rase_at_1m(pooled)
        report[name] = panel_summary
    report["macro_pass_at_1"] = stats([statistics.mean(run) for run in zip(
        *(report[name]["runs"] for name in DATASETS), strict=True)])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--require-rase", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, require_rase=args.require_rase), indent=2))


if __name__ == "__main__":
    main()
