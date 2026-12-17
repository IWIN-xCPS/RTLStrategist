"""Construct execution-selected training labels on an already isolated task split."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.meta_agent.sketch_planner import SketchPlanner
from src.train.paper_training_harness import build_executor, validate_execution_receipt
from src.train.strategy_data import (
    apply_strategy_delta, execution_utility, normalize_training_record,
)
from src.utils.env import load_dotenv

load_dotenv()


def select(panel, *, baseline=None):
    """Keep the correctness-first Pareto front, then break ties deterministically."""
    if not panel:
        return None

    def metrics(entry):
        _, result = entry
        return (int(result["passed"]), result["progress"], result["risk_alignment"],
                result["repair_gain"], -result["model_tokens"], -result["eda_calls"],
                -result["non_improving_attempts"])

    def dominates(left, right):
        a, b = metrics(left), metrics(right)
        return a != b and all(x >= y for x, y in zip(a, b))

    best = max(metrics(row)[0] for row in panel)
    front = [r for r in panel if metrics(r)[0] == best and not any(dominates(q, r) for q in panel)]
    winner = min(front, key=lambda r: (-execution_utility(r[1]), r[1]["model_tokens"],
                                      r[1]["eda_calls"], json.dumps(r[0], sort_keys=True)))
    if baseline is not None and execution_utility(winner[1]) <= execution_utility(baseline):
        return None
    return winner


def construct(row, teacher, execute, samples, *, allowed_splits=("train",)):
    if row.get("split") not in set(allowed_splits) or not row.get("decontamination_audit_id"):
        raise ValueError("requires prefiltered split rows with decontamination evidence")
    spec = row["spec"]
    tid = spec["task_id"]
    initial, state = None, None
    for kind in ("initial", "adaptive"):
        panel = []
        seen = set()
        for _ in range(samples):
            target = (teacher.plan(spec).to_dict() if initial is None
                      else teacher.revise(spec, initial[0], state))
            key = json.dumps(target, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            previous = initial[0] if initial else None
            sketch = target if not initial else apply_strategy_delta(previous, target["strategy_delta"])
            result = execute(planner_output=key, example_type=kind, spec=spec,
                             previous_sketch=previous, execution_state=state, task_id=tid,
                             repeat_index=0, capture_revision_context=kind == "initial")
            validate_execution_receipt(Path(result["execution_receipt"]),
                                       expected_source_task=tid, expected_sketch=sketch)
            panel.append((target, result))
        chosen = select(panel, baseline=initial[1] if initial else None)
        if chosen is None:
            return
        target, result = chosen
        audit = {"selection_rule": "correctness_first_paired_gain_v1" if initial else "correctness_first_pareto_v1",
                 "selected": result["execution_receipt_sha256"],
                 "panel": [r["execution_receipt_sha256"] for _, r in panel]}
        record = {**row, "example_type": kind, "selection_audit": audit}
        if initial:
            audit["baseline"] = initial[1]["execution_receipt_sha256"]
            record.update(execution_state=state, adaptation_decision=target)
        else:
            record["strategy_sketch"] = target
        yield normalize_training_record(record)
        if initial or result["passed"]:
            return
        contexts = json.loads(Path(result["execution_receipt"]).read_bytes()).get("public_replan_contexts")
        if not contexts:
            return
        initial = chosen
        state = {**contexts[0]["state"], "strategy_sketch": target}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--teacher-url", required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--split", choices=("train", "valid"), default="train")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    os.environ["RTLSTRATEGIST_SKETCH_PLANNER_REQUIRE_REMOTE"] = "1"
    teacher = SketchPlanner(mode="teacher", model=args.teacher, base_url=args.teacher_url,
                            api_key=os.getenv("OPENAI_API_KEY"))
    execute = build_executor(None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("x", encoding="utf-8", newline="\n") as out:
        for line in source:
            for record in construct(
                json.loads(line), teacher, execute, args.samples,
                allowed_splits=(args.split,),
            ):
                out.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
