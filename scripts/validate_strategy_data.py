"""Validate SketchPlanner SFT jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.meta_agent.strategy_sketch import normalize_strategy_sketch
from src.train.strategy_data import normalize_training_record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--require-counterfactual", action="store_true")
    ap.add_argument("--require-example-type", action="append", default=[])
    args = ap.parse_args()

    n = 0
    bad = []
    tiers = Counter()
    styles = Counter()
    design_types = Counter()
    candidates = Counter()
    utility_bins = Counter()
    example_types = Counter()
    counterfactual_fields = Counter()
    with Path(args.data).open() as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                normalized = normalize_training_record(
                    rec, require_counterfactual=args.require_counterfactual,
                )
                kind = normalized["example_type"]
                n += 1
                example_types[kind] += 1
                for attr in normalized.get("counterfactual_field_attribution") or []:
                    counterfactual_fields[attr["field"]] += 1
                if kind == "adaptive":
                    continue
                card = normalize_strategy_sketch(normalized["strategy_sketch"])
                tiers[card.difficulty.tier] += 1
                styles[card.strategy.workflow_style] += 1
                design_types[card.task_profile.design_type] += 1
                candidates[card.strategy.num_candidates] += 1
                utility_bins["simulation>=0.5"] += int(card.verification_utility.simulation >= 0.5)
                utility_bins["synthesis>=0.5"] += int(card.verification_utility.synthesis >= 0.5)
                utility_bins["formal>=0.5"] += int(card.verification_utility.formal >= 0.5)
                utility_bins["localization>=0.5"] += int(card.verification_utility.localization >= 0.5)
                utility_bins["decomposition>=0.5"] += int(card.verification_utility.decomposition >= 0.5)
            except Exception as e:
                bad.append({"line": i, "error": str(e)[:200]})

    report = {
        "n": n,
        "bad_count": len(bad),
        "bad_examples": bad[:20],
        "tiers": dict(tiers),
        "workflow_styles": dict(styles),
        "design_types": dict(design_types),
        "num_candidates": dict(candidates),
        "verification_utility": dict(utility_bins),
        "example_types": dict(example_types),
        "counterfactual_fields": dict(counterfactual_fields),
    }
    missing_types = sorted(set(args.require_example_type) - set(example_types))
    if missing_types:
        bad.append({"line": 0, "error": f"missing required example types: {missing_types}"})
        report["bad_count"] = len(bad)
        report["bad_examples"] = bad[:20]
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
