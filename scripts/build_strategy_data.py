"""Build SketchPlanner SFT data: RTL spec -> StrategySketch JSON.

Initial teacher can be heuristic/teacher/learned. The default heuristic teacher
is deterministic and cheap; stronger teacher labels can be generated later with
--planner-mode teacher.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.loader import BenchmarkLoader
from src.meta_agent.sketch_planner import SketchPlanner
from src.utils.env import load_dotenv

load_dotenv()


def _parse_source(s: str) -> tuple[str, str, str | None]:
    parts = s.split(":")
    if len(parts) == 1:
        return parts[0], "test", None
    if len(parts) == 2:
        return parts[0], parts[1], None
    return parts[0], parts[1], parts[2] or None


def _slim_spec(spec: dict) -> dict:
    md = dict(spec.get("metadata") or {})
    keep_md = {
        k: md.get(k)
        for k in (
            "benchmark", "category", "difficulty", "task_family",
            "design_type", "loc", "n_modules", "origin_bucket",
            "verification_type", "mask_type",
        )
        if md.get(k) is not None
    }
    return {
        "task_id": spec.get("task_id"),
        "description": spec.get("description", ""),
        "module_signature": spec.get("module_signature", ""),
        "testbench": "<provided>" if spec.get("testbench") else None,
        "reference_rtl": "<provided>" if spec.get("reference_rtl") else None,
        "metadata": keep_md,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True,
                    help="comma list, e.g. verilogeval-v2-ext:test,rtllm-v2:test")
    ap.add_argument("--planner-mode", default="heuristic",
                    choices=["heuristic", "teacher", "learned"])
    ap.add_argument("--planner-model", default=None)
    ap.add_argument("--planner-base-url", default=None)
    ap.add_argument("--planner-api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-per-source", type=int, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    key = os.environ.get(args.planner_api_key_env) if args.planner_api_key_env else None
    planner = SketchPlanner(
        mode=args.planner_mode,
        model=args.planner_model,
        base_url=args.planner_base_url or os.environ.get("OPENAI_BASE_URL"),
        api_key=key,
    )

    rows: list[dict] = []
    counts = Counter()
    for raw_src in args.sources.split(","):
        raw_src = raw_src.strip()
        if not raw_src:
            continue
        bench, split, subset = _parse_source(raw_src)
        specs = BenchmarkLoader.load(bench, split, subset=subset)
        if args.max_per_source is not None:
            specs = specs[: args.max_per_source]
        for spec in specs:
            card = planner.plan(spec)
            rows.append({
                "task_id": spec.get("task_id"),
                "source": raw_src,
                "spec": _slim_spec(spec),
                "strategy_sketch": card.to_dict(),
            })
            counts[(raw_src, card.difficulty.tier)] += 1
            if args.limit is not None and len(rows) >= args.limit:
                break
        if args.limit is not None and len(rows) >= args.limit:
            break

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "n": len(rows),
        "sources": args.sources,
        "planner_mode": args.planner_mode,
        "counts": {f"{k[0]}::{k[1]}": v for k, v in counts.items()},
    }
    (out.with_suffix(out.suffix + ".meta.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
