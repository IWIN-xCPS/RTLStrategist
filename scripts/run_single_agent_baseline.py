#!/usr/bin/env python3
"""Run SingleAgent-EDA and rejudge it with the common official/SEA evaluator."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.env import load_dotenv

load_dotenv()

from src.eval.external_baselines import ExternalBaselineConfig, evaluate_external_baseline
from src.eval.loader import BenchmarkLoader
from src.eval.single_agent_baseline import SingleAgentBaselineConfig, SingleAgentBaselineRunner


def _parse_pass_k(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", required=True,
                   choices=["cvdp", "chipbench", "rtllm-v2", "rtllm-v2.0",
                            "verilogeval-v2", "verilogeval-v2-ext"])
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--subset", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--task-id-file", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    p.add_argument("--base-url", default=None)
    p.add_argument("--max-repair-rounds", type=int, default=3)
    p.add_argument("--source-root", required=True,
                   help="RTLStrategist-shaped external source root for generated RTL traces")
    p.add_argument("--artifacts-dir", required=True,
                   help="official rejudge artifacts root")
    p.add_argument("--output", required=True)
    p.add_argument("--pass-k", default="1")
    p.add_argument("--official-simulator", default="verilator")
    p.add_argument("--official-timeout-sec", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=32768)
    args = p.parse_args()

    specs = BenchmarkLoader.load(args.benchmark, args.split, subset=args.subset)
    if args.task_id_file:
        keep = {line.strip() for line in Path(args.task_id_file).read_text().splitlines() if line.strip()}
        specs = [s for s in specs if s["task_id"] in keep]
    if args.limit is not None:
        specs = specs[: args.limit]

    SingleAgentBaselineRunner(
        SingleAgentBaselineConfig(
            source_root=Path(args.source_root),
            model=args.model,
            max_repair_rounds=args.max_repair_rounds,
            api_key_env=args.api_key_env,
            base_url_env=args.base_url_env,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            official_simulator=args.official_simulator,
            official_timeout_sec=args.official_timeout_sec,
        )
    ).run(specs)

    report = evaluate_external_baseline(
        specs,
        ExternalBaselineConfig(
            method="single-agent-eda",
            source_root=Path(args.source_root),
            artifacts_dir=Path(args.artifacts_dir),
            output_path=Path(args.output),
            pass_k=_parse_pass_k(args.pass_k),
            official_simulator=args.official_simulator,
            official_timeout_sec=args.official_timeout_sec,
        ),
    )
    print(
        f"method=single-agent-eda n={report['n_specs']} pass@k={report['pass_at_k']} "
        f"tokens={report['tokens']['total']} cost=${report['cost_usd']:.4f} "
        f"RTR={report.get('rtr')} RDR={report.get('rdr')} -> {args.output}"
    )


if __name__ == "__main__":
    main()
