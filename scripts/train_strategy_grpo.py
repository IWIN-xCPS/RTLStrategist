"""CLI: planner-level GRPO for StrategySketch generation."""
from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train.strategy_grpo import StrategyGRPOConfig, StrategyGRPOTrainer
from src.utils.env import load_dotenv

load_dotenv()


def _load_yaml_config(path: Path) -> dict:
    import yaml
    with Path(path).open() as f:
        return yaml.safe_load(f) or {}


def _filter_fields(d: dict) -> dict:
    allowed = {f.name for f in fields(StrategyGRPOConfig)}
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise ValueError(f"Unknown StrategyGRPOConfig keys: {unknown}")
    return {k: v for k, v in d.items() if k in allowed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--sft-lora-path", default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--num-epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume-from-checkpoint", default=None)
    ap.add_argument("--stop-after-step", type=int,
                    help="Save and stop at this optimizer step, keeping the configured LR schedule")
    ap.add_argument("--global-only", action="store_true",
                    help="Use the same online utility and route global advantage to all tokens")
    args = ap.parse_args()

    cfg_dict = {}
    if args.config:
        cfg_dict.update(_filter_fields(_load_yaml_config(args.config)))
    overrides = {
        "base_model": args.base_model,
        "sft_lora_path": args.sft_lora_path,
        "output_dir": str(args.output) if args.output else None,
        "num_epochs": args.num_epochs,
        "lr": args.lr,
    }
    cfg_dict.update({k: v for k, v in overrides.items() if v is not None})

    if args.global_only:
        if args.output is None:
            ap.error("--global-only requires a separate --output directory")
        cfg_dict.update(field_token_credit=False, global_credit_weight=1.0)
    if cfg_dict.get("field_token_credit") is False and args.output is not None:
        out_parts = {part.lower() for part in args.output.parts}
        if "grpo-cfa" in args.output.name.lower() or "planner-grpo-cfa" in out_parts:
            ap.error(
                "Global GRPO config requires a distinct --output directory "
                "(do not overwrite models/planner-grpo-cfa)"
            )

    cfg = StrategyGRPOConfig(**cfg_dict)
    out = StrategyGRPOTrainer(cfg).train(
        args.data,
        resume_from_checkpoint=args.resume_from_checkpoint,
        stop_after_step=args.stop_after_step,
    )
    print(f"Strategy GRPO done -> {out}")


if __name__ == "__main__":
    main()
