"""CLI: train SketchPlanner LoRA on StrategySketch SFT data."""
from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train.strategy_sft import StrategySFTConfig, StrategySFTTrainer
from src.utils.env import load_dotenv

load_dotenv()


def _load_yaml_config(path: Path) -> dict:
    import yaml
    with Path(path).open() as f:
        return yaml.safe_load(f) or {}


def _filter_fields(d: dict) -> dict:
    allowed = {f.name for f in fields(StrategySFTConfig)}
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise ValueError(f"Unknown StrategySFTConfig keys: {unknown}")
    return {k: v for k, v in d.items() if k in allowed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--eval-data", type=Path, default=None)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--num-epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-seq-length", type=int, default=None)
    ap.add_argument("--expected-data-sha256", default=None)
    args = ap.parse_args()

    cfg_dict = {}
    if args.config:
        cfg_dict.update(_filter_fields(_load_yaml_config(args.config)))
    overrides = {
        "eval_data": str(args.eval_data) if args.eval_data else None,
        "base_model": args.base_model,
        "output_dir": str(args.output) if args.output else None,
        "init_adapter": args.init_adapter,
        "num_epochs": args.num_epochs,
        "lr": args.lr,
        "max_seq_length": args.max_seq_length,
        "expected_data_sha256": args.expected_data_sha256,
    }
    cfg_dict.update({k: v for k, v in overrides.items() if v is not None})

    cfg = StrategySFTConfig(**cfg_dict)
    out = StrategySFTTrainer(cfg).train(args.data)
    print(f"Strategy SFT done -> {out}")


if __name__ == "__main__":
    main()
