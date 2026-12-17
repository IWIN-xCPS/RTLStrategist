"""Check the SketchPlanner LoRA files and configuration without loading the base model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_MODEL_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer_config.json",
)
CONFIG_FILES = ("strategy_sft_config.json", "strategy_grpo_config.json")


def verify_checkpoint(ckpt: Path, *, expect_base: str) -> dict:
    missing = [name for name in REQUIRED_MODEL_FILES if not (ckpt / name).exists()]
    config_file = next((name for name in CONFIG_FILES if (ckpt / name).exists()), None)
    if config_file is None:
        missing.append("strategy_sft_config.json|strategy_grpo_config.json")
    report = {
        "checkpoint": str(ckpt),
        "exists": ckpt.exists(),
        "missing": missing,
        "config_file": config_file,
        "ok": ckpt.exists() and not missing,
    }
    if config_file:
        cfg = json.loads((ckpt / config_file).read_text())
        report["base_model"] = cfg.get("base_model")
        report["output_dir"] = cfg.get("output_dir")
        report["base_model_ok"] = cfg.get("base_model") == expect_base
        report["ok"] = bool(report["ok"] and report["base_model_ok"])
    else:
        report["base_model_ok"] = False
        report["ok"] = False
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--expect-base", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    args = ap.parse_args()

    report = verify_checkpoint(Path(args.checkpoint), expect_base=args.expect_base)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
