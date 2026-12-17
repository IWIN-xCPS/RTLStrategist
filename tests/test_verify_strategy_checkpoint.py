from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_strategy_checkpoint import verify_checkpoint


def test_local_snapshot_base_is_verified_against_training_config(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sft"
    checkpoint.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"):
        (checkpoint / name).write_text("{}")
    snapshot = tmp_path / "models--Qwen--Qwen2.5-Coder-7B-Instruct" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (checkpoint / "strategy_sft_config.json").write_text(json.dumps({
        "base_model": str(snapshot),
        "output_dir": str(checkpoint),
    }))

    report = verify_checkpoint(checkpoint, expect_base=str(snapshot))

    assert report["ok"] is True
    assert report["base_model_ok"] is True


def test_checkpoint_rejects_a_different_expected_base(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sft"
    checkpoint.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"):
        (checkpoint / name).write_text("{}")
    (checkpoint / "strategy_sft_config.json").write_text(json.dumps({
        "base_model": "/models/pinned-7b",
        "output_dir": str(checkpoint),
    }))

    report = verify_checkpoint(checkpoint, expect_base="/models/other-7b")

    assert report["ok"] is False
    assert report["base_model_ok"] is False
