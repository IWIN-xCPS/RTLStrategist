from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import re

import yaml

from src.train.strategy_grpo import StrategyGRPOConfig
from src.train.strategy_sft import StrategySFTConfig

ROOT = Path(__file__).resolve().parents[1]

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_HARDCODED_SHA_RE = re.compile(r"""["'][0-9a-f]{64}["']""")


def _release_text_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel == "tests/test_release_hygiene.py":
            continue
        if any(part.startswith(".") and part not in {".env.example", ".gitignore"} for part in path.relative_to(ROOT).parts):
            continue
        if rel.startswith(("runs/", "checkpoints/", "dist/", "build/", "__pycache__/", "models/", "data/")):
            continue
        if any(part.endswith(".egg-info") or part == "__pycache__" for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix in {".pyc", ".pyo", ".so", ".safetensors", ".bin", ".pt", ".pth"}:
            continue
        files.append(path)
    return files


def test_release_contains_no_cjk_or_hardcoded_sha() -> None:
    cjk_hits: list[str] = []
    sha_hits: list[str] = []
    for path in _release_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if _CJK_RE.search(text):
            cjk_hits.append(rel)
        if rel.startswith(("src/", "scripts/")) and _HARDCODED_SHA_RE.search(text):
            sha_hits.append(rel)
    assert cjk_hits == [], f"Unexpected CJK text in: {cjk_hits}"
    assert sha_hits == [], f"Unexpected hardcoded SHA-256 literals in src/scripts: {sha_hits}"


def test_release_layout_and_required_metadata_present() -> None:
    required = [
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "THIRD_PARTY_NOTICES.md",
        ".env.example",
        ".gitignore",
        "models/README.md",
        "docs/reproduction.md",
        "configs/planner_sft.yaml",
        "configs/planner_grpo_cfa.yaml",
        "configs/planner_grpo_global.yaml",
    ]
    missing = [rel for rel in required if not (ROOT / rel).is_file()]
    assert missing == [], f"Missing release files: {missing}"


def test_training_configs_match_dataclass_schemas() -> None:
    sft_raw = yaml.safe_load((ROOT / "configs/planner_sft.yaml").read_text(encoding="utf-8"))
    sft_fields = {f.name for f in fields(StrategySFTConfig)}
    assert set(sft_raw) <= sft_fields
    sft_cfg = StrategySFTConfig(**sft_raw)
    assert sft_cfg.base_model == "Qwen/Qwen2.5-Coder-3B-Instruct"

    grpo_fields = {f.name for f in fields(StrategyGRPOConfig)}
    for name in ("planner_grpo_cfa.yaml", "planner_grpo_global.yaml"):
        grpo_raw = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        assert set(grpo_raw) <= grpo_fields
        grpo_cfg = StrategyGRPOConfig(**grpo_raw)
        assert grpo_cfg.base_model == "Qwen/Qwen2.5-Coder-3B-Instruct"


def test_release_removes_oracle_isolated_cli_and_docs() -> None:
    for rel in ("README.md", "docs/reproduction.md", "scripts/eval_run.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "--oracle-isolated" not in text, f"Unexpected --oracle-isolated in {rel}"
