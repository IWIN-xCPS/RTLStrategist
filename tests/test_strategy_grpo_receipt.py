import hashlib
import json
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import yaml

from src.train.strategy_grpo import (
    StrategyGRPOConfig,
    _is_rank_zero,
    _write_grpo_training_receipt,
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _torch_module():
    return SimpleNamespace(
        __version__="2.5.1+cu124",
        version=SimpleNamespace(cuda="12.4"),
        cuda=SimpleNamespace(is_available=lambda: False),
    )


def test_writes_hashed_grpo_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    sft = tmp_path / "sft"
    sft.mkdir()
    (sft / "adapter_model.safetensors").write_bytes(b"sft-adapter")
    (sft / "adapter_config.json").write_text("{}", encoding="utf-8")
    data = tmp_path / "grpo.jsonl"
    record = {
        "task_id": "task-a",
        "example_type": "initial",
        "spec": {"task_id": "task-a"},
        "counterfactual_field_attribution": [{"field": "strategy.use_formal", "field_effect": 0.5}],
        "selection_audit": {"status": "executed"},
    }
    data.write_text(json.dumps(record) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "adapter_model.safetensors").write_bytes(b"grpo-adapter")
    (out / "adapter_config.json").write_text("{}", encoding="utf-8")
    (out / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (out / "trainer_state.json").write_text('{"global_step": 10}', encoding="utf-8")
    (out / "strategy_grpo_config.json").write_text("{}", encoding="utf-8")
    cfg = StrategyGRPOConfig(
        base_model=str(base),
        sft_lora_path=str(sft),
        output_dir=str(out),
        reward_mode="counterfactual_field_attribution",
    )

    _write_grpo_training_receipt(
        out_dir=out,
        cfg=cfg,
        data_path=data,
        records=[record],
        torch_module=_torch_module(),
        transformers_module=SimpleNamespace(__version__="5.2.0"),
        trl_module=SimpleNamespace(__version__="0.15.2"),
        peft_module=SimpleNamespace(__version__="0.13.0"),
    )

    receipt = json.loads((out / "training_receipt.json").read_text(encoding="utf-8"))
    assert receipt["schema"] == "rtlstrategist.strategy_grpo_receipt.v1"
    assert receipt["status"] == "succeeded"
    assert receipt["generated_at"].endswith("+00:00")
    assert receipt["environment"]["world_size"] == 4
    assert receipt["base_model"]["config_sha256"] == _sha256(base / "config.json")
    assert receipt["train"]["sha256"] == _sha256(data)
    assert receipt["train"]["records"] == 1
    assert receipt["train"]["counterfactual_field_attributions"] == 1
    assert receipt["train"]["executed_selection_records"] == 1
    assert receipt["sft_lora"]["artifacts"]["adapter_model.safetensors"]["sha256"] == _sha256(
        sft / "adapter_model.safetensors"
    )
    assert receipt["artifacts"]["adapter_model.safetensors"]["sha256"] == _sha256(
        out / "adapter_model.safetensors"
    )


def test_rank_zero_detection(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert _is_rank_zero()
    monkeypatch.setenv("RANK", "1")
    assert not _is_rank_zero()
    monkeypatch.delenv("RANK")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert _is_rank_zero()


def test_release_grpo_configs_are_complete_and_distinct():
    root = Path(__file__).resolve().parents[1]
    base_model = "Qwen/Qwen2.5-Coder-3B-Instruct"
    sft_lora = "models/planner-sft"
    cases = (
        ("planner_grpo_cfa.yaml", "models/planner-grpo-cfa", True, 0.05),
        ("planner_grpo_global.yaml", "models/planner-grpo-global", False, 1.0),
    )
    allowed = {field.name for field in fields(StrategyGRPOConfig)}
    for filename, output_dir, field_credit, global_weight in cases:
        raw = yaml.safe_load((root / "configs" / filename).read_text(encoding="utf-8"))
        assert set(raw) <= allowed
        cfg = StrategyGRPOConfig(**raw)
        assert cfg.base_model == base_model
        assert cfg.sft_lora_path == sft_lora
        assert cfg.output_dir == output_dir
        assert cfg.field_token_credit is field_credit
        assert cfg.global_credit_weight == global_weight
        assert cfg.max_steps == 500
        assert cfg.num_generations == 16
        assert cfg.lr == 7.5e-7
        assert cfg.warmup_ratio == 0.10
        assert cfg.beta == 0.03
        assert cfg.epsilon == 0.20
