from __future__ import annotations

import hashlib
import inspect
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from src.meta_agent.sketch_planner import heuristic_strategy_sketch
from src.train.strategy_sft import (
    StrategySFTConfig,
    StrategySFTTrainer,
    _record_to_messages,
    load_strategy_records,
)
from src.train.strategy_data import (
    execution_utility,
    normalize_training_record,
    training_target,
)


def _spec() -> dict:
    return {
        "task_id": "s1",
        "description": "Design a 2-to-1 mux.",
        "module_signature": "module top(input a,b,sel, output y);",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {"difficulty": "Easy"},
    }


def _record() -> dict:
    spec = _spec()
    return {
        "task_id": "s1",
        "spec": spec,
        "strategy_sketch": heuristic_strategy_sketch(spec).to_dict(),
    }


def _adaptive_record() -> dict:
    rec = _record()
    return {
        "task_id": "s1-adapt",
        "example_type": "adaptive",
        "spec": rec["spec"],
        "execution_state": {
            "strategy_sketch": rec["strategy_sketch"],
            "failure_signature": "cycle_timing",
            "remaining_budget": {"workflow_executions": 1},
        },
        "adaptation_decision": {
            "strategy_delta": {"workflow_family": "cycle_timing_sequential"},
            "rationale": "The first failure is cycle-localized.",
        },
    }


def test_strategy_sft_messages_are_json_only_target() -> None:
    msgs = _record_to_messages(_record())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert "do not write workflow code" in msgs[0]["content"].lower()
    data = json.loads(msgs[2]["content"])
    assert data["schema_version"] == "1.0"
    assert "def run" not in msgs[2]["content"]


def test_strategy_sft_adaptive_messages_are_revision_json_only() -> None:
    msgs = _record_to_messages(_adaptive_record())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert "execution state" in msgs[1]["content"].lower()
    target = json.loads(msgs[2]["content"])
    assert target["strategy_delta"]["workflow_family"] == "cycle_timing_sequential"
    assert "def run" not in msgs[2]["content"]


def test_load_strategy_records_rejects_invalid_lines_without_silent_drop(tmp_path: Path) -> None:
    p = tmp_path / "strategy.jsonl"
    p.write_text(json.dumps(_record()) + "\n" + json.dumps({"bad": 1}) + "\n")
    with pytest.raises(ValueError, match=r"strategy\.jsonl:2: missing spec"):
        load_strategy_records(p)


def test_adaptive_training_record_requires_revision_delta_contract() -> None:
    rec = normalize_training_record(_adaptive_record())
    assert rec["example_type"] == "adaptive"
    assert training_target(rec)["strategy_delta"]["workflow_family"] == "cycle_timing_sequential"

    bad = _adaptive_record()
    bad["adaptation_decision"]["strategy_delta"] = {}
    with pytest.raises(ValueError, match="non-empty"):
        normalize_training_record(bad)


def test_counterfactual_effect_is_recomputed_from_execution_outcomes() -> None:
    rec = _record()
    rec["counterfactual_field_attribution"] = [{
        "field": "strategy.use_formal",
        "baseline_value": False,
        "candidate_value": True,
        "baseline_outcome": {"passed": False, "progress": 0.2},
        "candidate_outcome": {"passed": True, "progress": 1.0},
        "field_effect": -999,
        "execution_provenance": {"baseline_artifact": "a", "candidate_artifact": "b"},
    }]
    attr = normalize_training_record(rec, require_counterfactual=True)[
        "counterfactual_field_attribution"
    ][0]
    assert attr["field_effect"] > 1.5
    assert attr["field_effect"] == pytest.approx(
        execution_utility(attr["candidate_outcome"])
        - execution_utility(attr["baseline_outcome"])
    )


def _install_fake_stack(monkeypatch: pytest.MonkeyPatch) -> dict:
    captured = {}
    fake_trl = types.ModuleType("trl")
    fake_trl.SFTConfig = MagicMock()
    fake_trl.DataCollatorForCompletionOnlyLM = MagicMock()
    trainer_cls = MagicMock()
    trainer_inst = MagicMock()
    trainer_cls.return_value = trainer_inst
    fake_trl.SFTTrainer = trainer_cls
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    captured["trainer_inst"] = trainer_inst
    captured["trainer_cls"] = trainer_cls
    captured["completion_collator"] = fake_trl.DataCollatorForCompletionOnlyLM

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = MagicMock()
    fake_peft.PeftModel = MagicMock()
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    captured["peft_model"] = fake_peft.PeftModel

    fake_tx = types.ModuleType("transformers")
    tok = MagicMock()
    tok.pad_token = None
    tok.eos_token = "<eos>"
    fake_tx.AutoTokenizer = MagicMock()
    fake_tx.AutoTokenizer.from_pretrained = MagicMock(return_value=tok)
    fake_tx.AutoModelForCausalLM = MagicMock()
    fake_tx.AutoModelForCausalLM.from_pretrained = MagicMock(return_value=MagicMock())
    monkeypatch.setitem(sys.modules, "transformers", fake_tx)
    captured["tokenizer"] = tok

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_ds = types.ModuleType("datasets")
    fake_ds.Dataset = MagicMock()
    fake_ds.Dataset.from_list = MagicMock(side_effect=lambda x: x)
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    return captured


def test_strategy_sft_trainer_invokes_trl(tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install_fake_stack(monkeypatch)
    data = tmp_path / "strategy.jsonl"
    data.write_text(json.dumps(_record()) + "\n")
    data_sha256 = hashlib.sha256(data.read_bytes()).hexdigest()
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    out = tmp_path / "out"
    captured["trainer_inst"].train = MagicMock(
        side_effect=lambda: (out / "checkpoint-10").mkdir(parents=True, exist_ok=True)
    )
    captured["trainer_inst"].save_model = MagicMock(
        side_effect=lambda d: Path(d).mkdir(parents=True, exist_ok=True)
    )
    captured["tokenizer"].save_pretrained = MagicMock()

    result = StrategySFTTrainer(StrategySFTConfig(
        base_model=str(base),
        output_dir=str(out),
        num_epochs=1,
        per_device_batch_size=1,
        gradient_accumulation_steps=1,
        expected_data_sha256=data_sha256,
    )).train(data)

    assert result == out
    captured["trainer_inst"].train.assert_called_once()
    assert captured["completion_collator"].called
    assert (out / "strategy_sft_config.json").exists()
    assert (out / "checkpoint-10" / "strategy_sft_config.json").exists()
    receipt = json.loads((out / "training_receipt.json").read_text())
    assert receipt["status"] == "succeeded"
    assert receipt["train"]["records"] == 1
    assert receipt["validation"] is None
    assert receipt["base_model_config_sha256"] == hashlib.sha256(b"{}").hexdigest()


def test_strategy_sft_adapter_resume_uses_supported_peft_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_stack(monkeypatch)
    data = tmp_path / "strategy.jsonl"
    data.write_text(json.dumps(_record()) + "\n")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    out = tmp_path / "out"
    captured["trainer_inst"].train = MagicMock(
        side_effect=lambda: (out / "checkpoint-10").mkdir(parents=True, exist_ok=True)
    )
    captured["trainer_inst"].save_model = MagicMock(
        side_effect=lambda d: Path(d).mkdir(parents=True, exist_ok=True)
    )
    captured["tokenizer"].save_pretrained = MagicMock()
    wrapped = MagicMock()
    captured["peft_model"].from_pretrained.return_value = wrapped

    StrategySFTTrainer(StrategySFTConfig(
        base_model=str(base), output_dir=str(out), init_adapter=str(tmp_path / "adapter"),
        expected_example_counts={"initial": 1}, num_epochs=1,
        per_device_batch_size=1, gradient_accumulation_steps=1,
    )).train(data)

    assert captured["peft_model"].from_pretrained.call_args.kwargs == {"is_trainable": True}
    assert captured["trainer_cls"].call_args.kwargs["model"] is wrapped
    assert captured["trainer_cls"].call_args.kwargs["peft_config"] is None


def test_strategy_sft_trainer_evaluates_protected_validation(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install_fake_stack(monkeypatch)
    data = tmp_path / "strategy.jsonl"
    eval_data = tmp_path / "protected.jsonl"
    data.write_text(json.dumps(_record()) + "\n")
    eval_data.write_text(json.dumps(_record()) + "\n")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    out = tmp_path / "out"
    captured["trainer_inst"].train = MagicMock(
        side_effect=lambda: (out / "checkpoint-10").mkdir(parents=True, exist_ok=True)
    )
    captured["trainer_inst"].save_model = MagicMock(
        side_effect=lambda d: Path(d).mkdir(parents=True, exist_ok=True)
    )
    captured["trainer_inst"].evaluate = MagicMock(return_value={"eval_loss": 0.25})
    captured["tokenizer"].save_pretrained = MagicMock()

    StrategySFTTrainer(StrategySFTConfig(
        base_model=str(base),
        output_dir=str(out),
        eval_data=str(eval_data),
        expected_example_counts={"initial": 1},
        expected_eval_example_counts={"initial": 1},
        num_epochs=1,
        per_device_batch_size=1,
        gradient_accumulation_steps=1,
    )).train(data)

    captured["trainer_inst"].evaluate.assert_called_once()
    assert captured["trainer_cls"].call_args.kwargs["eval_dataset"] is not None
    metrics = json.loads((out / "validation_metrics.json").read_text())
    assert metrics == {"eval_loss": 0.25}
    receipt = json.loads((out / "training_receipt.json").read_text())
    assert receipt["validation"]["records"] == 1
    assert receipt["validation"]["metrics"] == {"eval_loss": 0.25}
    assert receipt["validation"]["sha256"] == hashlib.sha256(eval_data.read_bytes()).hexdigest()


def test_strategy_sft_rejects_training_hash_mismatch(tmp_path: Path) -> None:
    data = tmp_path / "strategy.jsonl"
    data.write_text(json.dumps(_record()) + "\n")
    cfg = StrategySFTConfig(
        base_model=str(tmp_path / "base"),
        output_dir=str(tmp_path / "out"),
        expected_data_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="training hash mismatch"):
        StrategySFTTrainer(cfg).train(data)


def test_strategy_sft_trainer_handles_hub_model_id_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_stack(monkeypatch)
    data = tmp_path / "strategy.jsonl"
    data.write_text(json.dumps(_record()) + "\n")
    out = tmp_path / "out"
    captured["trainer_inst"].train = MagicMock(
        side_effect=lambda: (out / "checkpoint-10").mkdir(parents=True, exist_ok=True)
    )
    captured["trainer_inst"].save_model = MagicMock(
        side_effect=lambda d: Path(d).mkdir(parents=True, exist_ok=True)
    )
    captured["tokenizer"].save_pretrained = MagicMock()

    StrategySFTTrainer(StrategySFTConfig(
        base_model="Qwen/Qwen2.5-Coder-3B-Instruct",
        output_dir=str(out),
        num_epochs=1,
        per_device_batch_size=1,
        gradient_accumulation_steps=1,
        local_files_only=False,
    )).train(data)

    receipt = json.loads((out / "training_receipt.json").read_text())
    assert receipt["status"] == "succeeded"
    assert receipt["base_model_config_sha256"] is None


def test_strategy_sft_rejects_validation_hash_mismatch(tmp_path: Path) -> None:
    data = tmp_path / "strategy.jsonl"
    eval_data = tmp_path / "protected.jsonl"
    data.write_text(json.dumps(_record()) + "\n")
    eval_data.write_text(json.dumps(_record()) + "\n")
    cfg = StrategySFTConfig(
        base_model=str(tmp_path / "base"),
        output_dir=str(tmp_path / "out"),
        eval_data=str(eval_data),
        expected_eval_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="validation hash mismatch"):
        StrategySFTTrainer(cfg).train(data)


def test_release_sft_extra_args_are_accepted_by_installed_trl() -> None:
    trl = pytest.importorskip("trl")
    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / "configs/planner_sft.yaml").read_text())
    cfg = StrategySFTConfig(**raw)
    accepted = set(inspect.signature(trl.SFTConfig.__init__).parameters)
    assert set(cfg.extra_args) <= accepted
    assert cfg.base_model == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert cfg.lora_r == 32
    assert cfg.lora_alpha == 64
    assert cfg.num_epochs == 2
    assert cfg.max_seq_length == 4096
