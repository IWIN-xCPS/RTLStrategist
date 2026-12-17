"""SFT utilities for training a small SketchPlanner model.

Data contains either an initial StrategySketch target or a feedback-conditioned
outer-loop StrategySketch delta. The assistant target is JSON only.
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

from src.meta_agent.strategy_sketch import normalize_strategy_sketch
from src.meta_agent.sketch_planner import (
    ADAPTATION_SYSTEM_PROMPT,
    ADAPTATION_USER_PROMPT,
    _SYSTEM_PROMPT,
    _USER_PROMPT,
    _spec_text,
    bounded_execution_state,
)
from src.train.strategy_data import (
    normalize_training_record,
    record_example_type,
    training_target,
)


STRATEGY_SYSTEM_PROMPT = _SYSTEM_PROMPT

def _write_config_and_copy_to_checkpoints(out_dir: Path, filename: str, cfg) -> None:
    text = json.dumps(asdict(cfg), indent=2)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(text)
    for ckpt in sorted(out_dir.glob("checkpoint-*")):
        if ckpt.is_dir():
            (ckpt / filename).write_text(text)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _write_training_receipt(
    *,
    out_dir: Path,
    cfg: StrategySFTConfig,
    data_path: Path,
    records: list[dict],
    eval_path: Path | None,
    eval_records: list[dict] | None,
    validation_metrics: dict | None,
    torch_module,
    transformers_module,
    trl_module,
    peft_module,
) -> None:
    artifact_names = (
        "adapter_model.safetensors",
        "adapter_model.bin",
        "adapter_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "trainer_state.json",
        "validation_metrics.json",
        "strategy_sft_config.json",
    )
    cuda = getattr(torch_module, "cuda", None)
    gpu_names = []
    if cuda is not None and cuda.is_available():
        gpu_names = [cuda.get_device_name(index) for index in range(cuda.device_count())]
    receipt = {
        "schema": "rtlstrategist.strategy_sft_receipt.v1",
        "status": "succeeded",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "config": asdict(cfg),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": getattr(torch_module, "__version__", None),
            "torch_cuda": getattr(getattr(torch_module, "version", None), "cuda", None),
            "transformers": getattr(transformers_module, "__version__", None),
            "trl": getattr(trl_module, "__version__", None),
            "peft": getattr(peft_module, "__version__", None),
            "accelerate": _package_version("accelerate"),
            "datasets": _package_version("datasets"),
            "gpus": gpu_names,
            "world_size": int(os.environ.get("WORLD_SIZE", "1") or 1),
            "rank": int(os.environ.get("RANK", "0") or 0),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0") or 0),
        },
        "base_model_config_sha256": (
            _file_sha256(base_cfg)
            if (base_cfg := Path(cfg.base_model) / "config.json").is_file()
            else None
        ),
        "train": {
            "path": str(data_path),
            "sha256": _file_sha256(data_path),
            "records": len(records),
            "example_counts": {
                kind: sum(record_example_type(record) == kind for record in records)
                for kind in ("initial", "adaptive")
            },
        },
        "validation": None,
        "checkpoints": sorted(path.name for path in out_dir.glob("checkpoint-*") if path.is_dir()),
        "artifacts": {
            name: {"path": str(out_dir / name), "sha256": _file_sha256(out_dir / name)}
            for name in artifact_names
            if (out_dir / name).is_file()
        },
    }
    if eval_path is not None:
        receipt["validation"] = {
            "path": str(eval_path),
            "sha256": _file_sha256(eval_path),
            "records": len(eval_records or []),
            "metrics": validation_metrics,
        }
    (out_dir / "training_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


@dataclass
class StrategySFTConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    output_dir: str = "checkpoints/strategy-planner-sft"
    init_adapter: Optional[str] = None

    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    lr: float = 2e-4
    num_epochs: int = 2
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_seq_length: int = 4096
    train_on_prompt: bool = False
    assistant_response_template: str = "<|im_start|>assistant\n"
    required_example_types: tuple[str, ...] = ()
    require_executed_selection: bool = False
    expected_data_sha256: Optional[str] = None
    expected_example_counts: dict = field(default_factory=dict)
    eval_data: Optional[str] = None
    expected_eval_example_counts: dict = field(default_factory=dict)
    expected_eval_sha256: Optional[str] = None
    expected_world_size: int = 0
    expected_optimizer_steps: int = 0

    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 3

    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
    report_to: str = "none"
    local_files_only: bool = True
    extra_args: dict = field(default_factory=dict)


def _record_to_messages(rec: dict) -> list[dict]:
    rec = normalize_training_record(rec)
    spec = rec["spec"]
    if record_example_type(rec) == "adaptive":
        incumbent = normalize_strategy_sketch(
            rec["execution_state"]["strategy_sketch"]
        ).to_dict()
        state = json.dumps(
            bounded_execution_state(rec["execution_state"]),
            ensure_ascii=False, indent=2, default=str,
        )[:5000]
        return [
            {"role": "system", "content": ADAPTATION_SYSTEM_PROMPT},
            {"role": "user", "content": ADAPTATION_USER_PROMPT.format(
                spec_text=_spec_text(spec),
                strategy_sketch=json.dumps(
                    incumbent, ensure_ascii=False, indent=2,
                )[:3500],
                execution_state=state,
            )},
            {"role": "assistant", "content": json.dumps(
                training_target(rec), ensure_ascii=False, indent=2,
            )},
        ]
    card = normalize_strategy_sketch(training_target(rec))
    return [
        {"role": "system", "content": STRATEGY_SYSTEM_PROMPT},
        {"role": "user", "content": _USER_PROMPT.format(spec_text=_spec_text(spec))},
        {"role": "assistant", "content": card.to_json(indent=2)},
    ]


def load_strategy_records(data_path: Path) -> list[dict]:
    out: list[dict] = []
    with Path(data_path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out.append(normalize_training_record(rec))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid strategy record at {data_path}:{line_number}: {exc}"
                ) from exc
    return out


def build_strategy_chat_dataset(records: list[dict], tokenizer=None):
    from datasets import Dataset
    rows = [{"messages": _record_to_messages(r)} for r in records]
    if tokenizer is not None:
        rows = [
            {"text": tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False,
            )}
            for row in rows
        ]
    return Dataset.from_list(rows)


class StrategySFTTrainer:
    def __init__(self, config: StrategySFTConfig) -> None:
        self.config = config

    def train(self, data_path: Path) -> Path:
        cfg = self.config
        records = load_strategy_records(data_path)
        if not records:
            raise ValueError(f"no usable strategy records in {data_path}")
        present_types = {record_example_type(rec) for rec in records}
        missing_types = set(cfg.required_example_types) - present_types
        if missing_types:
            raise ValueError(
                f"SFT data missing required example types: {sorted(missing_types)}"
            )
        counts = {
            kind: sum(record_example_type(rec) == kind for rec in records)
            for kind in ("initial", "adaptive")
        }
        for kind, expected in cfg.expected_example_counts.items():
            if counts.get(kind, 0) != int(expected):
                raise ValueError(
                    f"paper SFT count mismatch for {kind}: "
                    f"expected {expected}, found {counts.get(kind, 0)}"
                )
        data_sha256 = _file_sha256(data_path)
        if cfg.expected_data_sha256 and data_sha256 != cfg.expected_data_sha256:
            raise ValueError(
                f"paper SFT training hash mismatch: expected {cfg.expected_data_sha256}, "
                f"found {data_sha256}"
            )
        eval_path = Path(cfg.eval_data) if cfg.eval_data else None
        if eval_path is not None and cfg.expected_eval_sha256:
            eval_hash = _file_sha256(eval_path)
            if eval_hash != cfg.expected_eval_sha256:
                raise ValueError(
                    f"paper SFT validation hash mismatch: expected {cfg.expected_eval_sha256}, "
                    f"found {eval_hash}"
                )
        eval_records = load_strategy_records(eval_path) if eval_path is not None else None
        if eval_records is not None:
            eval_counts = {
                kind: sum(record_example_type(record) == kind for record in eval_records)
                for kind in ("initial", "adaptive")
            }
            for kind, expected in cfg.expected_eval_example_counts.items():
                if eval_counts.get(kind, 0) != int(expected):
                    raise ValueError(
                        f"paper SFT validation count mismatch for {kind}: "
                        f"expected {expected}, found {eval_counts.get(kind, 0)}"
                    )
        world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
        if cfg.expected_world_size and world_size != int(cfg.expected_world_size):
            raise ValueError(
                "paper SFT world-size mismatch: expected "
                f"{cfg.expected_world_size}, found {world_size}"
            )
        if cfg.expected_optimizer_steps:
            samples_per_rank = math.ceil(len(records) / world_size)
            batches_per_rank = math.ceil(
                samples_per_rank / int(cfg.per_device_batch_size)
            )
            updates_per_epoch = math.ceil(
                batches_per_rank / int(cfg.gradient_accumulation_steps)
            )
            computed_steps = updates_per_epoch * int(cfg.num_epochs)
            if computed_steps != int(cfg.expected_optimizer_steps):
                raise ValueError(
                    "paper SFT optimizer-step mismatch: expected "
                    f"{cfg.expected_optimizer_steps}, computed {computed_steps}"
                )
        if cfg.require_executed_selection:
            invalid = []
            for rec in records:
                audit = rec.get("selection_audit") or {}
                ex_type = record_example_type(rec)
                expected_rule = (
                    "correctness_first_paired_gain_v1"
                    if ex_type == "adaptive"
                    else "correctness_first_pareto_v1"
                )
                selected = audit.get("selected")
                panel = audit.get("panel")
                valid_panel = (
                    isinstance(panel, list)
                    and bool(panel)
                    and isinstance(selected, str)
                    and bool(selected)
                    and selected in panel
                )
                valid_baseline = (
                    ex_type != "adaptive"
                    or (isinstance(audit.get("baseline"), str) and bool(audit.get("baseline")))
                )
                if audit.get("selection_rule") != expected_rule or not valid_panel or not valid_baseline:
                    invalid.append(str(rec.get("task_id") or "?"))
            if invalid:
                raise ValueError(
                    "paper SFT requires executed selection provenance; "
                    f"missing/invalid for {len(invalid)} records, e.g. {invalid[:3]}"
                )

        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DataCollatorForCompletionOnlyLM
        from trl import SFTConfig as TrlSFTConfig
        from trl import SFTTrainer as TrlSFTTrainer

        tok = AutoTokenizer.from_pretrained(
            cfg.base_model,
            trust_remote_code=False,
            local_files_only=cfg.local_files_only,
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        dtype = torch.bfloat16 if cfg.bf16 else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            torch_dtype=dtype,
            trust_remote_code=False,
            local_files_only=cfg.local_files_only,
        )

        lora_cfg = None
        if cfg.init_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(
                model,
                cfg.init_adapter,
                is_trainable=True,
            )
        else:
            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=list(cfg.lora_target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )

        ds = build_strategy_chat_dataset(records, tokenizer=tok)
        eval_ds = (
            build_strategy_chat_dataset(eval_records, tokenizer=tok)
            if eval_records is not None else None
        )
        trl_kwargs = dict(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.lr,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            max_seq_length=cfg.max_seq_length,
            logging_steps=cfg.logging_steps,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            bf16=cfg.bf16,
            gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            ddp_find_unused_parameters=False,
            seed=cfg.seed,
            report_to=cfg.report_to,
        )
        trl_kwargs.update(cfg.extra_args)
        trl_args = TrlSFTConfig(**trl_kwargs)

        data_collator = None
        if not cfg.train_on_prompt:
            data_collator = DataCollatorForCompletionOnlyLM(
                response_template=cfg.assistant_response_template,
                tokenizer=tok,
            )

        trainer = TrlSFTTrainer(
            model=model,
            args=trl_args,
            train_dataset=ds,
            eval_dataset=eval_ds,
            processing_class=tok,
            peft_config=lora_cfg,
            data_collator=data_collator,
        )
        trainer.train()
        out_dir = Path(cfg.output_dir)
        validation_metrics = trainer.evaluate() if eval_ds is not None else None
        trainer.save_model(str(out_dir))
        if trainer.is_world_process_zero():
            tok.save_pretrained(str(out_dir))
            _write_config_and_copy_to_checkpoints(out_dir, "strategy_sft_config.json", cfg)
            if validation_metrics is not None:
                (out_dir / "validation_metrics.json").write_text(
                    json.dumps(validation_metrics, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
            import peft as peft_module
            import trl as trl_module
            import transformers as transformers_module

            _write_training_receipt(
                out_dir=out_dir,
                cfg=cfg,
                data_path=Path(data_path),
                records=records,
                eval_path=eval_path,
                eval_records=eval_records,
                validation_metrics=validation_metrics,
                torch_module=torch,
                transformers_module=transformers_module,
                trl_module=trl_module,
                peft_module=peft_module,
            )
        return out_dir
