# Model Weights and Serving Interfaces

Pretrained Strategy Planner checkpoints are hosted at [`Frostyyume/RTLStrategist-Planner`](https://huggingface.co/Frostyyume/RTLStrategist-Planner) (`4B/` on `Qwen/Qwen3-4B`; `3B/` on `Qwen/Qwen2.5-Coder-3B-Instruct`). Locally trained checkpoints use `Qwen/Qwen2.5-Coder-3B-Instruct` with an SFT or GRPO-CFA LoRA adapter; the [training guide](../docs/reproduction.md#4-planner-training) covers both stages.

## Expected directory layout

Git ignores local weights under `models/`. Training uses a Hugging Face Hub ID by default. For offline training, pass `--base-model models/Qwen2.5-Coder-3B-Instruct` and set `local_files_only: true` in the training preset.

- `models/RTLStrategist-Planner/4B/` — optional local download of `4B/` (`Qwen/Qwen3-4B`, Apache-2.0)
- `models/RTLStrategist-Planner/3B/` — optional local download of `3B/` (`Qwen/Qwen2.5-Coder-3B-Instruct`, Qwen Research License)
- `models/Qwen2.5-Coder-3B-Instruct/` — base model for Planner serving and training (`configs/planner_sft.yaml`, `configs/planner_grpo_cfa.yaml`)
- `models/planner-sft/` — SFT LoRA adapter directory (or output of `scripts/train_strategy_sft.py`)
- `models/planner-grpo-cfa/` — GRPO-CFA LoRA adapter directory (or output of `scripts/train_strategy_grpo.py`)
- `models/ChipMATE-V-9B/` or `models/Qwen2.5-Coder-14B-Instruct/` — optional local worker models served via vLLM or another OpenAI-compatible server

## Serving the Planner locally

The Planner server uses `lm-format-enforcer` to constrain generation to the `StrategySketch` and `AdaptationDecision` schemas.

Start the server directly from Hugging Face (`--subfolder 4B` or `--subfolder 3B`; omitting `--subfolder` defaults to `4B/`):

```sh
python -m pip install '.[serve]'
python -m scripts.serve_planner \
  --model-path Frostyyume/RTLStrategist-Planner \
  --subfolder 4B \
  --model-id rtlstrategist-planner \
  --port 18080
```

You can also pre-download locally (`hf download Frostyyume/RTLStrategist-Planner --include "4B/*" --local-dir models/RTLStrategist-Planner`) and pass `--model-path models/RTLStrategist-Planner/4B`, or pass a base model and `--adapter-path` for a locally trained LoRA adapter:

```sh
python -m scripts.serve_planner \
  --model-path models/Qwen2.5-Coder-3B-Instruct \
  --adapter-path models/planner-grpo-cfa \
  --model-id rtlstrategist-planner \
  --port 18080
```

For the base-model baseline, omit `--adapter-path`.

## Model endpoints

Configure each role independently in `scripts/eval_run.py` with CLI flags and environment variables.

1. **Strategy Planner** (`--strategy-base-url`, `--strategy-model`, `--strategy-api-key-env`). The `/v1/chat/completions` endpoint returns a JSON object matching `StrategySketch` or `AdaptationDecision`.
2. **Workflow Realizer** (`--vllm-base-url`, `--policy`, `--workflow-realizer-api-key-env`). In typed mode, the model returns `WorkflowSpec` JSON. The renderer converts the validated specification into a Python function with the signature `run(spec, runtime)`.
3. **EDA workers** (`--worker-base-url`, `--worker-model`, `--worker-api-key-env`). The worker endpoint serves `DesignerAgent`, `DesignDecomposerAgent`, `SVAWriterAgent`, and `WaveformLocalizerAgent`. Local options include `ChipMATE-V-9B` and `Qwen2.5-Coder-14B-Instruct`.
