# Reproduction

## 1. Environment setup

Use Python 3.11 or later on Linux/POSIX. The following tool versions have been tested.

- **Simulation** uses Verilator `5.026` and Icarus Verilog `10.3` with `vvp`.
- **Synthesis** uses Yosys `0.44`.
- **Formal verification** uses SymbiYosys `0.66` with Z3 `4.8.7` when the workflow schedules formal checks.

Install the extras for the stages you plan to run.

```sh
python -m pip install '.[test]'          # core evaluation + tests
python -m pip install '.[cvdp]'          # cocotb + pytest for CVDP cid003 harness
python -m pip install '.[serve,retrieval]'  # local schema-constrained Planner server + RAG
python -m pip install '.[train]'         # PyTorch + Transformers 4.46-4.x + TRL 0.15.2 + PEFT training
```

For a remote OpenAI-compatible endpoint, copy `.env.example` to `.env` and set the endpoint and API key.

Run EDA tools and the pinned benchmark harnesses in a low-privilege container. Mount the inputs and output directory needed for each job. Keep API keys out of the EDA environment and mount private judge files only for the processes that need them. Exclude user home directories from worker mounts.

## 2. Benchmark ingestion

Download the pinned datasets below. The full-panel validator checks task IDs and normalized content against [the panel manifest](../configs/benchmark_panels.json). See [Third-Party Notices](../THIRD_PARTY_NOTICES.md) for dataset licenses.

- [VerilogEval v2, dataset_spec-to-rtl](https://github.com/NVlabs/verilog-eval/tree/c498220d0a52248f8e3fdffe279075215bde2da6/dataset_spec-to-rtl)
- [Veri-Sure v2-ext, benchmarks/verilogeval-v2-ext](https://github.com/xyjoey/Veri-Sure/tree/6e92285a08f8010bb9461613f1c9752e80f60eb2/benchmarks/verilogeval-v2-ext)
- [RTLLM v2.0](https://github.com/hkust-zhiyao/RTLLM/tree/41b26896e33b536940116a975626455eed3de65e)
- [NVIDIA CVDP v1.1.0](https://huggingface.co/datasets/nvidia/cvdp-benchmark-dataset/tree/5b807d945f6a99aa645f7e43a64a2115e281b4bf), nonagentic code generation, no_commercial (simulator category).

The CVDP importer takes the module name from the harness `TOPLEVEL`, including the Hebbian rule and sequential decoder tasks where the prompt gives a different name. For incomplete ANSI headers, generation uses the top name and the original port description. The RTLLM importer uses the upstream directory name as the task ID and the testbench spelling for the DUT.

Import each benchmark into its own directory.

| Benchmark | Command |
| --- | --- |
| VerilogEval v2 (`dataset_spec-to-rtl`) | `python -m scripts.import_verilogeval --source-root <verilog-eval-v2-dir> --benchmark verilogeval-v2 --output data/verilogeval_v2/test.jsonl` |
| VerilogEval v2-ext (209-task Veri-Sure extended split) | `python -m scripts.import_verilogeval --source-root <veri-sure-ext-dir> --benchmark verilogeval-v2-ext --output data/verilogeval_v2_ext/test.jsonl` |
| RTLLM v2.0 | `python -m scripts.build_rtllm_v2 --source <rtllm-v2-dir> --output data/rtllm_v2/test.jsonl` |
| CVDP CID003 (`no_commercial` default) | `python -m scripts.import_cvdp_cid03 --input-dir <cvdp-raw-dir> --output data/cvdp/test.jsonl` |
| Optional public RTL tasks (VeriMM / VeriThoughts) | `python -m scripts.import_public_rtl_tasks --help` |

Validate the normalized JSONL files before evaluation.

```sh
python -m scripts.validate_imported_benchmarks --full-panel --benchmark verilogeval-v2
python -m scripts.validate_imported_benchmarks --full-panel --benchmark verilogeval-v2-ext
python -m scripts.validate_imported_benchmarks --full-panel --benchmark rtllm-v2.0
python -m scripts.validate_imported_benchmarks --full-panel --benchmark cvdp
```

## 3. Model-backed evaluation

Start the [Strategy Planner server](../models/README.md) using the released merged weights from [`Frostyyume/RTLStrategist-Planner`](https://huggingface.co/Frostyyume/RTLStrategist-Planner) (or pass `--adapter-path models/planner-grpo-cfa` with `--model-path models/Qwen2.5-Coder-3B-Instruct` for a locally trained LoRA adapter).

```sh
hf download Frostyyume/RTLStrategist-Planner --include "4B/*" --local-dir models/RTLStrategist-Planner
python -m scripts.serve_planner \
  --model-path models/RTLStrategist-Planner/4B \
  --model-id rtlstrategist-planner \
  --port 18080
```

For VerilogEval v2 and v2-ext, point `--public-testbench-dir` at the corresponding `dataset_spec-to-rtl` directory. This example runs VerilogEval v2 with seed 42.

```sh
RTLSTRATEGIST_EVAL_SEED=42 python -m scripts.eval_run \
  --paper-protocol --full-panel --paper-model-profile same-backbone \
  --public-testbench-dir <verilog-eval-v2-dir>/dataset_spec-to-rtl \
  --strategy-mode learned \
  --strategy-model rtlstrategist-planner \
  --strategy-base-url http://127.0.0.1:18080/v1 \
  --policy <backbone> \
  --vllm-base-url <openai-compatible-base-url> \
  --workflow-realizer-api-key-env OPENAI_API_KEY \
  --worker-model <backbone> \
  --worker-base-url http://127.0.0.1:8000/v1 \
  --benchmark verilogeval-v2 \
  --dataset-jsonl data/verilogeval_v2/test.jsonl \
  --artifacts-dir runs/eval_artifacts \
  --output runs/eval_report.json
```

For benchmarks with an embedded public harness, omit `--public-testbench-dir` and use the matching pair of arguments.

| Benchmark | Arguments |
| --- | --- |
| RTLLM v2.0 | `--benchmark rtllm-v2.0 --dataset-jsonl data/rtllm_v2/test.jsonl` |
| CVDP cid003 | `--benchmark cvdp --dataset-jsonl data/cvdp/test.jsonl` |

The Planner receives a handle to the public testbench. The simulation tool returns bounded diagnostics to guide repairs. The runner keeps reference RTL out of model inputs and freezes the selected candidate before a separate judge process returns the verdict. RTLLM and CVDP reuse the public test assets in that process.

To try a remote Teacher Planner, omit `--full-panel`, set `--strategy-model` to the teacher model ID, and pass `--strategy-mode teacher --strategy-base-url <openai-compatible-base-url> --strategy-api-key-env OPENAI_API_KEY`.

### Repeated runs

Table 2 uses the learned Planner and a common backbone on VerilogEval-v2-ext, RTLLM v2.0, and CVDP cid003 with seeds 42, 43, and 44. Give each model and ablation its own `--root`. Install `.[cvdp]` and both simulators. The default Verilog evaluation uses Icarus for public simulation and Verilator for the final check.

Set `BACKBONE` to the model ID, `MODEL_URL` to its endpoint, and `EXT_TB` to the v2-ext `dataset_spec-to-rtl` directory. The Planner defaults to `http://127.0.0.1:18080/v1`. Run the input check below, then remove `--preflight-only` to start evaluation.

    python -m scripts.run_repeats --root runs/main --backbone "$BACKBONE" --base-url "$MODEL_URL" --public-testbench-dir "$EXT_TB" --preflight-only

The repeat runner starts a process for each task. The default timeout is 3,600 seconds per task (`--task-timeout`). In-process integrations share the caller’s process and timeout policy.

To resume, rerun the same command with the same release, data, model revisions, and endpoints. The runner checks the run identity and terminal evidence before reusing a result. After an interruption, verify that the PID in `active.lock` has exited before removing the lock. Check the provider’s usage records before retrying a timed-out request, since the provider may have processed it.

Aggregate the completed runs with the following command.

    python -m scripts.summarize_repeats --root runs/main

### Reading the results

**Pass@1.** Reports store fractions. For each seed, the summary averages the three benchmark scores with equal weight. It then reports the mean and sample standard deviation across seeds.

**RASE@1M.** For Table 3, pool risk-aligned successes and raw model tokens across seeds within each of the six VerilogEval-v2-ext families. Compute successes per million tokens for each family, then average the six rates. The summary labels scores from automatically derived profiles as `diagnostic_rase_at_1m`.

For `rase_at_1m`, freeze one reviewed, method-independent annotation set before running the models. Pass `--annotations-dir DIR` to `scripts.run_repeats` and `--require-rase` to `scripts.summarize_repeats`. Use the filenames `verilogeval-v2-ext.jsonl`, `rtllm-v2.0.jsonl`, and `cvdp.jsonl` under `DIR`. Each file covers every task in its benchmark once. Each row contains `task_id`, `reporting_family`, and `reporting_risk_vector` with the ten [semantic risk keys](../src/eval/sea.py) and values in `[0, 1]`. These labels are used for reporting.

## 4. Planner training

The SFT preset uses seed 42. Both GRPO presets use seed 53.

- `configs/planner_sft.yaml` — LoRA SFT on `Qwen/Qwen2.5-Coder-3B-Instruct` (`r=32`, `alpha=64`, `dropout=0.05`, `lr=1e-4` linear, `warmup=0.03`, `max_seq_length=4096`, effective batch `32`, 2 epochs).
- `configs/planner_grpo_cfa.yaml` — Controlled Field Attribution GRPO (`500` steps, `G=16`, `per_device_batch_size=16`, `lr=7.5e-7` constant, `warmup=0.10`, `beta=0.03`, `epsilon=0.20`, `schema_reward=0.02`, `global_credit_weight=0.05`, `field_effect_min_abs=0.01`, `field_effect_clip=0.50`, `invalid_penalty=-1.20`, `max_grad_norm=0.1`, `require_online_execution=true`).
- `configs/planner_grpo_global.yaml` — Matched global-credit GRPO ablation (`field_token_credit=false`, `global_credit_weight=1.0`, `require_online_execution=true`).

### Prepare training tasks

The SFT preset expectations match the paper setup (8,618 initial labels and 4,000 adaptive labels with execution-selection metadata; Appendix A.6 constructs the paper Planner training pool from RTL-BenchLS, while `scripts.import_public_rtl_tasks` supports optional ingestion from VeriMM or VeriThoughtsTrainSet). Use a separate preset for subsets. For a single-proposal smoke test, use `scripts.build_strategy_data`.

Before calling the teacher, prepare `data/raw_tasks.jsonl` with `task_id`, `description`, and `module_signature` on each line. Screen the tasks against all three evaluation panels.

    python -m scripts.build_strategy_clean_splits --before-teacher --input data/raw_tasks.jsonl --final-test ext=data/verilogeval_v2_ext/test.jsonl --final-test rtllm=data/rtllm_v2/test.jsonl --final-test cvdp=data/cvdp/test.jsonl --output-dir runs/splits

The splitter groups related designs and identical public specifications, then hashes each group into training, validation, or development buckets with an 80/10/10 allocation. Review the rejected tasks and freeze the split IDs before sampling. For the paper’s validation panels, use the original lists of 512 SFT and 64 CFA specifications.

### Configure the execution harness

Store the training testbenches and reference designs in a separate, frozen JSONL file. Each row contains `task_id`, `partition` (`sft_train` or `cfa_train`), `description`, `module_signature`, `testbench`, and `reference_rtl`. The teacher receives the public task specification. The harness verifies input digests and records each model operation.

| Input | Environment variables |
| --- | --- |
| Training JSONL and its SHA-256 digest | `RTLSTRATEGIST_CFA_TRAINING_HARNESS`, `RTLSTRATEGIST_CFA_TRAINING_HARNESS_SHA256` |
| Realizer quota preflight file and its SHA-256 digest | `RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT`, `RTLSTRATEGIST_CFA_REALIZER_PREFLIGHT_SHA256` |
| Realizer endpoint, model ID, and name of the API key variable for remote endpoints | `RTLSTRATEGIST_CFA_REALIZER_BASE_URL`, `RTLSTRATEGIST_CFA_REALIZER_MODEL`, `RTLSTRATEGIST_CFA_REALIZER_API_KEY_ENV` |
| Worker model directory and SHA-256 digest of its `config.json` | `RTLSTRATEGIST_CFA_WORKER_MODEL_PATH`, `RTLSTRATEGIST_CFA_WORKER_CONFIG_SHA256` |
| Worker loopback endpoint and model ID | `RTLSTRATEGIST_CFA_WORKER_BASE_URL`, `RTLSTRATEGIST_CFA_WORKER_MODEL` |
| Execution artifacts directory | `RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS` |

### Select training labels

Set `TEACHER_URL` to the teacher endpoint and `SAMPLES` to the number of proposals per task. The selection script calls the teacher and executes distinct proposals.

    python -m scripts.select_strategy_targets --input runs/splits/sft_train.jsonl --teacher deepseek-v4-pro --teacher-url "$TEACHER_URL" --samples "$SAMPLES" --output data/strategy_sft_train.jsonl

The selector first filters for passing proposals when available. It removes dominated quality–cost combinations, then ranks the remaining proposals by higher execution utility, fewer model tokens, fewer EDA calls, and finally the sorted-key JSON representation. For a failed initial proposal, the selector uses the recorded public feedback to request a revision and keeps it when execution utility improves. Store the execution receipts separately from the model inputs.

### Collect counterfactual rollouts

Use the same frozen CFA tasks on both workers. Give each worker a distinct `WORKER_ID` (`chipmate` or `qwen14b`) and set its model path, configuration digest, ID, and endpoint. Run the following commands once per worker. Three repeats on each worker give six matched pairs per intervention (Supplement A.6).

    D="runs/cfa/$WORKER_ID"
    export RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS="$D/artifacts"
    python -m scripts.build_strategy_counterfactual_rollouts prepare --input data/cfa_frozen.jsonl --paper-fields --repeats 3 --worker-id "$WORKER_ID" --output-dir "$D"
    python -m scripts.build_strategy_counterfactual_rollouts execute --index "$D/index.jsonl"
    python -m scripts.build_strategy_counterfactual_rollouts collect --index "$D/index.jsonl" --artifacts-root "$D/artifacts" --output "$D/effects.jsonl"

Merge and audit the paired results.

    python -m scripts.build_strategy_counterfactual_rollouts merge --input runs/cfa/chipmate/effects.jsonl --input runs/cfa/qwen14b/effects.jsonl --output runs/cfa/merged.jsonl
    python -m scripts.build_strategy_counterfactual_rollouts audit --input runs/cfa/merged.jsonl --output runs/cfa/accepted.jsonl

The audit checks that the two workers ran all six matched pairs, that the intervention took effect, and that the runs completed without infrastructure errors. It keeps an intervention if at least five pairs change a failure to a pass, or if the absolute mean effect is at least 0.01 and at least five pairs agree on its direction.

Review the retained and rejected counts. Keep the execution receipts for both sides of each pair and the intervention values. Select the frozen inputs matching `source` and `task_id` in `accepted.jsonl`, save them as `data/cfa_retained.jsonl`, and build the GRPO dataset.

    python -m scripts.build_strategy_grpo_data --input data/cfa_retained.jsonl --counterfactuals runs/cfa/accepted.jsonl --require-counterfactual --replace-counterfactuals --output data/strategy_grpo_cfa_train.jsonl

### Train the Planner

Train the SFT adapter first, then use it to initialize online GRPO-CFA. Set `RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS` to a dedicated directory for the training run.

```sh
python -m scripts.train_strategy_sft \
  --config configs/planner_sft.yaml \
  --data data/strategy_sft_train.jsonl \
  --eval-data data/strategy_sft_valid.jsonl \
  --output models/planner-sft

python -m scripts.train_strategy_grpo \
  --config configs/planner_grpo_cfa.yaml \
  --sft-lora-path models/planner-sft \
  --data data/strategy_grpo_cfa_train.jsonl \
  --output models/planner-grpo-cfa
```

For the global-credit ablation, use `--config configs/planner_grpo_global.yaml --output models/planner-grpo-global` with the same SFT adapter.

For multi-GPU training, run each training script with `accelerate launch` and adjust `gradient_accumulation_steps` in `configs/planner_sft.yaml` to keep the effective batch size at 32.
