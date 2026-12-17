"""Run complete pinned panels. Each task runs in a separately timed OS process."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from scripts.summarize_repeats import DATASETS, SEEDS
from src.eval.artifact_integrity import check_panel, task_directory_name
from src.eval.loader import BenchmarkLoader
from src.utils.env import load_dotenv
from src.utils.subprocess_utils import run_process_group

load_dotenv()


def check_toolchain(datasets: tuple[str, ...] | list[str]) -> None:
    """Fail closed when required simulation or CVDP dependencies are unavailable."""
    selected = set(datasets)
    has_iverilog = bool(shutil.which("iverilog") and shutil.which("vvp"))
    has_verilator = bool(shutil.which("verilator"))
    if "cvdp" in selected:
        if importlib.util.find_spec("cocotb_tools.runner") is None:
            raise RuntimeError(
                "CVDP requires cocotb>=2.0 providing cocotb_tools.runner (install with `pip install '.[cvdp]'`)."
            )
        if not has_iverilog:
            raise RuntimeError("CVDP requires both `iverilog` and `vvp` on PATH.")
    if selected & {"verilogeval-v2", "verilogeval-v2-ext", "rtllm-v2", "rtllm-v2.0"}:
        if not (has_iverilog or has_verilator):
            raise RuntimeError("RTL simulation requires `iverilog`/`vvp` or `verilator` on PATH.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public-testbench-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, help="optional directory of BENCHMARK.jsonl labels")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--planner-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--planner", default="rtlstrategist-planner")
    parser.add_argument("--task-timeout", type=int, default=3600)
    parser.add_argument("--ablation", default="none", choices=(
        "none", "without-strategy-sketch", "without-adaptive-workflow", "without-replanning"))
    parser.add_argument("--preflight-only", action="store_true", help="check inputs without contacting models")
    args = parser.parse_args()
    if args.task_timeout <= 0:
        parser.error("task timeout must be positive")
    panels = {name: BenchmarkLoader.load(name, "test") for name in DATASETS}
    for name, specs in panels.items():
        check_panel(name, specs)
    for spec in panels[DATASETS[0]]:
        if not (args.public_testbench_dir / (spec["task_id"] + "_test.sv")).is_file():
            parser.error("missing published testbench for " + spec["task_id"])
    check_toolchain(DATASETS)
    if args.preflight_only:
        print("Validated", sum(map(len, panels.values())), "tasks for seeds", SEEDS)
        return
    # Run only a single writer per root. A timed-out child cannot publish a summary.
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "active.lock").open("x", encoding="utf-8") as lock:
        try:
            lock.write(str(os.getpid()))
            lock.flush()
            with tempfile.TemporaryDirectory(prefix="rtlstrategist-panel-") as tmp:
                for name, specs in panels.items():
                    for seed in SEEDS:
                        run_panel(args, name, specs, seed, Path(tmp))
        finally:
            lock.close()
            (args.root / "active.lock").unlink()


def run_panel(args, name, specs, seed, temp):
    directory = args.root / name / str(seed)
    env = dict(os.environ, RTLSTRATEGIST_EVAL_SEED=str(seed), RTLSTRATEGIST_CVDP_HARNESS_SEED="75031",
               PYTHONDONTWRITEBYTECODE="1")
    command = [
        sys.executable, "-B", "-m", "scripts.eval_run", "--paper-protocol", "--full-panel",
        "--paper-ablation", args.ablation, "--strategy-mode", "learned",
        "--strategy-base-url", args.planner_url, "--strategy-model", args.planner,
        "--policy", args.backbone, "--vllm-base-url", args.base_url,
        "--workflow-realizer-api-key-env", "OPENAI_API_KEY",
        "--worker-model", args.backbone, "--worker-base-url", args.base_url,
        "--worker-api-key-env", "OPENAI_API_KEY", "--benchmark", name,
        "--artifacts-dir", str(directory), "--workdir", str(directory / "work"),
    ]
    if name == DATASETS[0]:
        command.extend(["--public-testbench-dir", str(args.public_testbench_dir)])
    if args.annotations_dir:
        command.extend(["--annotations-jsonl", str(args.annotations_dir / (name + ".jsonl"))])
    selection = temp / "selection.txt"
    for spec in specs:
        tid = spec["task_id"]
        selection.write_text(tid + "\n", encoding="utf-8")
        print(name, seed, tid, flush=True)
        try:
            completed = run_process_group([
                *command, "--task-id-file", str(selection), "--resume-from-artifacts",
                "--output", str(temp / "single.json"),
            ], env={**env, "RTLSTRATEGIST_OPERATION_LEDGER_PATH":
                    str(directory / task_directory_name(tid) / "foundation" / "operations.jsonl")},
                timeout=args.task_timeout)
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(f"{name}/{seed}/{tid}: task process timed out") from exc
        if completed.returncode:
            raise SystemExit(f"{name}/{seed}/{tid}: evaluation failed\n{completed.stderr[-2000:]}")
    merged = run_process_group(
        [*command, "--merge-artifacts-only", "--output", str(directory / "report.json")],
        env=env,
        timeout=args.task_timeout,
    )
    if merged.returncode:
        raise SystemExit(f"{name}/{seed}: report merge failed\n{merged.stderr[-2000:]}")


if __name__ == "__main__":
    main()
