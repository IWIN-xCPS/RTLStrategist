"""Run a one-task, credential-free integration check with Icarus Verilog or Verilator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.runner import EvalConfig, EvalRunner
from src.eval.sealed_judge import run_sealed_official_judge
from src.meta_agent.workflow_types import GeneratedWorkflow
from src.types import RTLSpec
from src.workers.simulator import SimulatorAgent
from src.workflow_runtime.runtime import LLMConfig, WorkflowRuntime


TASK_ID = "release-smoke-xor"

WORKFLOW = '''
def run(spec, runtime):
    rtl = spec["module_signature"].split("endmodule", 1)[0] + "\\nassign y = a ^ b;\\nendmodule\\n"
    runtime.record_rtl(rtl)
    sim = runtime.simulator.run(rtl, spec["testbench"], timeout_sec=15)
    if sim.pass_rate != 1.0:
        raise RuntimeError("Public simulation failed: " + (sim.error_msg or sim.log))
    return rtl
'''

PUBLIC_TB = """module tb;
reg a, b;
wire y;
TopModule dut(.a(a), .b(b), .y(y));
initial begin
    a=0; b=0; #1;
    if (y === 1'b0) $display("PASS: public zero");
    else $display("FAIL: public zero");
    $finish;
end
endmodule"""

JUDGE_TB = """module tb;
reg a, b;
wire y, expected;
integer i;
TopModule dut(.a(a), .b(b), .y(y));
RefModule ref_dut(.a(a), .b(b), .y(expected));
initial begin
    for (i=0; i<4; i=i+1) begin
        {a,b}=i[1:0]; #1;
        if (y === expected) $display("PASS: sealed case %0d", i);
        else $display("FAIL: sealed case %0d", i);
    end
    $finish;
end
endmodule
"""

REFERENCE = """module RefModule(input a, input b, output y);
assign y = (a && !b) || (!a && b);
endmodule
"""

CONTROL_RTL = """module TopModule(input a, input b, output y);
assign y = 1'b0;
endmodule
"""


class FixtureRealizer:
    """Supply a synthetic workflow and check the method sees public input only."""

    def generate_workflow(self, spec: RTLSpec, **kwargs) -> list[GeneratedWorkflow]:
        if spec.get("testbench") != PUBLIC_TB.strip() or spec.get("reference_rtl"):
            raise RuntimeError("Evaluator exposed judge inputs to the method")
        return [GeneratedWorkflow(reasoning="Synthetic XOR fixture", workflow_code=WORKFLOW)]


def _detect_simulator() -> str | None:
    if shutil.which("iverilog") and shutil.which("vvp"):
        return "iverilog"
    if shutil.which("verilator"):
        return "verilator"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for reports and receipts")
    args = parser.parse_args()
    sim_name = _detect_simulator()
    if sim_name is None:
        parser.error("Install Icarus Verilog (iverilog/vvp) or Verilator on PATH")

    output = args.output.resolve()
    output.mkdir(parents=True)
    spec: RTLSpec = {
        "task_id": TASK_ID,
        "description": "Implement a two-input exclusive OR gate.",
        "module_signature": "module TopModule(input a, input b, output y);",
        "testbench": JUDGE_TB,
        "public_testbench": PUBLIC_TB,
        "reference_rtl": REFERENCE,
        "metadata": {},
    }
    runtime = WorkflowRuntime(
        LLMConfig(backend="vllm-local", model="release-fixture", base_url="http://127.0.0.1:9/v1"),
        workdir=output / "work",
        stub_unused_workers=True,
        stub_planner=True,
    )
    runtime.simulator = SimulatorAgent(sim_name)
    artifacts = output / "artifacts"
    runner = EvalRunner(
        FixtureRealizer(), runtime, artifacts_dir=artifacts,
        config=EvalConfig(
            oracle_isolation=True, golden_tb_feedback=False, use_official_aux_verifier=False,
            official_simulator=sim_name, official_timeout_sec=20, timeout_sec=30,
        ),
    )
    report = runner.run([spec], output_path=output / "report.json")
    task_dir = artifacts / TASK_ID
    rtl = (task_dir / "final_selected_rtl.sv").read_bytes()
    receipt = json.loads((task_dir / "sealed_official_receipt.json").read_text(encoding="utf-8"))
    selected = next(candidate for candidate in report["per_spec"][0]["candidates"] if candidate["selected"])
    trace = selected["trace_summary"]["tool_calls"]
    if (
        report["n_specs"] != 1 or report["pass_at_k"] != {"1": 1.0}
        or trace.get(sim_name, 0) != 1
        or receipt["status"] != "succeeded" or receipt["verdict"] != {"passed": True}
        or receipt["inputs"]["candidate_rtl_sha256"] != hashlib.sha256(rtl).hexdigest()
    ):
        raise RuntimeError("The public simulation, sealed verdict and report did not agree")
    control_public = SimulatorAgent(sim_name).run(CONTROL_RTL, PUBLIC_TB, timeout_sec=15)
    control_sealed = run_sealed_official_judge(
        CONTROL_RTL,
        testbench=JUDGE_TB,
        reference_rtl=REFERENCE,
        simulator=sim_name,
        timeout_sec=20,
    )
    if control_public.pass_rate != 1.0 or control_sealed != {"passed": False}:
        raise RuntimeError(
            "Sealed judge control verification failed: "
            f"public={control_public.pass_rate}, sealed={control_sealed}"
        )
    print(json.dumps({
        "task": TASK_ID, "mode": "deterministic_workflow_fixture", "simulator": sim_name,
        "model_calls": 0, "public_simulations": trace[sim_name],
        "sealed_verdict": receipt["verdict"], "control_rejected": True,
        "pass_at_1": report["pass_at_k"]["1"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
