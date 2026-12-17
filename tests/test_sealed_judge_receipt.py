from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from src.eval.sealed_judge import _judge_files, run_sealed_cvdp_judge, run_sealed_official_judge
from src.workers.simulator import SimResult


def _successful_worker(cmd, **kwargs):
    output = Path(cmd[cmd.index("--output") + 1])
    output.write_text(json.dumps({"passed": True}, indent=2) + "\n", encoding="utf-8")
    return subprocess.CompletedProcess(cmd, 0)


def test_official_verilog_judge_runs_without_waveform_instrumentation(tmp_path: Path) -> None:
    candidate = "module TopModule; endmodule\n"
    testbench = "module tb; TopModule dut(); initial $finish; endmodule\n"
    (tmp_path / "candidate.sv").write_text(candidate, encoding="utf-8")
    (tmp_path / "official_tb.sv").write_text(testbench, encoding="utf-8")
    (tmp_path / "reference.sv").write_text("", encoding="utf-8")

    with patch("src.eval.sealed_judge.SimulatorAgent") as constructor:
        simulator = constructor.return_value
        simulator.run.return_value = SimResult(pass_rate=1.0)
        assert _judge_files(tmp_path, "verilator", 60) == {"passed": True}

    constructor.assert_called_once_with("verilator", trace=False)
    simulator.run.assert_called_once_with(candidate, testbench, timeout_sec=60, aux_files={})


def test_official_judge_receipt_binds_inputs_and_verdict(tmp_path: Path) -> None:
    rtl = "module TopModule; endmodule\n"
    testbench = "module tb; initial $finish; endmodule\n"
    reference = "module RefModule; endmodule\n"
    verdict_path = tmp_path / "verdict.json"
    receipt_path = tmp_path / "receipt.json"

    with patch("src.eval.sealed_judge.subprocess.run", side_effect=_successful_worker):
        verdict = run_sealed_official_judge(
            rtl,
            testbench=testbench,
            reference_rtl=reference,
            output_path=verdict_path,
            receipt_path=receipt_path,
        )

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert verdict == {"passed": True}
    assert receipt["status"] == "succeeded"
    assert receipt["returncode"] == 0
    assert receipt["timed_out"] is False
    assert receipt["inputs"]["candidate_rtl_sha256"] == hashlib.sha256(rtl.encode()).hexdigest()
    assert receipt["inputs"]["testbench_sha256"] == hashlib.sha256(testbench.encode()).hexdigest()
    assert receipt["inputs"]["reference_rtl_sha256"] == hashlib.sha256(reference.encode()).hexdigest()
    assert receipt["verdict_sha256"] == hashlib.sha256(verdict_path.read_bytes()).hexdigest()
    assert testbench not in receipt_path.read_text(encoding="utf-8")
    assert reference not in receipt_path.read_text(encoding="utf-8")


def test_official_judge_timeout_is_unknown_not_failure(tmp_path: Path) -> None:
    receipt_path = tmp_path / "receipt.json"
    with patch(
        "src.eval.sealed_judge.subprocess.run",
        side_effect=subprocess.TimeoutExpired("sealed-judge", 1),
    ):
        verdict = run_sealed_official_judge(
            "module TopModule; endmodule\n",
            testbench="module tb; endmodule\n",
            reference_rtl="",
            output_path=tmp_path / "verdict.json",
            receipt_path=receipt_path,
        )

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert verdict == {"passed": False}
    assert receipt["status"] == "unknown"
    assert receipt["timed_out"] is True
    assert receipt["verdict_sha256"] is None


def test_cvdp_judge_receipt_hashes_metadata_without_copying_it(tmp_path: Path) -> None:
    metadata = {"benchmark": "cvdp", "cvdp_harness": {"files": {"secret.py": "SECRET_HARNESS"}}}
    receipt_path = tmp_path / "receipt.json"
    with patch("src.eval.sealed_judge.subprocess.run", side_effect=_successful_worker):
        run_sealed_cvdp_judge(
            "module TopModule; endmodule\n",
            metadata=metadata,
            output_path=tmp_path / "verdict.json",
            receipt_path=receipt_path,
        )

    receipt_text = receipt_path.read_text(encoding="utf-8")
    receipt = json.loads(receipt_text)
    expected = hashlib.sha256(json.dumps(metadata, ensure_ascii=False).encode()).hexdigest()
    assert receipt["status"] == "succeeded"
    assert receipt["judge"] == "cvdp_python_harness"
    assert receipt["inputs"]["metadata_sha256"] == expected
    assert "SECRET_HARNESS" not in receipt_text
