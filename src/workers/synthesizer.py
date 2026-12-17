"""SynthesizerAgent: Yosys generic synthesis wrapper."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.utils.subprocess_utils import (
    run_process_group,
    safe_cleanup_tempdir,
    scrub_sensitive_env,
)
from src.workers._tempdirs import managed_eda_tempdir
from src.workflow_runtime.workspace import current_workspace_policy


@dataclass
class SynthResult:
    success: bool
    error_msg: Optional[str] = None
    cells_count: dict = field(default_factory=dict)
    estimated_area: float = 0.0
    estimated_wns: Optional[float] = None
    log: str = ""


_CELL_LINE_RE = re.compile(r"^\s{5,}(\S+)\s+(\d+)\s*$")
_TOTAL_CELLS_RE = re.compile(r"Number of cells:\s+(\d+)")
_CELL_LINE_NEW_RE = re.compile(r"^\s+(\d+)\s+(\S+)\s*$")
_TOTAL_CELLS_NEW_RE = re.compile(r"^\s+(\d+)\s+cells\s*$")


def _parse_stat(stdout: str) -> tuple[dict, float]:
    """Parse (cells_count, estimated_area) from the final Yosys stat section."""
    marker = "Printing statistics."
    text = stdout.rsplit(marker, 1)[-1] if marker in stdout else stdout
    cells: dict[str, int] = {}
    in_new_cell_breakdown = False
    reported_total = None
    for line in text.splitlines():
        if re.match(r"^\s*===\s+.+?\s+===\s*$", line):
            cells = {}
            reported_total = None
            in_new_cell_breakdown = False
            continue
        total = _TOTAL_CELLS_NEW_RE.match(line)
        if total:
            reported_total = int(total.group(1))
            in_new_cell_breakdown = True
            continue
        if in_new_cell_breakdown:
            cell = _CELL_LINE_NEW_RE.match(line)
            if cell:
                cells[cell.group(2)] = int(cell.group(1))
                continue
            in_new_cell_breakdown = False
        m = _CELL_LINE_RE.match(line)
        if m:
            name, count = m.group(1), int(m.group(2))
            # Skip header tokens like "Number" or "of" which lack the stat indentation.
            cells[name] = count
    if cells:
        area = float(sum(cells.values()))
    else:
        m = _TOTAL_CELLS_RE.search(text)
        area = float(m.group(1)) if m else float(reported_total or 0)
    return cells, area


class SynthesizerAgent:
    """RTL synthesis wrapper built on Yosys generic synthesis and stat parsing."""

    def synth(
        self,
        rtl: str,
        target_freq_mhz: Optional[float] = None,
        liberty_file: Optional[str] = None,
    ) -> SynthResult:
        tempdir = None
        try:
            tempdir = managed_eda_tempdir("rtlstrategist_synth_")
            workdir = Path(tempdir.name)
            (workdir / "design.v").write_text(rtl, encoding="utf-8")
            return self._run_yosys(workdir, target_freq_mhz, liberty_file)
        except Exception as e:
            return SynthResult(success=False, error_msg=f"synthesizer wrapper crash: {e!r}")
        finally:
            safe_cleanup_tempdir(tempdir)

    def _run_yosys(
        self,
        workdir: Path,
        target_freq_mhz: Optional[float],
        liberty_file: Optional[str],
    ) -> SynthResult:
        if not shutil.which("yosys"):
            return SynthResult(success=False, error_msg="yosys not on PATH")

        script_parts = [
            "read_verilog -sv design.v",
            "hierarchy -auto-top",
            "check",
            "synth -auto-top",
        ]
        if liberty_file is not None:
            policy = current_workspace_policy()
            if policy is not None:
                liberty_file = str(policy.resource(liberty_file))
            if (
                not liberty_file
                or any(ch in liberty_file for ch in ";\"'`\r\n$")
                or any(ch.isspace() for ch in liberty_file)
                or not Path(liberty_file).is_file()
            ):
                return SynthResult(
                    success=False,
                    error_msg=f"invalid liberty_file path: {liberty_file!r}",
                )
            script_parts.append(f"abc -liberty {liberty_file}")
        script_parts.append("stat")
        script = "; ".join(script_parts)

        try:
            proc = run_process_group(
                ["yosys", "-p", script],
                cwd=workdir,
                env=scrub_sensitive_env(),
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return SynthResult(success=False, error_msg="yosys synth timeout (>120s)")

        log = proc.stdout + proc.stderr
        if proc.returncode != 0:
            return SynthResult(
                success=False,
                error_msg=f"yosys synth returncode={proc.returncode}",
                log=log,
            )

        cells, area = _parse_stat(proc.stdout)
        return SynthResult(
            success=True,
            cells_count=cells,
            estimated_area=area,
            estimated_wns=None,
            log=log,
        )
