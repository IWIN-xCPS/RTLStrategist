"""vcd_diff: timing_shift pattern detection."""
from __future__ import annotations

from pathlib import Path

from src.eda.vcd_diff import diff_vcds


VCD_HEADER = """$timescale 1ns $end
$scope module tb $end
$scope module dut $end
$var wire {w} {sym} {name} $end
$upscope $end
$upscope $end
$enddefinitions $end
"""


def _make_vcd(path: Path, name: str, width: int, sym: str,
              samples: list[tuple[int, str]]) -> None:
    nm = f"{name}[{width-1}:0]" if width > 1 else name
    out = [VCD_HEADER.format(w=width, sym=sym, name=nm)]
    for t, v in samples:
        out.append(f"#{t}")
        out.append(f"{v}{sym}" if width == 1 else f"b{v} {sym}")
    path.write_text("\n".join(out) + "\n")


def test_timing_shift_lag_one_cycle(tmp_path: Path) -> None:
    """gen output lags ref by exactly 1 cycle."""
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    seq = ["0000", "0001", "0011", "0111", "1111", "1110", "1100", "1000"]
    ref_samples = [(i * 10, v) for i, v in enumerate(seq)]
    # gen is ref shifted by +1 cycle (lags by 1)
    gen_samples = [(0, "0000")] + [((i + 1) * 10, v) for i, v in enumerate(seq[:-1])]
    _make_vcd(ref, "out", 4, "!", ref_samples)
    _make_vcd(gen, "out", 4, "!", gen_samples)
    rep = diff_vcds(str(gen), str(ref), clock_period=10, max_cycle=15)
    assert rep.diverged
    # the structural classifier sees multi-cycle multi-bit divergence (general),
    # then timing-shift rescues it
    assert rep.pattern is not None
    assert rep.pattern["type"] == "timing_shift", f"got {rep.pattern}"
    assert rep.pattern["shift"] == 1
    assert "pipeline" in (rep.edit_primitive or "").lower() or \
           "shift" in (rep.edit_primitive or "").lower() or \
           "register" in (rep.edit_primitive or "").lower()
