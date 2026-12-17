"""Unit tests for src.eda.vcd_diff — hand-crafted VCDs, no verilator required."""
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


def _make_vcd(path: Path, port_name: str, width: int, sym: str, samples: list[tuple[int, str]]) -> None:
    """Write minimal VCD with one signal that takes given (time, binval) samples."""
    out = [VCD_HEADER.format(w=width, sym=sym, name=f"{port_name}[{width-1}:0]" if width > 1 else port_name)]
    for t, v in samples:
        out.append(f"#{t}")
        if width == 1:
            out.append(f"{v}{sym}")
        else:
            out.append(f"b{v} {sym}")
    path.write_text("\n".join(out) + "\n")


def _samples_steady(values: list[str], period: int = 10, start: int = 0) -> list[tuple[int, str]]:
    return [(start + i * period, v) for i, v in enumerate(values)]


def test_no_divergence(tmp_path: Path) -> None:
    a = tmp_path / "a.vcd"
    b = tmp_path / "b.vcd"
    samples = _samples_steady(["0000", "0001", "0010", "0011"])
    _make_vcd(a, "out", 4, "!", samples)
    _make_vcd(b, "out", 4, "!", samples)
    rep = diff_vcds(str(a), str(b), clock_period=10)
    assert not rep.diverged
    assert rep.ports == []


def test_bitwise_divergence(tmp_path: Path) -> None:
    """One bit flips consistently — classify as 'bitwise'."""
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    # ref: 0000, 0001, 0010, 0011
    _make_vcd(ref, "out", 4, "!", _samples_steady(["0000", "0001", "0010", "0011"]))
    # gen: 0000, 0001, 0011, 0011  ← bit-1 wrong at cycle 2
    _make_vcd(gen, "out", 4, "!", _samples_steady(["0000", "0001", "0011", "0011"]))
    rep = diff_vcds(str(gen), str(ref), clock_period=10)
    assert rep.diverged
    assert len(rep.ports) == 1
    p = rep.ports[0]
    assert p.port == "out"
    assert p.first_diverge_cycle == 2
    assert p.expected == "0010"
    assert p.got == "0011"
    assert rep.pattern["type"] == "bitwise"
    assert "bit" in rep.edit_primitive.lower()


def test_reset_divergence(tmp_path: Path) -> None:
    """Divergence at cycle 0 → reset/init."""
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    _make_vcd(ref, "out", 4, "!", _samples_steady(["0000", "0001", "0010"]))
    _make_vcd(gen, "out", 4, "!", _samples_steady(["1111", "0001", "0010"]))
    rep = diff_vcds(str(gen), str(ref), clock_period=10)
    assert rep.diverged
    assert rep.pattern["type"] == "reset_or_init"
    assert "reset" in rep.edit_primitive.lower()


def test_sporadic_divergence(tmp_path: Path) -> None:
    """One single cycle differs in long trace — sporadic / corner."""
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    # 20 samples; only cycle 15 differs by many bits (bitwise won't fit)
    ref_vals = [f"{i:08b}" for i in range(20)]
    gen_vals = list(ref_vals)
    gen_vals[15] = "11111111"  # 6 bit flips → not bitwise
    _make_vcd(ref, "out", 8, "!", _samples_steady(ref_vals))
    _make_vcd(gen, "out", 8, "!", _samples_steady(gen_vals))
    rep = diff_vcds(str(gen), str(ref), clock_period=10)
    assert rep.diverged
    assert rep.ports[0].first_diverge_cycle == 15
    assert rep.pattern["type"] == "sporadic"


def test_x_values_ignored(tmp_path: Path) -> None:
    """Divergence on x-vs-defined value should NOT be counted (pre-reset)."""
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    _make_vcd(ref, "out", 4, "!", [(0, "xxxx"), (10, "0001"), (20, "0010")])
    _make_vcd(gen, "out", 4, "!", [(0, "0000"), (10, "0001"), (20, "0010")])
    rep = diff_vcds(str(gen), str(ref), clock_period=10)
    assert not rep.diverged, f"expected no div but got {rep.summary()}"


def test_summary_string(tmp_path: Path) -> None:
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    _make_vcd(ref, "out", 4, "!", _samples_steady(["0000", "0001", "0010"]))
    _make_vcd(gen, "out", 4, "!", _samples_steady(["0000", "0001", "0011"]))
    rep = diff_vcds(str(gen), str(ref), clock_period=10)
    s = rep.summary()
    assert "out" in s
    assert "cycle 2" in s
    assert "expected=0010" in s
    assert "got=0011" in s


def test_max_cycle_horizon(tmp_path: Path) -> None:
    """Late divergence past max_cycle should be hidden."""
    ref = tmp_path / "ref.vcd"
    gen = tmp_path / "gen.vcd"
    # diff at cycle 50, but cap at 30
    _make_vcd(ref, "out", 4, "!", _samples_steady(["0000"] * 60))
    gen_vals = ["0000"] * 60
    gen_vals[50] = "1111"
    _make_vcd(gen, "out", 4, "!", _samples_steady(gen_vals))
    rep = diff_vcds(str(gen), str(ref), clock_period=10, max_cycle=30)
    assert not rep.diverged
