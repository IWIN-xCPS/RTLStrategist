"""VCD diff & pattern classification — pre-LLM EDA-grounded waveform reasoning.

Differs from MAGE-style waveform feedback in three ways:
  (a) ground truth: we diff against a *reference RTL VCD* (not LLM-imagined expectations)
  (b) localization: first-divergence (time, port, value) computed deterministically, no LLM
  (c) pattern → edit-primitive classification (reset / bitwise / timing-shift / sporadic / general)

Public API:
  diff_vcds(gen_path, ref_path, ports_of_interest=None, clock_period=10)
      → DivergenceReport

Notes on time / cycle semantics:
  - VCD time units are simulator-native (e.g. 1ps with `timescale 1ns/1ps`).
  - `clock_period` is in those same units; for VerilogEval-v2 TBs the convention is
    10 ns clock under 1 ns timescale ⇒ 10. Callers can override.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class PortDivergence:
    port: str
    first_diverge_time: int
    first_diverge_cycle: int
    expected: str
    got: str
    sample_count: int = 0
    width: int = 0


@dataclass
class DivergenceReport:
    diverged: bool
    ports: list[PortDivergence] = field(default_factory=list)
    pattern: Optional[dict] = None
    edit_primitive: Optional[str] = None
    ref_only_ports: list[str] = field(default_factory=list)
    gen_only_ports: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Compact human-readable summary for prompt injection."""
        if not self.diverged:
            return "no port-level divergence detected vs reference"
        lines = [f"divergence on {len(self.ports)} port(s):"]
        for p in self.ports[:6]:
            lines.append(
                f"  - {p.port}: first diff at cycle {p.first_diverge_cycle} "
                f"(t={p.first_diverge_time}); expected={p.expected}, got={p.got}; "
                f"{p.sample_count} sample(s) differ"
            )
        if self.pattern:
            lines.append(f"pattern: {self.pattern.get('type')} — {self.pattern.get('details', '')}")
        if self.edit_primitive:
            lines.append(f"edit hint: {self.edit_primitive}")
        return "\n".join(lines)


def _load_vcd(path: str) -> Any:
    """Lazy import vcdvcd to keep tests cheap when not used."""
    from vcdvcd import VCDVCD

    return VCDVCD(str(path), store_tvs=True)


def _strip_hier(name: str) -> str:
    """tb.dut.out[7:0] → out  (last hier component, strip bit-range)."""
    leaf = name.split(".")[-1]
    # drop bit-range / index for matching across hierarchies
    return leaf.split("[")[0]


def _normalize_value(v: str) -> str:
    return (v or "").strip().lower()


def _build_port_map(vcd: Any) -> dict[str, str]:
    """Build leaf-name → full-hier-name lookup.

    When multiple hier paths share a leaf (e.g. tb.dut.out and tb.ref.out),
    we keep the *first* (alphabetically) since the caller may pre-filter
    ports_of_interest. Ambiguity is resolved by the caller in practice.
    """
    pmap: dict[str, str] = {}
    for full in vcd.references_to_ids:
        leaf = _strip_hier(full)
        # Prefer the shallowest path (top-level DUT ports over deep internals)
        prev = pmap.get(leaf)
        if prev is None or full.count(".") < prev.count("."):
            pmap[leaf] = full
    return pmap


def _tv_of(vcd: Any, full_name: str) -> list[tuple[int, str]]:
    sig_id = vcd.references_to_ids[full_name]
    sig = vcd.data[sig_id]
    raw = list(sig.tv)
    # vcdvcd returns (time_int, value_str)
    return [(int(t), str(v)) for t, v in raw]


def _find_first_divergence(
    gen_tv: list[tuple[int, str]],
    ref_tv: list[tuple[int, str]],
    max_time: Optional[int],
) -> Optional[tuple[int, str, str, int]]:
    """Walk both tv streams at the union of change times.

    Returns (first_diverge_time, gen_val, ref_val, n_distinct_diff_points) or None.
    A divergence is only counted if neither side is x/z (avoid false-positives
    from un-initialized registers before reset releases).
    """
    if not gen_tv and not ref_tv:
        return None
    times = sorted({t for t, _ in gen_tv} | {t for t, _ in ref_tv})
    if max_time is not None:
        times = [t for t in times if t <= max_time]
    gi = ri = 0
    cur_g = "x"
    cur_r = "x"
    first: Optional[tuple[int, str, str]] = None
    n_diff = 0
    for t in times:
        while gi < len(gen_tv) and gen_tv[gi][0] <= t:
            cur_g = _normalize_value(gen_tv[gi][1])
            gi += 1
        while ri < len(ref_tv) and ref_tv[ri][0] <= t:
            cur_r = _normalize_value(ref_tv[ri][1])
            ri += 1
        # Ignore points where the reference is undefined / hi-Z (pre-reset)
        if any(c in cur_r for c in "xz"):
            continue
        if cur_g != cur_r:
            n_diff += 1
            if first is None:
                first = (t, cur_g, cur_r)
    if first is None:
        return None
    return (first[0], first[1], first[2], n_diff)


def _hamming(a: str, b: str) -> int:
    """Counts differing chars; both sides assumed same length & binary digits."""
    return sum(1 for x, y in zip(a, b) if x != y)


def _value_width(v: str) -> int:
    """Bit-width approximated by the binary-digit value string."""
    return len(v.lstrip("b"))


def _classify_pattern(ports: list[PortDivergence]) -> dict:
    """Heuristic classification — feeds edit-primitive selection."""
    if not ports:
        return {"type": "none", "details": ""}

    # reset / init: every divergence at cycle ≤ 1
    if all(p.first_diverge_cycle <= 1 for p in ports):
        return {
            "type": "reset_or_init",
            "details": f"all {len(ports)} divergent port(s) differ at cycle 0–1",
        }

    # bitwise: same-width values where only a few bits flip, consistent across ports
    bitwise_ok = True
    max_flips = 0
    for p in ports:
        g, e = p.got, p.expected
        # strip leading 'b' marker if present
        g = g.lstrip("b")
        e = e.lstrip("b")
        if len(g) != len(e) or not g or any(c in g + e for c in "xz"):
            bitwise_ok = False
            break
        flips = _hamming(g, e)
        if flips == 0 or flips > 3:
            bitwise_ok = False
            break
        max_flips = max(max_flips, flips)
    if bitwise_ok:
        return {
            "type": "bitwise",
            "details": f"≤{max_flips} bit(s) differ per port; suspect bit-level op / index / sign-ext",
        }

    # sporadic: very few sample-points differ
    if all(p.sample_count <= 3 for p in ports):
        return {
            "type": "sporadic",
            "details": "few sample points diverge; likely corner-case (overflow / boundary / wrap)",
        }

    return {
        "type": "general",
        "details": f"{len(ports)} port(s) diverge; pattern not fitting a specific primitive",
    }


_EDIT_PRIMITIVES = {
    "reset_or_init": (
        "Check reset polarity (active-high vs active-low) and that every output flip-flop "
        "is reset to its spec-mandated initial value. Look for missing `if (rst)` branch "
        "or wrong reset value."
    ),
    "bitwise": (
        "Only a few bits diverge. Inspect bit-level operators (& | ^ ~), bit indices, "
        "and sign-extension. Common culprits: `assign x = a & b` should be `|`, "
        "or `x[0]` indexed where `x[N-1]` was meant."
    ),
    "timing_shift": (
        "Output appears shifted by N cycle(s). Add or remove a pipeline register, "
        "or check the comparison threshold of a counter (`== N` vs `== N-1`)."
    ),
    "sporadic": (
        "Edge case. Check counter wrap-around, FSM state on last cycle, overflow handling, "
        "and inputs at simulation start/end."
    ),
    "general": (
        "Widespread divergence — re-read the spec carefully, especially port directionality, "
        "timing semantics (combinational vs registered), and any state-machine description."
    ),
}


def _suggest_edit(pattern: Optional[dict]) -> Optional[str]:
    if not pattern:
        return None
    return _EDIT_PRIMITIVES.get(pattern.get("type"))


def _sample_at_cycles(tv: list[tuple[int, str]], clock_period: int,
                      max_cycle: int) -> list[str]:
    """Sample signal value at each cycle's clock edge — array of length max_cycle+1."""
    out = ["x"] * (max_cycle + 1)
    cur = "x"
    idx = 0
    for c in range(max_cycle + 1):
        target = c * clock_period
        while idx < len(tv) and tv[idx][0] <= target:
            cur = _normalize_value(tv[idx][1])
            idx += 1
        out[c] = cur
    return out


def _detect_timing_shift(gen_tv_list: list[list[tuple[int, str]]],
                          ref_tv_list: list[list[tuple[int, str]]],
                          clock_period: int, max_cycle: int) -> Optional[int]:
    """If gen consistently equals ref shifted by k cycles (|k|<=3) across all
    diverging ports for ≥85% of *transition* cycles, return that shift k.

    Only transition cycles (where ref or gen value changes vs prev cycle) count
    — avoids the steady-state-constant bias that would falsely call any 2-sample
    reset bug a "timing shift" thanks to ~200 trailing identical samples.

    Returns positive k = gen lags ref by k cycles (gen needs to advance by k or
    add k pipeline registers); negative = gen leads ref.
    """
    if not gen_tv_list:
        return None
    gen_samples = [_sample_at_cycles(g, clock_period, max_cycle) for g in gen_tv_list]
    ref_samples = [_sample_at_cycles(r, clock_period, max_cycle) for r in ref_tv_list]
    best_k = None
    best_ratio = 0.0
    for k in range(-3, 4):
        if k == 0:
            continue
        match = 0
        total = 0
        for g, r in zip(gen_samples, ref_samples):
            for c in range(1, max_cycle + 1):
                cs = c + k    # ref[c] should == gen[c+k] when gen lags ref by k
                if cs < 1 or cs > max_cycle:
                    continue
                # transition-only: at least one side changed at this cycle
                if g[cs] == g[cs - 1] and r[c] == r[c - 1]:
                    continue
                if any(x in g[cs] + r[c] for x in "xz"):
                    continue
                total += 1
                if g[cs] == r[c]:
                    match += 1
        if total < 4:
            continue
        ratio = match / total
        if ratio >= 0.85 and ratio > best_ratio:
            best_ratio = ratio
            best_k = k
    return best_k


def _diff_core(
    gen_vcd: Any,
    ref_vcd: Any,
    gen_map: dict[str, str],
    ref_map: dict[str, str],
    ports_of_interest: Optional[list[str]],
    clock_period: int,
    max_cycle: Optional[int],
    max_ports_reported: int,
) -> DivergenceReport:
    """Shared diff logic over two pre-built port maps. `gen_vcd` and `ref_vcd` may
    be the same object (when both hierarchies live in one VCD)."""
    common = set(gen_map) & set(ref_map)
    if ports_of_interest is not None:
        candidates = [p for p in ports_of_interest if p in common]
    else:
        candidates = sorted(common)

    max_time = max_cycle * clock_period if max_cycle else None

    divergences: list[PortDivergence] = []
    for p in candidates:
        gen_tv = _tv_of(gen_vcd, gen_map[p])
        ref_tv = _tv_of(ref_vcd, ref_map[p])
        d = _find_first_divergence(gen_tv, ref_tv, max_time=max_time)
        if d is None:
            continue
        t, vg, vr, n = d
        divergences.append(
            PortDivergence(
                port=p,
                first_diverge_time=t,
                first_diverge_cycle=t // clock_period if clock_period else t,
                expected=vr,
                got=vg,
                sample_count=n,
                width=_value_width(vg),
            )
        )

    divergences.sort(key=lambda d: (d.first_diverge_cycle, -d.sample_count))
    divergences = divergences[:max_ports_reported]

    rep = DivergenceReport(
        diverged=bool(divergences),
        ports=divergences,
        ref_only_ports=sorted(set(ref_map) - set(gen_map))[:10],
        gen_only_ports=sorted(set(gen_map) - set(ref_map))[:10],
    )
    if divergences:
        rep.pattern = _classify_pattern(divergences)
        # Try timing-shift detection for non-bitwise / non-sporadic patterns
        # (i.e. general or reset_or_init). High-confidence shift overrides.
        if rep.pattern and rep.pattern.get("type") in ("general", "reset_or_init"):
            horizon = max_cycle or 200
            gen_tvs = [_tv_of(gen_vcd, gen_map[p.port]) for p in divergences]
            ref_tvs = [_tv_of(ref_vcd, ref_map[p.port]) for p in divergences]
            k = _detect_timing_shift(gen_tvs, ref_tvs, clock_period, horizon)
            if k is not None:
                rep.pattern = {
                    "type": "timing_shift",
                    "details": (f"gen output lags ref by {k} cycle(s)" if k > 0
                                else f"gen output leads ref by {-k} cycle(s)"),
                    "shift": k,
                }
        rep.edit_primitive = _suggest_edit(rep.pattern)
    return rep


def _vcd_max_time(vcd: Any) -> int:
    """Largest timestamp across all signals — proxy for simulation duration."""
    mx = 0
    for sid in getattr(vcd, "data", {}).values():
        tv = getattr(sid, "tv", None) or []
        if tv:
            t = int(tv[-1][0])
            if t > mx:
                mx = t
    return mx


def _adaptive_max_cycle(vcd: Any, clock_period: int,
                        floor_cycles: int, ceiling_cycles: int = 50000) -> int:
    """Extend the comparison window to the simulation duration, up to ceiling_cycles."""
    end_t = _vcd_max_time(vcd)
    if end_t <= 0:
        return floor_cycles
    sim_cycles = end_t // max(clock_period, 1)
    return max(floor_cycles, min(sim_cycles, ceiling_cycles))


def _filter_map_by_instance(vcd: Any, instance_name: str) -> dict[str, str]:
    """Pick signals whose full hier path traverses `instance_name`."""
    pmap: dict[str, str] = {}
    needle = f".{instance_name}."
    for full in vcd.references_to_ids:
        # match either tb.<instance>.signal or <instance>.signal at the root
        if needle in "." + full + ".":
            leaf = _strip_hier(full)
            prev = pmap.get(leaf)
            if prev is None or full.count(".") < prev.count("."):
                pmap[leaf] = full
    return pmap


def diff_single_vcd_dual_hier(
    vcd_path: str,
    gen_instance: str,
    ref_instance: str,
    ports_of_interest: Optional[list[str]] = None,
    clock_period: int = 10,
    max_cycle: Optional[int] = None,
    max_ports_reported: int = 8,
) -> DivergenceReport:
    """For testbenches that instantiate both gen + ref modules (VerilogEval-v2
    convention), diff the two hierarchies within the same VCD — no second sim.

    `max_cycle=None` (default) auto-expands to the actual sim duration (capped
    at 50k cycles). Set explicitly to limit early-window analysis."""
    vcd = _load_vcd(vcd_path)
    if max_cycle is None:
        max_cycle = _adaptive_max_cycle(vcd, clock_period, floor_cycles=200)
    gen_map = _filter_map_by_instance(vcd, gen_instance)
    ref_map = _filter_map_by_instance(vcd, ref_instance)
    return _diff_core(vcd, vcd, gen_map, ref_map, ports_of_interest,
                      clock_period, max_cycle, max_ports_reported)


def diff_vcds(
    gen_vcd_path: str,
    ref_vcd_path: str,
    ports_of_interest: Optional[list[str]] = None,
    clock_period: int = 10,
    max_cycle: Optional[int] = 200,
    max_ports_reported: int = 8,
) -> DivergenceReport:
    """Compare two VCDs and return a structured divergence report.

    `clock_period` is in VCD native time units (often ns or ps). `max_cycle` caps the
    horizon so a few-cycle bug isn't drowned in 10k cycles of propagated error.
    """
    gen = _load_vcd(gen_vcd_path)
    ref = _load_vcd(ref_vcd_path)

    gen_map = _build_port_map(gen)
    ref_map = _build_port_map(ref)

    return _diff_core(gen, ref, gen_map, ref_map, ports_of_interest,
                      clock_period, max_cycle, max_ports_reported)


