"""Deterministic, four-state checks for private RTL training judges."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import random
import re

from src.reward.equiv_tb import _is_clock, _is_reset, _reset_active_low, parse_signature

_IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_$]*\Z")
_NUMERIC_RANGE = re.compile(r"\[\s*(\d+)\s*:\s*(\d+)\s*\]\Z")
_EDGE = re.compile(r"\b(posedge|negedge)\s+([a-zA-Z_][a-zA-Z0-9_$]*)")
_RTL_COMMENTS_AND_STRINGS = re.compile(
    r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*.*?\*/', re.S,
)
_QUALITY_HEADER = re.compile(r"^// RTLStrategist private judge v2: samples=(\d+)\n")
_MISMATCHES = re.compile(r"^Mismatches: (\d+) in (\d+) samples$", re.M)
_MONITOR = re.compile(
    r"RTLQ total=(\d+) unknown=(\d+) varying=(\d+) outputs=(\d+) "
    r"stuck0=(\d+) stuck1=(\d+) delayed=(\d+)"
)


@dataclass(frozen=True)
class JudgeBench:
    text: str
    samples: int
    arm: str
    stimuli: dict


def rtl_without_comments(rtl: str) -> str:
    return _RTL_COMMENTS_AND_STRINGS.sub(lambda m: '""' if m[0].startswith('"') else " ", rtl)


def _port_width(port) -> int:
    if not port.width:
        return 1
    bounds = _NUMERIC_RANGE.fullmatch(port.width)
    if not bounds:
        raise ValueError("symbolic_or_unpacked_width")
    msb, lsb = map(int, bounds.groups())
    width = abs(msb - lsb) + 1
    if width > 512:
        raise ValueError("oversized_port")
    return width


def _layout(signature, reference):
    body = rtl_without_comments(reference)
    info = parse_signature(signature)
    if not info or not info.outputs:
        raise ValueError("unparsed_interface")
    if "#(" in re.sub(r"\s+", "", signature) or re.search(r"\binout\b", signature):
        raise ValueError("parameterized_or_bidirectional_interface")
    if re.search(r"\]\s*[a-zA-Z_$][\w$]*\s*\[|\b(?:real|shortreal|time|integer|int)\b|\\", signature):
        raise ValueError("unsupported_port_declaration")
    names = [p.name for p in info.ports]
    if len(set(names)) != len(names) or not all(_IDENTIFIER.fullmatch(name) for name in names):
        raise ValueError("ambiguous_port_names")
    if re.search(r"\bmodule\s+" + re.escape(info.module_name) + r"\b", body):
        if info.module_name == "RefModule":
            raise ValueError("reserved_module_name")
    widths = {p.name: _port_width(p) for p in info.ports}
    edges = _EDGE.findall(body)
    inputs = {p.name for p in info.inputs}
    raised_reset = {name for _, name in edges if name in inputs and _is_reset(name)}
    driven_edge = {name for _, name in edges if name in inputs and not _is_reset(name)}
    named_clocks = {name for name in inputs if _is_clock(name)}
    clocks = driven_edge or (named_clocks if edges else set())
    if len(clocks) > 1 or (edges and len(clocks) != 1):
        raise ValueError("unsupported_clock_domains")
    clock = next(iter(clocks), None)
    resets = raised_reset or {name for name in inputs if _is_reset(name)}
    if clock and len(resets) > 1:
        raise ValueError("ambiguous_reset")
    reset = next(iter(resets), None) if clock else None
    if clock and (widths[clock] != 1 or (reset and widths[reset] != 1)):
        raise ValueError("non_scalar_clock_or_reset")
    if clock and any(name not in {clock, reset} for _, name in edges):
        raise ValueError("unsupported_secondary_clock")
    active_low = _reset_active_low(reset) if reset else False
    if reset and raised_reset:
        polarities = {edge for edge, name in edges if name == reset}
        if len(polarities) != 1:
            raise ValueError("ambiguous_reset_edge")
        active_low = polarities == {"negedge"}
    elif reset:
        condition = r"\bif\s*\(\s*([!~]?)\s*" + re.escape(reset) + r"\s*\)"
        polarities = {bool(value) for value in re.findall(condition, body)}
        if len(polarities) == 1:
            active_low = polarities.pop()
    data = [p for p in info.inputs if p.name not in {clock, reset}]
    if not data or len(info.ports) > 72:
        raise ValueError("unobservable_or_oversized_interface")
    return info, widths, data, clock, reset, active_low


def _vectors(widths, seed, count, sequential):
    """Exercise corners across every bit, then add an independent random tail."""
    rng = random.Random(seed)
    limits = [(1 << width) - 1 for width in widths]
    if sum(widths) <= 8 and not sequential:
        return list(itertools.product(*(range(limit + 1) for limit in limits))), "exhaustive"
    alternating = [sum(1 << i for i in range(0, width, 2)) for width in widths]
    upper = [1 << (width - 1) for width in widths]
    edges = [
        tuple(0 for _ in widths), tuple(limits), tuple(alternating),
        tuple(limit ^ pattern for limit, pattern in zip(limits, alternating)),
        tuple(upper), tuple(bit - 1 for bit in upper),
    ]
    for index, (width, limit) in enumerate(zip(widths, limits)):
        for bit in sorted({0, width // 2, width - 1}):
            single, rest = [0] * len(widths), list(limits)
            single[index] = 1 << bit
            rest[index] = limit ^ (1 << bit)
            edges.extend((tuple(single), tuple(rest)))
    edges = list(dict.fromkeys(edges))
    # These paired values also exercise wide overflow/carry and equal operands.
    if len(widths) >= 2:
        for base in (limits, upper, alternating):
            edges.append(tuple(base[0] & limit for limit in limits))
    random_count = max(count // 2, count - len(edges))
    random_vectors = []
    for i in range(random_count):
        values = [rng.getrandbits(width) for width in widths]
        if i % 8 == 0:
            values[0] = limits[0]
        random_vectors.append(tuple(values))
    if sequential:
        edges = [vector for vector in edges for _ in range(2)]
    return edges + random_vectors, "directed_and_full_width_random"


def build_quality_tb(signature: str, reference: str, seed: int, vector_budget: int = 160) -> JudgeBench:
    if vector_budget < 16:
        raise ValueError("vector budget must be at least 16")
    info, widths, data, clock, reset, active_low = _layout(signature, reference)
    vectors, mode = _vectors([widths[p.name] for p in data], seed, vector_budget, bool(clock))
    signal = {p.name: f"p{index}" for index, p in enumerate(info.inputs)}
    lines = ["`timescale 1ns/1ps", "module tb;"]
    for p in info.inputs:
        lines.append(f"  reg {p.width} {signal[p.name]};")
    for i, p in enumerate(info.outputs):
        lines.extend((
            f"  wire {p.width} d{i}, r{i};",
            f"  reg {p.width} first{i}, prev{i}[0:1];",
            f"  reg varied{i}, nz{i}, no{i}, delayed{i};",
        ))
    lines.append("  integer total, mismatches, unknown; reg had[0:1];")
    for module, side in ((info.module_name, "d"), ("RefModule", "r")):
        bindings = [f".{p.name}({signal[p.name]})" for p in info.inputs]
        bindings.extend(f".{p.name}({side}{i})" for i, p in enumerate(info.outputs))
        lines.append(f"  {module} {side}_instance ({', '.join(bindings)});")
    unknown = " || ".join(f"(^r{i} === 1'bx)" for i in range(len(info.outputs)))
    mismatch = " || ".join(f"(d{i} !== r{i})" for i in range(len(info.outputs)))
    lines.extend(("  task observe(input integer phase);", "    begin", "      total=total+1;",
                  f"      if ({unknown}) unknown=unknown+1;", "      else begin",
                  f"        if ({mismatch}) mismatches=mismatches+1;"))
    for i, p in enumerate(info.outputs):
        width = widths[p.name]
        lines += [
            f"        if (total-unknown == 1) first{i}=r{i};",
            f"        if (r{i} != first{i}) varied{i}=1;",
            f"        if (r{i} != {width}'h0) nz{i}=1;",
            f"        if (r{i} != {width}'h{(1 << width)-1:x}) no{i}=1;",
            f"        if (had[phase] && (r{i} != prev{i}[phase])) delayed{i}=1;",
            f"        prev{i}[phase]=r{i};",
        ]
    lines += ["        had[phase]=1;", "      end", "    end", "  endtask", "  initial begin",
              "    total=0; mismatches=0; unknown=0; had[0]=0; had[1]=0;"]
    for i in range(len(info.outputs)):
        lines.append(f"    varied{i}=0; nz{i}=0; no{i}=0; delayed{i}=0;")
    for p in info.inputs:
        lines.append(f"    {signal[p.name]}=0;")
    clock_wire = signal[clock] if clock else None
    reset_wire = signal[reset] if reset else None
    reset_on, reset_off = int(not active_low), int(active_low)

    if clock_wire:
        if reset_wire:
            lines.append(f"    {reset_wire}={reset_on};")
        lines.append(f"    repeat (4) begin #4; {clock_wire}=1; #4; {clock_wire}=0; end")
        if reset_wire:
            lines.append(f"    #2; {reset_wire}={reset_off};")
    else:
        lines.append("    #4;")
    for i, vector in enumerate(vectors):
        if reset_wire and i in {len(vectors) // 3, 2 * len(vectors) // 3}:
            lines.append(f"    {reset_wire}={reset_on}; #2; {clock_wire}=1; #4; {clock_wire}=0;")
            lines.append(f"    #2; {reset_wire}={reset_off};")
        assignments = " ".join(f"{signal[p.name]}={widths[p.name]}'h{value:x};"
                               for p, value in zip(data, vector))
        if clock_wire:
            lines.append(f"    {assignments} #4; {clock_wire}=1; #3; observe(0); "
                         f"#1; {clock_wire}=0; #3; observe(1);")
        else:
            lines.append(f"    {assignments} #4; observe(0);")
    n = len(info.outputs)
    sums = ["+".join(f"(0+{name}{i})" for i in range(n))
            for name in ("varied", "nz", "no", "delayed")]
    lines += [
        f'    $display("RTLQ total=%0d unknown=%0d varying=%0d outputs={n} '
        f'stuck0=%0d stuck1=%0d delayed=%0d", total, unknown, {", ".join(sums)});',
        '    $display("Mismatches: %0d in %0d samples", mismatches+unknown, total);',
        "    $finish;", "  end", "endmodule",
    ]
    total_samples = len(vectors) * (2 if clock else 1)
    lines.insert(0, f"// RTLStrategist private judge v2: samples={total_samples}")
    return JudgeBench(
        text="\n".join(lines) + "\n", samples=total_samples,
        arm="single_clock" if clock else "combinational", stimuli={
            "seed": seed, "mode": mode, "input_bits": sum(widths[p.name] for p in data),
            "vector_count": len(vectors), "reset_pulses": 3 if reset else 0,
        },
    )


def observed_quality(bench: JudgeBench, verdict) -> dict:
    matches = _MONITOR.findall(verdict.log or "")
    if verdict.error_msg or len(matches) != 1:
        raise ValueError("strengthened_judge_incomplete")
    keys = ("samples", "unknown_samples", "varying_outputs", "outputs",
            "stuck_zero_detected", "stuck_one_detected", "delay_detected")
    measured = dict(zip(keys, map(int, matches[0])))
    if measured["samples"] != bench.samples:
        raise ValueError("strengthened_judge_short_run")
    return measured


def strict_training_verdict(testbench: str, verdict) -> bool | None:
    """Return a complete-run verdict when a locked judge opts in."""
    header = _QUALITY_HEADER.match(testbench)
    if header is None:
        return None
    expected = int(header[1])
    summary = _MONITOR.findall(verdict.log or "")
    mismatches = _MISMATCHES.findall(verdict.log or "")
    return (
        not verdict.error_msg and expected > 0 and len(summary) == 1
        and tuple(map(int, summary[0][:2])) == (expected, 0)
        and mismatches == [("0", str(expected))]
    )
