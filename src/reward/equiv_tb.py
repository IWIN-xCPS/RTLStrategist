"""Reference-equivalence simulation helper for dense pass-rate reward signals.

Given a module_signature and two implementations (candidate DUT and reference RTL),
generates a self-checking testbench instantiating both side-by-side over N random
stimulus cycles and reporting ``Mismatches: K in N samples``, which matches
``SimulatorAgent._scan_pass_fail`` to yield continuous pass_rate = (N - K) / N.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from src.workers.simulator import SimulatorAgent

_MODULE_NAME_RE = re.compile(r"\bmodule\s+(\w+)")
_CLOCK_NAMES = ("clk", "clock", "clk_in", "clk_i", "clock_in")
_DIR_RE = re.compile(r"\b(input|output|inout)\b")
_WIDTH_RE = re.compile(r"(\[[^\]]*\])")


@dataclass
class _Port:
    direction: str           # input / output / inout
    width: str               # "[3:0]" or ""
    name: str


@dataclass
class SignatureInfo:
    module_name: str
    ports: list[_Port] = field(default_factory=list)

    @property
    def inputs(self) -> list[_Port]:
        return [p for p in self.ports if p.direction in ("input", "inout")]

    @property
    def outputs(self) -> list[_Port]:
        return [p for p in self.ports if p.direction == "output"]


def _is_clock(name: str) -> bool:
    n = name.lower()
    return n in _CLOCK_NAMES or n == "clk" or n.startswith("clk")


def _is_reset(name: str) -> bool:
    n = name.lower()
    return "rst" in n or "reset" in n


def _reset_active_low(name: str) -> bool:
    n = name.lower()
    return n.endswith("_n") or n.endswith("n") and ("rst" in n or "reset" in n)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\r\n]*", " ", text)


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def parse_signature(signature: str) -> Optional[SignatureInfo]:
    """Parse module name and port list (direction, width, name) from a Verilog header.

    Supports single/multi-line headers, parameter blocks ``#(...)``, net/reg/signed
    qualifiers, non-ANSI port declarations, and comma-separated grouped declarations.
    Returns None on parse failure.
    """
    clean = _strip_comments(signature or "")
    m = _MODULE_NAME_RE.search(clean)
    if not m:
        return None
    module_name = m.group(1)

    pos = m.end()
    while pos < len(clean) and clean[pos].isspace():
        pos += 1
    if pos < len(clean) and clean[pos] == "#":
        pos += 1
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
        if pos >= len(clean) or clean[pos] != "(":
            return None
        param_end = _matching_paren(clean, pos)
        if param_end < 0:
            return None
        pos = param_end + 1
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
    if pos >= len(clean) or clean[pos] != "(":
        return None
    end = _matching_paren(clean, pos)
    if end < 0:
        return None
    port_blob = clean[pos + 1:end]

    ports: list[_Port] = []
    last_dir: Optional[str] = None
    last_width = ""
    has_ansi_dir = bool(_DIR_RE.search(port_blob))
    if not has_ansi_dir:
        body = clean[end + 1 :]
        endmod = re.search(r"\bendmodule\b", body)
        if endmod:
            body = body[: endmod.start()]
        port_names = [
            tok
            for seg in port_blob.split(",")
            if (tok := seg.strip()) and re.match(r"^[A-Za-z_]\w*$", tok)
        ]
        body_map: dict[str, _Port] = {}
        for dm in re.finditer(
            r"\b(input|output|inout)\b\s*(?:(?:wire|reg|logic|signed|unsigned)\s+)*(\[[^\]]*\])?\s*([^;]+);",
            body,
        ):
            d_dir = dm.group(1)
            d_width = dm.group(2) or ""
            for raw_item in dm.group(3).split(","):
                nm = re.search(r"\b([A-Za-z_]\w*)\s*(?:=.*)?$", raw_item.strip())
                if nm and nm.group(1) not in body_map:
                    body_map[nm.group(1)] = _Port(direction=d_dir, width=d_width, name=nm.group(1))
        if body_map:
            ports = [body_map[p] for p in port_names if p in body_map]
            return SignatureInfo(module_name=module_name, ports=ports) if ports else None
        last_dir = "input"

    for seg in port_blob.split(","):
        seg = seg.strip()
        if not seg:
            continue
        dm = _DIR_RE.search(seg)
        if dm:
            last_dir = dm.group(1)
            last_width = ""  # reset width when direction changes unless specified inline
        elif last_dir is None:
            last_dir = "input"
        wm = _WIDTH_RE.search(seg)
        if wm:
            last_width = wm.group(1)
        toks = re.findall(r"\w+", seg)
        if not toks:
            continue
        name = toks[-1]
        # Avoid treating Verilog keywords or width numbers as port names.
        if name in ("input", "output", "inout", "wire", "reg", "logic", "signed", "unsigned"):
            continue
        if name.isdigit():
            continue
        ports.append(_Port(direction=last_dir, width=last_width, name=name))

    if not ports:
        return None
    return SignatureInfo(module_name=module_name, ports=ports)


def first_module_name(rtl: str) -> Optional[str]:
    m = _MODULE_NAME_RE.search(rtl)
    return m.group(1) if m else None


def rename_module(rtl: str, new_name: str, old_name: Optional[str] = None) -> str:
    """Rename ``old_name`` (defaulting to the first module) in ``rtl`` to ``new_name``.

    Updates only ``module <name>`` and ``endmodule : <name>``, leaving instances intact.
    """
    target = old_name or first_module_name(rtl)
    if not target:
        return rtl
    rtl = re.sub(r"\bmodule\s+" + re.escape(target) + r"\b",
                 "module " + new_name, rtl, count=1)
    rtl = re.sub(r"(\bendmodule\s*:\s*)" + re.escape(target) + r"\b",
                 r"\1" + new_name, rtl)
    return rtl


def build_equiv_tb(
    info: SignatureInfo,
    dut_name: str,
    ref_name: str = "RefModule",
    n_vectors: int = 64,
) -> Optional[str]:
    """Build a self-checking equivalence testbench instantiating dut and ref side-by-side.

    Returns None when the signature has no output ports to compare.
    """
    if not info.outputs:
        return None

    clk = next((p for p in info.inputs if _is_clock(p.name)), None)
    rst = next((p for p in info.inputs if _is_reset(p.name) and p is not clk), None)
    data_in = [p for p in info.inputs if p is not clk and p is not rst]

    L: list[str] = []
    L.append("`timescale 1ns/1ps")
    L.append("module tb;")
    for p in info.inputs:
        L.append(f"  reg {p.width} {p.name};")
    for p in info.outputs:
        L.append(f"  wire {p.width} {p.name}__dut;")
        L.append(f"  wire {p.width} {p.name}__ref;")
    L.append("  integer i; integer mism; integer nsamp;")
    L.append("")

    def _conn(inst_suffix: str) -> str:
        parts = []
        for p in info.inputs:
            parts.append(f".{p.name}({p.name})")
        for p in info.outputs:
            parts.append(f".{p.name}({p.name}{inst_suffix})")
        return ", ".join(parts)

    L.append(f"  {dut_name} dut_i ({_conn('__dut')});")
    L.append(f"  {ref_name} ref_i ({_conn('__ref')});")
    L.append("")

    mism_expr = " || ".join(f"({p.name}__dut !== {p.name}__ref)" for p in info.outputs)

    if clk is not None:
        L.append(f"  initial {clk.name} = 0;")
        L.append(f"  always #5 {clk.name} = ~{clk.name};")
        L.append("  initial begin")
        L.append("    mism = 0; nsamp = 0;")
        for p in data_in:
            L.append(f"    {p.name} = 0;")
        if rst is not None:
            L.append(f"    {rst.name} = {0 if _reset_active_low(rst.name) else 1};")
        L.append(f"    repeat (3) @(posedge {clk.name});")
        if rst is not None:
            L.append(f"    {rst.name} = {1 if _reset_active_low(rst.name) else 0};")
        L.append(f"    for (i = 0; i < {n_vectors}; i = i + 1) begin")
        L.append(f"      @(negedge {clk.name});")
        for p in data_in:
            L.append(f"      {p.name} = $random;")
        L.append(f"      @(posedge {clk.name});")
        L.append("      #1;")
        L.append("      nsamp = nsamp + 1;")
        L.append(f"      if ({mism_expr}) begin")
        L.append('        if (mism == 0) $display("First mismatch occurred at time %0t", $time);')
        L.append("        mism = mism + 1;")
        L.append("      end")
        L.append(
            f'      if (i == {n_vectors - 1}) '
            f'$display("Mismatches: %0d in {n_vectors} samples", mism);'
        )
        L.append("    end")
    else:
        L.append("  initial begin")
        L.append("    mism = 0; nsamp = 0;")
        L.append(f"    for (i = 0; i < {n_vectors}; i = i + 1) begin")
        for p in data_in:
            L.append(f"      {p.name} = $random;")
        L.append("      #5;")
        L.append("      nsamp = nsamp + 1;")
        L.append(f"      if ({mism_expr}) begin")
        L.append('        if (mism == 0) $display("First mismatch occurred at time %0t", $time);')
        L.append("        mism = mism + 1;")
        L.append("      end")
        L.append(
            f'      if (i == {n_vectors - 1}) '
            f'$display("Mismatches: %0d in {n_vectors} samples", mism);'
        )
        L.append("      #5;")
        L.append("    end")

    L.append("    $finish;")
    L.append("  end")
    L.append("endmodule")
    return "\n".join(L)


def equiv_pass_rate(
    dut_rtl: str,
    reference_rtl: str,
    module_signature: str,
    simulator: str = "iverilog",
    n_vectors: int = 64,
    timeout_sec: int = 30,
) -> tuple[float, list[str]]:
    """Run an equivalence simulation and return (pass_rate in [0, 1], diagnostics)."""
    info = parse_signature(module_signature)
    if info is None or not info.outputs:
        return 0.0, ["equiv: signature parse failed or no output ports"]
    dut_name = first_module_name(dut_rtl)
    if not dut_name:
        return 0.0, ["equiv: dut has no module declaration"]

    ref_top = first_module_name(reference_rtl)
    ref_renamed = rename_module(reference_rtl, "RefModule", old_name=ref_top)
    if dut_name == "RefModule":  # avoid module name collision with reference
        dut_rtl = rename_module(dut_rtl, "DutModule", old_name="RefModule")
        dut_name = "DutModule"

    tb = build_equiv_tb(info, dut_name=dut_name, ref_name="RefModule", n_vectors=n_vectors)
    if tb is None:
        return 0.0, ["equiv: could not build TB (no outputs)"]

    combined = dut_rtl + "\n\n" + ref_renamed
    res = SimulatorAgent(simulator).run(combined, tb, timeout_sec=timeout_sec)
    log = res.log or ""
    if "Mismatches:" not in log and "No mismatched" not in log:
        # Compilation or simulation failed before producing comparison output.
        reason = res.error_msg or "equiv: sim produced no comparison output"
        return 0.0, [reason] + list(res.failed_tests[:3])
    return res.pass_rate, list(res.failed_tests)
