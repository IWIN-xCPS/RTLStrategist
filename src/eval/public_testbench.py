"""Augment a released VerilogEval testbench for the existing repair loop."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from src.eval.official_aux import (
    ContractPort,
    _extract_signal_widths,
    _iter_module_instantiations,
    _strip_sv_comments,
    parse_module_contract,
    run_cvdp_harness,
)
from src.eval.sealed_judge import candidate_rtl_is_disallowed
from src.utils.subprocess_utils import run_process_group, scrub_sensitive_env
from src.workers.simulator import SimResult, SimulatorAgent, validate_aux_files


PUBLIC_TESTBENCH_HANDLE = "Published VerilogEval testbench with first-mismatch diagnostics."
_TOP = re.compile(r"\bmodule\s+tb\s*(?:\(\s*\))?\s*;(?P<body>.*?)\bendmodule\b", re.S)
_NAMED_PORT = re.compile(r"\.(\w+)\s*(?:\(\s*(\w+)\s*\))?\s*\Z")
_NATIVE_CHECK = re.compile(r"\bif\s*\(\s*!\s*tb_match\s*\)\s*begin\b")
_CUSTOM_CHECK = re.compile(r'\$display\("Mismatch @%0t:')
_SUMMARY = re.compile(r"^Mismatches:\s*(\d+)\s+in\s+(\d+)\s+samples\s*$", re.M)
_DIAGNOSTIC = re.compile(
    r"^PublicTB (?:public|probe) sample=\d+ time=\s*\d+ port=\w+ "
    r"expected=[\da-fxz]+ actual=[\da-fxz]+(?: \w+=[\da-fxz]+)*$", re.I
)
_TRACE_DIAGNOSTIC = re.compile(
    r"^PublicTB trace sample=\d+ time=\s*\d+(?:\s+\w+=[\da-fxz]+)+$", re.I,
)
_CANDIDATE_DIAGNOSTIC = re.compile(r"^(%Error(?:-[\w]+)?):\s+(?:\./)?design\.v:(\d+)(?::(\d+))?: (.+)$")
_GENERIC_ERROR = re.compile(r"^(%Error(?:-[\w]+)?):\s*(.+)$")
_PER_OUT_HINT = re.compile(r"^Hint:\s*Output\s+'\w+'\s+has\s+\d+\s+mismatches?\.", re.I)
_PIN_ERROR = re.compile(r"^%Error-PINNOTFOUND:.*?Pin not found:\s*'([\w]+)'")
_LITERAL = re.compile(r"\b\d+'s?([bdho])([\da-f_]+)\b", re.I)
_STATEFUL_OR_PARTIAL = re.compile(
    r"\b(?:posedge|negedge|sequential|latency|high impedance|tri-state|don't.care|dont.care|"
    r"undefined|unspecified|reserved|undefined behavior)\b", re.I
)
_STATEFUL_WITHOUT_DONTCARE = re.compile(
    r"\b(?:posedge|negedge|sequential|latency|high impedance|tri-state|"
    r"undefined|unspecified|reserved|undefined behavior)\b", re.I
)
_PUBTB_PORT_INPUTS = re.compile(
    r"^PublicTB (?:public|probe) sample=\d+ time=\s*\d+ port=(\w+) "
    r"expected=[\da-fxz]+ actual=[\da-fxz]+((?: \w+=[\da-fxz]+)*)$",
    re.I,
)
_INITIAL_RESET_HINT = (
    "PublicTB initial sample=1 mismatch: first check failed at sample=1 (first sampling edge); "
    "inspect synchronous/asynchronous reset polarity and initial value, first-cycle register "
    "initialization, and power-up output state."
)
_FORMAT_VERSION = "rtlstrategist.public_testbench"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mask_comments(text: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*.*?\*/',
                  lambda m: m[0] if m[0].startswith('"') else re.sub(r"[^\r\n]", " ", m[0]),
                  text, flags=re.S)


def _named_ports(port_list: str) -> dict[str, str]:
    ports = {}
    for connection in port_list.split(","):
        match = _NAMED_PORT.fullmatch(connection.strip())
        if match is None or match[1] in ports:
            raise ValueError("Unsupported public testbench port binding")
        ports[match[1]] = match[2] or match[1]
    return ports


def _bindings(body: str, known_dirs: dict[str, str] | None = None):
    instances = {module: _named_ports(blob)
                 for module, _, blob in _iter_module_instantiations(_strip_sv_comments(body))
                 if module in {"TopModule", "RefModule"}}
    if instances.keys() != {"TopModule", "RefModule"}:
        raise ValueError("Published testbench must connect the candidate and reference modules")
    dut, ref = instances["TopModule"], instances["RefModule"]
    shared = set(dut.values()) & set(ref.values())
    known = known_dirs or {}
    if known:
        inputs = [
            port for port, signal in dut.items()
            if known.get(port) == "input" or (port not in known and signal in shared)
        ]
        outputs = [
            port for port, signal in dut.items()
            if known.get(port) in {"output", "inout"} or (port not in known and signal not in shared)
        ]
        ref_outputs = {
            port: signal for port, signal in ref.items()
            if known.get(port) in {"output", "inout"} or (port not in known and signal not in shared)
        }
        if not outputs:
            inputs = [port for port, signal in dut.items() if signal in shared]
            ref_outputs = {port: signal for port, signal in ref.items() if signal not in shared}
            outputs = [port for port, signal in dut.items() if signal not in shared]
    else:
        inputs = [port for port, signal in dut.items() if signal in shared]
        ref_outputs = {port: signal for port, signal in ref.items() if signal not in shared}
        outputs = [port for port, signal in dut.items() if signal not in shared]
    pairs = {port: ref_outputs[port] for port in outputs if port in ref_outputs}
    if len(outputs) == len(ref_outputs):
        unpaired_refs = iter(signal for signal in ref_outputs.values() if signal not in pairs.values())
        pairs.update({port: next(unpaired_refs) for port in outputs if port not in pairs})
    if set(pairs) != set(outputs) or not outputs:
        raise ValueError("Cannot pair the published testbench outputs")
    return dut, ref, inputs, pairs


_TRACE_RING_DEPTH = 16
_CUSTOM_TRACE_MAX_PORTS = 16
_CUSTOM_TRACE_MAX_WIDTH = 512
_NUMERIC_RANGE_RE = re.compile(r"^\s*\d+\s*:\s*\d+\s*$")
_SIGNAL_DECL_CHECK_RE = re.compile(
    r"\b(?:logic|wire|reg)\b\s*(?:signed|unsigned|\s)*(?:\[([^\]]+)\]\s*)?([^;]+);",
    re.S,
)
_BLOCK_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|\b(begin|end|endtask|endfunction|endmodule)\b')


def _find_matching_paren(text: str, open_idx: int, limit: int) -> int | None:
    depth = 0
    i = open_idx
    while i < limit:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < limit:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    break
                i += 1
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _find_enclosing_if_begin(body: str, pos: int) -> tuple[int, int] | None:
    """Locate the immediately enclosing `if (...) begin` before `pos` at a statement boundary."""
    candidates = list(re.finditer(r"\bif\s*\(", body[:pos]))
    for m in reversed(candidates):
        prefix = body[:m.start()].rstrip()
        if re.search(r"\belse\s*\Z", prefix):
            continue
        if prefix and not (prefix.endswith(";") or re.search(r"\bbegin\s*\Z", prefix)):
            continue
        open_idx = body.find("(", m.start(), pos)
        if open_idx == -1:
            continue
        close_idx = _find_matching_paren(body, open_idx, pos)
        if close_idx is None:
            continue
        begin_m = re.match(r"\s*begin\b", body[close_idx + 1:pos])
        if begin_m is None:
            continue
        after_begin = close_idx + 1 + begin_m.end()
        depth = 1
        aborted = False
        for tok_m in _BLOCK_TOKEN_RE.finditer(body, after_begin, pos):
            tok = tok_m.group(1)
            if not tok:
                continue
            if tok in {"endtask", "endfunction", "endmodule"}:
                aborted = True
                break
            depth += 1 if tok == "begin" else -1
            if depth <= 0:
                aborted = True
                break
        if not aborted and depth > 0:
            return (m.start(), after_begin)
    return None


def _custom_sample_expr(body: str) -> str | None:
    if re.search(r"\bsamples\b", body):
        return "samples"
    if re.search(r"\bstats1\.clocks\b", body):
        return "stats1.clocks"
    return None


def _custom_trace_ports_safe(
    body: str,
    dut: dict,
    inputs: list,
    outputs: dict,
    widths: dict[str, int],
) -> bool:
    if not outputs or len(inputs) > _CUSTOM_TRACE_MAX_PORTS or len(outputs) > _CUSTOM_TRACE_MAX_PORTS:
        return False
    traced_nets = {dut[p] for p in inputs} | {dut[p] for p in outputs} | set(outputs.values())
    if not all(net in widths and 1 <= widths[net] <= _CUSTOM_TRACE_MAX_WIDTH for net in traced_nets):
        return False
    clean_body = _strip_sv_comments(body)
    for decl_m in _SIGNAL_DECL_CHECK_RE.finditer(clean_body):
        range_expr, names_part = decl_m.group(1), decl_m.group(2)
        declared_names = set()
        for raw in names_part.split(","):
            seg = raw.strip()
            name_m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_$]*)\b(.*)$", seg)
            if not name_m:
                continue
            sig_name, trailing = name_m.group(1), name_m.group(2)
            if sig_name in traced_nets:
                declared_names.add(sig_name)
                if "[" in trailing:
                    return False
        if declared_names and range_expr is not None and not _NUMERIC_RANGE_RE.fullmatch(range_expr):
            return False
    return True


def _custom_trace_plan(
    body: str,
    custom_pos: int,
    dut: dict,
    inputs: list,
    outputs: dict,
    widths: dict[str, int],
) -> tuple[bool, tuple[int, int] | None, str]:
    sample_expr = _custom_sample_expr(body)
    if sample_expr is None:
        return (False, None, "samples")
    enclosing_if = _find_enclosing_if_begin(body, custom_pos)
    if enclosing_if is None:
        return (False, None, sample_expr)
    if not _custom_trace_ports_safe(body, dut, inputs, outputs, widths):
        return (False, None, sample_expr)
    return (True, enclosing_if, sample_expr)





def _first_mismatch_task(
    dut: dict,
    inputs: list,
    outputs: dict,
    widths: dict | None = None,
    *,
    enable_trace: bool = False,
    max_public_samples: int = 3,
    dedupe_inputs: bool = False,
) -> str:
    context = "".join(f" {port}=%0h" for port in inputs[:12])
    values = "".join(f", {dut[port]}" for port in inputs[:12])
    widths = widths or {}
    total_in_width = sum(widths.get(dut[p], 1) for p in inputs) if inputs else 0
    use_dedupe = bool(dedupe_inputs and inputs and 1 <= total_in_width <= 6)
    trace_in = [p for p in inputs if 1 <= widths.get(dut[p], 1) <= 512][:12] if enable_trace else []
    trace_out = (
        [(p, exp) for p, exp in outputs.items() if 1 <= widths.get(dut[p], 1) <= 512][:8]
        if enable_trace
        else []
    )
    use_ring = bool(enable_trace and (trace_in or trace_out) and trace_out)
    depth = _TRACE_RING_DEPTH
    max_slot = depth - 1

    lines = ["  int rtlstrategist_pubtb_count = 0;"]
    if use_dedupe:
        n_states = 1 << total_in_width
        lines.append(f"  logic [{n_states - 1}:0] rtlstrategist_pubtb_seen = {n_states}'d0;")
    if use_ring:
        in_fmt = "".join(f" {p}=%0h" for p in trace_in)
        out_fmt = "".join(f" {p}_exp=%0h {p}_act=%0h" for p, _ in trace_out)
        live_in_args = "".join(f", {dut[p]}" for p in trace_in)
        live_out_args = "".join(f", {exp}, {dut[p]}" for p, exp in trace_out)
        lines += [
            "  integer rtlstrategist_h_idx = 0;",
            "  integer rtlstrategist_h_cnt = 0;",
            "  integer rtlstrategist_post_trace = 0;",
            f"  integer rtlstrategist_h_samp [0:{max_slot}];",
            f"  time rtlstrategist_h_time [0:{max_slot}];",
        ]
        for i, p in enumerate(trace_in):
            w = widths.get(dut[p], 1)
            rng = f"[{w - 1}:0] " if w > 1 else ""
            lines.append(f"  logic {rng}rtlstrategist_hi_{i} [0:{max_slot}];")
        for j, (p, _) in enumerate(trace_out):
            w = widths.get(dut[p], 1)
            rng = f"[{w - 1}:0] " if w > 1 else ""
            lines.append(f"  logic {rng}rtlstrategist_he_{j} [0:{max_slot}];")
            lines.append(f"  logic {rng}rtlstrategist_ha_{j} [0:{max_slot}];")

        lines += [
            "  task automatic rtlstrategist_pubtb_record(input integer sample_no);",
            "    if (rtlstrategist_pubtb_count == 0) begin",
            "      rtlstrategist_h_samp[rtlstrategist_h_idx] = sample_no;",
            "      rtlstrategist_h_time[rtlstrategist_h_idx] = $time;",
        ]
        for i, p in enumerate(trace_in):
            lines.append(f"      rtlstrategist_hi_{i}[rtlstrategist_h_idx] = {dut[p]};")
        for j, (p, exp) in enumerate(trace_out):
            lines.append(f"      rtlstrategist_he_{j}[rtlstrategist_h_idx] = {exp};")
            lines.append(f"      rtlstrategist_ha_{j}[rtlstrategist_h_idx] = {dut[p]};")
        lines += [
            f"      rtlstrategist_h_idx = (rtlstrategist_h_idx + 1) % {depth};",
            f"      if (rtlstrategist_h_cnt < {depth}) rtlstrategist_h_cnt += 1;",
            "    end else if (rtlstrategist_post_trace > 0) begin",
            "      rtlstrategist_post_trace -= 1;",
            f'      $display("PublicTB trace sample=%0d time=%0t{in_fmt}{out_fmt}", '
            f"sample_no, $time{live_in_args}{live_out_args});",
            "    end",
            "  endtask",
        ]

    lines.append("  task automatic rtlstrategist_pubtb_first(input integer sample_no);")
    if use_dedupe:
        lines.append(f"    logic [{total_in_width - 1}:0] rtlstrategist_key;")
    if use_ring:
        in_args = "".join(f", rtlstrategist_hi_{i}[rtlstrategist_pos]" for i in range(len(trace_in)))
        out_args = "".join(
            f", rtlstrategist_he_{j}[rtlstrategist_pos], rtlstrategist_ha_{j}[rtlstrategist_pos]"
            for j in range(len(trace_out))
        )
        lines += [
            "    integer rtlstrategist_k;",
            "    integer rtlstrategist_pos;",
            "    if (rtlstrategist_pubtb_count == 0 && rtlstrategist_h_cnt > 0) begin",
            "      for (rtlstrategist_k = 0; rtlstrategist_k < rtlstrategist_h_cnt; rtlstrategist_k += 1) begin",
            f"        rtlstrategist_pos = (rtlstrategist_h_idx + {depth} - rtlstrategist_h_cnt + rtlstrategist_k) % {depth};",
            f'        $display("PublicTB trace sample=%0d time=%0t{in_fmt}{out_fmt}", '
            f"rtlstrategist_h_samp[rtlstrategist_pos], rtlstrategist_h_time[rtlstrategist_pos]{in_args}{out_args});",
            "      end",
            "      if (sample_no == 1) rtlstrategist_post_trace = 5;",
            "    end",
        ]
    lines.append(f"    if (rtlstrategist_pubtb_count < {max_public_samples}) begin")
    indent = "      "
    if use_dedupe:
        key_expr = "{" + ", ".join(dut[p] for p in inputs) + "}"
        lines += [
            f"      rtlstrategist_key = {key_expr};",
            "      if ((^rtlstrategist_key === 1'bx) || !rtlstrategist_pubtb_seen[rtlstrategist_key]) begin",
            "        if (^rtlstrategist_key !== 1'bx) rtlstrategist_pubtb_seen[rtlstrategist_key] = 1'b1;",
        ]
        indent = "        "
    lines.append(f"{indent}rtlstrategist_pubtb_count += 1;")
    for port, expected in outputs.items():
        actual = dut[port]
        lines += [
            f"{indent}if ({expected} !== {actual})",
            f'{indent}  $display("PublicTB public sample=%0d time=%0t port={port} expected=%0h actual=%0h{context}", '
            f"sample_no, $time, {expected}, {actual}{values});",
        ]
    if use_dedupe:
        lines.append("      end")
    return "\n".join(lines + ["    end", "  endtask", ""])


def _directed_probe(dut, ref, inputs, outputs, widths, candidate: str) -> str:
    """Exercise width/sign boundaries and literals from the first candidate."""
    pwidth = {port: widths.get(dut[port], 1) for port in inputs}
    maximum = {p: (1 << w) - 1 for p, w in pwidth.items()}
    middle = {p: 1 << (w - 1) for p, w in pwidth.items()}
    patterns = [
        tuple(0 for p in inputs),
        tuple(maximum[p] for p in inputs),
        tuple(middle[p] for p in inputs),
        tuple(middle[p] - 1 for p in inputs),
        tuple(1 for p in inputs),
        tuple(maximum[p] if i % 2 else 0 for i, p in enumerate(inputs)),
        tuple(0 if i % 2 else maximum[p] for i, p in enumerate(inputs)),
    ]
    bases = {"b": 2, "d": 10, "h": 16, "o": 8}
    for match in list(_LITERAL.finditer(_strip_sv_comments(candidate)))[:16]:
        try:
            value = int(match[2].replace("_", ""), bases[match[1].lower()])
        except ValueError:
            continue
        if not 0 < value < max(maximum.values()):
            continue
        for offset in (-1, 0, 1):
            patterns.append(tuple((value + offset) & maximum[p] for p in inputs))
    patterns = list(dict.fromkeys(patterns))[:16]

    lines = ["`timescale 1ns/1ps", "module tb;", "  integer errors = 0;"]
    drives = {dut[port]: f"drive_{port}" for port in inputs}
    for port in inputs:
        lines.append(f"  reg [{pwidth[port] - 1}:0] drive_{port};")
    out_wires = {}
    for port, expected in outputs.items():
        for kind, net in (("got", dut[port]), ("expected", expected)):
            wire = out_wires[net] = f"{kind}_{port}"
            lines.append(f"  wire [{widths.get(net, widths.get(dut[port], 1)) - 1}:0] {wire};")
    nets = {**drives, **out_wires}
    for module, instance, bindings in (("TopModule", "top_module1", dut), ("RefModule", "good1", ref)):
        lines.append(f"  {module} {instance} (" +
                     ", ".join(f".{p}({nets[n]})" for p, n in bindings.items()) + ");")
    mismatch = " || ".join(f"(expected_{p} !== got_{p})" for p in outputs)
    context = "".join(f" {p}=%0h" for p in inputs)
    values = "".join(f", drive_{p}" for p in inputs)
    lines += ["  task automatic check_sample(input integer sample_no);", "    #1;",
              f"    if ({mismatch}) begin", "      if (errors < 3) begin"]
    for port in outputs:
        lines += [
            f"        if (expected_{port} !== got_{port})",
            f'          $display("PublicTB probe sample=%0d time=%0t port={port} expected=%0h actual=%0h{context}", '
            f"sample_no, $time, expected_{port}, got_{port}{values});",
        ]
    lines += ["      end", "      errors += 1;", "    end", "  endtask", "  initial begin"]
    for i, values in enumerate(patterns):
        lines.extend(f"    drive_{p} = {pwidth[p]}'h{v:x};" for p, v in zip(inputs, values))
        lines.append(f"    check_sample({i});")
    lines += [f'    $display("Mismatches: %0d in {len(patterns)} samples", errors);',
              "    $finish;", "  end", "endmodule", ""]
    return "\n".join(lines)


class PublishedTestbench:
    def __init__(self, spec: dict, release_dir: Path) -> None:
        task_id = str(spec["task_id"])
        if not re.fullmatch(r"[A-Za-z0-9_]+", task_id):
            raise ValueError("Invalid published benchmark task ID")
        self.reference_path = release_dir / f"{task_id}_ref.sv"
        tb_bytes = (release_dir / f"{task_id}_test.sv").read_bytes()
        ref_bytes = self.reference_path.read_bytes()
        original = tb_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        ref_text = ref_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        self.original_raw_sha = _sha_bytes(tb_bytes)
        self.reference_raw_sha = _sha_bytes(ref_bytes)
        self.reference_sha = _sha(ref_text)
        if original != spec.get("testbench") or self.reference_sha != _sha(spec.get("reference_rtl") or ""):
            raise ValueError(f"{task_id} differs from the published testbench/reference pair")
        self.original_sha = _sha(original)

        masked = _mask_comments(original)
        top = _TOP.search(masked)
        if top is None:
            raise ValueError("Could not find the public testbench top")
        body = top["body"]
        builder = parse_module_contract(
            module_signature=spec.get("module_signature") or "",
            description=spec["description"],
        )
        builder_dirs = {
            cp.name: cp.direction
            for cp in builder.ports
            if cp.direction in {"input", "output", "inout"}
        }
        self._dut, self._ref, self._inputs, self._outputs = _bindings(body, known_dirs=builder_dirs)
        self._widths = _extract_signal_widths(body)
        ports = [
            ContractPort(
                p,
                "inout" if builder_dirs.get(p) == "inout" else ("input" if p in self._inputs else "output"),
                self._widths.get(n, 1),
            )
            for p, n in self._dut.items()
        ]
        self.contract = replace(builder, source_of_truth="published_testbench", module_name="TopModule",
                                ports=ports, official_tb_sha256=self.original_sha)

        # Run the unmodified published testbench stimuli and return a
        # uniform bounded diagnostic window on mismatch.
        self._probe_allowed = False
        self._small_comb_diag = False
        self._has_clock_or_reset = any(
            re.search(r"clk|clock|rst|reset", p, re.I) for p in self._inputs
        )

        native = _NATIVE_CHECK.search(body)
        self._native_check = bool(native)
        end = top.end("body")
        max_public_samples = 3
        can_trace = False
        if native:
            can_trace = True
            rec_at = top.start("body") + native.start()
            insert_at = top.start("body") + native.end()
            hook = "\n          rtlstrategist_pubtb_first(stats1.clocks);"
            task = _first_mismatch_task(
                self._dut,
                self._inputs,
                self._outputs,
                self._widths,
                enable_trace=True,
                max_public_samples=max_public_samples,
                dedupe_inputs=self._small_comb_diag,
            )
            record_hook = (
                "rtlstrategist_pubtb_record(stats1.clocks);\n          "
                if "task automatic rtlstrategist_pubtb_record" in task
                else ""
            )
            self.augmented = (
                original[:rec_at]
                + record_hook
                + original[rec_at:insert_at]
                + hook
                + original[insert_at:end]
                + task
                + original[end:]
            )
        elif custom := _CUSTOM_CHECK.search(body):
            can_trace, enclosing_if, sample_expr = _custom_trace_plan(
                body, custom.start(), self._dut, self._inputs, self._outputs, self._widths,
            )
            insert_at = top.start("body") + custom.start()
            hook = f"rtlstrategist_pubtb_first({sample_expr});\n            "
            task = _first_mismatch_task(
                self._dut,
                self._inputs,
                self._outputs,
                self._widths,
                enable_trace=can_trace,
                max_public_samples=max_public_samples,
                dedupe_inputs=self._small_comb_diag,
            )
            if can_trace and enclosing_if is not None and "task automatic rtlstrategist_pubtb_record" in task:
                rec_at = top.start("body") + enclosing_if[0]
                record_hook = f"rtlstrategist_pubtb_record({sample_expr});\n        "
                self.augmented = (
                    original[:rec_at]
                    + record_hook
                    + original[rec_at:insert_at]
                    + hook
                    + original[insert_at:end]
                    + task
                    + original[end:]
                )
            else:
                self.augmented = original[:insert_at] + hook + original[insert_at:end] + task + original[end:]
        else:
            raise ValueError("The public comparator has no supported mismatch hook")
        self._initial_reset_hint = bool(
            (native or can_trace)
            and (self._has_clock_or_reset or _STATEFUL_WITHOUT_DONTCARE.search(spec["description"]))
        )
        # Insert only the diagnostic task and its call, keeping all released stimuli and checks.
        self.augmented_sha = _sha(self.augmented)
        self._probe = None

    def receipt(self) -> dict:
        return {
            "schema": _FORMAT_VERSION,
            "published_testbench_sha256": self.original_sha,
            "published_testbench_raw_sha256": self.original_raw_sha,
            "augmented_testbench_sha256": self.augmented_sha,
            "published_reference_sha256": self.reference_sha,
            "published_reference_raw_sha256": self.reference_raw_sha,
            "directed_probe_sha256": None,
        }

    def write_probe(self, path: Path) -> None:
        return None

    def simulate(self, rtl: str, *, simulator: str, timeout_sec: int) -> tuple[SimResult, dict]:
        with tempfile.TemporaryDirectory(prefix="rtlstrategist-public-sim-") as tmp:
            workdir = Path(tmp)
            (workdir / "candidate.sv").write_bytes(rtl.encode("utf-8"))
            (workdir / "public.sv").write_bytes(self.augmented.encode("utf-8"))
            command = [sys.executable, "-B", "-m", "src.eval.public_testbench",
                       tmp, str(self.reference_path), self.reference_sha, simulator, str(timeout_sec)]
            if self._initial_reset_hint:
                command.append("--initial-reset-hint")
            env = scrub_sensitive_env()
            env["RTLSTRATEGIST_EDA_TMPDIR"] = tmp
            try:
                child = run_process_group(
                    command,
                    env=env,
                    cwd=Path(__file__).resolve().parents[2],
                    timeout=timeout_sec + 5,
                    text=False,
                )
                if child.returncode != 0:
                    raise RuntimeError("Public testbench simulator failed")
                output = json.loads(child.stdout)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                return SimResult(0.0, error_msg=f"public testbench runner: {type(exc).__name__}"), {
                    **self.receipt(), "rtl_sha256": _sha(rtl),
                }
        return SimResult(**output["result"]), {**self.receipt(), **output["simulation"], "rtl_sha256": _sha(rtl)}


def _compile_feedback(result: SimResult, prefix_lines: int) -> list[str]:
    feedback = []
    generic = []
    for line in result.log.splitlines():
        if pin := _PIN_ERROR.match(line):
            feedback.append(f"Public testbench could not connect required port {pin[1]}.")
        elif error := _CANDIDATE_DIAGNOSTIC.match(line):
            line_no = int(error[2])
            if line_no > prefix_lines:
                feedback.append(
                    f"{error[1]} candidate.sv:{line_no - prefix_lines}:{error[3] or '1'}: {error[4][:180]}"
                )
        elif gen := _GENERIC_ERROR.match(line):
            msg = gen[2]
            if "design.v" not in msg and "Exiting due to" not in msg:
                generic.append(f"{gen[1]}: {msg[:180]}")
    return (feedback or generic[:4])[:8]


def _dedupe_pubtb_by_inputs(pubtb_lines: list[str], max_inputs: int) -> list[str]:
    seen_inputs: list[str] = []
    seen_port_inputs: set[tuple[str, str]] = set()
    kept: list[str] = []
    for line in pubtb_lines:
        match = _PUBTB_PORT_INPUTS.match(line)
        if match:
            port, inputs_part = match.group(1), match.group(2)
            if inputs_part not in seen_inputs:
                if len(seen_inputs) >= max_inputs:
                    continue
                seen_inputs.append(inputs_part)
            if (port, inputs_part) in seen_port_inputs:
                continue
            seen_port_inputs.add((port, inputs_part))
        kept.append(line)
    return kept


def _summarize(
    result: SimResult,
    prefix_lines: int,
    *,
    max_public_inputs: int | None = None,
    initial_reset_hint: bool = False,
) -> tuple[SimResult, dict]:
    matches = list(_SUMMARY.finditer(result.log))
    if result.error_msg:
        lines = _compile_feedback(result, prefix_lines)
        return SimResult(0.0, lines, result.error_msg, log="\n".join([result.error_msg, *lines])), {}
    failing = [m for m in matches if int(m[2]) <= 0 or int(m[1]) > 0]
    marker = failing[-1] if failing else (matches[-1] if matches else None)
    if marker is None or int(marker[2]) <= 0 or int(marker[1]) > int(marker[2]):
        return SimResult(0.0, error_msg="Public testbench did not report a valid sample count"), {}
    failures, count = map(int, marker.groups())
    if failures == 0 and re.search(
        r"SIMULATION FAILED|First mismatch occurred at time", result.log, re.I
    ):
        failures = 1
    pubtb_lines = [line.strip() for line in result.log.splitlines() if _DIAGNOSTIC.fullmatch(line.strip())]
    hint_lines = [line.strip() for line in result.log.splitlines() if _PER_OUT_HINT.match(line.strip())]
    trace_lines = [line.strip() for line in result.log.splitlines() if _TRACE_DIAGNOSTIC.fullmatch(line.strip())]
    if max_public_inputs is not None:
        selected_pubtb = _dedupe_pubtb_by_inputs(pubtb_lines, max_public_inputs)
    else:
        selected_pubtb = pubtb_lines[:9]
    extra_hints: list[str] = []
    if (
        initial_reset_hint
        and failures > 0
        and trace_lines
        and any(line.startswith("PublicTB public sample=1 ") for line in selected_pubtb)
    ):
        extra_hints.append(_INITIAL_RESET_HINT)
    selected_traces = trace_lines[:16]
    cap = max(28, len(selected_pubtb) + len(selected_traces) + 6)
    lines = list(dict.fromkeys([*selected_pubtb, *hint_lines[:5], *selected_traces, *extra_hints]))[:cap]
    summary = f"Mismatches: {failures} in {count} samples"
    return SimResult((count - failures) / count, lines if failures else [],
                     log="\n".join([summary, *lines])), {"mismatches": failures, "samples": count}


def _simulate_in_subprocess(workdir: Path, reference_path: Path, expected_hash: str,
                            simulator_name: str, timeout_sec: int,
                            *, max_public_inputs: int | None = None,
                            initial_reset_hint: bool = False) -> dict:
    reference = reference_path.read_text(encoding="utf-8")
    if _sha(reference) != expected_hash:
        raise ValueError("Published reference changed")
    candidate = (workdir / "candidate.sv").read_bytes().decode("utf-8")
    if candidate_rtl_is_disallowed(candidate, scoring=True):
        rejected = SimResult(
            0.0,
            ["Candidate RTL contains disallowed simulation/testbench escape constructs or verdict markers."],
            error_msg="candidate_rtl_rejected",
            log="candidate_rtl_rejected",
        )
        return {"result": vars(rejected), "simulation": {"native": {}, "directed_probe": None, "effective_rtl_sha256": _sha(candidate)}}
    effective = reference + "\n\n" + candidate
    simulator = SimulatorAgent(simulator_name, trace=False)
    prefix_lines = reference.count("\n") + 2
    native, native_counts = _summarize(
        simulator.run(effective, (workdir / "public.sv").read_bytes().decode("utf-8"), timeout_sec),
        prefix_lines,
        max_public_inputs=max_public_inputs,
        initial_reset_hint=initial_reset_hint,
    )
    details = {"native": native_counts, "directed_probe": None, "effective_rtl_sha256": _sha(effective)}
    return {"result": vars(native), "simulation": details}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a published public testbench in an EDA subprocess.")
    parser.add_argument("workdir", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reference_sha")
    parser.add_argument("simulator", choices=("verilator", "iverilog"))
    parser.add_argument("timeout", type=int)
    parser.add_argument("--max-public-inputs", type=int, default=None)
    parser.add_argument("--initial-reset-hint", action="store_true")
    args = parser.parse_args()
    print(json.dumps(_simulate_in_subprocess(
        args.workdir, args.reference, args.reference_sha,
        args.simulator, args.timeout,
        max_public_inputs=args.max_public_inputs,
        initial_reset_hint=args.initial_reset_hint,
    ), allow_nan=False))


if __name__ == "__main__":
    main()


_VERILOG_COMPILE_LINE_RE = re.compile(
    r"(?:%Error|PINNOTFOUND|Cannot find file containing module|syntax error|\berror:)",
    re.I,
)
_VERILOG_FOOTER_RE = re.compile(
    r"^(?:-\s*tb\.v:\d+:\s*Verilog \$finish|-\s*S i m u l a t i o n\s+R e p o r t|-\s*Verilator:|%Warning)",
    re.I,
)
_VERILOG_FAIL_SIGNAL_RE = re.compile(
    r"(?:fail|error|mismatch|expected|got|test completed)",
    re.I,
)
_CVDP_TESTS_TABLE_RE = re.compile(r"\bTESTS=(\d+)\s+PASS=(\d+)\s+FAIL=(\d+)\b")
_CVDP_COMPILE_ERR_RE = re.compile(
    r"(?:syntax error|I give up\.|Unable to bind|Unknown module|(?:\S+\.(?:v|sv)):\d+:.*\berror:|%Error|Compile failed|"
    r"CalledProcessError.*(?:iverilog|verilator)|Failed to compile)",
    re.I,
)
_CVDP_DIAG_PRIORITY_RE = re.compile(
    r"(?:AssertionError|\bFAIL:|\bExpected\b|\bGot\b|mismatch|\bassert\b)",
    re.I,
)
_CVDP_ROW_FAIL_RE = re.compile(r"\*\*.*?\bFAIL\b.*?\*\*|\bTESTS=\d+\s+PASS=\d+\s+FAIL=\d+")
_CVDP_PYTEST_FAIL_RE = re.compile(r"^(?:FAILED\s+|ERROR\s+.*Failed\s+\d+\s+of\s+\d+\s+tests)", re.I)


def _clean_line(line: str, tmp_root: str | None = None) -> str:
    text = line.strip()
    if tmp_root:
        text = text.replace(tmp_root + "/", "").replace(tmp_root + "\\", "").replace(tmp_root, ".")
    return re.sub(r"\s{2,}", " ", text)


def _verilog_compile_feedback(result: SimResult) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for raw in str(result.log or "").splitlines():
        line = _clean_line(raw)
        if not line or "Exiting due to" in line:
            continue
        if _VERILOG_COMPILE_LINE_RE.search(line):
            line = line[:240]
            if line not in seen:
                seen.add(line)
                lines.append(line)
        if len(lines) >= 12:
            break
    if not lines and result.failed_tests:
        lines = [_clean_line(str(x))[:240] for x in result.failed_tests[:8] if str(x).strip()]
    return lines[:12]


def _summarize_verilog_failure(result: SimResult) -> list[str]:
    priority: list[str] = []
    secondary: list[str] = []
    seen: set[str] = set()
    for raw in str(result.log or "").splitlines():
        line = _clean_line(raw)
        if not line or _VERILOG_FOOTER_RE.match(line):
            continue
        if line in seen:
            continue
        seen.add(line)
        if _VERILOG_FAIL_SIGNAL_RE.search(line):
            priority.append(line[:240])
        else:
            secondary.append(line[:240])
    combined = list(dict.fromkeys([*priority[:12], *secondary[:8]]))[:16]
    if combined:
        return combined
    return [_clean_line(str(x))[:240] for x in (result.failed_tests or [])[:8] if str(x).strip()]


def _summarize_cvdp_failure(log: str, tmp_root: str | None = None) -> list[str]:
    priority: list[str] = []
    tables: list[str] = []
    pytest_lines: list[str] = []
    non_empty: list[str] = []
    for raw in str(log or "").splitlines():
        line = _clean_line(raw, tmp_root=tmp_root)
        if not line:
            continue
        non_empty.append(line[:240])
        if _CVDP_DIAG_PRIORITY_RE.search(line):
            priority.append(line[:240])
        elif _CVDP_ROW_FAIL_RE.search(line):
            tables.append(line[:240])
        elif _CVDP_PYTEST_FAIL_RE.search(line):
            pytest_lines.append(line[:240])
    combined = list(dict.fromkeys([*priority[:12], *tables[:8], *pytest_lines[:6]]))[:24]
    if combined:
        return combined
    return list(dict.fromkeys(non_empty[-20:]))[:20]


class PublicVerilogTestbench:
    """Published self-checking Verilog testbench without reference RTL."""

    def __init__(self, spec: dict) -> None:
        tb = str(spec.get("testbench") or "").replace("\r\n", "\n").replace("\r", "\n")
        if not tb.strip():
            raise ValueError("Self-checking public testbench missing")
        if "RefModule" in tb:
            raise ValueError("PublicVerilogTestbench requires a self-checking testbench without RefModule")
        raw_aux = (spec.get("metadata") or {}).get("testbench_files")
        self._aux_files = validate_aux_files(raw_aux)
        if self._aux_files:
            canonical_aux = json.dumps(self._aux_files, sort_keys=True, ensure_ascii=False)
            self.original_sha = _sha(tb + "\n--aux--\n" + canonical_aux)
        else:
            self.original_sha = _sha(tb)
        self.augmented = tb
        self.augmented_sha = self.original_sha
        self.handle = "Published self-checking Verilog testbench with bounded failure diagnostics."
        self.contract = replace(
            parse_module_contract(
                module_signature=str(spec.get("module_signature") or ""),
                description=str(spec.get("description") or ""),
                official_tb=tb,
            ),
            source_of_truth="published_testbench",
            official_tb_sha256=self.original_sha,
        )

    def receipt(self) -> dict:
        return {
            "schema": _FORMAT_VERSION,
            "kind": "verilog_self_checking",
            "published_testbench_sha256": self.original_sha,
            "augmented_testbench_sha256": self.augmented_sha,
            "published_reference_sha256": None,
            "directed_probe_sha256": None,
        }

    def write_probe(self, path: Path) -> None:
        return None

    def simulate(self, rtl: str, *, simulator: str, timeout_sec: int) -> tuple[SimResult, dict]:
        rtl_sha = _sha(rtl)
        details = {
            **self.receipt(),
            "rtl_sha256": rtl_sha,
            "effective_rtl_sha256": rtl_sha,
        }
        if candidate_rtl_is_disallowed(rtl, scoring=True):
            return SimResult(
                0.0,
                ["Candidate RTL contains disallowed simulation/testbench escape constructs or verdict markers."],
                error_msg="candidate_rtl_rejected",
                log="candidate_rtl_rejected",
            ), details
        res = SimulatorAgent(simulator, trace=False).run(
            rtl,
            self.augmented,
            timeout_sec=timeout_sec,
            aux_files=self._aux_files,
        )
        if res.error_msg:
            lines = _verilog_compile_feedback(res)
            msg = "\n".join([res.error_msg, *lines])[:2500]
            return SimResult(0.0, lines or [res.error_msg], res.error_msg, log=msg), details
        if float(res.pass_rate or 0.0) >= 1.0:
            return SimResult(1.0, [], None, log="PASS: public testbench passed"), details
        diag = _summarize_verilog_failure(res)
        log = "\n".join(diag)[:2500] or str(res.log or "")[-1500:]
        return SimResult(float(res.pass_rate or 0.0), diag, None, log=log), details


class PublicCVDPTestbench:
    """Published CVDP cocotb/pytest harness with bounded local failure feedback."""

    _HARNESS_METADATA_KEYS = (
        "benchmark",
        "subset",
        "category",
        "difficulty",
        "cvdp_categories",
        "cvdp_target_files",
        "cvdp_top_module",
        "cvdp_harness",
    )

    def __init__(self, spec: dict) -> None:
        raw_meta = dict(spec.get("metadata") or {})
        files = ((raw_meta.get("cvdp_harness") or {}).get("files") or {})
        if not isinstance(files, dict) or not files:
            raise ValueError("CVDP public harness files missing")
        self._metadata = {k: raw_meta[k] for k in self._HARNESS_METADATA_KEYS if k in raw_meta}
        canonical_files = json.dumps(
            sorted((str(k), str(v)) for k, v in files.items()),
            separators=(",", ":"),
        )
        self.original_sha = _sha(canonical_files)
        self.augmented = json.dumps({"cvdp_harness_files": sorted(str(k) for k in files)}, sort_keys=True)
        self.augmented_sha = self.original_sha
        self.handle = "Published CVDP cocotb/pytest test harness with bounded failure diagnostics."
        self.contract = replace(
            parse_module_contract(
                module_signature=str(spec.get("module_signature") or ""),
                description=str(spec.get("description") or ""),
                official_tb="",
            ),
            source_of_truth="published_testbench",
            official_tb_sha256=self.original_sha,
        )

        if raw_meta.get("interface_source") == "description":
            self.contract = replace(self.contract, module_name=raw_meta["cvdp_top_module"],
                                    ports=[], raw_module_header=None)

    def receipt(self) -> dict:
        return {
            "schema": _FORMAT_VERSION,
            "kind": "cvdp_cocotb_harness",
            "published_testbench_sha256": self.original_sha,
            "augmented_testbench_sha256": self.augmented_sha,
            "published_reference_sha256": None,
            "directed_probe_sha256": None,
        }

    def write_probe(self, path: Path) -> None:
        return None

    def _from_harness_result(self, res: dict, *, rtl: str, tmp_root: str | None = None) -> tuple[SimResult, dict]:
        rtl_sha = _sha(rtl)
        details = {
            **self.receipt(),
            "rtl_sha256": rtl_sha,
            "effective_rtl_sha256": rtl_sha,
            "pytest_summary": res.get("pytest_summary"),
            "cvdp_harness_seed": res.get("cvdp_harness_seed"),
        }
        log = str(res.get("log") or "")
        if res.get("passed") is True:
            return SimResult(1.0, [], None, log="PASS: CVDP public harness passed"), details
        if res.get("timed_out") or res.get("infra_failure"):
            err = str(res.get("error_msg") or res.get("infra_failure_reason") or "cvdp harness failed")
            tail = "\n".join(_summarize_cvdp_failure(log, tmp_root=tmp_root))[:2500] or err
            return SimResult(0.0, [err], err, log=tail), details
        table_matches = list(_CVDP_TESTS_TABLE_RE.finditer(log))
        if not table_matches and _CVDP_COMPILE_ERR_RE.search(log):
            compile_lines = [
                _clean_line(line, tmp_root=tmp_root)[:240]
                for line in log.splitlines()
                if _CVDP_COMPILE_ERR_RE.search(line)
            ][:16]
            if not compile_lines:
                compile_lines = _summarize_cvdp_failure(log, tmp_root=tmp_root)[:12]
            err = "cvdp compile failed"
            return (
                SimResult(0.0, compile_lines or [err], err, log="\n".join([err, *compile_lines])[:2500]),
                details,
            )
        if table_matches:
            total_tests = sum(int(m.group(1)) for m in table_matches)
            total_pass = sum(int(m.group(2)) for m in table_matches)
            pr = min(0.999, total_pass / total_tests) if total_tests > 0 else 0.0
        else:
            pr = min(0.999, float((res.get("pytest_summary") or {}).get("pass_rate") or 0.0))
        diag = _summarize_cvdp_failure(log, tmp_root=tmp_root)
        return SimResult(pr, diag[:16], None, log="\n".join(diag)[:3500]), details

    def simulate(self, rtl: str, *, simulator: str, timeout_sec: int) -> tuple[SimResult, dict]:
        if candidate_rtl_is_disallowed(rtl, scoring=True):
            return SimResult(0.0, [], "candidate_rtl_rejected"), {"candidate_rejected": True}
        with tempfile.TemporaryDirectory(prefix="rtlstrategist-cvdp-sim-") as tmp:
            res = run_cvdp_harness(
                rtl,
                self._metadata,
                Path(tmp),
                timeout_sec=timeout_sec,
                python_executable=sys.executable,
            )
            harness_dir = str(res.get("cvdp_harness_dir") or tmp)
            return self._from_harness_result(res, rtl=rtl, tmp_root=harness_dir)
