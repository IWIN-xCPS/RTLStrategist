"""Cheap RTL interface gates for eval repair/refine loops."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.eval.official_aux import parse_module_contract


_MODULE_RE = re.compile(r"\bmodule\s+([a-zA-Z_][a-zA-Z0-9_$]*)\b")
_ANSI_DIR_PREFIX_RE = re.compile(
    r"^\s*(input|output|inout)\b\s*"
    r"(?:(?:wire|reg|logic|bit|signed|unsigned)\s+)*"
    r"(\[[^\]]+\])?\s*(.+)$",
    re.I | re.S,
)
_NON_ANSI_DECL_RE = re.compile(
    r"\b(input|output|inout)\b\s*"
    r"(?:(?:wire|reg|logic|bit|signed|unsigned)\s+)*"
    r"(\[[^\]]+\])?\s*([^;]+);",
    re.I | re.S,
)
_PORT_IDENT_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_$]*)\s*(?:=.*)?$", re.S)


def _strip_comments(rtl: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", rtl or "", flags=re.S)
    return re.sub(r"//[^\r\n]*", " ", text)


def _width_from_range(range_text: str | None) -> int | None:
    if not range_text:
        return 1
    if re.search(r"[a-zA-Z_`]", range_text):
        return None
    nums = [int(x) for x in re.findall(r"\d+", range_text)]
    if len(nums) >= 2:
        return abs(nums[0] - nums[1]) + 1
    return 1


def _balanced_group(text: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : idx], idx
    return None


def _parse_ansi_ports(signature: str) -> list[tuple[str, str, int | None]]:
    ports: list[tuple[str, str, int | None]] = []
    current_dir: str | None = None
    current_width: int | None = 1
    for segment in str(signature or "").split(","):
        item = segment.strip()
        if not item:
            continue
        dir_match = _ANSI_DIR_PREFIX_RE.match(item)
        if dir_match is not None:
            current_dir = dir_match.group(1).lower()
            current_width = _width_from_range(dir_match.group(2))
            rest = re.sub(
                r"^(?:(?:wire|reg|logic|bit|signed|unsigned)\s+)+",
                "",
                dir_match.group(3).strip(),
                flags=re.I,
            ).strip()
            name_match = _PORT_IDENT_RE.match(rest)
            if name_match is not None:
                ports.append((name_match.group(1), current_dir, current_width))
            continue
        if current_dir is None:
            continue
        name_match = _PORT_IDENT_RE.match(item)
        if name_match is not None:
            ports.append((name_match.group(1), current_dir, current_width))
    return ports


def _parse_non_ansi_ports(port_blob: str, body: str) -> dict[str, tuple[str, int | None]]:
    port_order = [
        tok.strip()
        for tok in str(port_blob or "").split(",")
        if tok.strip() and re.match(r"^[a-zA-Z_][a-zA-Z0-9_$]*$", tok.strip())
    ]
    if not port_order:
        return {}
    allowed = set(port_order)
    found: dict[str, tuple[str, int | None]] = {}
    for m in _NON_ANSI_DECL_RE.finditer(body):
        direction = m.group(1).lower()
        width = _width_from_range(m.group(2))
        for raw_name in m.group(3).split(","):
            name = re.sub(r"=.*$", "", raw_name).strip()
            name_m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_$]*)$", name)
            if name_m and name_m.group(1) in allowed:
                found[name_m.group(1)] = (direction, width)
    return {p: found[p] for p in port_order if p in found}


def _canonical_ports(rtl: str, module_name: str) -> dict[str, tuple[str, int | None]]:
    clean = _strip_comments(rtl or "")
    for match in re.finditer(r"\bmodule\s+" + re.escape(module_name) + r"\b", clean):
        pos = match.end()
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
        if pos < len(clean) and clean[pos] == "#":
            pos += 1
            while pos < len(clean) and clean[pos].isspace():
                pos += 1
            grp = _balanced_group(clean, pos)
            if grp is None:
                continue
            pos = grp[1] + 1
            while pos < len(clean) and clean[pos].isspace():
                pos += 1
        grp = _balanced_group(clean, pos)
        if grp is None:
            continue
        port_blob, end_ports = grp
        ansi = _parse_ansi_ports(port_blob)
        if ansi:
            return {name: (direction, width) for name, direction, width in ansi}
        endm = re.search(r"\bendmodule\b", clean[end_ports + 1:])
        body = clean[end_ports + 1 : end_ports + 1 + endm.start()] if endm else clean[end_ports + 1:]
        return _parse_non_ansi_ports(port_blob, body)
    return {}


def _contract_ports(module_signature: str) -> tuple[str, dict[str, tuple[str, int | None]]]:
    try:
        contract = parse_module_contract(module_signature=module_signature or "", description="")
    except Exception:
        return "", {}
    name = contract.module_name
    ports: dict[str, tuple[str, int | None]] = {
        p.name: (p.direction.lower(), int(p.width) if int(p.width) > 0 else 1)
        for p in contract.ports
        if p.name
    }
    # Preserve symbolic width tolerance when raw signature has parameter expressions like [W-1:0]
    raw_ports = _canonical_ports(module_signature or "", name) if name else {}
    for pname, (pdir, pwidth) in raw_ports.items():
        if pname in ports and pwidth is None:
            ports[pname] = (ports[pname][0], None)
        elif pname not in ports:
            ports[pname] = (pdir, pwidth)
    return name, ports


@dataclass(frozen=True)
class RTLGateResult:
    ok: bool
    reason: str
    module_names: list[str]
    expected_module: str
    topmodule_present: bool
    fragment_like: bool
    rtl_len: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def module_names(rtl: str) -> list[str]:
    clean = _strip_comments(rtl or "")
    return list(dict.fromkeys(m.group(1) for m in _MODULE_RE.finditer(clean)))


def expected_module_name(module_signature: str, fallback: str = "TopModule") -> str:
    name, _ = _contract_ports(module_signature)
    return name or fallback


def gate_rtl_interface(rtl: str, module_signature: str) -> RTLGateResult:
    text = rtl or ""
    names = module_names(text)
    expected = expected_module_name(module_signature)
    expected_ports = _contract_ports(module_signature)[1]
    top_present = expected in names
    fragment_like = bool(text.strip()) and (not names or "endmodule" not in text)
    if not text.strip():
        return RTLGateResult(False, "empty_rtl", names, expected, top_present, fragment_like, len(text))
    if fragment_like:
        return RTLGateResult(False, "fragment_output", names, expected, top_present, fragment_like, len(text))
    if not top_present:
        return RTLGateResult(False, "topmodule_missing", names, expected, top_present, fragment_like, len(text))
    if expected_ports:
        actual_ports = _canonical_ports(text, expected)
        if actual_ports:
            missing = []
            direction_mismatch = []
            width_mismatch = []
            for port_name, (exp_dir, exp_width) in sorted(expected_ports.items()):
                got = actual_ports.get(port_name)
                if got is None:
                    missing.append(port_name)
                    continue
                got_dir, got_width = got
                if got_dir != exp_dir:
                    direction_mismatch.append(port_name)
                    continue
                if exp_width is not None and got_width is not None and int(got_width) != int(exp_width):
                    width_mismatch.append(port_name)
            extra = sorted(set(actual_ports) - set(expected_ports))
            if missing:
                return RTLGateResult(
                    False,
                    f"interface_missing_ports:{','.join(missing[:4])}",
                    names,
                    expected,
                    top_present,
                    fragment_like,
                    len(text),
                )
            if direction_mismatch:
                return RTLGateResult(
                    False,
                    f"interface_direction_mismatch:{','.join(direction_mismatch[:4])}",
                    names,
                    expected,
                    top_present,
                    fragment_like,
                    len(text),
                )
            if width_mismatch:
                return RTLGateResult(
                    False,
                    f"interface_width_mismatch:{','.join(width_mismatch[:4])}",
                    names,
                    expected,
                    top_present,
                    fragment_like,
                    len(text),
                )
            if extra:
                return RTLGateResult(
                    False,
                    f"interface_extra_ports:{','.join(extra[:4])}",
                    names,
                    expected,
                    top_present,
                    fragment_like,
                    len(text),
                )
        else:
            return RTLGateResult(
                False,
                "interface_signature_unparseable",
                names,
                expected,
                top_present,
                fragment_like,
                len(text),
            )
    return RTLGateResult(True, "ok", names, expected, top_present, fragment_like, len(text))


def write_gate(path: Path, gate: RTLGateResult) -> None:
    import json

    path.write_text(json.dumps(gate.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
