"""Import pinned public RTL sources into the private task and reference format."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reward.equiv_tb import parse_signature


SOURCES = {
    "verimm": {
        "revision": "51dfca2ed819367bdb9a2cf305bb3f36d0ff5cb7",
        "url": "https://github.com/WAVE-AT-IDEA/VeriMM-Dataset",
        "license": "CC-BY-4.0",
    },
    "verithoughts": {
        "revision": "75e905d5e8c8bbc6157d4cbe522d56ca5db9af8d",
        "url": "https://huggingface.co/datasets/wilyub/VeriThoughtsTrainSet",
        "license": "MIT dataset; BSD-3-Clause MetRex source",
    },
}
_LITERALS_COMMENTS = re.compile(r'"(?:[^"\\]|\\.)*"|//[^\r\n]*|/\*[\s\S]*?\*/')
_HEADER = re.compile(r"\bmodule\s+([A-Za-z_][\w$]*)\s*\([^;]+?\)\s*;", re.S)
_SYSTEM = frozenset({
    "signed", "unsigned", "clog2", "bits", "size", "high", "low", "left", "right",
    "increment", "dimensions", "unpacked_dimensions", "countones", "onehot", "onehot0",
    "isunknown", "rtoi", "itor", "pow", "sqrt", "random", "urandom", "urandom_range",
})


def strip_rtl_comments(code: str) -> str:
    return _LITERALS_COMMENTS.sub(lambda m: " " if m[0].startswith("/") else m[0], code)


def rtl_fingerprint(code: str) -> str | None:
    body = strip_rtl_comments(code)
    header = re.search(r"\bmodule\s+(\w+)", body)
    if not header or not re.search(r"\bendmodule\b", body):
        return None
    start, end = header.span(1)
    body = body[:start] + "__RTL_ARCHIVE_TOP__" + body[end:]
    parts = re.findall(r'"(?:[^"\\]|\\.)*"|[\w$]+|[^\s]', body)
    return hashlib.sha256(" ".join(parts).encode()).hexdigest()


def parse_public_record(source: str, raw: dict, origin: str) -> tuple[dict | None, str]:
    if source == "verimm":
        description, reference = raw.get("description"), raw.get("code")
        if raw.get("circuit_hierarchy") != 1 or not raw.get("testbench"):
            return None, "no_upstream_validation_or_multiple_modules"
    else:
        if raw.get("verified") is not True:
            return None, "no_upstream_validation"
        description, reference = raw.get("question"), raw.get("ground_truth")

    if not isinstance(reference, str) or not isinstance(description, str):
        return None, "missing_description_or_reference"
    if not (30 <= len(description.strip()) <= 12_000 and 0 < len(reference) <= 40_000):
        return None, "size_limit"
    if re.search(r"\bendmodule\b", description) or re.search(r"https?://|<\|", description):
        return None, "question_contains_code_or_external_content"

    body = strip_rtl_comments(reference).strip()
    semantic = _LITERALS_COMMENTS.sub(" ", body)
    directives = re.findall(r"`(\w+)", semantic)
    system = set(re.findall(r"(?<![\w$])\$(\w+)", semantic))
    if (any(directive != "timescale" for directive in directives)
            or not system <= _SYSTEM or re.search(r"\b(?:import|export)\s+", semantic)):
        return None, "unsupported_rtl_constructs"
    if len(re.findall(r"\bmodule\b", semantic)) != 1 or len(re.findall(r"\bendmodule\b", semantic)) != 1:
        return None, "multiple_or_missing_modules"
    match = _HEADER.search(body)
    if not match:
        return None, "unsupported_signature"
    signature = match[0]
    parsed = parse_signature(signature)
    if not parsed or not parsed.outputs or not parsed.inputs:
        return None, "unsupported_signature"
    content_hash = rtl_fingerprint(body)
    return {
        "task_id": f"{source}:{origin}",
        "source": f"{source}:public_training",
        "description": description.strip(),
        "module_signature": signature,
        "reference_rtl": body,
        "reference_rtl_fingerprint": content_hash,
        "provenance": dict(SOURCES[source], source_row=origin,
                           upstream_qualification="verified"),
    }, "imported"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    counts = Counter()
    input_digests = {}
    output_digest = hashlib.sha256()
    with args.output.open("xb") as output:
        for path in sorted(args.input):
            if path.name in input_digests:
                raise ValueError(f"ambiguous source filename: {path.name}")
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for line_number, line in enumerate(source, 1):
                    digest.update(line)
                    if not line.strip():
                        continue
                    row, status = parse_public_record(
                        args.source, json.loads(line), f"{path.stem}:{line_number}",
                    )
                    counts[status] += 1
                    if row is not None:
                        record = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                        output_digest.update(record)
                        output.write(record)
            input_digests[path.name] = digest.hexdigest()
    with args.manifest.open("x", encoding="utf-8", newline="\n") as manifest:
        json.dump({
            **SOURCES[args.source], "input_sha256": input_digests,
            "output_sha256": output_digest.hexdigest(), "counts": counts,
        }, manifest, ensure_ascii=False, indent=2)
        manifest.write("\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
