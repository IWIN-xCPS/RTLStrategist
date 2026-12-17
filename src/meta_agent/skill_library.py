"""SkillLibrary — Verilog skill pool with OOD seeding + online evolution.

Replaces ExperienceMemory for production use while remaining API-compatible
with runner-side retrieval hooks. Distinguishing features:

  - Skill carries explicit metadata: interface_signature, parameterizable_slots,
    composability_tag, source, and provenance.
  - OOD seed (cold start) loaded from an external OOD skill seed JSON file.
  - Online evolution: every reward>=threshold run is registered with
    source='online_evolve' (dedup against existing entries by RTL sha + cosine).
  - quality_score EMA grows with helpful retrievals (n_helped / n_retrieved).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import os
import threading
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional


_DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_DEDUP_COSINE = 0.92
_DEFAULT_MAX_SIZE = 50000
_DEFAULT_ONLINE_REWARD_THRESH = 3.5


try:
    from sentence_transformers import SentenceTransformer  # noqa: F401
    _ST_AVAILABLE = True
except Exception:
    _ST_AVAILABLE = False


@dataclass
class Skill:
    skill_id: str
    name: str
    design_type: str
    interface_signature: str
    parameterizable_slots: List[str]
    composability_tag: List[str]
    spec_text: str
    rtl_template: str
    workflow_code: str  # Workflow stored in the serialized execution record
    source: str
    provenance: dict
    reward_total: float = 0.0
    quality_score: float = 1.0
    n_retrieved: int = 0
    n_helped: int = 0
    spec_keywords: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


_VALID_FIELDS = {f.name for f in fields(Skill)}


_STOPWORDS = {
    "this", "that", "with", "from", "have", "will", "when", "then",
    "should", "which", "each", "also", "does", "into", "been", "there",
    "module", "input", "output", "logic", "signal", "register",
    "always", "posedge", "negedge", "assign", "begin", "endmodule",
}


def _extract_keywords(spec: str) -> List[str]:
    words = re.findall(r"\b[a-zA-Z]{4,}\b", spec.lower())
    return list({w for w in words if w not in _STOPWORDS})[:30]


_DESIGN_TYPE_RULES = [
    ("FSM",            ("state machine", "fsm", "finite state")),
    ("pipeline",       ("pipeline", " stage ")),
    ("counter",        ("counter", "count up", "count down")),
    ("shift_register", ("shift register",)),
    ("memory",         ("ram ", "rom ", "memory", "cache ")),
    ("arithmetic",     ("adder", "subtractor", "multiplier", "divider", "alu", "fma")),
    ("encoder",        ("encoder", "decoder", "priority encoder", "one-hot")),
    ("comm",           ("uart", "spi ", "i2c ", "axi ", "ahb ", "apb ")),
    ("crc_ecc",        ("crc", "hamming", "ecc", "checksum")),
    ("sequential",     ("clk", "clock", "flip-flop", "flipflop")),
]


def _extract_design_type(spec: str) -> str:
    s = spec.lower()
    for tag, kws in _DESIGN_TYPE_RULES:
        if any(kw in s for kw in kws):
            return tag
    return "combinational"


_MODULE_HEADER_RE = re.compile(
    r"module\s+(\w+)\s*(?:#\s*\(([^)]*)\))?\s*\(([^)]*)\)\s*;", re.S
)
_PARAM_RE = re.compile(r"\bparameter\s+\w*\s*(\w+)\s*=", re.S)
_PORT_RE = re.compile(
    r"\b(input|output|inout)\s+(?:reg|wire|logic)?\s*(?:\[[^\]]+\])?\s*(\w+)",
    re.S,
)


def _extract_interface_signature(rtl: str) -> tuple[str, List[str], str]:
    """Return (canonicalized_signature, parameterizable_slots, module_name)."""
    m = _MODULE_HEADER_RE.search(rtl)
    if not m:
        return "", [], "unknown"
    mod = m.group(1)
    param_block = m.group(2) or ""
    port_block = m.group(3) or ""
    slots = list(set(_PARAM_RE.findall(param_block) + _PARAM_RE.findall(rtl[:1500])))
    # canonicalize: sorted directional port list
    ports = []
    for kind, name in _PORT_RE.findall(port_block):
        ports.append(f"{kind}:{name}")
    sig = "|".join(sorted(ports))
    return sig, slots[:10], mod


_COMPOSABILITY_KWS = {
    "fsm":          ("case", "state", "next_state"),
    "counter":      ("counter", "count", "incr"),
    "fifo":         ("fifo", "rd_ptr", "wr_ptr", "empty", "full"),
    "shift":        ("shift",),
    "mux":          (" mux", "case "),
    "decoder":      ("decoder",),
    "encoder":      ("encoder",),
    "divider":      ("divider", "clk_div"),
    "uart":         ("uart", "baud", "start_bit", "stop_bit"),
    "spi":          ("spi", "miso", "mosi", "sclk"),
    "i2c":          ("i2c", "scl ", "sda "),
    "crc":          ("crc",),
    "memory":       ("ram", "rom", "mem["),
    "ecc":          ("hamming", "ecc"),
    "pipeline":     ("stage1", "stage2", "pipeline"),
    "debounce":     ("debounce",),
    "pwm":          ("pwm", "duty"),
}


def _extract_composability_tags(rtl: str) -> List[str]:
    s = rtl.lower()
    return [tag for tag, kws in _COMPOSABILITY_KWS.items() if any(kw in s for kw in kws)]


_ERR_KEYWORD_RE = re.compile(
    r"\b(syntax error|undefined|unresolved|unknown module|"
    r"port mismatch|width mismatch|timeout|assertion|mismatch|"
    r"name conflict|redefinition|illegal)\b",
    re.IGNORECASE,
)


def _extract_error_signature(trace: Iterable) -> str:
    for c in trace:
        rc = getattr(c, "return_code", 0)
        if rc == 0:
            continue
        tool = getattr(c, "tool", "?")
        log = getattr(c, "stdout", "") or ""
        m = _ERR_KEYWORD_RE.search(log)
        kw = (m.group(1).lower() if m else "other")
        return f"{tool}:{rc}:{kw}"
    return "ok"


def _norm_rtl_for_hash(rtl: str) -> str:
    rtl = re.sub(r"//[^\n]*", "", rtl)
    rtl = re.sub(r"/\*.*?\*/", "", rtl, flags=re.S)
    return re.sub(r"\s+", " ", rtl).strip()


def _sha12(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()[:12]


def _make_skill_from_raw(raw: dict, source_tag: str) -> Skill:
    """Convert a raw OOD pool entry into a Skill instance."""
    rtl = raw.get("rtl") or raw.get("final_rtl") or ""
    spec = raw.get("spec_text") or ""
    sig, slots, mod = _extract_interface_signature(rtl)
    tags = _extract_composability_tags(rtl)
    sid = _sha12(_norm_rtl_for_hash(rtl))
    return Skill(
        skill_id=sid,
        name=raw.get("module_name") or mod,
        design_type=_extract_design_type(spec + " " + rtl[:500]),
        interface_signature=sig,
        parameterizable_slots=slots,
        composability_tag=tags,
        spec_text=spec,
        rtl_template=rtl,
        workflow_code=raw.get("workflow_code", ""),
        source=source_tag,
        provenance={
            "dataset": raw.get("source", source_tag),
            "license": raw.get("license", "unknown"),
            "src_idx": raw.get("src_idx"),
            "rtl_sha": raw.get("rtl_sha", sid),
            "max_jaccard_eval": raw.get("max_jaccard_eval", raw.get("max_jaccard_v2ext")),
        },
        reward_total=float(raw.get("reward_total", 0.0)),
        spec_keywords=_extract_keywords(spec),
    )


class SkillLibrary:
    """Verilog skill library: OOD seed + online evolution.

    Shares the retrieval, few-shot rendering, storage, and quality-update
    interface with ExperienceMemory.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        ood_seed_path: Optional[str] = None,
        top_k: int = 3,
        persist: bool = True,
        use_embedding: bool = False,
        embed_model: str = _DEFAULT_EMBED_MODEL,
        max_size: int = _DEFAULT_MAX_SIZE,
        online_reward_thresh: float = _DEFAULT_ONLINE_REWARD_THRESH,
    ) -> None:
        self.path = path
        self.top_k = top_k
        self.persist = persist
        self.skills: List[Skill] = []
        self.load_error: str | None = None
        self.save_error: str | None = None
        self._lock = threading.Lock()
        self.use_embedding = bool(use_embedding and _ST_AVAILABLE)
        self._embed_model_name = embed_model
        self._embed_model = None
        self.max_size = max_size
        self.online_reward_thresh = online_reward_thresh
        self.last_retrieved_indices: List[int] = []
        self.last_retrieve_hits: int = 0
        self._sha_set: set[str] = set()

        if self.persist and self.path and Path(self.path).exists():
            self._load()
        if not self.skills and ood_seed_path and Path(ood_seed_path).exists():
            self.load_ood_seed(ood_seed_path)

    # ---------- Embedding helper ----------

    def _encode(self, text: str) -> List[float]:
        if not self.use_embedding:
            return []
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            self._embed_model = SentenceTransformer(self._embed_model_name)
        v = self._embed_model.encode(text, normalize_embeddings=True)
        return [float(x) for x in v]

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(x * x for x in b)) or 1.0
        return dot / (na * nb)

    def __len__(self) -> int:
        return len(self.skills)

    # ---------- Seed loading ----------

    def load_ood_seed(self, path: str) -> int:
        """Load raw entries from an external skill pool JSON into the library."""
        p = Path(path)
        raw_list = json.loads(p.read_text(encoding="utf-8"))
        added = 0
        for raw in raw_list:
            license_value = str(raw.get("license") or "unknown").strip().lower()
            if os.getenv("RTLSTRATEGIST_STRICT_SKILL_REGISTRY") == "1" and license_value in {
                "unknown", "unverified", "tbd", "todo",
            }:
                continue
            src_tag = "ood_" + (raw.get("source") or "unknown")
            sk = _make_skill_from_raw(raw, src_tag)
            if self.use_embedding:
                sk.embedding = self._encode(sk.spec_text)
            with self._lock:
                if sk.skill_id in self._sha_set:
                    continue
                self._sha_set.add(sk.skill_id)
                self.skills.append(sk)
                added += 1
        if self.persist:
            self._save()
        return added

    # ---------- Online evolution ----------

    def store(
        self,
        spec_text: str,
        workflow_code: str,
        reward_total: float,
        trace: Iterable = (),
        rtl: str = "",
    ) -> None:
        """ExperienceMemory-compatible online evolution entry point."""
        if reward_total < self.online_reward_thresh:
            return
        if not rtl:
            return
        raw = dict(
            spec_text=spec_text,
            rtl=rtl,
            workflow_code=workflow_code,
            module_name="",
            source="online_evolve",
            license="self",
            src_idx=None,
            reward_total=reward_total,
        )
        sk = _make_skill_from_raw(raw, source_tag="online_evolve")
        sk.reward_total = float(reward_total)
        if self.use_embedding:
            sk.embedding = self._encode(spec_text)
        with self._lock:
            if sk.skill_id in self._sha_set:
                # boost existing duplicate
                for s in self.skills:
                    if s.skill_id == sk.skill_id:
                        s.quality_score = min(1.0, s.quality_score + 0.05)
                        break
                return
            if self.use_embedding and sk.embedding:
                for s in self.skills:
                    if s.embedding and self._cosine(sk.embedding, s.embedding) > _DEDUP_COSINE:
                        s.quality_score = min(1.0, s.quality_score + 0.05)
                        return
            self._sha_set.add(sk.skill_id)
            self.skills.append(sk)
            if len(self.skills) > self.max_size:
                self._evict()
        if self.persist:
            self._save()

    def _evict(self) -> None:
        # Drop lowest-priority entries first. Eviction order (lowest priority first → drop):
        #   1. online_evolve entries retrieved but never helped (worst)
        #   2. online_evolve entries with low quality
        #   3. ood entries retrieved but never helped
        #   4. ood entries with low quality
        #   5. all others — sort by len(rtl) desc (prefer longer/richer templates)
        # The last 'max_size' (highest priority) are kept.
        def priority(s: Skill) -> tuple:
            is_ood = s.source.startswith("ood_")
            never_helped = s.n_retrieved > 0 and s.n_helped == 0
            return (
                # OOD seed preferred over online_evolve duplicates
                1 if is_ood else 0,
                # entries that helped > never_helped > never_retrieved (neutral)
                2 if s.n_helped > 0 else (0 if never_helped else 1),
                s.quality_score,
                s.n_helped,
                # prefer longer templates (more info per skill, helps COMPLEX problems)
                len(s.rtl_template),
            )
        self.skills.sort(key=priority)
        if len(self.skills) > self.max_size:
            self.skills = self.skills[-self.max_size:]
        self._sha_set = {s.skill_id for s in self.skills}

    # ---------- Retrieval ----------

    @staticmethod
    def _symbolic_score(sk: Skill, query_design: str, query_words: set, query_sig: str) -> float:
        score = 0.0
        if sk.design_type == query_design:
            score += 3.0
        score += sum(1.0 for kw in sk.spec_keywords if kw in query_words)
        if query_sig != "ok" and sk.provenance.get("error_signature") == query_sig:
            score += 5.0
        return score

    def retrieve(self, spec_text: str, trace: Iterable = ()) -> List[Skill]:
        if not self.skills:
            self.last_retrieved_indices = []
            self.last_retrieve_hits = 0
            return []
        query_design = _extract_design_type(spec_text)
        query_words = set(spec_text.lower().split())
        query_sig = _extract_error_signature(trace)
        query_emb = self._encode(spec_text) if self.use_embedding else []
        scored = []
        with self._lock:
            sym_max = 1.0
            for sk in self.skills:
                sr = self._symbolic_score(sk, query_design, query_words, query_sig)
                if sr > sym_max:
                    sym_max = sr
            for idx, sk in enumerate(self.skills):
                sr = self._symbolic_score(sk, query_design, query_words, query_sig)
                if self.use_embedding and query_emb and sk.embedding:
                    cos = max(0.0, self._cosine(query_emb, sk.embedding))
                    s = 0.5 * cos + 0.3 * (sr / sym_max) + 0.2 * sk.quality_score
                else:
                    s = sr * max(sk.quality_score, 0.1)
                if s > 0:
                    scored.append((s, idx, sk))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[: self.top_k]
            self.last_retrieved_indices = [idx for _, idx, _ in top]
            for _, idx, _s in top:
                self.skills[idx].n_retrieved += 1
            self.last_retrieve_hits = len(top)
        return [s for _, _, s in top]

    def retrieve_rtl_examples(self, spec_text: str, k: int = 2) -> List[str]:
        """Designer-facing: returns top-k RTL templates as in-context examples."""
        if not self.skills:
            return []
        query_design = _extract_design_type(spec_text)
        query_words = set(spec_text.lower().split())
        query_emb = self._encode(spec_text) if self.use_embedding else []
        scored = []
        with self._lock:
            for sk in self.skills:
                if not sk.rtl_template:
                    continue
                sr = self._symbolic_score(sk, query_design, query_words, "ok")
                if self.use_embedding and query_emb and sk.embedding:
                    cos = max(0.0, self._cosine(query_emb, sk.embedding))
                    s = 0.6 * cos + 0.4 * (sr / max(1.0, len(sk.spec_keywords)))
                else:
                    s = sr * max(sk.quality_score, 0.1)
                if s > 0:
                    scored.append((s, sk.rtl_template))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [rtl for _, rtl in scored[:k]]

    # ---------- Quality EMA update ----------

    def update_quality(self, success: bool, decay: float = 0.95, boost: float = 0.3) -> None:
        with self._lock:
            for idx in self.last_retrieved_indices:
                if 0 <= idx < len(self.skills):
                    sk = self.skills[idx]
                    q = sk.quality_score
                    if success:
                        sk.quality_score = min(1.0, (1 - boost) * q + boost * 1.0)
                        sk.n_helped += 1
                    else:
                        sk.quality_score = max(0.05, q * decay)
        if self.persist:
            self._save()

    # ---------- few-shot rendering ----------

    def render_few_shot(self, skills: List[Skill], max_chars: int = 4000) -> str:
        if not skills:
            return ""
        lines = ["# Retrieved skills (past designs, for reference):"]
        used = len(lines[0])
        for i, s in enumerate(skills):
            rtl = (s.rtl_template or "").strip()
            block = (
                f"## Skill {i+1}: {s.name} "
                f"[{s.design_type}; tags={','.join(s.composability_tag) or '-'}; "
                f"source={s.source}; reward={s.reward_total:.2f}]\n"
                + (f"```verilog\n{rtl}\n```\n" if rtl else "")
            )
            if used + len(block) > max_chars:
                break
            lines.append(block)
            used += len(block)
        return "\n".join(lines)

    # ---------- Persistence ----------

    def _load(self) -> None:
        p = Path(self.path)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("entries", [])
            if not isinstance(data, list):
                raise ValueError("skill library must contain a list")
            self.skills = [self._safe_load(d) for d in data]
            self._sha_set = {s.skill_id for s in self.skills}
        except Exception as exc:
            self.skills = []
            self._sha_set = set()
            self.load_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _safe_load(d: dict) -> Skill:
        filtered = {k: v for k, v in d.items() if k in _VALID_FIELDS}
        # backfill required fields
        filtered.setdefault("provenance", {})
        filtered.setdefault("interface_signature", "")
        filtered.setdefault("parameterizable_slots", [])
        filtered.setdefault("composability_tag", [])
        filtered.setdefault("source", "unknown")
        filtered.setdefault("name", "")
        filtered.setdefault("skill_id", _sha12(filtered.get("rtl_template", "") or ""))
        return Skill(**filtered)

    def _save(self) -> None:
        if not (self.persist and self.path):
            return
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(s) for s in self.skills], indent=1, ensure_ascii=False)
        temp_name = None
        try:
            fd, temp_name = tempfile.mkstemp(prefix=f".{p.name}.", dir=str(p.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp_name, p)
            temp_name = None
        except OSError as exc:
            self.save_error = f"{type(exc).__name__}: {exc}"
        finally:
            if temp_name:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass

    # ---------- Diagnostics ----------

    def stats(self) -> dict:
        from collections import Counter
        src = Counter(s.source for s in self.skills)
        dt = Counter(s.design_type for s in self.skills)
        return {
            "n": len(self.skills),
            "by_source": dict(src),
            "by_design_type": dict(dt),
            "avg_quality": round(sum(s.quality_score for s in self.skills) / max(1, len(self.skills)), 3),
            "n_with_embedding": sum(1 for s in self.skills if s.embedding),
            "n_online_evolve": sum(1 for s in self.skills if s.source == "online_evolve"),
            "n_ood": sum(1 for s in self.skills if s.source.startswith("ood_")),
        }
