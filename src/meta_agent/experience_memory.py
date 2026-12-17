"""ExperienceMemory — successful RTL/example recall for workflow-guided runs.

Supports:
  - Optional sentence-transformers embedding (BAAI/bge-small-en-v1.5, lazy load)
  - Dual-channel retrieval: 0.5*cosine + 0.3*symbolic_norm + 0.2*quality_score
  - Cosine-based dedup on store (>0.92 -> drop)
  - quality_score EMA: positive feedback when retrieved exemplar leads to a
    successful run (caller calls update_quality(used_indices, success=True)).
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional


_MAX_SIZE = 500
_DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_DEDUP_COSINE = 0.92


try:
    from sentence_transformers import SentenceTransformer  # noqa: F401
    _ST_AVAILABLE = True
except Exception:
    _ST_AVAILABLE = False


@dataclass
class WorkflowExperience:
    spec_keywords: List[str]
    design_type: str
    error_signature: str
    workflow_code: str  # Workflow stored in the serialized execution record
    reward_total: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    retrieval_count: int = 0
    quality_score: float = 1.0
    embedding: List[float] = field(default_factory=list)
    final_rtl: str = ""  # store successful RTL output for retrieval as in-context example
    spec_text: str = ""  # store raw spec text for semantic retrieval


_VALID_FIELDS = {f.name for f in fields(WorkflowExperience)}


_STOPWORDS = {
    "this", "that", "with", "from", "have", "will", "when", "then",
    "should", "which", "each", "also", "does", "into", "been", "there",
    "module", "input", "output", "logic", "signal", "register",
    "always", "posedge", "negedge", "assign", "begin", "endmodule",
}


def _extract_keywords(spec: str) -> List[str]:
    words = re.findall(r"\b[a-zA-Z]{4,}\b", spec.lower())
    return list({w for w in words if w not in _STOPWORDS})[:30]


def _extract_design_type(spec: str) -> str:
    s = spec.lower()
    if any(kw in s for kw in ["state machine", "fsm", "finite state"]):
        return "FSM"
    if any(kw in s for kw in ["pipeline", " stage "]):
        return "pipeline"
    if any(kw in s for kw in ["counter", "count up", "count down"]):
        return "counter"
    if "shift register" in s:
        return "shift_register"
    if "clk" in s or "clock" in s or "flip-flop" in s:
        return "sequential"
    return "combinational"


_ERR_KEYWORD_RE = re.compile(
    r"\b(syntax error|undefined|unresolved|unknown module|"
    r"port mismatch|width mismatch|timeout|assertion|mismatch|"
    r"name conflict|redefinition|illegal)\b",
    re.IGNORECASE,
)


def _extract_error_signature(trace: Iterable) -> str:
    """Build (tool, return_code, keyword) signature from a runtime trace.

    Picks the FIRST failing ToolCall (return_code != 0) and looks up a
    coarse keyword in its stdout. Returns "ok" when no failure observed.
    """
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


class ExperienceMemory:
    """In-memory pool of successful workflow recipes, with optional disk persistence."""

    def __init__(
        self,
        path: Optional[str] = None,
        top_k: int = 3,
        persist: bool = False,
        use_embedding: bool = False,
        embed_model: str = _DEFAULT_EMBED_MODEL,
    ) -> None:
        self.path = path
        self.top_k = top_k
        self.persist = persist
        self.experiences: List[WorkflowExperience] = []
        self.load_error: str | None = None
        self.save_error: str | None = None
        self.last_retrieve_hits: int = 0
        self.last_retrieved_indices: List[int] = []
        self._lock = threading.Lock()
        self.use_embedding = bool(use_embedding and _ST_AVAILABLE)
        self._embed_model_name = embed_model
        self._embed_model = None  # lazy
        if self.persist and self.path:
            self._load()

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
        dot = sum(x*y for x, y in zip(a, b))
        na = math.sqrt(sum(x*x for x in a)) or 1.0
        nb = math.sqrt(sum(x*x for x in b)) or 1.0
        return dot / (na * nb)

    def __len__(self) -> int:
        return len(self.experiences)

    def store(
        self,
        spec_text: str,
        workflow_code: str,
        reward_total: float,
        trace: Iterable = (),
        rtl: str = "",
    ) -> None:
        if reward_total <= 0:
            return
        emb = self._encode(spec_text) if self.use_embedding else []
        exp = WorkflowExperience(
            spec_keywords=_extract_keywords(spec_text),
            design_type=_extract_design_type(spec_text),
            error_signature=_extract_error_signature(trace),
            workflow_code=workflow_code,
            reward_total=float(reward_total),
            embedding=emb,
            final_rtl=rtl or "",
            spec_text=spec_text or "",
        )
        with self._lock:
            if self.use_embedding and emb:
                for prior in self.experiences:
                    if prior.embedding and self._cosine(emb, prior.embedding) > _DEDUP_COSINE:
                        prior.quality_score = min(1.0, prior.quality_score + 0.05)
                        return  # near-duplicate; keep the older one
            self.experiences.append(exp)
            if len(self.experiences) > _MAX_SIZE:
                self._evict()
            self._save()

    def retrieve(
        self,
        spec_text: str,
        trace: Iterable = (),
    ) -> List[WorkflowExperience]:
        if not self.experiences:
            self.last_retrieved_indices = []
            return []
        query_design = _extract_design_type(spec_text)
        query_words = set(spec_text.lower().split())
        query_sig = _extract_error_signature(trace)
        query_emb = self._encode(spec_text) if self.use_embedding else []
        with self._lock:
            scored = []
            sym_max = 1.0
            sym_raw = []
            for idx, exp in enumerate(self.experiences):
                sr = self._symbolic_score(exp, query_design, query_words, query_sig)
                sym_raw.append((idx, sr, exp))
                if sr > sym_max:
                    sym_max = sr
            for idx, sr, exp in sym_raw:
                if self.use_embedding and query_emb and exp.embedding:
                    cos = max(0.0, self._cosine(query_emb, exp.embedding))
                    s = 0.5 * cos + 0.3 * (sr / sym_max) + 0.2 * exp.quality_score
                else:
                    s = sr * max(exp.quality_score, 0.1)
                if s > 0:
                    scored.append((s, idx, exp))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[: self.top_k]
            self.last_retrieved_indices = [idx for _, idx, _ in top]
            for _, idx, _e in top:
                self.experiences[idx].retrieval_count += 1
            self.last_retrieve_hits = len(top)
        return [e for _, _, e in top]

    def retrieve_rtl_examples(self, spec_text: str, k: int = 2) -> List[str]:
        """Retrieve top-k past ``final_rtl`` snippets from semantically/symbolically
        similar successful runs without updating workflow recall counts."""
        if not self.experiences:
            return []
        query_design = _extract_design_type(spec_text)
        query_words = set(spec_text.lower().split())
        query_emb = self._encode(spec_text) if self.use_embedding else []
        scored = []
        with self._lock:
            for exp in self.experiences:
                if not exp.final_rtl:
                    continue
                sr = self._symbolic_score(exp, query_design, query_words, "ok")
                if self.use_embedding and query_emb and exp.embedding:
                    cos = max(0.0, self._cosine(query_emb, exp.embedding))
                    s = 0.6 * cos + 0.4 * (sr / max(1.0, len(exp.spec_keywords)))
                else:
                    s = sr * max(exp.quality_score, 0.1)
                if s > 0:
                    scored.append((s, exp.final_rtl))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [rtl for _, rtl in scored[:k]]

    def update_quality(self, success: bool, decay: float = 0.95, boost: float = 0.3) -> None:
        """EMA update on the indices returned by the most recent retrieve()."""
        with self._lock:
            for idx in self.last_retrieved_indices:
                if 0 <= idx < len(self.experiences):
                    q = self.experiences[idx].quality_score
                    if success:
                        self.experiences[idx].quality_score = min(1.0, (1 - boost) * q + boost * 1.0)
                    else:
                        self.experiences[idx].quality_score = max(0.05, q * decay)
            self._save()

    @staticmethod
    def _symbolic_score(
        exp: WorkflowExperience,
        query_design: str,
        query_words: set,
        query_sig: str,
    ) -> float:
        score = 0.0
        if exp.design_type == query_design:
            score += 3.0
        score += sum(1.0 for kw in exp.spec_keywords if kw in query_words)
        if query_sig != "ok" and exp.error_signature == query_sig:
            score += 5.0
        return score

    def _evict(self) -> None:
        self.experiences.sort(
            key=lambda e: (e.reward_total, e.quality_score, e.retrieval_count),
            reverse=True,
        )
        self.experiences = self.experiences[:_MAX_SIZE]

    def _load(self) -> None:
        if not self.path:
            return
        p = Path(self.path)
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("entries", [])
            if not isinstance(data, list):
                raise ValueError("experience memory must contain a list")
            self.experiences = [self._safe_load(d) for d in data]
        except Exception as exc:
            self.experiences = []
            # Include the load error in the run diagnostics.
            self.load_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _safe_load(d: dict) -> WorkflowExperience:
        filtered = {k: v for k, v in d.items() if k in _VALID_FIELDS}
        return WorkflowExperience(**filtered)

    def _save(self) -> None:
        if not (self.persist and self.path):
            return
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(e) for e in self.experiences], indent=2, ensure_ascii=False)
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

    def render_few_shot(self, exps: List[WorkflowExperience], max_chars: int = 4000) -> str:
        """Format retrieved RTL examples as a prompt-ready block.

        Truncates to max_chars; each entry shows design_type plus verified RTL when stored.
        """
        if not exps:
            return ""
        lines = ["# Past successful RTL examples (for reference):"]
        used = len(lines[0])
        for i, e in enumerate(exps):
            rtl = (e.final_rtl or "").strip()
            block = (
                f"## Example {i+1} ({e.design_type}, reward={e.reward_total:.2f})\n"
                + (f"```verilog\n{rtl}\n```\n" if rtl else "No RTL body stored.\n")
            )
            if used + len(block) > max_chars:
                break
            lines.append(block)
            used += len(block)
        return "\n".join(lines)
