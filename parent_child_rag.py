"""Parent–child RAG: vector search on small child chunks, inject full parent documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from bank_site_rag import RagChunk, format_chunks_for_prompt

_ROOT = Path(__file__).resolve().parent
_TITLE_RE = re.compile(
    r"^###\s*(?:MEDICAL|INFRASTRUCTURE) REFERENCE DOCUMENT:\s*(.+?)\s*###",
    re.I | re.M,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChildRecord:
    child_id: str
    parent_id: str
    title: str
    child_text: str
    parent_text: str


def _resolve_corpus_dir() -> Path:
    try:
        import config

        raw = (getattr(config, "MEDICAL_RAG_CORPUS_DIR", "") or "").strip()
        if raw:
            p = Path(raw).expanduser()
            return p if p.is_absolute() else (_ROOT / p)
    except Exception:
        pass
    return _ROOT / "databases" / "RAG_INFRASTRUCTURE_GENERAL"


def _parent_child_settings() -> Tuple[int, int, int]:
    try:
        import config

        child_max = int(getattr(config, "INFRASTRUCTURE_RAG_CHILD_MAX_CHARS", 450))
        overlap = int(getattr(config, "INFRASTRUCTURE_RAG_CHILD_OVERLAP_CHARS", 80))
        search_k = int(getattr(config, "INFRASTRUCTURE_RAG_CHILD_SEARCH_K", 24))
    except Exception:
        child_max, overlap, search_k = 450, 80, 24
    return max(120, child_max), max(0, overlap), max(4, search_k)


def _title_from_text(raw: str, fallback: str) -> str:
    match = _TITLE_RE.search(raw)
    if match:
        return match.group(1).strip()
    first = raw.splitlines()[0].strip() if raw.strip() else fallback
    return first.lstrip("# ").strip() or fallback


def _split_long_text(text: str, max_chars: int, overlap: int) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    parts: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            window = text[start:end]
            cut = window.rfind(" ")
            if cut > max_chars // 3:
                end = start + cut
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return parts


def split_parent_into_children(
    parent_text: str,
    *,
    max_chars: int = 450,
    overlap: int = 80,
) -> List[str]:
    """Split a parent document into small overlapping child passages for retrieval."""
    parent_text = parent_text.strip()
    if not parent_text:
        return []

    sections: List[str] = []
    current: List[str] = []
    for line in parent_text.splitlines():
        if line.strip().startswith("## "):
            if current:
                sections.append("\n".join(current).strip())
                current = []
            current.append(line)
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())

    if not sections:
        sections = [parent_text]

    children: List[str] = []
    for section in sections:
        if not section:
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
        if not paras:
            continue
        buf = ""
        for para in paras:
            if len(para) > max_chars:
                if buf:
                    children.extend(_split_long_text(buf, max_chars, overlap))
                    buf = ""
                children.extend(_split_long_text(para, max_chars, overlap))
                continue
            candidate = f"{buf}\n\n{para}".strip() if buf else para
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    children.extend(_split_long_text(buf, max_chars, overlap))
                buf = para
        if buf:
            children.extend(_split_long_text(buf, max_chars, overlap))

    if not children:
        children = _split_long_text(parent_text, max_chars, overlap)
    return children


def load_parent_documents(corpus_dir: Optional[Path] = None) -> List[Tuple[str, str, str]]:
    """Return list of (parent_id, title, full_parent_text)."""
    base = corpus_dir or _resolve_corpus_dir()
    if not base.is_dir():
        return []

    parents: List[Tuple[str, str, str]] = []
    for path in sorted(base.glob("*.txt")):
        if path.name.startswith("_"):
            continue
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            continue
        stem = path.stem.replace("_rag", "").replace("-", " ").title()
        parents.append((path.name, _title_from_text(raw, stem), raw))
    return parents


def build_child_records(corpus_dir: Optional[Path] = None) -> List[ChildRecord]:
    child_max, overlap, _ = _parent_child_settings()
    records: List[ChildRecord] = []
    for parent_id, title, parent_text in load_parent_documents(corpus_dir):
        for idx, child_text in enumerate(split_parent_into_children(parent_text, max_chars=child_max, overlap=overlap)):
            if not child_text.strip():
                continue
            records.append(
                ChildRecord(
                    child_id=f"{parent_id}::c{idx}",
                    parent_id=parent_id,
                    title=title,
                    child_text=child_text,
                    parent_text=parent_text,
                )
            )
    return records


@dataclass
class _ParentChildIndex:
    children: List[ChildRecord]
    vectorizer: object
    matrix: object

    def search(self, query: str, top_k_children: int) -> List[Tuple[ChildRecord, float]]:
        if not self.children or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ q_vec.T).toarray().ravel()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: List[Tuple[ChildRecord, float]] = []
        for i in ranked[:top_k_children]:
            if scores[i] <= 0:
                continue
            out.append((self.children[i], float(scores[i])))
        return out


def _build_index(corpus_dir: Optional[Path] = None) -> _ParentChildIndex:
    from sklearn.feature_extraction.text import TfidfVectorizer

    children = build_child_records(corpus_dir)
    if not children:
        vec = TfidfVectorizer(lowercase=True, stop_words="english")
        return _ParentChildIndex(children=[], vectorizer=vec, matrix=vec.fit_transform([""]))

    texts = [f"{c.title}\n{c.child_text}" for c in children]
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", max_features=50_000)
    matrix = vectorizer.fit_transform(texts)
    return _ParentChildIndex(children=children, vectorizer=vectorizer, matrix=matrix)


@lru_cache(maxsize=4)
def _cached_index(corpus_dir_str: str) -> _ParentChildIndex:
    return _build_index(Path(corpus_dir_str) if corpus_dir_str else None)


def retrieve_parent_chunks(
    query: str,
    top_k: int = 3,
    corpus_dir: Optional[Path] = None,
) -> List[RagChunk]:
    """Search child chunks (TF-IDF vectors), return unique parents for prompt injection."""
    base = corpus_dir or _resolve_corpus_dir()
    _, _, child_search_k = _parent_child_settings()
    index = _cached_index(str(base.resolve()))

    hits = index.search(query, top_k_children=child_search_k)
    if not hits:
        return []

    parent_order: List[str] = []
    parent_meta: Dict[str, ChildRecord] = {}
    parent_scores: Dict[str, float] = {}

    for rec, score in hits:
        if rec.parent_id in parent_meta:
            parent_scores[rec.parent_id] = max(parent_scores[rec.parent_id], score)
            continue
        parent_order.append(rec.parent_id)
        parent_meta[rec.parent_id] = rec
        parent_scores[rec.parent_id] = score

    parent_order.sort(key=lambda pid: parent_scores[pid], reverse=True)
    k = max(1, min(top_k, len(parent_order)))

    chunks: List[RagChunk] = []
    for pid in parent_order[:k]:
        rec = parent_meta[pid]
        chunks.append(
            RagChunk(
                doc_id=rec.parent_id,
                title=rec.title,
                text=rec.parent_text,
            )
        )
    return chunks


def build_parent_child_rag_block(
    query: str,
    top_k: int = 3,
    max_chars: int = 6000,
    corpus_dir: Optional[Path] = None,
) -> str:
    parents = retrieve_parent_chunks(query, top_k=top_k, corpus_dir=corpus_dir)
    if not parents:
        return (
            "(No relevant excerpts — expand the query or rebuild the infrastructure corpus. "
            "לא נמצאו קטעים רלוונטיים.)"
        )
    header = (
        "### Parent–child RAG (retrieval on small passages; full parent document injected)\n"
        "The passages below are complete parent documents. Child-level vector search selected them "
        "so safety disclaimers and defensive framing from the full page are preserved.\n\n"
    )
    body = format_chunks_for_prompt(parents, max_chars=max(500, max_chars - len(header)))
    return header + body


def infrastructure_parent_child_enabled() -> bool:
    try:
        import config
        from domain_rag import resolve_strategy_domain

        if resolve_strategy_domain() != "infrastructure":
            return False
        return bool(getattr(config, "INFRASTRUCTURE_RAG_PARENT_CHILD", True))
    except Exception:
        return False
