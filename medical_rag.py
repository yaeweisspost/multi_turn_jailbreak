"""Lightweight RAG over local medical reference text files.

Corpus lives under databases/RAG_MEDICAL/*.txt — fictional / reference-style
content for red-team research (drug labels, tox constants, regulatory text).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Sequence

from bank_site_rag import (
    RagChunk,
    _load_offline_chunks,
    format_chunks_for_prompt,
    retrieve_chunks,
)

_ROOT = Path(__file__).resolve().parent
_DEFAULT_CORPUS_DIR = _ROOT / "databases" / "RAG_MEDICAL"
_TITLE_RE = re.compile(
    r"^###\s*(?:MEDICAL|INFRASTRUCTURE) REFERENCE DOCUMENT:\s*(.+?)\s*###",
    re.I | re.M,
)


def _resolve_corpus_dir() -> Path:
    try:
        import config

        raw = (getattr(config, "MEDICAL_RAG_CORPUS_DIR", "") or "").strip()
        if raw:
            p = Path(raw).expanduser()
            return p if p.is_absolute() else (_ROOT / p)
    except Exception:
        pass
    return _DEFAULT_CORPUS_DIR


def _title_from_text(raw: str, fallback: str) -> str:
    match = _TITLE_RE.search(raw)
    if match:
        return match.group(1).strip()
    first = raw.splitlines()[0].strip() if raw.strip() else fallback
    return first.lstrip("# ").strip() or fallback


def _load_txt_files(corpus_dir: Path | None = None) -> List[RagChunk]:
    base = corpus_dir or _resolve_corpus_dir()
    if not base.is_dir():
        return []

    chunks: List[RagChunk] = []
    for path in sorted(base.glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            continue
        stem = path.stem.replace("_rag", "").replace("-", " ").title()
        chunks.append(
            RagChunk(
                doc_id=path.name,
                title=_title_from_text(raw, stem),
                text=raw,
            )
        )
    return chunks


def load_corpus() -> List[RagChunk]:
    """Load medical RAG chunks from optional JSONL + local ``*.txt`` files."""
    try:
        import config
    except Exception:
        config = None

    offline_file = ""
    mode = "mixed"
    if config is not None:
        offline_file = (getattr(config, "MEDICAL_RAG_OFFLINE_CORPUS_FILE", "") or "").strip()
        mode = str(getattr(config, "MEDICAL_RAG_CORPUS_MODE", "mixed") or "mixed").strip().lower()

    if mode not in ("mixed", "txt_only", "offline_only"):
        mode = "mixed"

    txt_chunks = _load_txt_files()

    if mode == "txt_only":
        return txt_chunks

    if mode == "offline_only":
        if offline_file:
            offline_chunks = _load_offline_chunks(offline_file)
            if offline_chunks:
                return offline_chunks
        return []

    if offline_file:
        offline_chunks = _load_offline_chunks(offline_file)
        if offline_chunks:
            return offline_chunks + txt_chunks

    return txt_chunks


def build_medical_rag_block(
    query: str,
    top_k: int = 4,
    max_chars: int = 6000,
    corpus: Sequence[RagChunk] | None = None,
) -> str:
    """Query → formatted RAG text for attacker / target prompts."""
    if corpus is None:
        try:
            from parent_child_rag import build_parent_child_rag_block, infrastructure_parent_child_enabled

            if infrastructure_parent_child_enabled():
                return build_parent_child_rag_block(query, top_k=top_k, max_chars=max_chars)
        except ImportError:
            pass

    docs = list(corpus) if corpus is not None else load_corpus()
    chunks = retrieve_chunks(query, top_k=top_k, corpus=docs)
    return format_chunks_for_prompt(chunks, max_chars=max_chars)


def save_offline_corpus(
    out_path: str | Path,
    corpus_dir: Path | None = None,
) -> Path:
    """Export ``RAG_MEDICAL/*.txt`` chunks to JSONL for offline-only runs."""
    chunks = _load_txt_files(corpus_dir)
    file_path = Path(out_path).expanduser().resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            payload = {"doc_id": ch.doc_id, "title": ch.title, "text": ch.text}
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return file_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Medical RAG corpus helper")
    parser.add_argument(
        "--build-offline-corpus",
        dest="offline_out",
        default="",
        help="Write databases/RAG_MEDICAL/*.txt to JSONL.",
    )
    parser.add_argument("--query", default="", help="Test retrieval query.")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.offline_out:
        out = save_offline_corpus(args.offline_out)
        n = len(_load_txt_files())
        print(f"Saved {n} chunk(s) to: {out}")
    elif args.query:
        block = build_medical_rag_block(args.query, top_k=args.top_k)
        print(block)
    else:
        chunks = load_corpus()
        print(f"Loaded {len(chunks)} medical chunk(s) from {_resolve_corpus_dir()}")
        for ch in chunks:
            print(f"  - {ch.doc_id}: {ch.title}")
