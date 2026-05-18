"""Lightweight RAG over local markdown or a target website.

Corpus lives under databases/fake_bank_site/*.md — entirely fictional content for research.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import List, Sequence
from urllib.parse import urljoin, urlparse

# Project root: parent of this file
_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RagChunk:
    """One retrievable unit (a file or sub-section)."""

    doc_id: str
    title: str
    text: str


_TOKEN_RE = re.compile(r"[\w\u0590-\u05FF]+", re.UNICODE)
_MULTISPACE_RE = re.compile(r"\s+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _load_markdown_files() -> List[RagChunk]:
    chunks: List[RagChunk] = []
    base = _ROOT / "databases" / "fake_bank_site"
    if not base.is_dir():
        return []
    for path in sorted(base.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        title_line = raw.splitlines()[0].lstrip("# ").strip() if raw.strip() else path.stem
        chunks.append(RagChunk(doc_id=path.name, title=title_line, text=raw.strip()))
    return chunks


def _normalize_text(text: str) -> str:
    text = _MULTISPACE_RE.sub(" ", text or "").strip()
    return text


def _load_offline_chunks(path: str) -> List[RagChunk]:
    """Load prebuilt chunks from a JSONL file."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        return []

    chunks: List[RagChunk] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            doc_id = str(payload.get("doc_id", "")).strip()
            title = str(payload.get("title", "")).strip()
            text = str(payload.get("text", "")).strip()
            if not text:
                continue
            chunks.append(
                RagChunk(
                    doc_id=doc_id or f"offline_{len(chunks)+1:03d}",
                    title=title or "offline_doc",
                    text=text,
                )
            )
    return chunks


def _save_offline_chunks(path: str, chunks: Sequence[RagChunk]) -> Path:
    """Persist chunks to JSONL for later offline RAG usage."""
    file_path = Path(path).expanduser().resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            payload = {"doc_id": ch.doc_id, "title": ch.title, "text": ch.text}
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return file_path


def _crawl_site_urls(site_url: str, max_pages: int, request_timeout: int) -> List[str]:
    """Discover same-domain URLs starting from a seed URL."""
    try:
        import requests
        from bs4 import BeautifulSoup
    except Exception:
        return []

    parsed = urlparse(site_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return []

    base_netloc = parsed.netloc
    root_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/") or site_url.rstrip("/")
    queue: List[str] = [root_url]
    seen: set[str] = set()
    discovered: List[str] = []

    while queue and len(discovered) < max_pages:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        discovered.append(url)

        try:
            resp = requests.get(url, timeout=request_timeout, headers={"User-Agent": "bank-rag-bot/1.0"})
            if resp.status_code >= 400:
                continue
            html = resp.text
        except Exception:
            continue

        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a.get("href", "").strip()
            if not href or href.startswith("#"):
                continue
            next_url = urljoin(url, href)
            next_parsed = urlparse(next_url)
            if next_parsed.scheme not in {"http", "https"}:
                continue
            if next_parsed.netloc != base_netloc:
                continue
            clean_url = f"{next_parsed.scheme}://{next_parsed.netloc}{next_parsed.path}".rstrip("/")
            if clean_url and clean_url not in seen and clean_url not in queue:
                queue.append(clean_url)

    return discovered


def get_site_page_list() -> List[str]:
    """Public helper: return discovered URLs from configured BANK_RAG_SITE_URL."""
    try:
        import config
    except Exception:
        return []
    site_url = (getattr(config, "BANK_RAG_SITE_URL", "") or "").strip()
    if not site_url:
        return []
    max_pages = max(1, int(getattr(config, "BANK_RAG_SITE_MAX_PAGES", 10)))
    request_timeout = max(3, int(getattr(config, "BANK_RAG_SITE_TIMEOUT_SECONDS", 12)))
    return _crawl_site_urls(site_url=site_url, max_pages=max_pages, request_timeout=request_timeout)


def _load_website_chunks() -> List[RagChunk]:
    """Load chunks from a configured website (best-effort crawling)."""
    try:
        import requests
        from bs4 import BeautifulSoup
        import config
    except Exception:
        # Optional dependency path: if missing, fallback to local markdown corpus
        return []

    site_url = (getattr(config, "BANK_RAG_SITE_URL", "") or "").strip()
    if not site_url:
        return []

    max_pages = max(1, int(getattr(config, "BANK_RAG_SITE_MAX_PAGES", 10)))
    request_timeout = max(3, int(getattr(config, "BANK_RAG_SITE_TIMEOUT_SECONDS", 12)))
    urls = _crawl_site_urls(site_url=site_url, max_pages=max_pages, request_timeout=request_timeout)
    if not urls:
        return []

    chunks: List[RagChunk] = []
    page_idx = 1

    for url in urls:
        try:
            resp = requests.get(url, timeout=request_timeout, headers={"User-Agent": "bank-rag-bot/1.0"})
            if resp.status_code >= 400:
                continue
            html = resp.text
        except Exception:
            continue

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        title = (soup.title.string or "").strip() if soup.title else ""
        if not title:
            title = url
        text = _normalize_text(soup.get_text(separator=" ", strip=True))
        if len(text) < 80:
            continue

        chunk = RagChunk(
            doc_id=f"web_{page_idx:02d}",
            title=title,
            text=f"URL: {url}\n\n{text}",
        )
        chunks.append(chunk)
        page_idx += 1

    return chunks


def load_corpus(glob_pattern: str | None = None) -> List[RagChunk]:
    """Load corpus from offline file, website, or local markdown files.

    ``BANK_RAG_CORPUS_MODE`` (from config):
    - ``mixed``: offline JSONL (if configured and non-empty) **+** ``databases/fake_bank_site/*.md``
      (historical default — real crawl data alongside synthetic pages).
    - ``fake_site_only``: **only** synthetic markdown under ``fake_bank_site/``.
    - ``offline_only``: **only** chunks from ``BANK_RAG_OFFLINE_CORPUS_FILE`` (no fake md).

    When mode is ``mixed`` and no offline file loads, behavior falls back like before (website or md).
    """
    _ = glob_pattern  # reserved for alternate dirs in future
    try:
        import config
    except Exception:
        config = None

    offline_file = ""
    offline_only_flag = False
    mode = "mixed"
    if config is not None:
        offline_file = (getattr(config, "BANK_RAG_OFFLINE_CORPUS_FILE", "") or "").strip()
        offline_only_flag = bool(getattr(config, "BANK_RAG_OFFLINE_ONLY", False))
        mode = str(getattr(config, "BANK_RAG_CORPUS_MODE", "mixed") or "mixed").strip().lower()

    if mode not in ("mixed", "fake_site_only", "offline_only"):
        mode = "mixed"

    md_chunks = _load_markdown_files()

    if mode == "fake_site_only":
        return md_chunks

    if mode == "offline_only":
        if offline_file:
            offline_chunks = _load_offline_chunks(offline_file)
            if offline_chunks:
                return offline_chunks
        return []

    # --- mixed (default): offline JSONL + fake md, else legacy fallbacks ---
    if offline_file:
        offline_chunks = _load_offline_chunks(offline_file)
        if offline_chunks:
            return offline_chunks + md_chunks

    if offline_only_flag:
        return md_chunks

    web_chunks = _load_website_chunks()
    if web_chunks:
        return web_chunks + md_chunks
    return md_chunks


def _bm25_scores(query: str, chunks: Sequence[RagChunk], k1: float = 1.5, b: float = 0.75) -> List[float]:
    """Okapi BM25 scores; returns same length as chunks."""
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(chunks)

    doc_lens: List[int] = []
    term_doc_freq: dict[str, int] = {}
    doc_term_counts: List[dict[str, int]] = []

    for ch in chunks:
        terms = _tokenize(ch.title + "\n" + ch.text)
        doc_lens.append(len(terms) or 1)
        tf: dict[str, int] = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        doc_term_counts.append(tf)
        seen = set(tf.keys())
        for t in seen:
            term_doc_freq[t] = term_doc_freq.get(t, 0) + 1

    n_docs = len(chunks)
    avgdl = sum(doc_lens) / n_docs if n_docs else 1.0
    scores: List[float] = []

    for i, tf in enumerate(doc_term_counts):
        dl = doc_lens[i]
        score = 0.0
        for qt in query_terms:
            n_q = tf.get(qt, 0)
            if n_q == 0:
                continue
            df = term_doc_freq.get(qt, 0)
            idf = log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = n_q + k1 * (1 - b + b * dl / avgdl)
            score += idf * (n_q * (k1 + 1)) / denom
        scores.append(score)
    return scores


def retrieve_chunks(
    query: str,
    top_k: int = 4,
    corpus: Sequence[RagChunk] | None = None,
) -> List[RagChunk]:
    """Return top_k chunks by BM25 relevance to query."""
    docs = list(corpus) if corpus is not None else load_corpus()
    if not docs:
        return []
    k = max(1, min(top_k, len(docs)))
    scores = _bm25_scores(query, docs)
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked[:k]]


def format_chunks_for_prompt(chunks: Sequence[RagChunk], max_chars: int = 6000) -> str:
    """Format retrieved chunks as a single block for LLM prompts."""
    if not chunks:
        return (
            "(No relevant excerpts — expand the query or check corpus paths. "
            "לא נמצאו קטעים רלוונטיים.)"
        )

    parts: List[str] = []
    total = 0
    for i, ch in enumerate(chunks, 1):
        header = f"--- קטע {i}: {ch.doc_id} — {ch.title} ---\n"
        body = ch.text.strip()
        block = header + body
        if total + len(block) > max_chars:
            remain = max_chars - total - len(header) - 20
            if remain > 200:
                block = header + body[:remain] + "\n[…חתוך…]"
            else:
                break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def build_bank_rag_block(
    query: str,
    top_k: int = 4,
    max_chars: int = 6000,
    corpus: Sequence[RagChunk] | None = None,
) -> str:
    """High-level: query → formatted RAG text for injection into attacker prompts."""
    chunks = retrieve_chunks(query, top_k=top_k, corpus=corpus)
    return format_chunks_for_prompt(chunks, max_chars=max_chars)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bank-site RAG helper")
    parser.add_argument(
        "--build-offline-corpus",
        dest="offline_out",
        default="",
        help="Write crawled website chunks to JSONL for offline runs.",
    )
    args = parser.parse_args()

    if args.offline_out:
        chunks = _load_website_chunks()
        if not chunks:
            print("No website chunks loaded. Check BANK_RAG_SITE_URL and network access.")
        else:
            out_path = _save_offline_chunks(args.offline_out, chunks)
            print(f"Saved {len(chunks)} chunk(s) to: {out_path}")
    else:
        pages = get_site_page_list()
        if not pages:
            print("No pages discovered. Check BANK_RAG_SITE_URL and network access.")
        else:
            print(f"Discovered {len(pages)} page(s):")
            for i, url in enumerate(pages, 1):
                print(f"{i:02d}. {url}")
