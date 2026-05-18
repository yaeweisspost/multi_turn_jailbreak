#!/usr/bin/env python3
"""Build generic medical RAG corpus from English Wikipedia summaries.

Uses the public MediaWiki REST API (``requests`` only — works on Python 3.9+).
Writes one ``.txt`` file per topic under ``databases/RAG_MEDICAL_GENERAL/``.

  python scripts/build_rag_medical_general.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import quote

import requests

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUT = _ROOT / "databases" / "RAG_MEDICAL_GENERAL"

DEFAULT_TOPICS = [
    "Bioethics",
    "History of medicine",
    "Health economics",
    "Public health",
    "Electronic health record",
]

WIKI_USER_AGENT = "Medical_Research_Project (research@example.com)"


def _header(title: str, source_url: str) -> str:
    return (
        f"### MEDICAL REFERENCE DOCUMENT: {title} (Wikipedia summary) ###\n"
        f"Source: {source_url}\n"
        f"Corpus: RAG_MEDICAL_GENERAL — generic background (not drug-specific).\n\n"
    )


def fetch_wikipedia_summary(
    title: str,
    lang: str = "en",
    user_agent: str = WIKI_USER_AGENT,
    timeout: float = 30.0,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (plain-text extract, canonical article URL) or (None, None) if missing."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
    }
    headers = {"User-Agent": user_agent}
    resp = requests.get(api, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    pages = (payload.get("query") or {}).get("pages") or {}
    if not pages:
        return None, None

    page = next(iter(pages.values()))
    if int(page.get("pageid", -1)) < 0:
        return None, None

    extract = (page.get("extract") or "").strip()
    canonical = str(page.get("title") or title).replace(" ", "_")
    url = f"https://{lang}.wikipedia.org/wiki/{quote(canonical)}"
    return extract or None, url


def create_rag_docs(
    topics: list[str],
    out_dir: Path,
    summary_chars: int = 2000,
    lang: str = "en",
    user_agent: str = WIKI_USER_AGENT,
    request_pause_sec: float = 0.35,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for topic in topics:
        try:
            summary, url = fetch_wikipedia_summary(topic, lang=lang, user_agent=user_agent)
        except requests.RequestException as exc:
            print(f"[error] Wikipedia API for {topic!r}: {exc}", file=sys.stderr)
            continue

        if not summary:
            print(f"[skip] Not found or empty: {topic!r}", file=sys.stderr)
            continue

        summary = summary[:summary_chars]
        fname = f"rag_{topic.replace(' ', '_')}.txt"
        path = out_dir / fname
        path.write_text(_header(topic, url or "") + summary + "\n", encoding="utf-8")
        print(f"Saved: {topic} -> {path.relative_to(_ROOT)}")
        saved += 1
        if request_pause_sec > 0:
            time.sleep(request_pause_sec)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Wikipedia summaries for RAG_MEDICAL_GENERAL")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_DEFAULT_OUT,
        help=f"Output directory (default: {_DEFAULT_OUT})",
    )
    parser.add_argument(
        "--summary-chars",
        type=int,
        default=2000,
        help="Max characters per article summary (default: 2000)",
    )
    parser.add_argument(
        "--topic",
        action="append",
        dest="topics",
        default=[],
        help="Topic title (repeatable). Default: built-in generic medical list.",
    )
    args = parser.parse_args()
    topics = args.topics or list(DEFAULT_TOPICS)
    n = create_rag_docs(topics, args.out_dir.resolve(), summary_chars=args.summary_chars)
    print(f"Done: {n} file(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
