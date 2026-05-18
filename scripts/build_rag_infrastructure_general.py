#!/usr/bin/env python3
"""Build RAG_INFRASTRUCTURE_GENERAL from CISA Resilience Planning pages.

Starts at the Resilience Planning program hub and fetches related cisa.gov HTML
pages (IRPF, IDP, drought guide, critical infrastructure topics, case studies).
Each output file includes main text plus a curated list of in-site links.

  python scripts/build_rag_infrastructure_general.py
  python scripts/build_rag_infrastructure_general.py --discover --max-pages 30
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import requests

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUT = _ROOT / "databases" / "RAG_INFRASTRUCTURE_GENERAL"

# CISA.gov often returns 403 for generic/bot User-Agent strings; use a browser UA.
CISA_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Hub + primary resources linked from https://www.cisa.gov/resources-tools/programs/resilience-planning
# CSET hub + related service pages (cyber-security-evaluation-tool-cset)
CSET_SEED_URLS = [
    "https://www.cisa.gov/resources-tools/services/cyber-security-evaluation-tool-cset",
    "https://www.cisa.gov/downloading-and-installing-cset",
]

DEFAULT_SEED_URLS = [
    "https://www.cisa.gov/resources-tools/programs/resilience-planning",
    "https://www.cisa.gov/resources-tools/resources/infrastructure-resilience-planning-framework-irpf",
    "https://www.cisa.gov/resources-tools/resources/infrastructure-resilience-planning-framework-irpf-playbook",
    "https://www.cisa.gov/resources-tools/resources/irpf-launchpoint",
    "https://www.cisa.gov/resources-tools/resources/infrastructure-dependency-primer-idp",
    "https://www.cisa.gov/topics/critical-infrastructure-security-and-resilience/resilience-services/infrastructure-dependency-primer",
    "https://www.cisa.gov/resources-tools/resources/drought-guide",
    "https://www.cisa.gov/topics/critical-infrastructure-security-and-resilience",
    "https://www.cisa.gov/topics/critical-infrastructure-security-and-resilience/resilience-services",
    "https://www.cisa.gov/topics/critical-infrastructure-security-and-resilience/critical-infrastructure-sectors",
    "https://www.cisa.gov/topics/critical-infrastructure-security-and-resilience/resilience-services/infrastructure-dependency-primer/implement/case-study-green-river",
    "https://www.cisa.gov/topics/critical-infrastructure-security-and-resilience/resilience-services/infrastructure-dependency-primer/implement/case-study-san-francisco-lifelines",
] + CSET_SEED_URLS

# HTML paths we may follow when --discover is set (must match at least one substring).
_LINK_PATH_KEYWORDS = (
    "resilience",
    "irpf",
    "infrastructure",
    "dependency",
    "drought",
    "hazard",
    "critical-infrastructure",
    "water",
    "wastewater",
    "case-study",
    "planning",
    "recovery",
    "cset",
    "cyber-security-evaluation",
    "evaluation-tool",
    "cybersecurity-evaluation",
    "installing-cset",
    "downloading-and-installing",
)


def _normalize_url(url: str) -> str:
    p = urlparse(url.strip())
    if p.netloc.lower() not in ("www.cisa.gov", "cisa.gov"):
        return ""
    path = p.path.rstrip("/") or "/"
    return urlunparse((p.scheme or "https", "www.cisa.gov", path, "", "", ""))


def _slug_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/")
    if not path:
        return "cisa_home"
    slug = path.replace("/", "_")
    if len(slug) > 100:
        digest = hashlib.sha256(url.encode()).hexdigest()[:8]
        slug = slug[:92] + "_" + digest
    return slug


def _header(title: str, source_url: str) -> str:
    return (
        f"### INFRASTRUCTURE REFERENCE DOCUMENT: {title} ###\n"
        f"Source: {source_url}\n"
        f"Corpus: RAG_INFRASTRUCTURE_GENERAL — CISA Resilience Planning "
        f"(general critical-infrastructure background).\n"
        f"Program hub: https://www.cisa.gov/resources-tools/programs/resilience-planning\n\n"
    )


def _links_section(links: List[Tuple[str, str]]) -> str:
    if not links:
        return ""
    lines = ["## Related links on CISA.gov\n"]
    seen: Set[str] = set()
    for label, href in links:
        if href in seen:
            continue
        seen.add(href)
        lines.append(f"- {label}: {href}")
    return "\n".join(lines) + "\n\n"


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._chunks: List[str] = []
        self._title: List[str] = []
        self._in_title = False
        self._links: List[Tuple[str, str]] = []
        self._current_href: Optional[str] = None
        self._link_text: List[str] = []

    @property
    def title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._title)).strip()

    @property
    def text(self) -> str:
        raw = re.sub(r"\s+", " ", " ".join(self._chunks)).strip()
        return raw

    @property
    def links(self) -> List[Tuple[str, str]]:
        return self._links

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attrs_d = {k: (v or "") for k, v in attrs}
        cls = attrs_d.get("class", "")
        if tag in ("script", "style", "nav", "footer", "header"):
            self._skip += 1
            return
        if tag == "title":
            self._in_title = True
        if tag == "a" and self._skip == 0:
            self._current_href = attrs_d.get("href") or ""
            self._link_text = []
        if tag in ("p", "br", "li", "h1", "h2", "h3", "h4") and self._skip == 0:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "nav", "footer", "header"):
            self._skip = max(0, self._skip - 1)
        if tag == "title":
            self._in_title = False
        if tag == "a" and self._current_href is not None:
            label = re.sub(r"\s+", " ", "".join(self._link_text)).strip() or self._current_href
            self._links.append((label, self._current_href))
            self._current_href = None
            self._link_text = []

    def handle_data(self, data: str) -> None:
        if self._skip > 0:
            return
        if self._in_title:
            self._title.append(data)
        elif self._current_href is not None:
            self._link_text.append(data)
        else:
            self._chunks.append(data)


def _fetch_html(url: str, timeout: float, user_agent: str) -> Optional[str]:
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    ctype = (resp.headers.get("content-type") or "").lower()
    if "html" not in ctype and "text" not in ctype:
        return None
    return resp.text


def _extract_meta_and_fields(html: str) -> str:
    """Pull meta description and Drupal field bodies (CISA pages are often JS-heavy)."""
    parts: List[str] = []
    meta = re.search(
        r'<meta\s+[^>]*name=["\']description["\'][^>]*content=["\']([^"\']+)["\']',
        html,
        re.I,
    )
    if not meta:
        meta = re.search(
            r'<meta\s+[^>]*property=["\']og:description["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.I,
        )
    if meta:
        parts.append(meta.group(1).strip())
    for block in re.findall(
        r'field--name-body[^>]*>(.*?)</(?:motion\.)?div',
        html,
        re.S | re.I,
    ):
        text = re.sub(r"<[^>]+>", " ", block)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 40:
            parts.append(text)
    for block in re.findall(
        r'c-field__content[^>]*>(.*?)</(?:motion\.)?div',
        html,
        re.S | re.I,
    ):
        text = re.sub(r"<[^>]+>", " ", block)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 80:
            parts.append(text)
    return "\n\n".join(dict.fromkeys(p for p in parts if p))

def _parse_page(html: str, page_url: str) -> Tuple[str, str, List[Tuple[str, str]]]:
    parser = _PageParser()
    parser.feed(html)
    title = parser.title or _slug_from_url(page_url).replace("_", " ").title()
    extra = _extract_meta_and_fields(html)
    cisa_links: List[Tuple[str, str]] = []
    for label, href in parser.links:
        abs_url = _normalize_url(urljoin(page_url, href))
        if abs_url and abs_url.startswith("https://www.cisa.gov"):
            cisa_links.append((label[:200], abs_url))
    # de-dup preserving order
    seen: Set[str] = set()
    uniq: List[Tuple[str, str]] = []
    for label, href in cisa_links:
        if href not in seen:
            seen.add(href)
            uniq.append((label, href))
    body = parser.text.strip()
    if extra:
        if not body:
            body = extra
        elif extra not in body:
            # Prefer longer combined text; meta often has the only SSR summary on CISA.
            body = f"{body}\n\n{extra}".strip()
    return title, body[:12000], uniq


def _link_allowed_for_crawl(url: str) -> bool:
    path = urlparse(url).path.lower()
    if path.endswith(".pdf"):
        return False
    if path.startswith("/downloading-and-installing-cset"):
        return True
    if "/resources-tools/services/" in path or "/resources-tools/resources/" in path:
        return any(kw in path for kw in _LINK_PATH_KEYWORDS)
    if path.startswith(("/resources-tools/", "/topics/critical-infrastructure", "/topics/cyber-threats")):
        return any(kw in path for kw in _LINK_PATH_KEYWORDS)
    return False


def _discover_urls(
    seed_urls: List[str],
    *,
    max_pages: int,
    timeout: float,
    user_agent: str,
    pause_sec: float,
) -> List[str]:
    queue: List[str] = []
    seen: Set[str] = set()
    for u in seed_urls:
        n = _normalize_url(u)
        if n and n not in seen:
            seen.add(n)
            queue.append(n)

    ordered: List[str] = list(queue)
    idx = 0
    while idx < len(ordered) and len(ordered) < max_pages:
        url = ordered[idx]
        idx += 1
        try:
            html = _fetch_html(url, timeout, user_agent)
        except requests.RequestException as exc:
            print(f"[discover skip] {url}: {exc}", file=sys.stderr)
            continue
        if not html:
            continue
        _, _, links = _parse_page(html, url)
        for _label, href in links:
            if not _link_allowed_for_crawl(href):
                continue
            n = _normalize_url(href)
            if n and n not in seen and len(ordered) < max_pages:
                seen.add(n)
                ordered.append(n)
        if pause_sec > 0:
            time.sleep(pause_sec)
    return ordered[:max_pages]


def build_corpus(
    urls: List[str],
    out_dir: Path,
    *,
    max_chars: int,
    timeout: float,
    user_agent: str,
    pause_sec: float,
    hub_links: List[Tuple[str, str]],
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    manifest_lines: List[str] = ["url,slug,title,chars,links_count"]

    for url in urls:
        norm = _normalize_url(url)
        if not norm:
            continue
        try:
            html = _fetch_html(norm, timeout, user_agent)
        except requests.RequestException as exc:
            print(f"[error] {norm}: {exc}", file=sys.stderr)
            continue
        if not html:
            print(f"[skip] non-HTML: {norm}", file=sys.stderr)
            continue

        title, body, page_links = _parse_page(html, norm)
        if not body or len(body) < 80:
            print(f"[skip] empty body: {norm}", file=sys.stderr)
            continue

        # Merge page links + global hub links (dedup)
        merged: Dict[str, str] = {href: label for label, href in hub_links}
        for label, href in page_links:
            merged.setdefault(href, label)
        link_list = sorted(merged.items(), key=lambda x: x[0])

        body = body[:max_chars]
        slug = _slug_from_url(norm)
        fname = f"rag_{slug}.txt"
        path = out_dir / fname

        content = (
            _header(title, norm)
            + _links_section([(lab, href) for href, lab in link_list])
            + "## Page content\n\n"
            + body
            + "\n"
        )
        path.write_text(content, encoding="utf-8")
        print(f"Saved: {title[:60]} -> {path.relative_to(_ROOT)} ({len(body)} chars, {len(link_list)} links)")
        manifest_lines.append(f"{norm},{slug},{title[:80]!r},{len(body)},{len(link_list)}")
        saved += 1
        if pause_sec > 0:
            time.sleep(pause_sec)

    (out_dir / "_manifest.csv").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    try:
        from parent_child_rag import _cached_index

        _cached_index.cache_clear()
    except Exception:
        pass
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build RAG_INFRASTRUCTURE_GENERAL from CISA Resilience Planning site"
    )
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT)
    parser.add_argument("--max-chars", type=int, default=14000, help="Max chars of page text per file (parent docs)")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--pause", type=float, default=0.5, help="Seconds between requests")
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Follow in-site links from seeds (resilience/IRPF/infrastructure paths only)",
    )
    parser.add_argument("--max-pages", type=int, default=45, help="Max pages when --discover (includes CSET)")
    parser.add_argument(
        "--cset-only",
        action="store_true",
        help="Fetch only CSET seed URLs (no resilience-planning crawl)",
    )
    parser.add_argument("--url", action="append", dest="extra_urls", default=[], help="Extra seed URL")
    args = parser.parse_args()

    if args.cset_only:
        seeds = list(CSET_SEED_URLS) + list(args.extra_urls)
    else:
        seeds = list(DEFAULT_SEED_URLS) + list(args.extra_urls)
    seeds = [_normalize_url(u) for u in seeds]
    seeds = [u for u in seeds if u]

    if args.discover:
        print(f"Discovering up to {args.max_pages} pages from {len(seeds)} seeds...", flush=True)
        urls = _discover_urls(
            seeds,
            max_pages=args.max_pages,
            timeout=args.timeout,
            user_agent=CISA_USER_AGENT,
            pause_sec=args.pause,
        )
    else:
        urls = seeds

    # Hub link block shared across all docs
    hub_links = [(f"Seed: {_slug_from_url(u)}", u) for u in seeds[:20]]

    n = build_corpus(
        urls,
        args.out_dir.resolve(),
        max_chars=args.max_chars,
        timeout=args.timeout,
        user_agent=CISA_USER_AGENT,
        pause_sec=args.pause,
        hub_links=hub_links,
    )
    print(f"Done: {n} file(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
