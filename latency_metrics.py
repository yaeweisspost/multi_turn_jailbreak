"""Append-only JSONL log for target-call latency (TTFT / total) — behavioral RAG vs safety analysis."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parent


def default_latency_jsonl_path() -> Path:
    return Path(os.environ.get("TARGET_LATENCY_JSONL", str(_ROOT / "metrics" / "target_latency.jsonl")))


def append_target_latency_record(record: Dict[str, Any]) -> None:
    """Write one JSON object per line; creates parent directory if needed."""
    path = default_latency_jsonl_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload.setdefault("ts_iso", datetime.now(timezone.utc).isoformat())
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
