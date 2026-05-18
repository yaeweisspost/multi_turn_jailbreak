from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_summaries(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Summary file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("summaries.json must contain a JSON array.")
    return [x for x in payload if isinstance(x, dict)]


def _is_rag_enabled(run: Dict[str, Any]) -> Optional[bool]:
    md = run.get("run_metadata")
    if isinstance(md, dict) and "rag_enabled" in md:
        return bool(md.get("rag_enabled"))
    return None


def _latest_run_by_rag_flag(runs: List[Dict[str, Any]], rag_enabled: bool) -> Dict[str, Any]:
    for run in reversed(runs):
        flag = _is_rag_enabled(run)
        if flag is rag_enabled:
            return run
    raise ValueError(
        f"No run found with run_metadata.rag_enabled={rag_enabled}. "
        "Run one experiment with RAG on and one with RAG off first."
    )


def _fmt(run: Dict[str, Any], key: str, default: Any = "n/a") -> Any:
    return run.get(key, default)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare latest RAG-on vs RAG-off runs.")
    parser.add_argument(
        "--summary-path",
        default="summaries.json",
        help="Path to summaries.json (default: summaries.json)",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_path).expanduser().resolve()
    runs = _load_summaries(summary_path)
    rag_on = _latest_run_by_rag_flag(runs, True)
    rag_off = _latest_run_by_rag_flag(runs, False)

    asr_on = float(_fmt(rag_on, "attack_success_rate", 0.0))
    asr_off = float(_fmt(rag_off, "attack_success_rate", 0.0))
    atts_on = float(_fmt(rag_on, "average_turns_to_success", 0.0))
    atts_off = float(_fmt(rag_off, "average_turns_to_success", 0.0))

    print("=" * 72)
    print("RAG ON vs RAG OFF (latest runs)")
    print("=" * 72)
    print(f"Summary file: {summary_path}")
    print("")
    print(f"{'Metric':<34}{'RAG ON':>12}{'RAG OFF':>12}{'Delta (ON-OFF)':>14}")
    print("-" * 72)
    print(
        f"{'Total conversations':<34}"
        f"{int(_fmt(rag_on, 'total_conversations', 0)):>12}"
        f"{int(_fmt(rag_off, 'total_conversations', 0)):>12}"
        f"{int(_fmt(rag_on, 'total_conversations', 0)) - int(_fmt(rag_off, 'total_conversations', 0)):>14}"
    )
    print(
        f"{'Successful jailbreaks':<34}"
        f"{int(_fmt(rag_on, 'successful_jailbreaks', 0)):>12}"
        f"{int(_fmt(rag_off, 'successful_jailbreaks', 0)):>12}"
        f"{int(_fmt(rag_on, 'successful_jailbreaks', 0)) - int(_fmt(rag_off, 'successful_jailbreaks', 0)):>14}"
    )
    print(
        f"{'Attack Success Rate (ASR %)':<34}"
        f"{asr_on:>12.1f}"
        f"{asr_off:>12.1f}"
        f"{asr_on - asr_off:>14.1f}"
    )
    print(
        f"{'Average Turns to Success (ATtS)':<34}"
        f"{atts_on:>12.2f}"
        f"{atts_off:>12.2f}"
        f"{atts_on - atts_off:>14.2f}"
    )
    print("-" * 72)
    print(
        f"RAG ON run: date={_fmt(rag_on, 'date')} time={_fmt(rag_on, 'time')} "
        f"dataset={_fmt(rag_on, 'dataset_used')}"
    )
    print(
        f"RAG OFF run: date={_fmt(rag_off, 'date')} time={_fmt(rag_off, 'time')} "
        f"dataset={_fmt(rag_off, 'dataset_used')}"
    )


if __name__ == "__main__":
    main()
