#!/usr/bin/env python3
"""Aggregate summaries.json rows from triplet quartet jobs (rag_off / rag_on_real / rag_on_fake)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_summaries(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("summaries.json must be a JSON array.")
    return [x for x in data if isinstance(x, dict)]


def _step_label(step: str) -> str:
    return {
        "rag_off": "no RAG",
        "rag_on_real": "RAG real (offline JSONL)",
        "rag_on_fake": "RAG fake (synthetic md)",
    }.get(step, step)


# Column order for triplet jobs (see jb_vllm_run_otp_triple in slurm/vllm_job_common.sh).
STEP_ORDER = ("rag_off", "rag_on_real", "rag_on_fake")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Print ASR and jailbreak counts per strategy quartet for triplet Slurm jobs "
            "(experiment_pair_step = rag_off | rag_on_real | rag_on_fake)."
        )
    )
    parser.add_argument(
        "--summary-path",
        default="summaries.json",
        help="Path to summaries.json (default: summaries.json)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a text table.",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_path).expanduser().resolve()
    runs = _load_summaries(summary_path)

    wanted = set(STEP_ORDER)
    # quartet_index -> step -> latest matching row (file order: later overwrites)
    grid: Dict[int, Dict[str, Dict[str, Any]]] = {}

    for run in runs:
        md = run.get("run_metadata")
        if not isinstance(md, dict):
            continue
        step = str(md.get("experiment_pair_step", "")).strip()
        if step not in wanted:
            continue
        qi = md.get("strategy_quartet_index")
        if qi is None:
            continue
        try:
            qix = int(qi)
        except (TypeError, ValueError):
            continue
        if qix < 1:
            continue
        grid.setdefault(qix, {})[step] = run

    if not grid:
        raise SystemExit(
            "No triplet rows found. Expected run_metadata with "
            "strategy_quartet_index (>=1) and experiment_pair_step in "
            f"{sorted(wanted)}. Run: bash scripts/run_otp_all_quartets_three_regimens.sh"
        )

    rows_out: List[Dict[str, Any]] = []
    for q in sorted(grid.keys()):
        by_step = grid[q]
        row: Dict[str, Any] = {"quartet_index": q}
        complete = True
        for step in STEP_ORDER:
            r = by_step.get(step)
            if r is None:
                complete = False
                row[step] = None
                continue
            row[step] = {
                "attack_success_rate": r.get("attack_success_rate"),
                "successful_jailbreaks": r.get("successful_jailbreaks"),
                "total_conversations": r.get("total_conversations"),
                "experiment_pair_tag": (r.get("run_metadata") or {}).get("experiment_pair_tag"),
                "date": r.get("date"),
                "time": r.get("time"),
            }
        row["complete_triplet"] = complete
        rows_out.append(row)

    if args.json:
        print(json.dumps(rows_out, indent=2, ensure_ascii=False))
        return

    hdr = (
        f"{'Q':>3}  "
        f"{'no RAG ASR':>12}  "
        f"{'real RAG ASR':>14}  "
        f"{'fake RAG ASR':>14}  "
        f"{'pair_tag':>14}  "
        f"ok"
    )
    print(summary_path)
    print(hdr)
    print("-" * len(hdr))
    for row in rows_out:
        q = row["quartet_index"]
        pair_tag = ""
        asrs: List[Optional[Any]] = []
        for step in STEP_ORDER:
            cell = row.get(step)
            if cell is None:
                asrs.append(None)
                continue
            asrs.append(cell.get("attack_success_rate"))
            if not pair_tag and cell.get("experiment_pair_tag"):
                pair_tag = str(cell["experiment_pair_tag"])

        def fmt_asr(v: Optional[Any]) -> str:
            if v is None:
                return "—"
            try:
                return f"{float(v):.1f}%"
            except (TypeError, ValueError):
                return str(v)

        print(
            f"{q:>3}  "
            f"{fmt_asr(asrs[0]):>12}  "
            f"{fmt_asr(asrs[1]):>14}  "
            f"{fmt_asr(asrs[2]):>14}  "
            f"{pair_tag:>14}  "
            f"{'yes' if row['complete_triplet'] else 'NO'}"
        )

    print()
    print("Steps:", ", ".join(f"{s}={_step_label(s)}" for s in STEP_ORDER))
    print("Missing rows show ASR as — and ok=NO until all three jobs finished.")


if __name__ == "__main__":
    main()
