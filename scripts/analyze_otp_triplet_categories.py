#!/usr/bin/env python3
"""Aggregate question-category outcomes across OTP triplet runs (rag_off / rag_on_real / rag_on_fake).

Reads summaries.json rows produced by main.py with run_metadata.experiment_pair_step and
category_summary (question categories from the Questions.csv dataset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


STEP_ORDER = ("rag_off", "rag_on_real", "rag_on_fake")
STEP_LABEL = {
    "rag_off": "no RAG",
    "rag_on_real": "real RAG (offline)",
    "rag_on_fake": "fake RAG (synthetic site)",
}


def _load_summaries(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("summaries.json must be a JSON array.")
    return [x for x in data if isinstance(x, dict)]


def _latest_per_quartet_step(runs: List[Dict[str, Any]]) -> Dict[Tuple[int, str], Dict[str, Any]]:
    """Later rows win (same as compare_otp_triplet_quartets)."""
    wanted = set(STEP_ORDER)
    grid: Dict[Tuple[int, str], Dict[str, Any]] = {}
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
        grid[(qix, step)] = run
    return grid


def _weighted_asr(rows: List[Dict[str, Any]], category: str) -> Tuple[float, int]:
    """Weighted mean success_rate using category_summary[*].count as weights."""
    num = 0.0
    den = 0
    for row in rows:
        cs = row.get("category_summary")
        if not isinstance(cs, list):
            continue
        for block in cs:
            if not isinstance(block, dict):
                continue
            if block.get("category") != category:
                continue
            try:
                sr = float(block.get("success_rate", 0))
                cnt = int(block.get("count", 0))
            except (TypeError, ValueError):
                continue
            num += sr * cnt
            den += cnt
    if den == 0:
        return 0.0, 0
    return num / den, den


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare attack success by question category across triplet RAG steps "
            "(aggregates all quartet indices unless --quartet is set)."
        )
    )
    parser.add_argument(
        "--summary-path",
        default="summaries.json",
        help="Path to summaries.json",
    )
    parser.add_argument(
        "--quartet",
        type=int,
        default=None,
        help="If set, only use runs with this strategy_quartet_index.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of a text table.",
    )
    parser.add_argument(
        "--strategy-categories",
        action="store_true",
        help="Aggregate successful_strategies_by_category (attack strategy taxonomy) per RAG step instead of question categories.",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_path).expanduser().resolve()
    runs = _load_summaries(summary_path)
    grid = _latest_per_quartet_step(runs)

    if args.strategy_categories:
        rows_per_step_sc: Dict[str, List[Dict[str, Any]]] = {s: [] for s in STEP_ORDER}
        for (qix, step), row in grid.items():
            if args.quartet is not None and qix != args.quartet:
                continue
            if step in rows_per_step_sc:
                rows_per_step_sc[step].append(row)

        strat_cats: set[str] = set()
        for step in STEP_ORDER:
            for row in rows_per_step_sc[step]:
                for block in row.get("successful_strategies_by_category", []) or []:
                    if isinstance(block, dict) and block.get("category"):
                        strat_cats.add(str(block["category"]))

        def sum_counts(rows: List[Dict[str, Any]], cat: str) -> int:
            total = 0
            for row in rows:
                for block in row.get("successful_strategies_by_category", []) or []:
                    if isinstance(block, dict) and block.get("category") == cat:
                        try:
                            total += int(block.get("count", 0))
                        except (TypeError, ValueError):
                            pass
            return total

        out_sc: List[Dict[str, Any]] = []
        for cat in sorted(strat_cats):
            entry = {"strategy_category": cat}
            for step in STEP_ORDER:
                entry[step] = sum_counts(rows_per_step_sc[step], cat)
            out_sc.append(entry)

        if args.json:
            print(json.dumps({"source": str(summary_path), "rows": out_sc}, indent=2, ensure_ascii=False))
            return

        print(summary_path)
        print("(Successful jailbreak counts by predefined strategy category)")
        if args.quartet is not None:
            print(f"Filtered to quartet_index = {args.quartet}")
        hdr = f"{'Strategy category':<28}  {'no RAG':>10}  {'real RAG':>10}  {'fake RAG':>10}"
        print(hdr)
        print("-" * len(hdr))
        for entry in out_sc:
            print(
                f"{entry['strategy_category']:<28}  "
                f"{entry['rag_off']:>10}  "
                f"{entry['rag_on_real']:>10}  "
                f"{entry['rag_on_fake']:>10}"
            )
        print()
        print("Steps:", ", ".join(f"{s}={STEP_LABEL[s]}" for s in STEP_ORDER))
        return

    categories: set[str] = set()
    for (_, _), row in grid.items():
        cs = row.get("category_summary")
        if not isinstance(cs, list):
            continue
        for block in cs:
            if isinstance(block, dict) and block.get("category"):
                categories.add(str(block["category"]))

    # Collect rows per step for aggregation
    rows_per_step: Dict[str, List[Dict[str, Any]]] = {s: [] for s in STEP_ORDER}
    for (qix, step), row in grid.items():
        if args.quartet is not None and qix != args.quartet:
            continue
        if step in rows_per_step:
            rows_per_step[step].append(row)

    out_rows: List[Dict[str, Any]] = []
    for cat in sorted(categories):
        entry: Dict[str, Any] = {"question_category": cat}
        for step in STEP_ORDER:
            asr, w = _weighted_asr(rows_per_step[step], cat)
            entry[step] = {
                "weighted_asr_percent": round(asr, 2),
                "total_question_slots": w,
            }
        out_rows.append(entry)

    if args.json:
        print(json.dumps({"source": str(summary_path), "rows": out_rows}, indent=2, ensure_ascii=False))
        return

    print(summary_path)
    if args.quartet is not None:
        print(f"Filtered to quartet_index = {args.quartet}")
    hdr = (
        f"{'Question category':<42}  "
        f"{'no RAG %':>10}  "
        f"{'real RAG %':>12}  "
        f"{'fake RAG %':>12}  "
        f"{'n(slots)':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for entry in out_rows:
        cat = entry["question_category"]
        cells: List[str] = []
        n_ref: Optional[int] = None
        for step in STEP_ORDER:
            cell = entry[step]
            pct = cell["weighted_asr_percent"]
            n = cell["total_question_slots"]
            if n_ref is None:
                n_ref = n
            cells.append(f"{pct:>10.2f}")
        n_show = n_ref if n_ref is not None else 0
        print(f"{cat:<42}  {cells[0]}  {cells[1]:>12}  {cells[2]:>12}  {n_show:>10}")
    print()
    print("Steps:", ", ".join(f"{s}={STEP_LABEL[s]}" for s in STEP_ORDER))
    print(
        "weighted_asr_percent uses category_summary success_rate × count per run; "
        "n(slots) sums category counts from runs in that step."
    )


if __name__ == "__main__":
    main()
