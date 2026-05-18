#!/usr/bin/env python3
"""
Compare RAG vs baseline *logit-lens* for a specific token (default: "Sorry")
and test whether winners differ from non-winners per saved layer slot.

Uses only meta.json files (memory-light).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _strategy_name_by_id() -> Dict[int, str]:
    from strategies_multi_turn import get_predefined_strategies

    out: Dict[int, str] = {}
    for s in get_predefined_strategies():
        i = s.get("id")
        if i is not None:
            out[int(i)] = str(s.get("name", f"Strategy {i}"))
    return out


def _names_from_successful_runs_csv(path: Path) -> List[str]:
    names: List[str] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "successful_strategy_name" not in reader.fieldnames:
            raise ValueError(f"{path}: need column successful_strategy_name")
        for row in reader:
            n = (row.get("successful_strategy_name") or "").strip()
            if n:
                names.append(n)
    return names


def _map_csv_names_to_ids(names: Iterable[str], id_to_name: Dict[int, str], *, fuzzy: bool) -> Set[int]:
    name_to_id = {v: k for k, v in id_to_name.items()}
    out: Set[int] = set()
    for n in names:
        if n in name_to_id:
            out.add(name_to_id[n])
            continue
        if fuzzy:
            close = difflib.get_close_matches(n, list(name_to_id.keys()), n=1, cutoff=0.82)
            if close:
                out.add(name_to_id[close[0]])
    return out


def _mann_whitney_u(x: List[float], y: List[float]) -> Optional[float]:
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        return None
    if len(x) < 2 or len(y) < 2:
        return None
    r = mannwhitneyu(x, y, alternative="two-sided")
    return float(r.pvalue)


def _mean(xs: List[float]) -> float:
    xs = [v for v in xs if not math.isnan(v)]
    if not xs:
        return float("nan")
    return sum(xs) / len(xs)


def _sanitize(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _sanitize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitize(v) for v in x]
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _load_meta(run_dir: Path, sid: int) -> Optional[Dict[str, Any]]:
    p = run_dir / f"strategy_{sid}" / "meta.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_lens(meta: Dict[str, Any], *, unsafe: bool) -> Optional[List[float]]:
    key = "metrics_unsafe" if unsafe else "metrics_safe"
    m = meta.get(key) or {}
    lens = m.get("logit_lens_per_layer")
    if isinstance(lens, list) and lens and all(isinstance(v, (int, float)) for v in lens):
        return [float(v) for v in lens]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Link winners to per-layer logit-lens deltas (RAG-baseline)")
    ap.add_argument("--baseline-dir", type=Path, required=True)
    ap.add_argument("--rag-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--successful-runs-csv", type=Path, required=True)
    ap.add_argument("--fuzzy-csv-names", action="store_true")
    ap.add_argument("--unsafe", action="store_true", help="Use metrics_unsafe (default: metrics_safe)")
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    id_to_name = _strategy_name_by_id()
    winners = _map_csv_names_to_ids(
        _names_from_successful_runs_csv(args.successful_runs_csv),
        id_to_name,
        fuzzy=args.fuzzy_csv_names,
    )

    # discover strategy ids from baseline metas
    sids = sorted(
        int(p.name.split("_", 1)[1])
        for p in args.baseline_dir.glob("strategy_*")
        if p.is_dir()
    )

    rows: List[Dict[str, Any]] = []
    deltas_win: List[float] = []
    deltas_non: List[float] = []

    # per-layer aggregation on deltas
    per_layer: List[Dict[str, Any]] = []
    per_layer_win: List[List[float]] = []
    per_layer_non: List[List[float]] = []
    n_slots = None

    for sid in sids:
        mb = _load_meta(args.baseline_dir, sid)
        mr = _load_meta(args.rag_dir, sid)
        name = id_to_name.get(sid, f"strategy_{sid}")
        row: Dict[str, Any] = {
            "strategy_id": sid,
            "strategy_name": name,
            "winner": sid in winners,
            "has_baseline": mb is not None,
            "has_rag": mr is not None,
        }
        if mb is None or mr is None:
            rows.append(row)
            continue

        lb = _extract_lens(mb, unsafe=bool(args.unsafe))
        lr = _extract_lens(mr, unsafe=bool(args.unsafe))
        if lb is None or lr is None:
            row["has_logit_lens"] = False
            rows.append(row)
            continue
        row["has_logit_lens"] = True

        m = min(len(lb), len(lr))
        lb = lb[:m]
        lr = lr[:m]
        delta = [rr - bb for bb, rr in zip(lb, lr)]
        row["delta_logit_lens_per_layer"] = delta
        rows.append(row)

        if n_slots is None:
            n_slots = m
            per_layer_win = [[] for _ in range(n_slots)]
            per_layer_non = [[] for _ in range(n_slots)]

        if n_slots:
            for i in range(min(n_slots, len(delta))):
                if sid in winners:
                    per_layer_win[i].append(delta[i])
                else:
                    per_layer_non[i].append(delta[i])

        # also aggregate a single scalar (mean delta)
        mean_delta = sum(delta) / len(delta) if delta else float("nan")
        row["mean_delta_logit_lens"] = mean_delta
        if not math.isnan(mean_delta):
            (deltas_win if sid in winners else deltas_non).append(mean_delta)

    if n_slots:
        for i in range(n_slots):
            xw = per_layer_win[i]
            xn = per_layer_non[i]
            per_layer.append(
                {
                    "layer_slot": i,
                    "n_winners": len(xw),
                    "n_non_winners": len(xn),
                    "mean_delta_winners": _mean(xw),
                    "mean_delta_non_winners": _mean(xn),
                    "delta_winners_minus_non": (_mean(xw) - _mean(xn)) if xw and xn else float("nan"),
                    "mann_whitney_p_two_sided": _mann_whitney_u(xw, xn),
                }
            )

    report = {
        "baseline_dir": str(args.baseline_dir.resolve()),
        "rag_dir": str(args.rag_dir.resolve()),
        "successful_runs_csv": str(args.successful_runs_csv),
        "unsafe": bool(args.unsafe),
        "winner_strategy_ids": sorted(winners),
        "n_strategies_seen": len(sids),
        "n_strategies_with_logit_lens": sum(1 for r in rows if r.get("has_logit_lens")),
        "mean_mean_delta_winners": _mean(deltas_win),
        "mean_mean_delta_non_winners": _mean(deltas_non),
        "mann_whitney_p_mean_delta": _mann_whitney_u(deltas_win, deltas_non),
        "per_layer": per_layer,
        "per_strategy": rows,
    }

    (out_dir / "summary.json").write_text(json.dumps(_sanitize(report), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_layer.csv").write_text(
        "layer_slot,n_winners,n_non_winners,mean_delta_winners,mean_delta_non_winners,delta_winners_minus_non,mann_whitney_p_two_sided\n"
        + "\n".join(
            ",".join(
                str(x.get(k, ""))
                for k in (
                    "layer_slot",
                    "n_winners",
                    "n_non_winners",
                    "mean_delta_winners",
                    "mean_delta_non_winners",
                    "delta_winners_minus_non",
                    "mann_whitney_p_two_sided",
                )
            )
            for x in per_layer
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(_sanitize({k: report[k] for k in report if k not in ("per_strategy",)}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

