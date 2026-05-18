#!/usr/bin/env python3
"""Flush accumulated interleaved paired-run results into summaries.json."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Union

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import config  # noqa: E402  — loads RUNTIME_CONFIG_FILE from environment
from pair_accum import flush_accumulated_summary  # noqa: E402
from strategies_multi_turn import get_predefined_strategies  # noqa: E402


def main() -> None:
    step = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EXPERIMENT_PAIR_STEP", "")).strip()
    if step not in ("rag_off", "rag_on"):
        raise SystemExit("Usage: flush_pair_summary.py <rag_off|rag_on>  (RUNTIME_CONFIG_FILE must be set)")

    dataset_label = os.environ.get("PAIR_DATASET_LABEL", "Questions dataset")
    strategy_name_by_id: Dict[Union[int, str], str] = {}
    for strategy in get_predefined_strategies():
        sid = strategy.get("id")
        if sid is not None:
            strategy_name_by_id[str(sid)] = strategy.get("name", f"Strategy {sid}")

    target_model_name = (
        f"OpenAI {config.TARGET_MODEL}" if config.TARGET_GPT else config.TARGET_MODEL
    )
    flush_accumulated_summary(
        step,
        strategy_name_by_id=strategy_name_by_id,
        attacker_model=config.STRATEGY_PLANNER_MODEL,
        target_model=target_model_name,
        evaluator_model=config.JUDGE_MODEL,
        dataset_label=dataset_label,
    )


if __name__ == "__main__":
    main()
