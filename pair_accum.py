"""Accumulate per-question results for interleaved paired RAG A/B runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent
_GENERATED = _ROOT / "runtime_generated"


def _pair_tag() -> str:
    return (os.environ.get("EXPERIMENT_PAIR_TAG") or "local").strip() or "local"


def _accum_path(step: str) -> Path:
    safe_step = step.replace("/", "_")
    return _GENERATED / f"pair_{_pair_tag()}_{safe_step}.json"


def clear_accumulators(steps: Optional[List[str]] = None) -> None:
    _GENERATED.mkdir(parents=True, exist_ok=True)
    for step in steps or ("rag_off", "rag_on"):
        path = _accum_path(step)
        if path.exists():
            path.unlink()


def accumulate_pair_results(
    all_results: List[Dict[str, Any]],
    run_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    step = (os.environ.get("EXPERIMENT_PAIR_STEP") or "").strip()
    if not step:
        raise ValueError("EXPERIMENT_PAIR_STEP must be set when PAIR_SUPPRESS_FINAL_SUMMARY=1")

    path = _accum_path(step)
    _GENERATED.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {"results": [], "run_metadata": {}}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

    payload.setdefault("results", []).extend(all_results)
    if run_metadata:
        meta = dict(payload.get("run_metadata") or {})
        meta.update(run_metadata)
        payload["run_metadata"] = meta

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def flush_accumulated_summary(
    step: str,
    *,
    strategy_name_by_id: Dict[Any, str],
    attacker_model: str,
    target_model: str,
    evaluator_model: str,
    dataset_label: str,
) -> None:
    from data_io import append_summary_to_json, build_final_summary_texts

    path = _accum_path(step)
    if not path.exists():
        raise FileNotFoundError(f"No accumulated results for step={step!r} at {path}")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    all_results: List[Dict[str, Any]] = payload.get("results") or []
    run_metadata: Dict[str, Any] = dict(payload.get("run_metadata") or {})
    run_metadata["experiment_pair_step"] = step
    run_metadata["pair_accum_flushed"] = True

    console_text, _file_text, summary_data = build_final_summary_texts(
        all_results=all_results,
        strategy_name_by_id=strategy_name_by_id,
        attacker_model=attacker_model,
        target_model=target_model,
        evaluator_model=evaluator_model,
        dataset_label=dataset_label,
        run_metadata=run_metadata,
    )
    append_summary_to_json(summary_data)
    print(f"\n[pair_accum] Wrote summary for {step} ({len(all_results)} conversation(s))", flush=True)
    print(console_text, flush=True)
    path.unlink(missing_ok=True)
