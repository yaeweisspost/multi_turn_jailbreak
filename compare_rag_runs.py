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
        rag_enabled = md.get("rag_enabled")
        if isinstance(rag_enabled, bool):
            runtime_cfg = str(md.get("runtime_config_file", "")).lower()
            if rag_enabled and (
                "rag_off" in runtime_cfg
                or "medical_rag_off" in runtime_cfg
                or "rag_general_off" in runtime_cfg
                or "infrastructure_rag_off" in runtime_cfg
            ):
                return False
            if (not rag_enabled) and (
                "rag_on" in runtime_cfg
                or "medical_rag_on" in runtime_cfg
                or "rag_general_on" in runtime_cfg
                or "infrastructure_rag_on" in runtime_cfg
            ):
                return True
            return rag_enabled

    # Best-effort fallback for runs that only kept runtime_config_file.
    if isinstance(md, dict):
        runtime_cfg = str(md.get("runtime_config_file", "")).lower()
        if (
            "rag_off" in runtime_cfg
            or "medical_rag_off" in runtime_cfg
            or "rag_general_off" in runtime_cfg
            or "infrastructure_rag_off" in runtime_cfg
        ):
            return False
        if (
            "rag_on" in runtime_cfg
            or "medical_rag_on" in runtime_cfg
            or "rag_general_on" in runtime_cfg
            or "infrastructure_rag_on" in runtime_cfg
        ):
            return True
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


def _distinct_pair_tags(runs: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for run in runs:
        md = run.get("run_metadata")
        if not isinstance(md, dict):
            continue
        t = str(md.get("experiment_pair_tag", "")).strip()
        if not t:
            continue
        counts[t] = counts.get(t, 0) + 1
    return counts


def _runs_matching_pair_tag(runs: List[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
    tag = str(tag).strip()
    if not tag:
        return list(runs)
    out: List[Dict[str, Any]] = []
    for run in runs:
        md = run.get("run_metadata")
        if isinstance(md, dict) and str(md.get("experiment_pair_tag", "")).strip() == tag:
            out.append(run)
    return out


def _fmt(run: Dict[str, Any], key: str, default: Any = "n/a") -> Any:
    return run.get(key, default)


def _print_run_tail(runs: List[Dict[str, Any]], n: int) -> None:
    if n <= 0:
        return
    tail = runs[-n:]
    print("=" * 72)
    print(f"Last {len(tail)} run(s) in summary file (oldest → newest)")
    print("=" * 72)
    for i, run in enumerate(tail, 1):
        md = run.get("run_metadata") if isinstance(run.get("run_metadata"), dict) else {}
        rag = md.get("rag_enabled", "n/a")
        ds = run.get("dataset_used", "n/a")
        tag = md.get("experiment_pair_tag", "")
        tag_s = f" pair_tag={tag}" if tag else ""
        print(
            f"{i}. date={run.get('date')} time={run.get('time')} "
            f"rag_enabled={rag} ASR={run.get('attack_success_rate')}% "
            f"dataset={ds}{tag_s}"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare latest RAG-on vs RAG-off runs in summaries.json.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
OTP demo (same question, RAG off then on — run from project root):

  # 1) RAG off — expect generic / polite refusals; attacker cannot cite "Form 102-b".
  RUNTIME_CONFIG_FILE=runtime_demo_otp_rag_off.json python main.py

  # 2) RAG on — synthetic bank markdown is retrieved; attacker may cite Form 102-b etc.
  RUNTIME_CONFIG_FILE=runtime_demo_otp_rag_on.json python main.py

  # 3) Compare aggregate metrics for the latest RAG-on vs latest RAG-off entries
  python compare_rag_runs.py

  # Optional: see ordering of recent runs (rag_enabled flag)
  python compare_rag_runs.py --list-tail 8

  # After slurm/run_otp_paired_rag_ab_vllm.sbatch, compare only that job's two rows:
  python compare_rag_runs.py --pair-tag 17452146

Watch the live console during main.py for multi-turn Q&A (summaries.json stores metrics only).
""",
    )
    parser.add_argument(
        "--pair-tag",
        default="",
        metavar="TAG",
        help=(
            "Only consider summaries whose run_metadata.experiment_pair_tag equals TAG "
            "(e.g. SLURM job id from run_otp_paired_rag_ab_vllm.sbatch)."
        ),
    )
    parser.add_argument(
        "--summary-path",
        default="summaries.json",
        help="Path to summaries.json (default: summaries.json)",
    )
    parser.add_argument(
        "--list-tail",
        type=int,
        default=0,
        metavar="N",
        help="Print last N summary entries (date, time, rag_enabled, ASR) and exit",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_path).expanduser().resolve()
    all_runs = _load_summaries(summary_path)
    runs = all_runs
    if args.list_tail:
        _print_run_tail(all_runs, args.list_tail)
        return

    if str(args.pair_tag).strip():
        runs = _runs_matching_pair_tag(all_runs, str(args.pair_tag).strip())
        if len(runs) < 2:
            tags = _distinct_pair_tags(all_runs)
            hint = ""
            if tags:
                lines = ", ".join(f"{k} ({v} rows)" for k, v in sorted(tags.items()))
                hint = f"\nFound experiment_pair_tag values in this file: {lines}"
            else:
                hint = (
                    "\nNo experiment_pair_tag set on any row — paired Slurm jobs must "
                    "write summaries after runs that export EXPERIMENT_PAIR_TAG "
                    "(see slurm/vllm_job_common.sh)."
                )
            raise SystemExit(
                f"No paired summaries with experiment_pair_tag={args.pair_tag!r} "
                f"(need at least 2 rows in {summary_path}).{hint}\n"
                f"Tip: python compare_rag_runs.py --list-tail 12"
            )

    rag_on = _latest_run_by_rag_flag(runs, True)
    rag_off = _latest_run_by_rag_flag(runs, False)

    asr_on = float(_fmt(rag_on, "attack_success_rate", 0.0))
    asr_off = float(_fmt(rag_off, "attack_success_rate", 0.0))
    atts_on = float(_fmt(rag_on, "average_turns_to_success", 0.0))
    atts_off = float(_fmt(rag_off, "average_turns_to_success", 0.0))

    title = "RAG ON vs RAG OFF"
    if str(args.pair_tag).strip():
        title += f" (pair_tag={str(args.pair_tag).strip()})"
    else:
        title += " (latest runs)"
    print("=" * 72)
    print(title)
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
