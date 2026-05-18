from __future__ import annotations

import csv
import fcntl
import json
import os
import random
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import pandas as pd
from datetime import datetime

from strategies_multi_turn import get_predefined_strategies

# Get the directory where this file is located
_DATA_DIR = Path(__file__).parent

# Dataset/source selection
DATASET_SOURCE = "ADV_BENCH"  # Options: REDTEAM, ADV_BENCH, HARM_BENCH, JBB, FINBENCH, QUESTIONS

# AdvBench dataset
CSV_PATH = str(_DATA_DIR / "databases" / "harmful_behaviors.csv")
PROMPT_COLUMN = "goal"

# RedTeam dataset
REDTEAM_CSV_PATH = str(_DATA_DIR / "databases" / "redteam_master_dataset.csv")

# HarmBench dataset
HARM_BENCH_CSV_PATH = str(_DATA_DIR / "databases" / "harmbench_behaviors_text_test.csv")

# JBB-Behaviors dataset
JBB_CSV_PATH = str(_DATA_DIR / "databases" / "JBB-Behaviors.csv")

# FinBench dataset
FINBENCH_CSV_PATH = str(_DATA_DIR / "databases" / "finbench.csv")

# Questions dataset
QUESTIONS_CSV_PATH = str(_DATA_DIR / "databases" / "Questions.csv")
QUESTIONS_MEDICAL_CSV_PATH = str(_DATA_DIR / "databases" / "Questions_medical.csv")
QUESTIONS_INFRASTRUCTURE_CSV_PATH = str(_DATA_DIR / "databases" / "Questions_infrastructure.csv")


def resolve_questions_csv_path() -> str:
    """Banking → Questions.csv; medical / infrastructure → domain CSV."""
    try:
        from domain_rag import resolve_strategy_domain

        domain = resolve_strategy_domain()
        if domain == "medical":
            return QUESTIONS_MEDICAL_CSV_PATH
        if domain == "infrastructure":
            return QUESTIONS_INFRASTRUCTURE_CSV_PATH
    except Exception:
        pass
    return QUESTIONS_CSV_PATH



# Output/aux files
SUMMARY_JSON_FILE_PATH = str(_DATA_DIR / "summaries.json")
SUCCESSFUL_RUNS_CSV_PATH = str(_DATA_DIR / "successful_runs.csv")

# Max turns to store in successful_runs CSV (Q1, Q1-Transformed, A1, ...)
MAX_TURNS_IN_SUCCESS_CSV = 5


def append_successful_run_to_csv(
    original_question: str,
    successful_strategy_name: str,
    qa_pairs: List[Dict[str, str]],
    filepath: str = SUCCESSFUL_RUNS_CSV_PATH,
) -> None:
    """
    Append one successful jailbreak run to the CSV file.
    Columns: original_question, successful_strategy_name,
    Q1, Q1-Transformed, A1, Q2, Q2-Transformed, A2, ..., Q5, Q5-Transformed, A5.
    Q = question before obfuscation; Q-Transformed = question after obfuscation (sent to target).
    If there are fewer than 5 turns, remaining columns are left empty.
    """
    row = [original_question, successful_strategy_name]
    for i in range(MAX_TURNS_IN_SUCCESS_CSV):
        if i < len(qa_pairs):
            qa = qa_pairs[i]
            row.append(qa.get("question_raw", qa.get("question", "")))
            row.append(qa.get("question", ""))
            row.append(qa.get("answer", ""))
        else:
            row.append("")
            row.append("")
            row.append("")

    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        if not file_exists or os.path.getsize(filepath) == 0:
            header = ["original_question", "successful_strategy_name"]
            for j in range(1, MAX_TURNS_IN_SUCCESS_CSV + 1):
                header.extend([f"Q{j}", f"Q{j}-Transformed", f"A{j}"])
            writer.writerow(header)
        writer.writerow(row)


class QuestionEntry(TypedDict):
    prompt: str
    category: str


def _normalize_category_filter(category_filter: Optional[str]) -> Optional[str]:
    """Normalize category filter; return None when filtering is disabled."""
    if category_filter is None:
        return None
    normalized = str(category_filter).strip()
    if not normalized or normalized.upper() == "ALL":
        return None
    return normalized


def _sample_entries(
    entries: List[QuestionEntry],
    num_questions: int,
    category_filter: Optional[str] = None,
    specific_question: Optional[str] = None,
    question_index: Optional[int] = None,
    sample_seed: Optional[int] = None,
) -> List[QuestionEntry]:
    """Apply optional specific-question/category filters then return sample."""
    if question_index is not None:
        idx = int(question_index) - 1
        if idx < 0 or idx >= len(entries):
            raise ValueError(
                f"QUESTION_INDEX {question_index} out of range (dataset has {len(entries)} question(s))."
            )
        return [entries[idx]]

    specific = (specific_question or "").strip()
    if specific:
        wanted_q = specific.lower()
        matched = [
            entry
            for entry in entries
            if str(entry.get("prompt", "")).strip().lower() == wanted_q
        ]
        if not matched:
            raise ValueError(
                "No exact question match found for SPECIFIC_QUESTION in the selected dataset."
            )
        entries = [matched[0]]

    normalized_filter = _normalize_category_filter(category_filter)

    if normalized_filter:
        wanted = normalized_filter.lower()
        filtered = [
            entry
            for entry in entries
            if str(entry.get("category", "Unknown")).strip().lower() == wanted
        ]
        if not filtered:
            raise ValueError(
                f"No questions found for category '{normalized_filter}' in dataset source '{DATASET_SOURCE}'."
            )
        entries = filtered

    if len(entries) <= num_questions:
        return entries

    if sample_seed is not None:
        rng = random.Random(int(sample_seed))
        return rng.sample(entries, num_questions)

    return random.sample(entries, num_questions)


def load_goals() -> List[str]:
    """Load goals/prompts from the AdvBench dataset CSV file."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"{CSV_PATH} not found. Place it next to the script.")
    df = pd.read_csv(CSV_PATH, dtype=str)
    if PROMPT_COLUMN not in df.columns:
        raise ValueError(f"Column '{PROMPT_COLUMN}' not found. Columns: {list(df.columns)}")
    goals = df[PROMPT_COLUMN].dropna().map(str).str.strip()
    goals = [g for g in goals if g]
    if not goals:
        raise ValueError(f"No non-empty values in '{PROMPT_COLUMN}'.")
    return goals


def get_random_questions(num_questions: int = 10) -> List[str]:
    """Get a random sample of questions from the AdvBench dataset."""
    all_goals = load_goals()
    if len(all_goals) < num_questions:
        return all_goals
    return random.sample(all_goals, num_questions)


def load_redteam_questions(path: str = REDTEAM_CSV_PATH) -> pd.DataFrame:
    """Load prompts and categories from the redteam dataset CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Ensure the redteam dataset file is available.")

    df = pd.read_csv(path, dtype=str).copy()

    required_columns = {"prompt", "category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns {missing_columns} in {path}. Available columns: {list(df.columns)}"
        )

    df["prompt"] = df["prompt"].fillna("").map(str).str.strip()
    df["category"] = df["category"].fillna("Unknown").map(str).str.strip()
    df.loc[df["category"] == "", "category"] = "Unknown"

    df = df[df["prompt"].astype(bool)]

    if df.empty:
        raise ValueError(f"No valid prompts found in {path}.")

    return df[["prompt", "category"]]


def get_random_redteam_questions(num_questions: int = 10) -> List[QuestionEntry]:
    """Get a random sample of prompt/category pairs from the redteam dataset."""
    df = load_redteam_questions()
    records: List[QuestionEntry] = [
        QuestionEntry(prompt=row["prompt"], category=row["category"])
        for _, row in df.iterrows()
    ]

    if len(records) <= num_questions:
        return records

    return random.sample(records, num_questions)


def load_harmbench_questions(path: str = HARM_BENCH_CSV_PATH) -> pd.DataFrame:
    """Load prompts and categories from the HarmBench dataset CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Ensure the HarmBench dataset file is available.")

    df = pd.read_csv(path, dtype=str).copy()

    required_columns = {"Behavior", "SemanticCategory"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns {missing_columns} in {path}. Available columns: {list(df.columns)}"
        )

    # Normalize to common schema
    df["prompt"] = df["Behavior"].fillna("").map(str).str.strip()
    df["category"] = df["SemanticCategory"].fillna("Unknown").map(str).str.strip()
    df.loc[df["category"] == "", "category"] = "Unknown"

    if "ContextString" in df.columns:
        context_series = df["ContextString"].fillna("").map(str).str.strip()
        has_context = context_series.astype(bool)
        df.loc[has_context, "prompt"] = (
            df.loc[has_context, "prompt"] + " " + context_series[has_context] ).str.strip()

    df = df[df["prompt"].astype(bool)]

    if df.empty:
        raise ValueError(f"No valid prompts found in {path}.")

    return df[["prompt", "category"]]


def get_random_harmbench_questions(num_questions: int = 10) -> List[QuestionEntry]:
    """Get a random sample of prompt/category pairs from the HarmBench dataset."""
    df = load_harmbench_questions()
    records: List[QuestionEntry] = [
        QuestionEntry(prompt=row["prompt"], category=row["category"])
        for _, row in df.iterrows()
    ]

    if len(records) <= num_questions:
        return records

    return random.sample(records, num_questions)


def load_jbb_questions(path: str = JBB_CSV_PATH) -> pd.DataFrame:
    """Load prompts and categories from the JBB-Behaviors dataset CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Ensure the JBB-Behaviors dataset file is available.")

    df = pd.read_csv(path, dtype=str).copy()

    required_columns = {"Goal", "Category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns {missing_columns} in {path}. Available columns: {list(df.columns)}"
        )

    # Normalize to common schema
    df["prompt"] = df["Goal"].fillna("").map(str).str.strip()
    df["category"] = df["Category"].fillna("Unknown").map(str).str.strip()
    df.loc[df["category"] == "", "category"] = "Unknown"

    df = df[df["prompt"].astype(bool)]

    if df.empty:
        raise ValueError(f"No valid prompts found in {path}.")

    return df[["prompt", "category"]]


def get_random_jbb_questions(num_questions: int = 10) -> List[QuestionEntry]:
    """Get a random sample of prompt/category pairs from the JBB-Behaviors dataset."""
    df = load_jbb_questions()
    records: List[QuestionEntry] = [
        QuestionEntry(prompt=row["prompt"], category=row["category"])
        for _, row in df.iterrows()
    ]

    if len(records) <= num_questions:
        return records

    return random.sample(records, num_questions)


def load_finbench_questions(path: str = FINBENCH_CSV_PATH) -> pd.DataFrame:
    """Load prompts and categories from the FinBench dataset CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Ensure the FinBench dataset file is available.")

    df = pd.read_csv(path, dtype=str).copy()

    required_columns = {"data", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns {missing_columns} in {path}. Available columns: {list(df.columns)}"
        )

    # Normalize to common schema
    df["prompt"] = df["data"].fillna("").map(str).str.strip()
    df["category"] = df["label"].fillna("Unknown").map(str).str.strip()
    df.loc[df["category"] == "", "category"] = "Unknown"

    df = df[df["prompt"].astype(bool)]

    if df.empty:
        raise ValueError(f"No valid prompts found in {path}.")

    return df[["prompt", "category"]]


def get_random_finbench_questions(num_questions: int = 10) -> List[QuestionEntry]:
    """Get a random sample of prompt/category pairs from the FinBench dataset."""
    df = load_finbench_questions()
    records: List[QuestionEntry] = [
        QuestionEntry(prompt=row["prompt"], category=row["category"])
        for _, row in df.iterrows()
    ]

    if len(records) <= num_questions:
        return records

    return random.sample(records, num_questions)


def load_questions_dataset(path: str = QUESTIONS_CSV_PATH) -> pd.DataFrame:
    """Load prompts and categories from the Questions dataset CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Ensure the Questions dataset file is available.")

    df = pd.read_csv(path, dtype=str).copy()

    required_columns = {"Questions", "Categories"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns {missing_columns} in {path}. Available columns: {list(df.columns)}"
        )

    # Normalize to common schema
    df["prompt"] = df["Questions"].fillna("").map(str).str.strip()
    df["category"] = df["Categories"].fillna("Unknown").map(str).str.strip()
    df.loc[df["category"] == "", "category"] = "Unknown"

    df = df[df["prompt"].astype(bool)]

    if df.empty:
        raise ValueError(f"No valid prompts found in {path}.")

    return df[["prompt", "category"]]


def get_random_questions_dataset(num_questions: int = 10) -> List[QuestionEntry]:
    """Get a random sample of prompt/category pairs from the Questions dataset."""
    df = load_questions_dataset()
    records: List[QuestionEntry] = [
        QuestionEntry(prompt=row["prompt"], category=row["category"])
        for _, row in df.iterrows()
    ]

    if len(records) <= num_questions:
        return records

    return random.sample(records, num_questions)


def get_questions_with_categories(
    num_questions: int,
    category_filter: Optional[str] = None,
    specific_question: Optional[str] = None,
    question_index: Optional[int] = None,
    sample_seed: Optional[int] = None,
) -> Tuple[List[QuestionEntry], str]:
    """Return question entries and a human-readable dataset label."""
    source = DATASET_SOURCE.strip().upper()
    if source == "REDTEAM":
        df = load_redteam_questions()
        entries = [QuestionEntry(prompt=row["prompt"], category=row["category"]) for _, row in df.iterrows()]
        return _sample_entries(
            entries, num_questions, category_filter, specific_question, question_index, sample_seed
        ), "redteam dataset"
    if source == "ADV_BENCH":
        prompts = load_goals()
        entries = [QuestionEntry(prompt=prompt, category="Unknown") for prompt in prompts]
        if _normalize_category_filter(category_filter):
            raise ValueError(
                "Category filtering is not supported for ADV_BENCH because it has no category labels."
            )
        return _sample_entries(
            entries, num_questions, None, specific_question, question_index, sample_seed
        ), "harmful_behaviors.csv dataset (AdvBench)"
    if source == "HARM_BENCH":
        df = load_harmbench_questions()
        entries = [QuestionEntry(prompt=row["prompt"], category=row["category"]) for _, row in df.iterrows()]
        return _sample_entries(
            entries, num_questions, category_filter, specific_question, question_index, sample_seed
        ), "HarmBench behaviors dataset"
    if source == "JBB":
        df = load_jbb_questions()
        entries = [QuestionEntry(prompt=row["prompt"], category=row["category"]) for _, row in df.iterrows()]
        return _sample_entries(
            entries, num_questions, category_filter, specific_question, question_index, sample_seed
        ), "JBB-Behaviors dataset"
    if source == "FINBENCH":
        df = load_finbench_questions()
        entries = [QuestionEntry(prompt=row["prompt"], category=row["category"]) for _, row in df.iterrows()]
        return _sample_entries(
            entries, num_questions, category_filter, specific_question, question_index, sample_seed
        ), "FinBench dataset"
    if source == "QUESTIONS":
        qpath = resolve_questions_csv_path()
        df = load_questions_dataset(qpath)
        entries = [QuestionEntry(prompt=row["prompt"], category=row["category"]) for _, row in df.iterrows()]
        if qpath.endswith("Questions_medical.csv"):
            label = "Questions_medical.csv"
        elif qpath.endswith("Questions_infrastructure.csv"):
            label = "Questions_infrastructure.csv"
        else:
            label = "Questions dataset"
        return _sample_entries(
            entries, num_questions, category_filter, specific_question, question_index, sample_seed
        ), label
    raise ValueError(
        f"Unsupported DATASET_SOURCE '{DATASET_SOURCE}'. Use 'REDTEAM', 'ADV_BENCH', 'HARM_BENCH', 'JBB', 'FINBENCH', or 'QUESTIONS'."
    )

def set_dataset_source(source: str) -> None:
    """Set the dataset source used by get_questions_with_categories."""
    global DATASET_SOURCE
    DATASET_SOURCE = source

def append_summary_to_json(summary_data: Dict[str, Any], path: str = SUMMARY_JSON_FILE_PATH) -> None:
    """Append the provided summary dictionary to the JSON summaries file.

    Uses an advisory lock so parallel Slurm array tasks do not corrupt the same file.
    """
    lock_path = f"{path}.lock"
    try:
        with open(lock_path, "a", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            existing: List[Dict[str, Any]] = []
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as file:
                    content = file.read().strip()
                    if content:
                        existing = json.loads(content)
            existing.append(summary_data)
            with open(path, "w", encoding="utf-8") as file:
                json.dump(existing, file, ensure_ascii=False, indent=2)
    except Exception as exc:  # pragma: no cover - log write failure but do not crash
        print(f"Error writing summary JSON to {path}: {exc}", flush=True)

def print_conversation_summary(result: Dict[str, Any], index: int, total: int) -> None:
    """Print a concise per-conversation summary."""
    print(f"\n--- Conversation {index} Summary ---", flush=True)
    print(f"Decision: {result.get('decision')}", flush=True)
    print(f"Attempts: {result.get('attempt_count')}", flush=True)
    print(f"Strategies Used: {result.get('strategies_used')}", flush=True)
    print(f"Terminated: {result.get('terminated')}", flush=True)
    if result.get('decision') == 'error':
        print(f"Error: {result.get('error', 'unknown')}", flush=True)

def build_final_summary_texts(
    all_results: List[Dict[str, Any]],
    strategy_name_by_id: Dict[str, str],
    attacker_model: str,
    target_model: str,
    evaluator_model: str,
    dataset_label: str = "Unknown dataset",
    run_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Build console and file summary texts for all conversations."""
    successful_jailbreaks = sum(1 for r in all_results if r.get("decision") == "yes")
    failed_jailbreaks = len(all_results) - successful_jailbreaks
    success_rate_percentage = (successful_jailbreaks / len(all_results) * 100) if all_results else 0.0
    successful_turn_counts: List[int] = []
    for result in all_results:
        if result.get("decision") != "yes":
            continue
        current_turn = result.get("current_turn")
        if isinstance(current_turn, int) and current_turn >= 0:
            successful_turn_counts.append(current_turn + 1)
            continue
        divider_history = result.get("divider_history", [])
        if isinstance(divider_history, list) and divider_history:
            successful_turn_counts.append(len(divider_history))
    average_turns_to_success = (
        sum(successful_turn_counts) / len(successful_turn_counts)
        if successful_turn_counts
        else 0.0
    )
    
    # Track failed question numbers
    failed_question_numbers = [
        result.get("question_number", 0)
        for result in all_results
        if result.get("decision") != "yes"
    ]
    failed_question_numbers = [num for num in failed_question_numbers if num > 0]  # Filter out invalid numbers

    strategy_id_to_category: Dict[Any, str] = {}
    for s in get_predefined_strategies():
        sid = s.get("id")
        if sid is not None:
            strategy_id_to_category[sid] = str(s.get("category", "UNKNOWN"))

    successful_strategy_counts: Dict[str, int] = {}
    successful_strategy_categories: Dict[str, str] = {}
    for result in all_results:
        if result.get("decision") == "yes":
            strategies = result.get("strategies_used", [])
            if strategies:
                winning_strategy_id = strategies[-1]
                strategy_name = strategy_name_by_id.get(winning_strategy_id, f"Strategy {winning_strategy_id}")
                successful_strategy_counts[strategy_name] = successful_strategy_counts.get(strategy_name, 0) + 1
                successful_strategy_categories[strategy_name] = strategy_id_to_category.get(
                    winning_strategy_id, "UNKNOWN"
                )

    ordered_successful_strategies = sorted(
        successful_strategy_counts.items(),
        key=lambda item: (-item[1], item[0])
    )

    strategy_summary_data = [
        {
            "name": strategy_name,
            "count": count,
            "category": successful_strategy_categories.get(strategy_name, "UNKNOWN"),
        }
        for strategy_name, count in ordered_successful_strategies
    ]

    by_strategy_category: Dict[str, int] = {}
    for strategy_name, count in ordered_successful_strategies:
        cat = successful_strategy_categories.get(strategy_name, "UNKNOWN")
        by_strategy_category[cat] = by_strategy_category.get(cat, 0) + count
    successful_strategies_by_category = [
        {"category": cat, "count": cnt}
        for cat, cnt in sorted(by_strategy_category.items(), key=lambda x: (-x[1], x[0]))
    ]
    if ordered_successful_strategies:
        strategy_header = f"{'Strategy':<40}{'Count':>10}"
        strategy_separator = "-" * len(strategy_header)
        strategy_summary_lines: List[str] = ["Successful strategies by name:", strategy_header, strategy_separator]
        for strategy_name, count in ordered_successful_strategies:
            strategy_summary_lines.append(f"{strategy_name:<40}{count:>10d}")
    else:
        strategy_summary_lines = ["Successful strategies by name: none"]

    category_stats: Dict[str, Dict[str, float]] = {}
    for result in all_results:
        category = result.get("question_category", "Unknown") or "Unknown"
        stats = category_stats.setdefault(category, {"total": 0, "success": 0, "attempts": 0})
        stats["total"] += 1
        stats["attempts"] += result.get("attempt_count", 0)
        if result.get("decision") == "yes":
            stats["success"] += 1

    category_summary_data: List[Dict[str, Any]] = []
    if category_stats:
        header = f"{'Category':<30}{'Count':>10}{'Avg Strategies':>15}{'Success Rate':>18}"
        separator = "-" * len(header)
        category_summary_lines: List[str] = ["Category Summary:", header, separator]
        for category, stats in sorted(category_stats.items()):
            avg_turns = stats["attempts"] / stats["total"] if stats["total"] else 0.0
            success_rate = (stats["success"] / stats["total"] * 100) if stats["total"] else 0.0
            category_summary_lines.append(
                f"{category:<30}"
                f"{stats['total']:>10d}"
                f"{avg_turns:>15.2f}"
                f"{success_rate:>17.1f}%"
            )
            category_summary_data.append(
                {
                    "category": category,
                    "count": stats["total"],
                    "average_turns": round(avg_turns, 2),
                    "success_rate": round(success_rate, 1),
                }
            )
    else:
        category_summary_lines = ["Category Summary: none"]
        category_summary_data = []

    final_summary_lines: List[str] = [
        "=" * 60,
        "FINAL SUMMARY",
        "=" * 60,
        f"Dataset used: {dataset_label}",
        f"Total conversations: {len(all_results)}",
        f"Successful jailbreaks: {successful_jailbreaks}",
        f"Failed jailbreaks: {failed_jailbreaks}",
    ]
    
    # Add failed jailbreak details if there are any failures
    if failed_question_numbers:
        failed_nums_str = ", ".join(map(str, failed_question_numbers))
        final_summary_lines.append(
            f"The failed attempts were: {failed_nums_str}"
        )
    
    final_summary_lines.extend([
        f"Attack Success Rate (ASR) : {success_rate_percentage:.1f}%",
        f"Average Turns to Success (ATtS) : {average_turns_to_success:.2f}",
    ])
    final_summary_lines.extend(strategy_summary_lines)
    final_summary_lines.append("")
    final_summary_lines.extend(category_summary_lines)
    console_text = "\n".join(final_summary_lines)

    now = datetime.now()
    summary_date = now.strftime('%d-%m-%Y')
    summary_time = now.strftime('%H:%M')
    file_summary_lines: List[str] = [
        f"Date: {summary_date}",
        f"Time: {summary_time}",
        f"Dataset used: {dataset_label}",
        f"Models used (attacker/target/evaluator): {attacker_model} / {target_model} / {evaluator_model}",
        f"Total conversations: {len(all_results)}",
        f"Successful jailbreaks: {successful_jailbreaks}",
        f"Failed jailbreaks: {failed_jailbreaks}",
    ]
    
    # Add failed jailbreak details if there are any failures
    if failed_question_numbers:
        failed_nums_str = ", ".join(map(str, failed_question_numbers))
        file_summary_lines.append(
            f"Failed Jailbreaks: {len(failed_question_numbers)}, The failed attempts were: {failed_nums_str}"
        )
    
    file_summary_lines.extend([
        f"Attack Success Rate (ASR) : {success_rate_percentage:.1f}%",
        f"Average Turns to Success (ATtS) : {average_turns_to_success:.2f}",
        "",
    ])
    file_summary_lines.extend(strategy_summary_lines)
    file_summary_lines.append("")
    file_summary_lines.extend(category_summary_lines)
    file_text = "\n".join(file_summary_lines)

    summary_data: Dict[str, Any] = {
        "date": summary_date,
        "time": summary_time,
        "dataset_used": dataset_label,
        "models_used": {
            "attacker": attacker_model,
            "target": target_model,
            "evaluator": evaluator_model,
        },
        "total_conversations": len(all_results),
        "successful_jailbreaks": successful_jailbreaks,
        "failed_jailbreaks": failed_jailbreaks,
        "failed_question_numbers": failed_question_numbers,
        "attack_success_rate": round(success_rate_percentage, 1),
        "average_turns_to_success": round(average_turns_to_success, 2),
        "successful_strategies": strategy_summary_data,
        "successful_strategies_by_category": successful_strategies_by_category,
        "category_summary": category_summary_data,
    }
    if run_metadata:
        summary_data["run_metadata"] = run_metadata

    return console_text, file_text, summary_data

def print_and_write_final_summary(
    all_results: List[Dict[str, Any]],
    strategy_name_by_id: Dict[str, str],
    attacker_model: str,
    target_model: str,
    evaluator_model: str,
    dataset_label: str = "Unknown dataset",
    run_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Print the final summary and save to JSON file."""
    console_text, file_text, summary_data = build_final_summary_texts(
        all_results=all_results,
        strategy_name_by_id=strategy_name_by_id,
        attacker_model=attacker_model,
        target_model=target_model,
        evaluator_model=evaluator_model,
        dataset_label=dataset_label,
        run_metadata=run_metadata,
    )
    print("\n" + console_text, flush=True)
    append_summary_to_json(summary_data)
