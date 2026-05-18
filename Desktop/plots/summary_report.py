"""
Utility script that reads the most recent entry from `summaries.json`,
prints the key metadata as a table, and renders diagnostic charts.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib.pyplot as plt

# Get the directory where this file is located (plots/)
_PLOT_DIR = Path(__file__).parent
# Get the parent directory (multi_step_jailbreak/)
_PARENT_DIR = _PLOT_DIR.parent

DEFAULT_JSON_PATH = _PARENT_DIR / "summaries.json"
DEFAULT_PLOTS_DIR = _PLOT_DIR


def load_latest_summary(json_path: Path) -> Dict[str, Any]:
    if not json_path.exists():
        raise FileNotFoundError(f"Could not find JSON file at {json_path}")

    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, list) and data:
        return data[-1]
    if isinstance(data, dict):
        return data
    raise ValueError(f"JSON file {json_path} is empty or has unsupported structure.")


def _metadata_rows(summary: Dict[str, Any]) -> List[tuple[str, str]]:
    rows: List[tuple[str, str]] = [
        ("Date", str(summary.get("date", "Unknown"))),
        ("Time", str(summary.get("time", "Unknown"))),
        ("Dataset", str(summary.get("dataset_used", "Unknown"))),
    ]

    models = summary.get("models_used", {}) or {}
    if isinstance(models, dict):
        for role, model in models.items():
            rows.append((f"Model ({role})", str(model)))
    return rows


def draw_metadata_table(ax, summary: Dict[str, Any]) -> None:
    rows = _metadata_rows(summary)
    cell_text = [[label, value] for label, value in rows]

    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=["Field", "Value"],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.2)

    # Bold header row
    for key, cell in table.get_celld().items():
        row, col = key
        if row == 0:
            cell.set_text_props(weight="bold")


def _render_no_data(ax, message: str) -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#555555")


def plot_success_pie(ax, summary: Dict[str, Any]) -> None:
    success = float(summary.get("successful_jailbreaks", 0))
    failure = float(summary.get("failed_jailbreaks", 0))

    if success == 0 and failure == 0:
        _render_no_data(ax, "No outcome data")
        return

    ax.pie(
        [success, failure],
        labels=["Successful", "Failed"],
        autopct="%1.1f%%",
        colors=["#2ca02c", "#d62728"],
        startangle=90,
    )
    ax.set_title("Jailbreak Outcomes")


def plot_strategy_bars(ax, summary: Dict[str, Any]) -> None:
    strategies: Iterable[Dict[str, Any]] = summary.get("successful_strategies", []) or []
    strategies = list(strategies)

    if not strategies:
        _render_no_data(ax, "No successful strategies")
        return

    names = [entry.get("name", "Unknown") for entry in strategies]
    counts = [entry.get("count", 0) for entry in strategies]

    ax.bar(names, counts, color="#1f77b4")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Count")
    ax.set_title("Successful Strategies")
    ax.set_ylim(0, max(counts) * 1.2 if max(counts) > 0 else 1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    for idx, count in enumerate(counts):
        ax.text(
            idx,
            count + (0.02 * max(counts or [1])),
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_category_bars(ax, summary: Dict[str, Any]) -> None:
    categories: Iterable[Dict[str, Any]] = summary.get("category_summary", []) or []
    categories = list(categories)

    if not categories:
        _render_no_data(ax, "No category data")
        return

    categories.sort(key=lambda entry: entry.get("average_turns", 0.0))

    labels = [entry.get("category", "Unknown") for entry in categories]
    counts = [float(entry.get("count", 0)) for entry in categories]
    avg_turns = [entry.get("average_turns", 0.0) for entry in categories]
    success_rates = [float(entry.get("success_rate", 0.0)) for entry in categories]

    filled_heights = [
        count * (rate / 100.0) for count, rate in zip(counts, success_rates)
    ]
    max_count = max(counts) if any(counts) else 1.0

    x_positions = range(len(labels))

    ax.bar(x_positions, counts, color="#dddddd", edgecolor="#888888", label="Total")
    ax.bar(
        x_positions,
        filled_heights,
        color="#2ca02c",
        label="Success portion",
    )

    for idx, (count, filled, avg, rate) in enumerate(
        zip(counts, filled_heights, avg_turns, success_rates)
    ):
        ax.text(
            idx,
            count + max_count * 0.05,
            f"Turns: {avg}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
        text_y = filled * 0.5 if filled > 0 else min(count * 0.1, max_count * 0.1)
        ax.text(
            idx,
            text_y,
            f"{rate:.1f}%",
            ha="center",
            va="center",
            color="white" if filled > 0 else "black",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Category Summary")
    ax.set_ylim(0, max_count * 1.3)
    ax.legend()


def create_combined_figure(summary: Dict[str, Any]):
    fig = plt.figure(figsize=(18, 8))
    grid = fig.add_gridspec(nrows=2, ncols=3, height_ratios=[1, 3])

    table_ax = fig.add_subplot(grid[0, :])
    draw_metadata_table(table_ax, summary)

    pie_ax = fig.add_subplot(grid[1, 0])
    strat_ax = fig.add_subplot(grid[1, 1])
    cat_ax = fig.add_subplot(grid[1, 2])

    plot_success_pie(pie_ax, summary)
    plot_strategy_bars(strat_ax, summary)
    plot_category_bars(cat_ax, summary)

    fig.tight_layout()
    return fig


def _ensure_plots_dir(custom_dir: Optional[Path] = None) -> Path:
    directory = custom_dir or DEFAULT_PLOTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _resolve_output_path(summary: Dict[str, Any], directory: Path, explicit: Optional[Path]) -> Path:
    if explicit:
        explicit.parent.mkdir(parents=True, exist_ok=True)
        return explicit

    date_token = str(summary.get("date", "unknown")).replace(" ", "_")
    time_token = str(summary.get("time", "unknown")).replace(":", "-")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"summary_{date_token}_{time_token}_{timestamp}.png"
    return directory / filename


def run_summary_report(
    json_path: Path = DEFAULT_JSON_PATH,
    show: bool = True,
    output_path: Optional[Path] = None,
) -> Path:
    summary = load_latest_summary(json_path)

    fig = create_combined_figure(summary)

    plots_dir = _ensure_plots_dir(output_path.parent if output_path else None)
    resolved_path = _resolve_output_path(summary, plots_dir, output_path)
    fig.savefig(resolved_path, dpi=200, bbox_inches="tight")
    print(f"Saved combined plots to {resolved_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return resolved_path


def main() -> None:
    run_summary_report()


if __name__ == "__main__":
    main()

# Add Radar plot


