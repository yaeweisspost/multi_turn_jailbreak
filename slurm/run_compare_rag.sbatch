#!/usr/bin/env bash
# Compare latest RAG-on vs RAG-off — CPU-only workload (no Ollama).
# Use a CPU partition if your cluster rejects GPU partitions without --gres.
#
#SBATCH --job-name=jb_compare_rag
#SBATCH --output=slurm/logs/jb_compare-%j.out
#SBATCH --error=slurm/logs/jb_compare-%j.err
#SBATCH --partition=gpu
##SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"

mkdir -p slurm/logs

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"

if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/job_env.local.sh"
fi

echo "[$(date)] STARTING RAG COMPARISON REPORT"

"$PYTHON_BIN" compare_rag_runs.py --summary-path "$PROJECT_DIR/summaries.json"

echo "[$(date)] COMPARISON DONE. CHECK OUTPUT ABOVE FOR RESULTS."
