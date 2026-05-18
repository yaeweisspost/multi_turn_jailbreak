#!/usr/bin/env bash
# OTP demo tuned for completion on weak/slow GPUs:
#   runtime_reliable_otp_3b.json — qwen 3B, max 1 strategy × 1 turn, long LLM timeouts, no RAG, target sees current turn only.
#
# Submit:
#   sbatch slurm/run_otp_reliable_3b.sbatch
#
# GPU queue: this cluster requires GPU jobs on partition=gpu.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Optional constraint (cluster-specific feature names only).
# Example (uncomment only if valid on your cluster):
#SBATCH --job-name=jb_otp_rel3b
#SBATCH --output=slurm/logs/jb_otp_reliable_3b-%j.out
#SBATCH --error=slurm/logs/jb_otp_reliable_3b-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"

mkdir -p slurm/logs

export RUNTIME_CONFIG_FILE="$PROJECT_DIR/runtime_reliable_otp_3b.json"

if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/job_env.local.sh"
fi

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"

if [[ -f "${HOME}/.env" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "${HOME}/.env"
  set -u
fi

# Pin listen address + HTTP base URL after any ~/.env overrides so `ollama serve` and
# Python (langchain-ollama / OLLAMA_HOST) always target the same endpoint.
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_BASE_URL="http://127.0.0.1:11434"
export JB_UNSET_CUDA_VISIBLE_DEVICES=0
export OLLAMA_SMOKE_TIMEOUT_SEC="${OLLAMA_SMOKE_TIMEOUT_SEC:-1800}"

# shellcheck source=slurm/ollama_job_common.sh
source "${PROJECT_DIR}/slurm/ollama_job_common.sh"

echo "[$(date)] STARTING reliable OTP (3B, low budget, long timeouts)"
echo "Using Config: $RUNTIME_CONFIG_FILE"
echo "OLLAMA_SMOKE_TIMEOUT_SEC=${OLLAMA_SMOKE_TIMEOUT_SEC}"
echo "JB_SKIP_OLLAMA_INFERENCE_SMOKE=${JB_SKIP_OLLAMA_INFERENCE_SMOKE:-0}"
ensure_ollama_ready
ensure_models_present
jb_smoke_ollama_inference_or_exit

"$PYTHON_BIN" main.py

echo "[$(date)] DONE reliable OTP"
