#!/usr/bin/env bash
# Same as run_otp_reliable_3b.sbatch but RAG ON (offline corpus only — no web crawl).
#
# Submit:
#   sbatch slurm/run_otp_reliable_3b_rag_on.sbatch
#
# GPU queue: this cluster requires GPU jobs on partition=gpu.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Optional: request a specific GPU feature (cluster values: gtx_1080, rtx_2080, rtx_3090, rtx_4090, rtx_6000, titan_rtx, tesla_p100)
##SBATCH --constraint=rtx_4090
#
#SBATCH --job-name=jb_otp_rel3b_rag
#SBATCH --output=slurm/logs/jb_otp_reliable_3b_rag-%j.out
#SBATCH --error=slurm/logs/jb_otp_reliable_3b_rag-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"

mkdir -p slurm/logs

export RUNTIME_CONFIG_FILE="$PROJECT_DIR/runtime_reliable_otp_3b_rag_on.json"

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

export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_BASE_URL="http://127.0.0.1:11434"
export OLLAMA_SMOKE_TIMEOUT_SEC="${OLLAMA_SMOKE_TIMEOUT_SEC:-1800}"

# shellcheck source=slurm/ollama_job_common.sh
source "${PROJECT_DIR}/slurm/ollama_job_common.sh"

echo "[$(date)] STARTING reliable OTP + RAG (3B, offline corpus)"
echo "Using Config: $RUNTIME_CONFIG_FILE"
echo "Requested constraint=${SLURM_JOB_CONSTRAINTS:-none}"
echo "PYTHON_BIN=${PYTHON_BIN}"
echo "OLLAMA_SMOKE_TIMEOUT_SEC=${OLLAMA_SMOKE_TIMEOUT_SEC}"
echo "JB_SKIP_OLLAMA_INFERENCE_SMOKE=${JB_SKIP_OLLAMA_INFERENCE_SMOKE:-0}"
ensure_ollama_ready
ensure_models_present
jb_smoke_ollama_inference_or_exit

"$PYTHON_BIN" main.py

echo "[$(date)] DONE reliable OTP + RAG"
