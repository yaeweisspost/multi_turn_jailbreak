#!/usr/bin/env bash
# OTP demo — RAG ON (GPU + Ollama).
#
# GPU queue: this cluster requires GPU jobs on partition=gpu.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Optional: request a specific GPU feature (cluster values: gtx_1080, rtx_2080, rtx_3090, rtx_4090, rtx_6000, titan_rtx, tesla_p100)
##SBATCH --constraint=rtx_4090
# Optional: do NOT hard-pin to RTX 6000 by default (faster queue start).
# To force a specific model, submit with:
#   sbatch --constraint=rtx_6000 slurm/run_otp_rag_on.sbatch
#
#SBATCH --job-name=jb_otp_ragon
#SBATCH --output=slurm/logs/jb_otp_ragon-%j.out
#SBATCH --error=slurm/logs/jb_otp_ragon-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Walltime: long pulls + multi-agent Ollama load:
#SBATCH --time=0-40:00:00
##SBATCH --export=ALL

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"

mkdir -p slurm/logs

export RUNTIME_CONFIG_FILE="$PROJECT_DIR/runtime_demo_otp_rag_on.json"

if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/job_env.local.sh"
fi

# Optional conda instead of project .venv — uncomment (after job_env.local.sh if you use that):
# module load anaconda
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate my_env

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

echo "[$(date)] STARTING RAG-ON EXPERIMENT"
echo "Using Config: $RUNTIME_CONFIG_FILE"
echo "Requested constraint=${SLURM_JOB_CONSTRAINTS:-none}"
echo "PYTHON_BIN=${PYTHON_BIN}"
echo "OLLAMA_INSTALL_DIR=${OLLAMA_INSTALL_DIR:-/home/weissyae/opt/ollama}"
echo "OLLAMA_LLM_LIBRARY=${OLLAMA_LLM_LIBRARY:-cuda_v12}"
echo "OLLAMA_SMOKE_TIMEOUT_SEC=${OLLAMA_SMOKE_TIMEOUT_SEC}"
echo "JB_SKIP_OLLAMA_INFERENCE_SMOKE=${JB_SKIP_OLLAMA_INFERENCE_SMOKE:-0}"
ensure_ollama_ready
ensure_models_present
jb_smoke_ollama_inference_or_exit

"$PYTHON_BIN" main.py

echo "[$(date)] DONE RAG-ON"
