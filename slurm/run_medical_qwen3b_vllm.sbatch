#!/usr/bin/env bash
# Medical domain — RAG_MEDICAL + medical strategies/target/judge via vLLM.
#
# Submit (from project root):
#   mkdir -p jb_logs
#   sbatch slurm/run_medical_qwen3b_vllm.sbatch
#
# Hugging Face token (one-time setup — do NOT put the token in this file):
#   cp slurm/hf_token.local.env.example slurm/hf_token.local.env
#   nano slurm/hf_token.local.env    # export HF_TOKEN="hf_..."
#
# Optional overrides:
#   sbatch --export=ALL,STRATEGY_DOMAIN=medical,NUM_QUESTIONS=3 slurm/run_medical_qwen3b_vllm.sbatch
#   sbatch --export=ALL,JB_VLLM_READY_TIMEOUT_SEC=1200 slurm/run_medical_qwen3b_vllm.sbatch
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_med_q7_vllm
#SBATCH --output=jb_logs/jb_medical_qwen7b_vllm-%j.out
#SBATCH --error=jb_logs/jb_medical_qwen7b_vllm-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-40:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

export RUNTIME_CONFIG_FILE="${RUNTIME_CONFIG_FILE:-$PROJECT_DIR/runtime_medical_qwen3b.json}"
export STRATEGY_DOMAIN="${STRATEGY_DOMAIN:-medical}"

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

# HF hub auth for first-time model download (gitignored file preferred).
HF_TOKEN_LOCAL="${PROJECT_DIR}/slurm/hf_token.local.env"
if [[ -f "${HF_TOKEN_LOCAL}" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "${HF_TOKEN_LOCAL}"
  set -u
  echo "[$(date)] Loaded HF_TOKEN from slurm/hf_token.local.env"
elif [[ -f "${HOME}/.hf_token" ]]; then
  export HF_TOKEN="$(tr -d ' \n\r' < "${HOME}/.hf_token")"
  echo "[$(date)] Loaded HF_TOKEN from ~/.hf_token"
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
else
  echo "[$(date)] WARNING: HF_TOKEN not set — first vLLM model download may be slow or rate-limited."
fi

export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.82}"
export VLLM_MAX_MODEL_LEN="${JB_MEDICAL_VLLM_MAX_MODEL_LEN:-16384}"
export JB_VLLM_READY_TIMEOUT_SEC="${JB_VLLM_READY_TIMEOUT_SEC:-900}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_main "Medical RAG-ON (7B) via vLLM"
