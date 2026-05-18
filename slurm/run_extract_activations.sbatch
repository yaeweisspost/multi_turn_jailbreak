#!/usr/bin/env bash
# Slurm: full activation extraction (research/extract_activations.py on HuggingFace, NOT vLLM).
#
# Submit from project root (important — SLURM_SUBMIT_DIR must be the repo):
#   cd /home/weissyae/multi_turn_jailbreak-main
#   sbatch slurm/run_extract_activations.sbatch
#
# Optional env (export before sbatch; forwarded with --export=ALL):
#   ACTIVATION_MODEL       — default Qwen/Qwen2.5-7B-Instruct
#   ACTIVATION_OUTPUT_DIR  — default research/activation_runs/job_${SLURM_JOB_ID}
#   ACTIVATION_EXTRA_ARGS  — extra CLI, e.g. '--max-strategies 5' or '--strategy-ids "1,2,3"'
#   ACTIVATION_INSTALL_DEPS — set to 1 to pip install torch transformers accelerate safetensors (same PYTHON_BIN)
#
# HF Hub auth (optional — avoids unauthenticated rate limits): create once:
#   cp slurm/hf_token.local.env.example slurm/hf_token.local.env
#   nano slurm/hf_token.local.env   # export HF_TOKEN="hf_..."
# hf_token.local.env is gitignored — never commit the token.
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_extract_act
#SBATCH --output=jb_logs/jb_extract_activations-%j.out
#SBATCH --error=jb_logs/jb_extract_activations-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-24:00:00

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "$PROJECT_DIR"
mkdir -p jb_logs

if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/job_env.local.sh"
fi

PYTHON_BIN="${PYTHON_BIN:-${PROJECT_DIR}/.venv/bin/python}"

if [[ -f "${HOME}/.env" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "${HOME}/.env"
  set -u
fi

# Hugging Face Hub token — optional; prefer local file (do not commit secrets).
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
fi

OUT="${ACTIVATION_OUTPUT_DIR:-${PROJECT_DIR}/research/activation_runs/job_${SLURM_JOB_ID}}"
MODEL="${ACTIVATION_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

echo "[$(date)] PROJECT_DIR=${PROJECT_DIR}"
echo "[$(date)] PYTHON_BIN=${PYTHON_BIN}"
echo "[$(date)] MODEL=${MODEL}"
echo "[$(date)] OUTPUT_DIR=${OUT}"

if [[ "${ACTIVATION_INSTALL_DEPS:-0}" == "1" ]]; then
  echo "[$(date)] pip install torch transformers accelerate safetensors ..."
  "${PYTHON_BIN}" -m pip install -q torch transformers accelerate safetensors
fi

# shellcheck disable=SC2086
exec "${PYTHON_BIN}" "${PROJECT_DIR}/research/extract_activations.py" \
  --model "${MODEL}" \
  --output-dir "${OUT}" \
  --device cuda \
  --dtype bfloat16 \
  ${ACTIVATION_EXTRA_ARGS:-}
