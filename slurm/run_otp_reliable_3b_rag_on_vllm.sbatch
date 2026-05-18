#!/usr/bin/env bash
# Reliable OTP + RAG ON (offline corpus) via vLLM — matches runtime_reliable_otp_3b_rag_on.json.
#
# Submit:
#   sbatch slurm/run_otp_reliable_3b_rag_on_vllm.sbatch
#
# Same GPU/partition style as run_otp_rag_off_vllm.sbatch.
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_otp_rel3b_rag_vllm
# NOTE: create ./jb_logs before sbatch.
#SBATCH --output=jb_logs/jb_otp_reliable_3b_rag_vllm-%j.out
#SBATCH --error=jb_logs/jb_otp_reliable_3b_rag_vllm-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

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

export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.85}"
export VLLM_MAX_MODEL_LEN="${JB_OTP_VLLM_MAX_MODEL_LEN:-8192}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_main "reliable OTP + RAG (3B) via vLLM"
