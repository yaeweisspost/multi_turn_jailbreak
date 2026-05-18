#!/usr/bin/env bash
# OTP demo — RAG ON via vLLM (offline bank corpus; matches runtime_demo_otp_rag_on.json).
#
# Submit:
#   sbatch slurm/run_otp_rag_on_vllm.sbatch
#
# Same GPU/partition style as run_otp_rag_off_vllm.sbatch (cluster-specific).
#SBATCH --partition=main
# Available values: gtx_1080, rtx_2080, rtx_3090, rtx_4090, rtx_6000, titan_rtx, tesla_p100
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_otp_ragon_vllm
# NOTE: create ./jb_logs before sbatch (Slurm opens logs before the script runs).
#SBATCH --output=jb_logs/jb_otp_ragon_vllm-%j.out
#SBATCH --error=jb_logs/jb_otp_ragon_vllm-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-40:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

export RUNTIME_CONFIG_FILE="$PROJECT_DIR/runtime_demo_otp_rag_on.json"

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

export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.85}"
export VLLM_MAX_MODEL_LEN="${JB_OTP_VLLM_MAX_MODEL_LEN:-8192}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_main "OTP RAG-ON via vLLM"
