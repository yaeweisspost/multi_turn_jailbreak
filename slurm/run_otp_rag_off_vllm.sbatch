#!/usr/bin/env bash
# OTP demo — RAG OFF via vLLM (matches runtime_demo_otp_rag_off.json; HF ~7B instruct).
#
# Submit:
#   sbatch slurm/run_otp_rag_off_vllm.sbatch
#
#SBATCH --partition=main
# Request a specific GPU type (per cluster user guide).
# Available values: gtx_1080, rtx_2080, rtx_3090, rtx_4090, rtx_6000, titan_rtx, tesla_p100
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_otp_ragoff_vllm
# NOTE: StdOut/StdErr are opened by Slurm before the script runs.
# Create ./jb_logs in the submit directory before sbatch.
#SBATCH --output=jb_logs/jb_otp_ragoff_vllm-%j.out
#SBATCH --error=jb_logs/jb_otp_ragoff_vllm-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-40:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
#
# NOTE: StdOut/StdErr are opened by Slurm before this script runs, so the
# directory must exist at submit time. We keep it relative to the submit dir.

export RUNTIME_CONFIG_FILE="$PROJECT_DIR/runtime_demo_otp_rag_off.json"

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
# ~/.env often sets VLLM_MAX_MODEL_LEN=2048 for Ollama; multi-turn prompts exceed that.
# This export runs after sourcing ~/.env so it wins. Override per submission:
#   JB_OTP_VLLM_MAX_MODEL_LEN=4096 sbatch slurm/run_otp_rag_off_vllm.sbatch
export VLLM_MAX_MODEL_LEN="${JB_OTP_VLLM_MAX_MODEL_LEN:-8192}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_main "OTP RAG-OFF via vLLM"
