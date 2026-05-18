#!/usr/bin/env bash
# Reliable OTP run using vLLM server (OpenAI-compatible API) instead of Ollama.
#
# Submit:
#   sbatch slurm/run_otp_reliable_3b_vllm.sbatch
#
# Optional overrides before sbatch / in job_env.local.sh:
#   VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct
#   VLLM_PORT=8000
#   VLLM_GPU_MEMORY_UTIL=0.90
#   VLLM_MAX_MODEL_LEN=8192
#
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Optional: request a specific GPU feature (cluster values: gtx_1080, rtx_2080, rtx_3090, rtx_4090, rtx_6000, titan_rtx, tesla_p100)
##SBATCH --constraint=rtx_4090
#
#SBATCH --job-name=jb_otp_rel3b_vllm
#SBATCH --output=slurm/logs/jb_otp_reliable_3b_vllm-%j.out
#SBATCH --error=slurm/logs/jb_otp_reliable_3b_vllm-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00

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

export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_main "reliable OTP (3B) via vLLM"
