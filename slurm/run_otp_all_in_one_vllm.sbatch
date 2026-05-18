#!/usr/bin/env bash
# Single Slurm job: strategy quartets × (no RAG → real RAG → fake RAG), one vLLM server.
# Default: quartets 1..OTP_QUARTET_MAX (default 13). Limit with env (see jb_vllm_run_otp_all_quartets_triple):
#   OTP_QUARTET_COUNT=N     — run N quartets starting at OTP_QUARTET_START (default 1), capped at OTP_QUARTET_MAX
#   OTP_QUARTET_START / OTP_QUARTET_END — inclusive range; ignored if COUNT is set
#
# Submit from project root:
#   bash scripts/run_otp_everything.sh
#   bash scripts/run_otp_everything.sh --num-quartets 3
#
# Parallel throughput (separate GPUs/nodes): submit multiple jobs with disjoint quartet ranges, e.g.
#   OTP_QUARTET_START=1 OTP_QUARTET_END=4 sbatch slurm/run_otp_all_in_one_vllm.sbatch
#   OTP_QUARTET_START=5 OTP_QUARTET_END=9 sbatch ...
#
# Defaults below favor stable OTP runs: tighter context window (KV), conservative GPU util, target timeout.
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_otp_all_in_one
#SBATCH --output=jb_logs/jb_otp_all_in_one-%j.out
#SBATCH --error=jb_logs/jb_otp_all_in_one-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-120:00:00

set -euo pipefail

# Slurm copies this script to a spool directory; BASH_SOURCE does not point at the repo.
# SLURM_SUBMIT_DIR is the directory from which sbatch was run — use it as the project root.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "$PROJECT_DIR"
mkdir -p jb_logs runtime_generated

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
export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.80}"
export VLLM_MAX_MODEL_LEN="${JB_OTP_VLLM_MAX_MODEL_LEN:-4096}"

export RAG_AB_LATENCY_METRICS="${RAG_AB_LATENCY_METRICS:-1}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_otp_all_quartets_triple "OTP all quartets × triplet (single Slurm job)"
