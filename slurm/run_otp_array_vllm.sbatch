#!/usr/bin/env bash
# Slurm array: same OTP triplet sweep as run_otp_all_in_one_vllm.sbatch, but each array task
# runs a *disjoint* range of strategy quartets — one vLLM server per task (one GPU per task).
#
# Typical use (4 parallel tasks splitting quartets 1..13):
#   sbatch slurm/run_otp_array_vllm.sbatch
#
# Tune parallelism:
#   #SBATCH --array=0-3      → 4 tasks (edit this line and OTP_ARRAY_NUM_SPLITS below together)
#   export OTP_ARRAY_NUM_SPLITS=4   → must equal array upper_bound + 1
#
# Pin nodes (optional — uncomment or pass sbatch --nodelist=...):
#   sbatch --nodelist=cs-pheno-[03,05,07] slurm/run_otp_array_vllm.sbatch
#
# Same VRAM rule as always: each task starts its *own* vLLM; do not oversubscribe one GPU with
# multiple array tasks unless you know VRAM allows it (nvidia-smi while running).
#
# Prefer this over rewriting the Python pipeline to async: same throughput gains across GPUs with
# simpler debugging ("embarrassingly parallel" quartet ranges). Reserve async refactors for when a
# single GPU must go faster and profiling proves LLM wait time dominates.
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --array=0-3
#
#SBATCH --job-name=jb_otp_arr
#SBATCH --output=jb_logs/jb_otp_array-%A_%a.out
#SBATCH --error=jb_logs/jb_otp_array-%A_%a.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-120:00:00

set -euo pipefail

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

# Must match (#SBATCH --array upper bound - lower bound + 1), e.g. array 0-3 → 4 splits.
OTP_ARRAY_NUM_SPLITS="${OTP_ARRAY_NUM_SPLITS:-4}"
Q_CAP="${OTP_QUARTET_MAX:-13}"
tid="${SLURM_ARRAY_TASK_ID:?}"

if [[ "${OTP_ARRAY_NUM_SPLITS}" -lt 1 ]]; then
  echo "[ERROR] OTP_ARRAY_NUM_SPLITS must be >= 1" >&2
  exit 1
fi

# Ceil(Q_CAP / splits): chunk size per task
chunk=$(( (Q_CAP + OTP_ARRAY_NUM_SPLITS - 1) / OTP_ARRAY_NUM_SPLITS ))
export OTP_QUARTET_START=$(( tid * chunk + 1 ))
export OTP_QUARTET_END=$(( OTP_QUARTET_START + chunk - 1 ))
if [[ "${OTP_QUARTET_END}" -gt "${Q_CAP}" ]]; then
  export OTP_QUARTET_END="${Q_CAP}"
fi

if [[ "${OTP_QUARTET_START}" -gt "${Q_CAP}" ]]; then
  echo "[$(date)] Array task ${tid}: no quartets assigned (start ${OTP_QUARTET_START} > cap ${Q_CAP}). Exiting 0."
  exit 0
fi

unset OTP_QUARTET_COUNT

echo "[$(date)] Array task ${tid}/${OTP_ARRAY_NUM_SPLITS}: quartets ${OTP_QUARTET_START}..${OTP_QUARTET_END} (cap=${Q_CAP})"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_otp_all_quartets_triple "OTP quartets ${OTP_QUARTET_START}-${OTP_QUARTET_END} (array ${tid})"
