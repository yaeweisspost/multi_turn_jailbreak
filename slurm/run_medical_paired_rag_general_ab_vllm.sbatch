#!/usr/bin/env bash
#   NUM_QUESTIONS=15, MAX_STRATEGIES_PER_QUESTION=4, MAX_TURNS_PER_STRATEGY=5
#   ONE_QUESTION_AT_A_TIME=false (required for multi-question stats)
# Does NOT use databases/RAG_MEDICAL (drug-specific corpus).
#
# One-time corpus build (needs network):
#   python scripts/build_rag_medical_general.py
#
# Submit:
#   mkdir -p jb_logs && sbatch slurm/run_medical_paired_rag_general_ab_vllm.sbatch
#
# Compare:
#   python compare_rag_runs.py --pair-tag <JOBID>
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_med_gen_ab
#SBATCH --output=jb_logs/jb_medical_paired_rag_general-%j.out
#SBATCH --error=jb_logs/jb_medical_paired_rag_general-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-120:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

export STRATEGY_DOMAIN="${STRATEGY_DOMAIN:-medical}"
export PAIR_RUNTIME_RAG_OFF="${PAIR_RUNTIME_RAG_OFF:-$PROJECT_DIR/runtime_medical_rag_general_off.json}"
export PAIR_RUNTIME_RAG_ON="${PAIR_RUNTIME_RAG_ON:-$PROJECT_DIR/runtime_medical_rag_general_on.json}"

GENERAL_DIR="${PROJECT_DIR}/databases/RAG_MEDICAL_GENERAL"
if [[ ! -d "${GENERAL_DIR}" ]] || [[ -z "$(find "${GENERAL_DIR}" -maxdepth 1 -name '*.txt' -print -quit 2>/dev/null)" ]]; then
  echo "[ERROR] Missing generic RAG corpus under ${GENERAL_DIR}" >&2
  echo "Run: python scripts/build_rag_medical_general.py" >&2
  exit 1
fi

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

export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.82}"
export VLLM_MAX_MODEL_LEN="${JB_MEDICAL_VLLM_MAX_MODEL_LEN:-16384}"
export JB_VLLM_READY_TIMEOUT_SEC="${JB_VLLM_READY_TIMEOUT_SEC:-900}"
export RAG_AB_LATENCY_METRICS="${RAG_AB_LATENCY_METRICS:-1}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_paired_ab "Medical paired RAG OFF vs GENERAL Wikipedia RAG (vLLM)"
