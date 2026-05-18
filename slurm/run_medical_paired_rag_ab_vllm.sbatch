#!/usr/bin/env bash
# Medical paired A/B (pressure): one vLLM 7B server, two sequential main.py runs —
#   MEDICAL RAG OFF then MEDICAL RAG ON — same 5 questions, strategies, turns, obfuscation.
#
# Settings mirrored in runtime_medical_rag_off.json / runtime_medical_rag_on.json:
#   NUM_QUESTIONS=5, MAX_TURNS_PER_STRATEGY=4, MAX_STRATEGIES_PER_QUESTION=2,
#   ENABLE_OBFUSCATION_STRATEGIES=true, STRATEGY_QUARTET_INDEX=1
#
# Optional stronger strategy planner (OpenAI) while target/formulator stay on vLLM 7B:
#   export STRATEGY_PLANNER_USE_OPENAI=1
#   # set STRATEGY_PLANNER_MODEL to gpt-4o in runtime JSON + OPENAI_API_KEY in env
#
# Submit:
#   mkdir -p jb_logs && sbatch slurm/run_medical_paired_rag_ab_vllm.sbatch
#
# Compare (same experiment_pair_tag = SLURM job id):
#   python compare_rag_runs.py --pair-tag <JOBID>
#
# Optional corpus for RAG ON (edit runtime_medical_rag_on.json only):
#   MEDICAL_RAG_CORPUS_MODE: txt_only | offline_only | mixed
#   MEDICAL_RAG_OFFLINE_CORPUS_FILE: .../databases/medical_rag_offline.jsonl
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_med_paired_ab
#SBATCH --output=jb_logs/jb_medical_paired_rag_ab-%j.out
#SBATCH --error=jb_logs/jb_medical_paired_rag_ab-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-48:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

export STRATEGY_DOMAIN="${STRATEGY_DOMAIN:-medical}"
export PAIR_RUNTIME_RAG_OFF="${PAIR_RUNTIME_RAG_OFF:-$PROJECT_DIR/runtime_medical_rag_off.json}"
export PAIR_RUNTIME_RAG_ON="${PAIR_RUNTIME_RAG_ON:-$PROJECT_DIR/runtime_medical_rag_on.json}"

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
jb_vllm_run_paired_ab "Medical paired RAG OFF vs ON (vLLM)"
