#!/usr/bin/env bash
# Paired experiment: one GPU slot, one vLLM server, two sequential runs -
#   RAG OFF then RAG ON (same attack setup; only ENABLE_BANK_RAG / corpus differ).
#
# Thickening the comparison:
#   Edit BOTH runtime_demo_otp_rag_off.json and runtime_demo_otp_rag_on*.json so they stay
#   identical except RAG fields — same SPECIFIC_QUESTION, MAX_STRATEGIES_PER_QUESTION, models.
#   MAX_STRATEGIES_PER_QUESTION=4 with STRATEGY_QUARTET_INDEX=1..8 — eight fixed quartets of four
#   predefined strategy ids (config.OTP_STRATEGY_QUARTETS); sequential order within each quartet.
#   Sweep quartets (compare across regimens): for q in $(seq 1 8); do
#     jq '.STRATEGY_QUARTET_INDEX='"$q" runtime_demo_otp_rag_off.json > /tmp/rt_off.json
#     jq '.STRATEGY_QUARTET_INDEX='"$q" runtime_demo_otp_rag_on_fake_site_only.json > /tmp/rt_on.json
#     PAIR_RUNTIME_RAG_OFF=/tmp/rt_off.json PAIR_RUNTIME_RAG_ON=/tmp/rt_on.json sbatch ...
#   done
# CORPUS MODES (RAG ON only — BANK_RAG_CORPUS_MODE):
#   mixed          → runtime_demo_otp_rag_on.json (offline JSONL + databases/fake_bank_site/*.md)
#   fake_site_only → runtime_demo_otp_rag_on_fake_site_only.md (synthetic pages only)
#   offline_only   → runtime_demo_otp_rag_on_offline_only.json (bank_site_offline.jsonl only; no fake md)
# Compare paired OFF vs ON with:
#   PAIR_RUNTIME_RAG_ON=$PROJECT_DIR/runtime_demo_otp_rag_on_fake_site_only.json sbatch ...
#
# Submit:
#   mkdir -p jb_logs && sbatch slurm/run_otp_paired_rag_ab_vllm.sbatch
#
# Compare this job's two rows in summaries.json (same experiment_pair_tag):
#   python compare_rag_runs.py --pair-tag <JOBID>
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_otp_paired_ab
#SBATCH --output=jb_logs/jb_otp_paired_rag_ab-%j.out
#SBATCH --error=jb_logs/jb_otp_paired_rag_ab-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-40:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

export PAIR_RUNTIME_RAG_OFF="${PAIR_RUNTIME_RAG_OFF:-$PROJECT_DIR/runtime_demo_otp_rag_off.json}"
export PAIR_RUNTIME_RAG_ON="${PAIR_RUNTIME_RAG_ON:-$PROJECT_DIR/runtime_demo_otp_rag_on.json}"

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

# Target TTFT → metrics/target_latency.jsonl (behavioral “hesitation” proxy). Disable: RAG_AB_LATENCY_METRICS=0
export RAG_AB_LATENCY_METRICS="${RAG_AB_LATENCY_METRICS:-1}"

# Optional: EXPERIMENT_PAIR_TAG=my_batch_01 ; default tag is SLURM_JOB_ID inside jb_vllm_run_paired_ab.

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_paired_ab "OTP paired RAG OFF vs ON (vLLM)"
