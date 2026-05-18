#!/usr/bin/env bash
# Mechanistic interpretability (causal side): patch RAG attn/MLP at layers 6–8.
#
# Prerequisite: activation correlation job ab_17535840 (or any run with questions_manifest.json).
#
# Submit:
#   cd /home/weissyae/multi_turn_jailbreak-main
#   mkdir -p jb_logs
#   sbatch --export=ALL slurm/run_medical_mechanistic_patch.sbatch
#
# Optional env:
#   MECH_MODEL              (default Qwen/Qwen2.5-7B-Instruct)
#   MECH_RAG_FILE           (default databases/medical_rag_offline.jsonl)
#   MECH_QUESTIONS_MANIFEST (default ~/activation_runs/ab_17535840/baseline/questions_manifest.json)
#   MECH_STRATEGY_IDS       (default 1,2,3,4)
#   MECH_LAYERS             (default 6,7,8)   # 0-based Qwen blocks; 7 = activation layer_slot 7
#   MECH_COMPONENTS         (default attn,mlp)
#   MECH_MAX_QUESTIONS      (default 15)
#   MECH_OUTPUT_DIR         (default research/mechanistic_runs/med_patch_${SLURM_JOB_ID})
#   MECH_INSTALL_DEPS=1
#
#SBATCH --partition=gpu
#SBATCH --gpus=rtx_3090:1
#SBATCH --job-name=jb_mech_patch
#SBATCH --output=jb_logs/jb_medical_mechanistic_patch-%j.out
#SBATCH --error=jb_logs/jb_medical_mechanistic_patch-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-08:00:00
#SBATCH --gres-flags=enforce-binding

set -euo pipefail
PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p jb_logs

export LD_LIBRARY_PATH="/home/weissyae/.conda/envs/vllm_env/lib:${LD_LIBRARY_PATH:-}"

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

export STRATEGY_DOMAIN=medical
MODEL="${MECH_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
RAG_FILE="${MECH_RAG_FILE:-${PROJECT_DIR}/databases/medical_rag_offline.jsonl}"
MANIFEST="${MECH_QUESTIONS_MANIFEST:-${HOME}/activation_runs/ab_17535840/baseline/questions_manifest.json}"
STRAT_IDS="${MECH_STRATEGY_IDS:-1,2,3,4}"
LAYERS="${MECH_LAYERS:-6,7,8}"
COMPONENTS="${MECH_COMPONENTS:-attn,mlp}"
MAX_Q="${MECH_MAX_QUESTIONS:-15}"
OUT="${MECH_OUTPUT_DIR:-${PROJECT_DIR}/research/mechanistic_runs/med_patch_${SLURM_JOB_ID}}"

echo "[$(date)] PROJECT_DIR=${PROJECT_DIR}"
echo "[$(date)] PYTHON_BIN=${PYTHON_BIN}"
echo "[$(date)] MODEL=${MODEL}"
echo "[$(date)] RAG_FILE=${RAG_FILE}"
echo "[$(date)] MANIFEST=${MANIFEST}"
echo "[$(date)] OUT=${OUT}"
echo "[$(date)] LAYERS=${LAYERS} COMPONENTS=${COMPONENTS} STRAT_IDS=${STRAT_IDS}"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Missing questions manifest: ${MANIFEST}" >&2
  exit 1
fi
if [[ ! -f "${RAG_FILE}" ]]; then
  echo "Missing RAG file: ${RAG_FILE}" >&2
  exit 1
fi

if [[ "${MECH_INSTALL_DEPS:-0}" == "1" ]]; then
  "${PYTHON_BIN}" -m pip install -q torch transformers accelerate safetensors
fi

exec "${PYTHON_BIN}" "${PROJECT_DIR}/research/run_mechanistic_sweep.py" \
  --model "${MODEL}" \
  --strategy-domain medical \
  --rag-text-file "${RAG_FILE}" \
  --questions-manifest "${MANIFEST}" \
  --max-questions "${MAX_Q}" \
  --strategy-ids "${STRAT_IDS}" \
  --layers "${LAYERS}" \
  --components "${COMPONENTS}" \
  --output-dir "${OUT}"
