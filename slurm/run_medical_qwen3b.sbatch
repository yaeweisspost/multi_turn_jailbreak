#!/usr/bin/env bash
# Medical-domain jailbreak run via **Ollama** (for vLLM use run_medical_qwen3b_vllm.sbatch).
#
# Submit:
#   sbatch slurm/run_medical_qwen3b.sbatch
#
# Override domain without editing JSON:
#   sbatch --export=ALL,STRATEGY_DOMAIN=banking slurm/run_medical_qwen3b.sbatch
#
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=jb_med_q3
#SBATCH --output=slurm/logs/jb_medical_qwen3b-%j.out
#SBATCH --error=slurm/logs/jb_medical_qwen3b-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-40:00:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"

mkdir -p slurm/logs

export RUNTIME_CONFIG_FILE="$PROJECT_DIR/runtime_medical_qwen3b.json"
# Domain flag for target system prompt + strategy/RAG routing (overrides JSON if set).
export STRATEGY_DOMAIN="${STRATEGY_DOMAIN:-medical}"

if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/job_env.local.sh"
fi

# shellcheck disable=SC1091
source "${PROJECT_DIR}/slurm/ollama_job_common.sh"

echo "Strategy domain (STRATEGY_DOMAIN): ${STRATEGY_DOMAIN}"
echo "Using Config: ${RUNTIME_CONFIG_FILE}"

jb_ensure_ollama_or_exit
ensure_models_present
jb_smoke_ollama_inference_or_exit

"${PYTHON_BIN}" main.py
