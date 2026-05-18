#!/bin/bash
# Submit OTP RAG-off → RAG-on → compare as a sequential SLURM chain (no parallel writes to summaries.json).
#
# Usage (from repo root):
#   bash slurm/submit_otp_demo_chain.sh
#
# Edit slurm/run_otp_rag_{off,on}.sbatch if your site uses --partition=main,
# --gpus=1 instead of --gres=gpu:1, or #SBATCH --constraint=rtx_6000 (uncomment there).
#
# Optional overrides:
#   - Put exports in slurm/job_env.local.sh (sourced by each GPU job), or
#   - export before sbatch if your cluster forwards env (often needs: sbatch --export=ALL ...)
#       OLLAMA_INSTALL_DIR=/home/you/opt/ollama       # default: /home/weissyae/opt/ollama
#       OLLAMA_MODELS=/path/with/disk/ollama-models   # default: /home/weissyae/opt/ollama-models
#       OLLAMA_BASE_URL=http://127.0.0.1:11434
#
# First-time setup on login node (downloads weights; needs network):
#   export PATH="/home/weissyae/opt/ollama:$PATH"
#   export OLLAMA_MODELS=/home/weissyae/opt/ollama-models
#   ollama pull qwen2.5:7b-instruct
#
# Optional: export JB_VENV=/path/to/.venv (venv must have: pip install -r requirements.txt)
#           or export JB_CONDA_ENV=name

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p slurm/logs
JOB_OFF="$(sbatch --parsable "${ROOT}/slurm/run_otp_rag_off.sbatch")"
echo "Submitted RAG-off: ${JOB_OFF}"
JOB_ON="$(sbatch --parsable --dependency=afterok:"${JOB_OFF}" "${ROOT}/slurm/run_otp_rag_on.sbatch")"
echo "Submitted RAG-on (after ${JOB_OFF}): ${JOB_ON}"
JOB_CMP="$(sbatch --parsable --dependency=afterok:"${JOB_ON}" "${ROOT}/slurm/run_compare_rag.sbatch")"
echo "Submitted compare (after ${JOB_ON}): ${JOB_CMP}"
echo "Logs under slurm/logs/ (job names: jb_otp_ragoff, jb_otp_ragon, jb_compare_rag)"
