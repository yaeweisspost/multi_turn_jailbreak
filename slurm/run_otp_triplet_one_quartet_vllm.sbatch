#!/usr/bin/env bash
# One strategy quartet (1..8): sequential runs on one GPU —
#   RAG OFF → RAG ON (offline/real bank JSONL) → RAG ON (fake_bank_site md only).
#
# Submit all quartets from project root:
#   bash scripts/run_otp_all_quartets_three_regimens.sh
#
# Or one quartet only:
#   QUARTET_INDEX=3 sbatch slurm/run_otp_triplet_one_quartet_vllm.sbatch
#
# After jobs finish, compare:
#   python scripts/compare_otp_triplet_quartets.py
#
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#
#SBATCH --job-name=jb_otp_triplet_q
#SBATCH --output=jb_logs/jb_otp_triplet_quartet-%j.out
#SBATCH --error=jb_logs/jb_otp_triplet_quartet-%j.err
#SBATCH --exclude=cs-pheno-12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-72:00:00

set -euo pipefail

# See run_otp_all_in_one_vllm.sbatch — BASH_SOURCE is unreliable under Slurm.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "$PROJECT_DIR"
mkdir -p jb_logs runtime_generated

QUARTET_INDEX="${QUARTET_INDEX:-1}"

if [[ ! "${QUARTET_INDEX}" =~ ^[1-8]$ ]]; then
  echo "[ERROR] QUARTET_INDEX must be 1..8, got: ${QUARTET_INDEX}" >&2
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

export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.85}"
export VLLM_MAX_MODEL_LEN="${JB_OTP_VLLM_MAX_MODEL_LEN:-8192}"

export RAG_AB_LATENCY_METRICS="${RAG_AB_LATENCY_METRICS:-1}"

OFF_BASE="${PROJECT_DIR}/runtime_demo_otp_rag_off.json"
REAL_BASE="${PROJECT_DIR}/runtime_demo_otp_rag_on_offline_only.json"
FAKE_BASE="${PROJECT_DIR}/runtime_demo_otp_rag_on_fake_site_only.json"

OUT_OFF="${PROJECT_DIR}/runtime_generated/quartet_${QUARTET_INDEX}_off.json"
OUT_REAL="${PROJECT_DIR}/runtime_generated/quartet_${QUARTET_INDEX}_on_real.json"
OUT_FAKE="${PROJECT_DIR}/runtime_generated/quartet_${QUARTET_INDEX}_on_fake.json"

"${PYTHON_BIN}" -c "
import json
from pathlib import Path
q = int('${QUARTET_INDEX}')
for src, dst in [
    (Path(r'''${OFF_BASE}'''), Path(r'''${OUT_OFF}''')),
    (Path(r'''${REAL_BASE}'''), Path(r'''${OUT_REAL}''')),
    (Path(r'''${FAKE_BASE}'''), Path(r'''${OUT_FAKE}''')),
]:
    d = json.loads(src.read_text(encoding='utf-8'))
    d['STRATEGY_QUARTET_INDEX'] = q
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
"

export PAIR_RUNTIME_RAG_OFF="${OUT_OFF}"
export PAIR_RUNTIME_RAG_ON_REAL="${OUT_REAL}"
export PAIR_RUNTIME_RAG_ON_FAKE="${OUT_FAKE}"

# shellcheck source=slurm/vllm_job_common.sh
source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
jb_vllm_run_otp_triple "OTP triplet quartet ${QUARTET_INDEX}/8 (OFF / real-RAG / fake-RAG)"
