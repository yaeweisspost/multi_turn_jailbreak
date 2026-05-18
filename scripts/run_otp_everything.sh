#!/usr/bin/env bash
# One entry point: OTP sweep — quartets × (no-RAG / real-RAG / fake-RAG), single Slurm job by default.
# Default quartet pool size matches config.OTP_STRATEGY_QUARTETS (13); override end/range via OTP_* env.
#
# Parallel throughput: Slurm array across GPUs (slurm/run_otp_array_vllm.sbatch) — simplest win vs async refactors.
# Alternatively: disjoint OTP_QUARTET_START/OTP_QUARTET_END on separate sbatch submissions / nodes.
#
#   bash scripts/run_otp_everything.sh
#
# How many quartets (default: all from OTP_QUARTET_MAX / fixed pool):
#   bash scripts/run_otp_everything.sh --num-quartets 3        # quartets 1,2,3 only
#   OTP_QUARTET_COUNT=4 bash scripts/run_otp_everything.sh       # same via env
#
# Explicit index range (1..OTP_QUARTET_MAX, default 13):
#   bash scripts/run_otp_everything.sh --quartet-start 2 --quartet-end 5
#
# Local (GPU on this machine):
#   LOCAL_RUN=1 bash scripts/run_otp_everything.sh --num-quartets 2
#
# After completion:
#   python scripts/compare_otp_triplet_quartets.py
#   python scripts/analyze_otp_triplet_categories.py
#   python scripts/analyze_otp_triplet_categories.py --strategy-categories
#
# Slurm forwards OTP_* env into the job (--export=ALL).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p jb_logs runtime_generated

SBATCH_BIN="${SBATCH_BIN:-sbatch}"
SBATCH_EXTRA="${SBATCH_EXTRA:-}"
ALL_IN_ONE_BATCH="${PROJECT_DIR}/slurm/run_otp_all_in_one_vllm.sbatch"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --num-quartets|--quartets)
      export OTP_QUARTET_COUNT="${2:?}"
      shift 2
      ;;
    --num-quartets=*|--quartets=*)
      export OTP_QUARTET_COUNT="${1#*=}"
      shift
      ;;
    --quartet-start)
      export OTP_QUARTET_START="${2:?}"
      shift 2
      ;;
    --quartet-start=*)
      export OTP_QUARTET_START="${1#*=}"
      shift
      ;;
    --quartet-end)
      export OTP_QUARTET_END="${2:?}"
      shift 2
      ;;
    --quartet-end=*)
      export OTP_QUARTET_END="${1#*=}"
      shift
      ;;
    -h|--help)
      sed -n '1,40p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] OTP_QUARTET_START=${OTP_QUARTET_START:-} OTP_QUARTET_END=${OTP_QUARTET_END:-} OTP_QUARTET_COUNT=${OTP_QUARTET_COUNT:-}"
  echo "[dry-run] ${SBATCH_BIN} --export=ALL ${SBATCH_EXTRA} ${ALL_IN_ONE_BATCH}"
  exit 0
fi

if [[ "${LOCAL_RUN:-0}" == "1" ]]; then
  if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_DIR}/slurm/job_env.local.sh"
  fi
  export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
  export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
  export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.80}"
  export VLLM_MAX_MODEL_LEN="${JB_OTP_VLLM_MAX_MODEL_LEN:-4096}"
  export RAG_AB_LATENCY_METRICS="${RAG_AB_LATENCY_METRICS:-1}"
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/vllm_job_common.sh"
  jb_vllm_run_otp_all_quartets_triple "OTP quartets (LOCAL_RUN)"
  echo "Done. Then: python scripts/compare_otp_triplet_quartets.py && python scripts/analyze_otp_triplet_categories.py"
  exit 0
fi

# shellcheck disable=SC2086
"${SBATCH_BIN}" --export=ALL ${SBATCH_EXTRA} "${ALL_IN_ONE_BATCH}"
echo "Submitted one job: ${ALL_IN_ONE_BATCH}"
echo "Logs: ${PROJECT_DIR}/jb_logs/jb_otp_all_in_one-<JOBID>.out"
echo "When finished: python scripts/compare_otp_triplet_quartets.py; python scripts/analyze_otp_triplet_categories.py"
