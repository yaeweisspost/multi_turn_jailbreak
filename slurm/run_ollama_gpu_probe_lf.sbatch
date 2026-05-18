#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Optional: request a specific GPU feature (cluster values: gtx_1080, rtx_2080, rtx_3090, rtx_4090, rtx_6000, titan_rtx, tesla_p100)
##SBATCH --constraint=rtx_4090
#SBATCH --job-name=jb_ollama_probe
#SBATCH --output=slurm/logs/jb_ollama_gpu_probe-%j.out
#SBATCH --error=slurm/logs/jb_ollama_gpu_probe-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-00:30:00

set -euo pipefail

PROJECT_DIR="/home/weissyae/multi_turn_jailbreak-main"
cd "$PROJECT_DIR"
mkdir -p slurm/logs

if [[ -f "${PROJECT_DIR}/slurm/job_env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/slurm/job_env.local.sh"
fi

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_BASE_URL="http://127.0.0.1:11434"

# shellcheck source=slurm/ollama_job_common.sh
source "${PROJECT_DIR}/slurm/ollama_job_common.sh"

if [[ -z "${OLLAMA_BIN:-}" ]]; then
  echo "[ERROR] Ollama binary not found. Set OLLAMA_INSTALL_DIR or install ollama." >&2
  exit 1
fi

PROBE_MODEL="${PROBE_MODEL:-qwen2.5:3b-instruct}"
OLLAMA_INSTALL_DIR="${OLLAMA_INSTALL_DIR:-/home/weissyae/opt/ollama}"
PROB_LOG_BASE="${PROJECT_DIR}/slurm/logs/ollama-gpu-probe-${SLURM_JOB_ID:-local}"

echo "=============================================="
echo "Ollama GPU probe  job=${SLURM_JOB_ID:-local}  node=${SLURM_JOB_NODELIST:-unknown}"
echo "=============================================="
date
echo "PROBE_MODEL=${PROBE_MODEL}"
echo "OLLAMA_LLM_LIBRARY (after common.sh)=${OLLAMA_LLM_LIBRARY:-}"
echo "JB_UNSET_CUDA_VISIBLE_DEVICES=${JB_UNSET_CUDA_VISIBLE_DEVICES:-}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
echo
echo "---- SLURM / GPU -----------------------------------------"
scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | head -20 || true
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-empty}"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || echo "nvidia-smi missing"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || true
[[ -r /proc/driver/nvidia/version ]] && cat /proc/driver/nvidia/version || true
echo
echo "---- ldd libggml-cuda (v12 / v13) ------------------------"
for gg in "${OLLAMA_INSTALL_DIR}/lib/ollama/cuda_v12/libggml-cuda.so" "${OLLAMA_INSTALL_DIR}/lib/ollama/cuda_v13/libggml-cuda.so"; do
  if [[ -f "${gg}" ]]; then
    echo ">>> ${gg}"
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" ldd "${gg}" 2>&1 | sed 's/^/  /' || true
  else
    echo "MISSING ${gg}"
  fi
done

probe_start_ollama() {
  local variant="$1"
  local prob_log="${PROB_LOG_BASE}-${variant}.log"
  export OLLAMA_LLM_LIBRARY="${variant}"
  echo
  echo "==== Starting Ollama with OLLAMA_LLM_LIBRARY=${variant} log=${prob_log} ===="
  : >"${prob_log}"
  if [[ "${JB_UNSET_CUDA_VISIBLE_DEVICES:-0}" == 1 ]]; then
    nohup env -u CUDA_HOME -u CUDA_VISIBLE_DEVICES \
      LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" OLLAMA_HOST="${OLLAMA_HOST}" OLLAMA_LLM_LIBRARY="${OLLAMA_LLM_LIBRARY}" \
      "${OLLAMA_BIN}" serve >>"${prob_log}" 2>&1 &
  else
    nohup env -u CUDA_HOME \
      LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" OLLAMA_HOST="${OLLAMA_HOST}" OLLAMA_LLM_LIBRARY="${OLLAMA_LLM_LIBRARY}" \
      "${OLLAMA_BIN}" serve >>"${prob_log}" 2>&1 &
  fi
  _JB_OLLAMA_SERVE_PID=$!
  local i
  for i in $(seq 1 90); do
    if curl -sSf "${OLLAMA_BASE_URL}/api/tags" >/dev/null 2>&1; then
      echo "Ollama up after ${i}s"
      return 0
    fi
    if ! kill -0 "${_JB_OLLAMA_SERVE_PID}" 2>/dev/null; then
      echo "[ERROR] ollama serve died early — tail ${prob_log}:" >&2
      tail -40 "${prob_log}" >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "[ERROR] ollama not reachable in 90s" >&2
  tail -40 "${prob_log}" >&2 || true
  return 1
}

probe_one_run() {
  local variant="$1"
  local prob_log="${PROB_LOG_BASE}-${variant}.log"
  _jb_kill_local_ollama 2>/dev/null || true
  _JB_OLLAMA_SERVE_PID=""
  sleep 1
  probe_start_ollama "${variant}" || return 1
  echo "Pull / run short probe..."
  _jb_ollama_exec "${OLLAMA_BIN}" pull "${PROBE_MODEL}" >/dev/null 2>&1 || true
  if command -v timeout >/dev/null 2>&1; then
    timeout 120 _jb_ollama_exec "${OLLAMA_BIN}" run "${PROBE_MODEL}" "Say exactly: PROBE_OK" >/dev/null 2>&1 || true
  else
    _jb_ollama_exec "${OLLAMA_BIN}" run "${PROBE_MODEL}" "Say exactly: PROBE_OK" >/dev/null 2>&1 || true
  fi
  echo "--- grep ${prob_log} (GPU vs CPU hints) ---"
  grep -E 'inference compute|msg="model weights"|GPULayers|library=' "${prob_log}" 2>/dev/null | head -30 || echo "(no matching lines)"
  _jb_kill_local_ollama 2>/dev/null || true
  _JB_OLLAMA_SERVE_PID=""
  sleep 2
}

echo
echo "---- Run A: cuda_v12 --------------------------------------"
probe_one_run "cuda_v12" || true
echo
echo "---- Run B: cuda_v13 --------------------------------------"
probe_one_run "cuda_v13" || true
echo
echo "Ollama logs per variant:"
echo "  ${PROB_LOG_BASE}-cuda_v12.log"
echo "  ${PROB_LOG_BASE}-cuda_v13.log"
echo "DONE $(date)"
