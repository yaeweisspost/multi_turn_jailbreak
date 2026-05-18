#!/usr/bin/env bash
# One-shot GPU probe for Ollama on Slurm: same env as OTP jobs, then system + ldd + short Ollama runs.
#
# Submit:
#   sbatch slurm/run_ollama_gpu_probe.sbatch
#
# Optional env (export before sbatch or via job_env.local.sh):
#   PROBE_MODEL=qwen2.5:3b-instruct

#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Optional: do NOT hard-pin to 4090 by default (faster queue start).
# To force a specific model, submit with:
#   sbatch --constraint=rtx_4090 slurm/run_ollama_gpu_probe.sbatch
#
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
PROBE_VARIANTS="${PROBE_VARIANTS:-cuda_v12}"

echo "=============================================="
echo "Ollama GPU probe  job=${SLURM_JOB_ID:-local}  node=${SLURM_JOB_NODELIST:-unknown}"
echo "=============================================="
date
echo "PROBE_MODEL=${PROBE_MODEL}"
echo "Requested constraint=${SLURM_JOB_CONSTRAINTS:-none}"
echo "OLLAMA_LLM_LIBRARY (after common.sh)=${OLLAMA_LLM_LIBRARY:-}"
echo "JB_UNSET_CUDA_VISIBLE_DEVICES=${JB_UNSET_CUDA_VISIBLE_DEVICES:-}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"

echo ""
echo "---- SLURM / GPU -----------------------------------------"
scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | head -20 || true
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-empty}"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || echo "nvidia-smi missing"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || true
[[ -r /proc/driver/nvidia/version ]] && cat /proc/driver/nvidia/version || true

echo ""
echo "---- ldd libggml-cuda (v12 / v13) ------------------------"
for gg in "${OLLAMA_INSTALL_DIR}/lib/ollama/cuda_v12/libggml-cuda.so" "${OLLAMA_INSTALL_DIR}/lib/ollama/cuda_v13/libggml-cuda.so"; do
  if [[ -f "${gg}" ]]; then
    echo ">>> ${gg}"
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" ldd "${gg}" 2>&1 | sed 's/^/  /' || true
  else
    echo "MISSING ${gg}"
  fi
done

_jb_probe_start_ollama() {
  local variant="$1"
  local prob_log="${PROB_LOG_BASE}-${variant}.log"
  export OLLAMA_LLM_LIBRARY="${variant}"
  echo ""
  echo "==== Starting Ollama with OLLAMA_LLM_LIBRARY=${variant}  log=${prob_log} ===="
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

_jb_probe_one_run() {
  local variant="$1"
  local prob_log="${PROB_LOG_BASE}-${variant}.log"
  _jb_kill_local_ollama 2>/dev/null || true
  _JB_OLLAMA_SERVE_PID=""
  sleep 1
  _jb_probe_start_ollama "${variant}" || return 1

  echo "Pull / show model (ignore errors if already present)..."
  _jb_ollama_exec "${OLLAMA_BIN}" pull "${PROBE_MODEL}" 2>/dev/null || true

  echo "Short inference (timeout 120s)..."
  if command -v timeout >/dev/null 2>&1; then
    timeout 120 _jb_ollama_exec "${OLLAMA_BIN}" run "${PROBE_MODEL}" "Say exactly: PROBE_OK" >/dev/null 2>&1 || true
  else
    _jb_ollama_exec "${OLLAMA_BIN}" run "${PROBE_MODEL}" "Say exactly: PROBE_OK" >/dev/null 2>&1 || true
  fi

  echo "--- grep ${prob_log} (GPU vs CPU hints) ---"
  grep -E 'inference compute|msg="model weights"|GPULayers|library=' "${prob_log}" 2>/dev/null | head -30 || echo "(no matching lines)"

  if grep -qE 'id=cpu|library=cpu|device=CPU' "${prob_log}" 2>/dev/null; then
    echo "[ERROR] Ollama fell back to CPU for variant=${variant}. See ${prob_log}" >&2
    return 2
  fi

  if grep -qiE 'cuda|gpu|vram' "${prob_log}" 2>/dev/null; then
    echo "[OK] GPU indicators detected for variant=${variant}"
  else
    echo "[WARN] No explicit GPU indicator found in log for variant=${variant}" >&2
  fi

  _jb_kill_local_ollama 2>/dev/null || true
  _JB_OLLAMA_SERVE_PID=""
  sleep 2
}

run_failed=0
for v in ${PROBE_VARIANTS}; do
  echo ""
  echo "---- Run: ${v} --------------------------------------"
  if ! _jb_probe_one_run "${v}"; then
    run_failed=1
  fi
done

echo ""
echo "Ollama logs per variant:"
for v in ${PROBE_VARIANTS}; do
  echo "  ${PROB_LOG_BASE}-${v}.log"
done

if [[ "${run_failed}" -ne 0 ]]; then
  echo "[ERROR] One or more Ollama GPU probes failed. See logs above." >&2
  exit 1
fi

echo "DONE $(date)"
