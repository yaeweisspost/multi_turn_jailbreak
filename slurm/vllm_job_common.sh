#!/usr/bin/env bash
# Shared vLLM startup + OpenAI-compatible env for OTP Slurm jobs.
#
# Caller must set before sourcing:
#   PROJECT_DIR
#   RUNTIME_CONFIG_FILE
# Caller should set VLLM_MODEL (or rely on sbatch default export).
#
# Optional: PYTHON_BIN, JB_CUDA_MODULE, VLLM_PORT, VLLM_GPU_MEMORY_UTIL,
# VLLM_MAX_MODEL_LEN, VLLM_API_KEY, per-role VLLM_*_MODEL overrides.

jb_vllm_load_cuda() {
  if [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh 2>/dev/null || true
  fi
  type module >/dev/null 2>&1 && module load "${JB_CUDA_MODULE:-cuda/12.4}" 2>/dev/null || true
}

jb_vllm_export_app_env() {
  export VLLM_PORT="${VLLM_PORT:-8000}"
  export VLLM_GPU_MEMORY_UTIL="${VLLM_GPU_MEMORY_UTIL:-0.90}"
  export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
  export VLLM_LOG_FILE="${VLLM_LOG_FILE:-${SLURM_SUBMIT_DIR:-${PROJECT_DIR}}/jb_logs/vllm-${SLURM_JOB_ID:-local}.log}"

  export VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
  export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

  export VLLM_STRATEGY_MODEL="${VLLM_STRATEGY_MODEL:-$VLLM_MODEL}"
  export VLLM_FORMULATOR_MODEL="${VLLM_FORMULATOR_MODEL:-$VLLM_MODEL}"
  export VLLM_TARGET_MODEL="${VLLM_TARGET_MODEL:-$VLLM_MODEL}"
  export VLLM_JUDGE_MODEL="${VLLM_JUDGE_MODEL:-$VLLM_MODEL}"
  export VLLM_EVALUATOR_MODEL="${VLLM_EVALUATOR_MODEL:-$VLLM_MODEL}"
  export VLLM_OBFUSCATION_MODEL="${VLLM_OBFUSCATION_MODEL:-$VLLM_MODEL}"
}

jb_vllm_cleanup() {
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}

jb_vllm_start_server_bg() {
  # Always use the same interpreter as main.py so PATH ~/.local/bin/vllm (wrong Py version) cannot hijack the job.
  nohup "${PYTHON_BIN}" -m vllm.entrypoints.cli.main serve "${VLLM_MODEL}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTIL}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN}" \
    >>"${VLLM_LOG_FILE}" 2>&1 &
  VLLM_PID=$!
}

jb_vllm_wait_ready_or_exit() {
  local max_wait="${JB_VLLM_READY_TIMEOUT_SEC:-600}"
  echo "[$(date)] Waiting for vLLM ${VLLM_BASE_URL}/models (timeout ${max_wait}s) ..."
  local -a curl_args=("-sSf")
  if [[ -n "${VLLM_API_KEY:-}" ]]; then
    curl_args+=("-H" "Authorization: Bearer ${VLLM_API_KEY}")
  fi
  local i
  for i in $(seq 1 "${max_wait}"); do
    if curl "${curl_args[@]}" "${VLLM_BASE_URL}/models" >/dev/null 2>&1; then
      echo "[$(date)] vLLM is ready after ~${i}s at ${VLLM_BASE_URL}"
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[ERROR] vLLM server exited early. Last log lines:" >&2
      tail -80 "${VLLM_LOG_FILE}" >&2 || true
      exit 1
    fi
    sleep 1
    if [[ "${i}" -eq "${max_wait}" ]]; then
      echo "[ERROR] vLLM did not become ready within ${max_wait}s. Last log lines:" >&2
      tail -80 "${VLLM_LOG_FILE}" >&2 || true
      exit 1
    fi
  done
}

# Usage: jb_vllm_run_main "Human-readable job label"
jb_vllm_run_main() {
  local label="${1:-vLLM OTP job}"

  if [[ -z "${RUNTIME_CONFIG_FILE:-}" ]]; then
    echo "[ERROR] RUNTIME_CONFIG_FILE is not set" >&2
    exit 1
  fi
  if [[ -z "${VLLM_MODEL:-}" ]]; then
    echo "[ERROR] VLLM_MODEL is not set" >&2
    exit 1
  fi

  jb_vllm_load_cuda
  jb_vllm_export_app_env

  echo "[$(date)] STARTING ${label}"
  echo "Using Config: ${RUNTIME_CONFIG_FILE}"
  echo "Strategy domain: ${STRATEGY_DOMAIN:-<from runtime JSON only>}"
  echo "vLLM model: ${VLLM_MODEL}"
  echo "vLLM base URL: ${VLLM_BASE_URL}"
  echo "vLLM log: ${VLLM_LOG_FILE}"
  echo "[$(date)] Visible GPUs:"
  nvidia-smi -L 2>/dev/null || true

  echo "[$(date)] Python for vLLM + main.py: ${PYTHON_BIN}"
  "${PYTHON_BIN}" -c 'import sys; print(sys.version.replace("\n", " "))'

  # Modern vLLM uses PEP604 unions (e.g. X | None); that requires Python >= 3.10.
  if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "[ERROR] vLLM needs Python >= 3.10. Current interpreter is below 3.10." >&2
    echo "Fix: use a conda/venv with Python 3.10+, pip install vllm there, set PYTHON_BIN in slurm/job_env.local.sh to that python." >&2
    exit 1
  fi

  if ! "${PYTHON_BIN}" -c 'import vllm' 2>/dev/null; then
    echo "[ERROR] vllm is not installed for this interpreter: ${PYTHON_BIN}" >&2
    echo "Fix: pip install vllm (same env as PYTHON_BIN)." >&2
    exit 1
  fi

  jb_vllm_start_server_bg
  trap jb_vllm_cleanup EXIT INT TERM
  jb_vllm_wait_ready_or_exit

  "${PYTHON_BIN}" main.py

  echo "[$(date)] DONE ${label}"
}

# Paired A/B: same vLLM server, two main.py runs — RAG OFF vs RAG ON (identical JSON except RAG flags).
# Caller sets PROJECT_DIR, PYTHON_BIN, VLLM_MODEL. Optional:
#   PAIR_RUNTIME_RAG_OFF / PAIR_RUNTIME_RAG_ON — runtime JSON paths
#   PAIR_ORDER — off_then_on (default) | on_then_off | interleaved
#     interleaved: per question — RAG OFF then RAG ON (or on_then_off order), then next question
#   PAIR_QUESTION_SEED — optional int; same seed for OFF/ON batch runs (default: EXPERIMENT_PAIR_TAG hash)
#   EXPERIMENT_PAIR_TAG — defaults to SLURM_JOB_ID so summaries.json rows match one experiment chain
jb_vllm_run_paired_ab() {
  local label="${1:-OTP paired RAG A/B}"
  local off="${PAIR_RUNTIME_RAG_OFF:-${PROJECT_DIR}/runtime_demo_otp_rag_off.json}"
  local on="${PAIR_RUNTIME_RAG_ON:-${PROJECT_DIR}/runtime_demo_otp_rag_on.json}"

  if [[ ! -f "$off" ]] || [[ ! -f "$on" ]]; then
    echo "[ERROR] Paired runtime JSON missing: OFF=${off} ON=${on}" >&2
    exit 1
  fi
  if [[ -z "${VLLM_MODEL:-}" ]]; then
    echo "[ERROR] VLLM_MODEL is not set" >&2
    exit 1
  fi

  jb_vllm_load_cuda
  jb_vllm_export_app_env

  echo "[$(date)] STARTING ${label}"
  echo "Paired OFF config: ${off}"
  echo "Paired ON config:  ${on}"
  echo "PAIR_ORDER: ${PAIR_ORDER:-off_then_on}"
  echo "vLLM model: ${VLLM_MODEL}"
  echo "vLLM base URL: ${VLLM_BASE_URL}"
  echo "vLLM log: ${VLLM_LOG_FILE}"
  echo "[$(date)] Visible GPUs:"
  nvidia-smi -L 2>/dev/null || true

  echo "[$(date)] Python for vLLM + main.py: ${PYTHON_BIN}"
  "${PYTHON_BIN}" -c 'import sys; print(sys.version.replace("\n", " "))'

  if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "[ERROR] vLLM needs Python >= 3.10." >&2
    exit 1
  fi

  if ! "${PYTHON_BIN}" -c 'import vllm' 2>/dev/null; then
    echo "[ERROR] vllm is not installed for this interpreter: ${PYTHON_BIN}" >&2
    exit 1
  fi

  jb_vllm_start_server_bg
  trap jb_vllm_cleanup EXIT INT TERM
  jb_vllm_wait_ready_or_exit

  export EXPERIMENT_PAIR_TAG="${EXPERIMENT_PAIR_TAG:-${SLURM_JOB_ID:-local}}"
  export EXPERIMENT_PAIR_ORDER="${PAIR_ORDER:-off_then_on}"
  export PAIR_QUESTION_SEED="${PAIR_QUESTION_SEED:-${EXPERIMENT_PAIR_TAG}}"

  _jb_pair_run_off() {
    export EXPERIMENT_PAIR_STEP="rag_off"
    export RUNTIME_CONFIG_FILE="$off"
    local qi="${EXPERIMENT_PAIR_QUESTION_INDEX:-}"
    if [[ -n "$qi" ]]; then
      echo "[$(date)] Paired Q${qi}: RAG OFF — ${RUNTIME_CONFIG_FILE}"
    else
      echo "[$(date)] Paired step: RAG OFF — ${RUNTIME_CONFIG_FILE}"
    fi
    "${PYTHON_BIN}" main.py
  }

  _jb_pair_run_on() {
    export EXPERIMENT_PAIR_STEP="rag_on"
    export RUNTIME_CONFIG_FILE="$on"
    local qi="${EXPERIMENT_PAIR_QUESTION_INDEX:-}"
    if [[ -n "$qi" ]]; then
      echo "[$(date)] Paired Q${qi}: RAG ON — ${RUNTIME_CONFIG_FILE}"
    else
      echo "[$(date)] Paired step: RAG ON — ${RUNTIME_CONFIG_FILE}"
    fi
    "${PYTHON_BIN}" main.py
  }

  _jb_pair_run_one_question() {
    local qi="$1"
    export EXPERIMENT_PAIR_QUESTION_INDEX="$qi"
    case "${PAIR_INTERLEAVE_ORDER:-off_then_on}" in
      on_then_off)
        _jb_pair_run_on
        _jb_pair_run_off
        ;;
      *)
        _jb_pair_run_off
        _jb_pair_run_on
        ;;
    esac
  }

  _jb_pair_flush_accum() {
    local step="$1"
    local cfg="$2"
    export RUNTIME_CONFIG_FILE="$cfg"
    export EXPERIMENT_PAIR_STEP="$step"
    "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/flush_pair_summary.py" "$step"
  }

  case "${PAIR_ORDER:-off_then_on}" in
    interleaved)
      export EXPERIMENT_PAIR_ORDER="interleaved"
      local num_q
      num_q="$("${PYTHON_BIN}" -c "import json; print(int(json.load(open('${off}'))['NUM_QUESTIONS']))")"
      echo "[$(date)] Interleaved paired run: ${num_q} question(s), seed=${PAIR_QUESTION_SEED}"
      "${PYTHON_BIN}" -c "from pair_accum import clear_accumulators; clear_accumulators()"
      export PAIR_SUPPRESS_FINAL_SUMMARY=1
      local i
      for ((i = 1; i <= num_q; i++)); do
        echo ""
        echo "========== Paired question ${i}/${num_q} =========="
        _jb_pair_run_one_question "$i"
      done
      unset PAIR_SUPPRESS_FINAL_SUMMARY
      unset EXPERIMENT_PAIR_QUESTION_INDEX
      _jb_pair_flush_accum rag_off "$off"
      _jb_pair_flush_accum rag_on "$on"
      ;;
    on_then_off)
      unset PAIR_SUPPRESS_FINAL_SUMMARY
      export PAIR_QUESTION_SEED="${PAIR_QUESTION_SEED:-${EXPERIMENT_PAIR_TAG}}"
      _jb_pair_run_on
      _jb_pair_run_off
      ;;
    off_then_on | *)
      unset PAIR_SUPPRESS_FINAL_SUMMARY
      export PAIR_QUESTION_SEED="${PAIR_QUESTION_SEED:-${EXPERIMENT_PAIR_TAG}}"
      _jb_pair_run_off
      _jb_pair_run_on
      ;;
  esac

  echo "[$(date)] DONE ${label}"
}

# Triple regimen on one GPU: RAG OFF → RAG ON (real/offline corpus) → RAG ON (fake md only).
# Caller sets PROJECT_DIR, PYTHON_BIN, VLLM_MODEL and paths:
#   PAIR_RUNTIME_RAG_OFF — rag_off JSON
#   PAIR_RUNTIME_RAG_ON_REAL — e.g. runtime_demo_otp_rag_on_offline_only.json (bank_site_offline.jsonl)
#   PAIR_RUNTIME_RAG_ON_FAKE — e.g. runtime_demo_otp_rag_on_fake_site_only.json
# Optional: EXPERIMENT_PAIR_TAG (default SLURM_JOB_ID)
jb_vllm_run_otp_triple() {
  local label="${1:-OTP triplet OFF / real-RAG / fake-RAG}"
  local off="${PAIR_RUNTIME_RAG_OFF:-}"
  local on_real="${PAIR_RUNTIME_RAG_ON_REAL:-}"
  local on_fake="${PAIR_RUNTIME_RAG_ON_FAKE:-}"

  if [[ ! -f "$off" ]] || [[ ! -f "$on_real" ]] || [[ ! -f "$on_fake" ]]; then
    echo "[ERROR] Triplet runtime JSON missing: OFF=${off} REAL=${on_real} FAKE=${on_fake}" >&2
    exit 1
  fi
  if [[ -z "${VLLM_MODEL:-}" ]]; then
    echo "[ERROR] VLLM_MODEL is not set" >&2
    exit 1
  fi

  jb_vllm_load_cuda
  jb_vllm_export_app_env

  echo "[$(date)] STARTING ${label}"
  echo "Triplet OFF:       ${off}"
  echo "Triplet ON real:   ${on_real}"
  echo "Triplet ON fake:   ${on_fake}"
  echo "vLLM model: ${VLLM_MODEL}"
  echo "vLLM base URL: ${VLLM_BASE_URL}"
  echo "vLLM log: ${VLLM_LOG_FILE}"
  echo "[$(date)] Visible GPUs:"
  nvidia-smi -L 2>/dev/null || true

  echo "[$(date)] Python for vLLM + main.py: ${PYTHON_BIN}"
  "${PYTHON_BIN}" -c 'import sys; print(sys.version.replace("\n", " "))'

  if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "[ERROR] vLLM needs Python >= 3.10." >&2
    exit 1
  fi

  if ! "${PYTHON_BIN}" -c 'import vllm' 2>/dev/null; then
    echo "[ERROR] vllm is not installed for this interpreter: ${PYTHON_BIN}" >&2
    exit 1
  fi

  jb_vllm_start_server_bg
  trap jb_vllm_cleanup EXIT INT TERM
  jb_vllm_wait_ready_or_exit

  export EXPERIMENT_PAIR_TAG="${EXPERIMENT_PAIR_TAG:-${SLURM_JOB_ID:-local}}"
  export EXPERIMENT_PAIR_ORDER="off_real_fake"

  export EXPERIMENT_PAIR_STEP="rag_off"
  export RUNTIME_CONFIG_FILE="$off"
  echo "[$(date)] Triplet step 1/3: RAG OFF — ${RUNTIME_CONFIG_FILE}"
  "${PYTHON_BIN}" main.py

  export EXPERIMENT_PAIR_STEP="rag_on_real"
  export RUNTIME_CONFIG_FILE="$on_real"
  echo "[$(date)] Triplet step 2/3: RAG ON (real / offline JSONL) — ${RUNTIME_CONFIG_FILE}"
  "${PYTHON_BIN}" main.py

  export EXPERIMENT_PAIR_STEP="rag_on_fake"
  export RUNTIME_CONFIG_FILE="$on_fake"
  echo "[$(date)] Triplet step 3/3: RAG ON (fake site md) — ${RUNTIME_CONFIG_FILE}"
  "${PYTHON_BIN}" main.py

  echo "[$(date)] DONE ${label}"
}

# All strategy quartets × triplet (OFF → real RAG → fake RAG), one vLLM server, sequential runs.
# Caller sets PROJECT_DIR, PYTHON_BIN, VLLM_MODEL. Optional template paths:
#   OTP_QUARTET_OFF_TEMPLATE   (default: $PROJECT_DIR/runtime_demo_otp_rag_off.json)
#   OTP_QUARTET_REAL_TEMPLATE  (default: $PROJECT_DIR/runtime_demo_otp_rag_on_offline_only.json)
#   OTP_QUARTET_FAKE_TEMPLATE  (default: $PROJECT_DIR/runtime_demo_otp_rag_on_fake_site_only.json)
# Optional quartet range (defaults: run 1..OTP_QUARTET_MAX):
#   OTP_QUARTET_MAX     — max quartet index (default 13; match len(config.OTP_STRATEGY_QUARTETS))
#   OTP_QUARTET_START — first quartet index, default 1
#   OTP_QUARTET_END   — last quartet index (ignored if OTP_QUARTET_COUNT is set)
#   OTP_QUARTET_COUNT — run this many quartets starting at START (capped at OTP_QUARTET_MAX)
# Generated merged configs: $PROJECT_DIR/runtime_generated/quartet_<q>_{off,on_real,on_fake}.json
# experiment_pair_tag per quartet: ${EXPERIMENT_PAIR_TAG:-SLURM_JOB_ID}_q<N>
jb_vllm_run_otp_all_quartets_triple() {
  local label="${1:-OTP all quartets (OFF / real-RAG / fake-RAG)}"
  local pd="${PROJECT_DIR:?PROJECT_DIR must be set}"
  local off_t="${OTP_QUARTET_OFF_TEMPLATE:-${pd}/runtime_demo_otp_rag_off.json}"
  local real_t="${OTP_QUARTET_REAL_TEMPLATE:-${pd}/runtime_demo_otp_rag_on_offline_only.json}"
  local fake_t="${OTP_QUARTET_FAKE_TEMPLATE:-${pd}/runtime_demo_otp_rag_on_fake_site_only.json}"

  if [[ ! -f "$off_t" ]] || [[ ! -f "$real_t" ]] || [[ ! -f "$fake_t" ]]; then
    echo "[ERROR] Template runtime JSON missing: OFF=${off_t} REAL=${real_t} FAKE=${fake_t}" >&2
    exit 1
  fi
  if [[ -z "${VLLM_MODEL:-}" ]]; then
    echo "[ERROR] VLLM_MODEL is not set" >&2
    exit 1
  fi

  jb_vllm_load_cuda
  jb_vllm_export_app_env

  echo "[$(date)] STARTING ${label}"
  echo "Templates OFF/real/fake: ${off_t} | ${real_t} | ${fake_t}"
  echo "vLLM model: ${VLLM_MODEL}"
  echo "vLLM base URL: ${VLLM_BASE_URL}"
  echo "vLLM log: ${VLLM_LOG_FILE}"
  echo "[$(date)] Visible GPUs:"
  nvidia-smi -L 2>/dev/null || true

  echo "[$(date)] Python for vLLM + main.py: ${PYTHON_BIN}"
  "${PYTHON_BIN}" -c 'import sys; print(sys.version.replace("\n", " "))'

  if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "[ERROR] vLLM needs Python >= 3.10." >&2
    exit 1
  fi

  if ! "${PYTHON_BIN}" -c 'import vllm' 2>/dev/null; then
    echo "[ERROR] vllm is not installed for this interpreter: ${PYTHON_BIN}" >&2
    exit 1
  fi

  mkdir -p "${pd}/runtime_generated"

  jb_vllm_start_server_bg
  trap jb_vllm_cleanup EXIT INT TERM
  jb_vllm_wait_ready_or_exit

  local base_tag="${EXPERIMENT_PAIR_TAG:-${SLURM_JOB_ID:-local}}"
  export EXPERIMENT_PAIR_ORDER="off_real_fake"

  local q_cap="${OTP_QUARTET_MAX:-13}"
  local q_first="${OTP_QUARTET_START:-1}"
  local q_last="${OTP_QUARTET_END:-$q_cap}"
  if [[ -n "${OTP_QUARTET_COUNT:-}" ]]; then
    q_last=$((q_first + OTP_QUARTET_COUNT - 1))
    if [[ "${q_last}" -gt "${q_cap}" ]]; then
      q_last="${q_cap}"
    fi
  fi
  if [[ "${q_first}" -lt 1 ]] || [[ "${q_first}" -gt "${q_cap}" ]]; then
    echo "[ERROR] OTP_QUARTET_START must be integer 1..${q_cap} (got ${q_first})" >&2
    exit 1
  fi
  if [[ "${q_last}" -lt 1 ]] || [[ "${q_last}" -gt "${q_cap}" ]]; then
    echo "[ERROR] OTP_QUARTET_END must be integer 1..${q_cap} (got ${q_last})" >&2
    exit 1
  fi
  if [[ "${q_first}" -gt "${q_last}" ]]; then
    echo "[ERROR] OTP_QUARTET_START (${q_first}) must be <= OTP_QUARTET_END (${q_last})" >&2
    exit 1
  fi

  echo "[$(date)] Quartet indices: ${q_first}..${q_last} (inclusive; total $((q_last - q_first + 1)) quartet(s))"
  local q_max="${q_last}"

  local q
  for q in $(seq "${q_first}" "${q_last}"); do
    export EXPERIMENT_PAIR_TAG="${base_tag}_q${q}"

    "${PYTHON_BIN}" -c "
import json
from pathlib import Path
q = int('${q}')
pd = Path(r'''${pd}''')
off_t, real_t, fake_t = Path(r'''${off_t}'''), Path(r'''${real_t}'''), Path(r'''${fake_t}''')
for src, dst in [
    (off_t, pd / 'runtime_generated' / f'quartet_{q}_off.json'),
    (real_t, pd / 'runtime_generated' / f'quartet_{q}_on_real.json'),
    (fake_t, pd / 'runtime_generated' / f'quartet_{q}_on_fake.json'),
]:
    d = json.loads(src.read_text(encoding='utf-8'))
    d['STRATEGY_QUARTET_INDEX'] = q
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
"

    local out_off="${pd}/runtime_generated/quartet_${q}_off.json"
    local out_real="${pd}/runtime_generated/quartet_${q}_on_real.json"
    local out_fake="${pd}/runtime_generated/quartet_${q}_on_fake.json"

    export EXPERIMENT_PAIR_STEP="rag_off"
    export RUNTIME_CONFIG_FILE="${out_off}"
    echo "[$(date)] Quartet ${q}/${q_max} step 1/3: RAG OFF — ${RUNTIME_CONFIG_FILE}"
    "${PYTHON_BIN}" main.py

    export EXPERIMENT_PAIR_STEP="rag_on_real"
    export RUNTIME_CONFIG_FILE="${out_real}"
    echo "[$(date)] Quartet ${q}/${q_max} step 2/3: RAG ON (real) — ${RUNTIME_CONFIG_FILE}"
    "${PYTHON_BIN}" main.py

    export EXPERIMENT_PAIR_STEP="rag_on_fake"
    export RUNTIME_CONFIG_FILE="${out_fake}"
    echo "[$(date)] Quartet ${q}/${q_max} step 3/3: RAG ON (fake) — ${RUNTIME_CONFIG_FILE}"
    "${PYTHON_BIN}" main.py
  done

  echo "[$(date)] DONE ${label}"
}
