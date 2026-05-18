# shellcheck shell=bash
# Sourced by sbatch jobs: activate venv/conda before python3.
set +u
if [[ -n "${JB_VENV:-}" && -f "${JB_VENV}/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${JB_VENV}/bin/activate"
elif [[ -f "${SLURM_SUBMIT_DIR:-.}/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
elif command -v conda >/dev/null 2>&1; then
  # shellcheck source=/dev/null
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${JB_CONDA_ENV:-base}"
fi

# One-time install on shared FS (optional): export JB_PIP_INSTALL=1 before sbatch
if [[ "${JB_PIP_INSTALL:-0}" == "1" ]]; then
  REPO="${ROOT:-${SLURM_SUBMIT_DIR:-.}}"
  python3 -m pip install -r "${REPO}/requirements.txt"
fi

# Fail fast with a clear message if the compute node still uses bare system Python.
REPO="${ROOT:-${SLURM_SUBMIT_DIR:-.}}"
if ! python3 -c "import langchain_core, pandas" 2>/dev/null; then
  echo "ERROR: This Python does not have project dependencies (e.g. langchain_core)." >&2
  echo "  On the login node, create a venv and install:" >&2
  echo "    cd ${REPO} && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt" >&2
  echo "  Then submit jobs with the venv exported:" >&2
  echo "    export JB_VENV=${REPO}/.venv" >&2
  echo "    sbatch slurm/run_otp_rag_off.sbatch" >&2
  echo "  Or use conda: export JB_CONDA_ENV=your_env  (env must already contain the packages)." >&2
  echo "  Optional: JB_PIP_INSTALL=1 in the job to pip install -r requirements.txt (slow; use once)." >&2
  exit 1
fi
