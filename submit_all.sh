#!/bin/bash
# One entry point: submit OTP RAG-off → RAG-on → compare via SLURM (sequential dependencies).
# Usage:
#   cd /path/to/multi_turn_jailbreak-main
#   export JB_VENV=/path/to/.venv   # optional
#   bash submit_all.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec bash "${ROOT}/slurm/submit_otp_demo_chain.sh"
