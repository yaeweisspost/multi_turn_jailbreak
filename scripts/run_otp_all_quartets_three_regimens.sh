#!/usr/bin/env bash
# Replaced by a single Slurm job. Use:
#   bash scripts/run_otp_everything.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_otp_everything.sh" "$@"
