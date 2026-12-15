#!/usr/bin/env bash
# Serialize heavy commands (pytest, training, GPU jobs) across parallel agents.
# The local machine has 7.7 GB RAM and one 6 GB GPU, so only one heavy process
# may run at a time.  Usage:  scripts/locked.sh <command> [args...]
set -euo pipefail
LOCK_FILE="${GENREC_LOCK_FILE:-/tmp/genrec_heavy.lock}"
exec flock -w "${GENREC_LOCK_WAIT:-3600}" "$LOCK_FILE" "$@"
