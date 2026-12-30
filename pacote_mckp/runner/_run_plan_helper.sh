#!/usr/bin/env bash
# Uso interno: _run_plan_helper.sh <arquivo_em_plans> [args extras para runner_mckp.py]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env_common.sh"
plan_name="$1"
shift
run_plan "$SCRIPT_DIR/plans/$plan_name" "$@"
