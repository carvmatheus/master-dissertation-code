#!/usr/bin/env bash
# G0 Linha 1: Raw por tokens no Llama (115 antigos + casos novos). Export NEW_FROZEN_DIR antes.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env_common.sh"
require_new_frozen
exec "$SCRIPT_DIR/_run_plan_helper.sh" g0_linha1_raw_tokens_llama.json "$@"
