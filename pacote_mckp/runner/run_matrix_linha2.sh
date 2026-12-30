#!/usr/bin/env bash
# G0 Linha 2: ver plans/g0_linha2_mckp_uniform_llama_new.json e decisoes-orientador.md.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env_common.sh"
require_new_frozen
exec "$SCRIPT_DIR/_run_plan_helper.sh" "g0_linha2_mckp_uniform_llama_new.json" "$@"
