#!/usr/bin/env bash
# G0 Linha 4: ver plans/g0_linha4_sensibilidade_llama_old115.json e decisoes-orientador.md.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env_common.sh"
exec "$SCRIPT_DIR/_run_plan_helper.sh" "g0_linha4_sensibilidade_llama_old115.json" "$@"
