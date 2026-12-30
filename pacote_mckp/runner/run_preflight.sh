#!/usr/bin/env bash
# Preflight completo sem chamar benchmark (tags, servidor Ollama, disco, output-root).
# Uso: ./run_preflight.sh            (modelos em MODELS, separados por vírgula)
#      RUN_REPO_PREFLIGHT=1 ./run_preflight.sh   (também roda scripts/preflight_mckp.py pesado)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env_common.sh"

MODELS="${MODELS:-$LLAMA_TAG}"
echo "[preflight] Verificando Ollama/tags/disco/output-root para modelos: $MODELS"
if [ "${RUN_REPO_PREFLIGHT:-0}" = "1" ] && [ "${DRY_RUN:-0}" != "1" ]; then
  "$PYTHON_BIN" "$REPO_ROOT/scripts/preflight_mckp.py" --minimum-examples 3
fi

"$PYTHON_BIN" -B "$SCRIPT_DIR/runner_mckp.py" \
  --repo-root "$REPO_ROOT" \
  --python-exec "$PYTHON_BIN" \
  --ollama-bin "$OLLAMA_BIN" \
  --output-root "$OUTPUT_ROOT/preflight_check" \
  --models "$MODELS" \
  --contexts "${NUM_CTX:-2048}" \
  --strategies "${STRATEGIES:-mckp,mckp_uniform_control}" \
  --examples-per-benchmark 3 \
  --dry-run "$@"
