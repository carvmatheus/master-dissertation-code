#!/usr/bin/env bash
# Variáveis comuns dos scripts MCKP. Sobrescreva exportando antes de chamar o script.
# Compatível com Bash 3.2 do macOS (sem expansão de array vazio sob set -u).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." 2>/dev/null && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OLLAMA_BIN="${OLLAMA_BIN:-ollama}"
# OBRIGATÓRIO na prática exportar um OUTPUT_ROOT definitivo fora de repo/tests:
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/mckp-icml-runs}"
LLAMA_TAG="${LLAMA_TAG:-llama3.1:8b-instruct-q8_0}"
# Tags Qwen são CANDIDATAS a confirmar em `ollama list` (preflight aborta se ausente):
QWEN7B_TAG="${QWEN7B_TAG:-qwen2.5:7b}"
QWEN35B_TAG="${QWEN35B_TAG:-qwen3.6:35b-mlx}"  # Reserva aprovada no G0: export QWEN35B_TAG=qwen3:30b-a3b
# Nome da estratégia Raw por tokens decidida na integração (J.A.R.V.I.S./T014):
RAW_TOKENS_STRATEGY="${RAW_TOKENS_STRATEGY:-raw_tokens}"
OLD115_FROZEN_DIR="${OLD115_FROZEN_DIR:-$SCRIPT_DIR/../stats/old_115_frozen_datasets}"
NEW_FROZEN_DIR="${NEW_FROZEN_DIR:-}"

DRY_RUN_OPT=""
if [ "${DRY_RUN:-0}" = "1" ]; then
  DRY_RUN_OPT="--dry-run"
fi
SKIP_OPT="--skip-completed"
if [ "${SKIP_COMPLETED:-1}" = "0" ]; then
  SKIP_OPT=""
fi

require_new_frozen() {
  if [ -z "$NEW_FROZEN_DIR" ] || [ ! -d "$NEW_FROZEN_DIR" ]; then
    echo "ERRO: export NEW_FROZEN_DIR=/caminho/com/frozen_datasets (gerado por stats/congelar_casos.py no Mac após baixar pool ampliado)." >&2
    exit 3
  fi
}

run_plan() {
  local plan_file="$1"
  shift
  # shellcheck disable=SC2086
  "$PYTHON_BIN" -B "$SCRIPT_DIR/runner_mckp.py" \
    --repo-root "$REPO_ROOT" \
    --python-exec "$PYTHON_BIN" \
    --ollama-bin "$OLLAMA_BIN" \
    --output-root "$OUTPUT_ROOT" \
    --plan "$plan_file" \
    $DRY_RUN_OPT $SKIP_OPT \
    --set "RAW_TOKENS_STRATEGY=$RAW_TOKENS_STRATEGY" \
    --set "QWEN7B_TAG=$QWEN7B_TAG" \
    --set "QWEN35B_TAG=$QWEN35B_TAG" \
    --set "OLD115_FROZEN_DIR=$OLD115_FROZEN_DIR" \
    --set "NEW_FROZEN_DIR=$NEW_FROZEN_DIR" \
    "$@"
}
