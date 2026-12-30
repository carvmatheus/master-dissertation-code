#!/usr/bin/env bash
# Executa a matriz do Gate G0 na ordem que preserva primeiro o que NÃO se corta por falta de tempo.
# Ordem de corte do G0 (se faltar tempo, cortar nesta ordem): 35B (linha 6) -> linha 4 -> Qwen 7B (linha 5).
# Logo a execução faz primeiro 1 -> 2 -> 3 (Llama principal e ablações) -> 5 (Qwen 7B) -> 4 (sensibilidade 115) -> 6 (35B).
# Retomável: todas as chamadas passam --skip-completed (salvo SKIP_COMPLETED=0).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[ordem] Linha 1 (Raw tokens Llama) -> 2 (MCKP/uniforme novos) -> 3 (greedy/H2/H3) -> 5 (Qwen7B) -> 4 (sensib. 115) -> 6 (35B)"
"$DIR/run_matrix_linha1.sh" "$@"
"$DIR/run_matrix_linha2.sh" "$@"
"$DIR/run_matrix_linha3.sh" "$@"
"$DIR/run_matrix_linha5.sh" "$@"
"$DIR/run_matrix_linha4.sh" "$@"
"$DIR/run_matrix_linha6.sh" "$@"
