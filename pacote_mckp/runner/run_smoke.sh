#!/usr/bin/env bash
# Smoke de 10 exemplos por modelo (padrão: 10 no longbench, configurável) com projeção de horas.
# Exemplos:
#   DRY_RUN=1 ./run_smoke.sh
#   MODELS="llama3.1:8b-instruct-q8_0,qwen3.6:35b-mlx" SMOKE_BENCHMARKS="longbench,zeroscrolls" ./run_smoke.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env_common.sh"

SMOKE_MODELS="${MODELS:-$LLAMA_TAG}"
# Padrão: 10 exemplos por benchmark no longbench (=10 exemplos por estratégia/modelo).
# Para os 6 benchmarks com binding: export SMOKE_BENCHMARKS="longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization"
SMOKE_BENCHMARKS="${SMOKE_BENCHMARKS:-longbench}"
SMOKE_EXAMPLES="${SMOKE_EXAMPLES:-10}"
SMOKE_STRATEGIES="${STRATEGIES:-mckp,mckp_uniform_control}"

MODELS_NL="$(echo "$SMOKE_MODELS" | tr ', ' '\n\n')"
for m in $MODELS_NL; do
  [ -z "$m" ] && continue
  m_out="$OUTPUT_ROOT/smoke/$(echo "$m" | tr '/:' '__')"
  echo "=== SMOKE modelo=$m benchmarks=$SMOKE_BENCHMARKS exemplos/benchmark=$SMOKE_EXAMPLES out=$m_out ==="
  # shellcheck disable=SC2086
  "$PYTHON_BIN" -B "$SCRIPT_DIR/runner_mckp.py" \
    --repo-root "$REPO_ROOT" \
    --python-exec "$PYTHON_BIN" \
    --ollama-bin "$OLLAMA_BIN" \
    --output-root "$m_out" \
    --models "ollama/$m" \
    --contexts "${NUM_CTX:-2048}" \
    --strategies "$SMOKE_STRATEGIES" \
    --benchmarks "$SMOKE_BENCHMARKS" \
    --label "smoke_${SMOKE_EXAMPLES}" \
    --examples-per-benchmark "$SMOKE_EXAMPLES" \
    $DRY_RUN_OPT $SKIP_OPT \
    "$@"
done

if [ "${DRY_RUN:-0}" != "1" ]; then
  "$PYTHON_BIN" - <<'PY' "$OUTPUT_ROOT/smoke"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print("\n=== MEDIÇÃO DO SMOKE REAL (segundos por execução de run) ===")
for s in sorted(root.glob("*/runs_summary.json")):
    data = json.loads(s.read_text())
    real_jobs = [j for j in data.get("jobs", []) if j.get("status") in ("completed", "failed")]
    if not real_jobs:
        continue
    secs = sum(j.get("duration_seconds", 0.0) for j in real_jobs)
    print(f"{s.parent.name}: {len(real_jobs)} run(s), tempo total medido = {secs/60:.2f} min ({secs:.1f} s). Manifestos guardam duração e tokens por estratégia.")
PY
else
  echo "(--dry-run: nenhuma projeção calculada, pois não houve medição de benchmark.)"
fi
