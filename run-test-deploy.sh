#!/usr/bin/env bash
# run-test-deploy.sh — testes MCKP que faltam rodar no Mac (empresa ou pessoal).
# Uso:
#   ./run-test-deploy.sh [opcao]
# Opcoes:
#   --mode NOME        pull | unit | smoke (padrao) | geometry | minrate | all | g0
#                      pull: so roda ollama pull das tags pedidas e sai.
#                      unit: so testes pytest offline (sem LLM e sem Ollama).
#                      smoke: unit + preflight real + smoke de 10 exemplos no LongBench.
#                      geometry: repete a grade geometrica (v9) com margem corrigida nos 7 benchmarks x 20 casos,
#                                mais referencia raw_tokens, e verifica ZERO estouro de orcamento.
#                      minrate: grade geometrica com min_adaptive_rate=0.12 (proposto na secao 3.10 da analise).
#                      all: unit + smoke + geometry + minrate (nao inclui o g0, que leva dias).
#                      g0: congela os 300 casos novos (tiktoken) e roda a matriz do Gate G0 (horas/dias).
#   --models LISTA     Tags Ollama separadas por virgula (padrao: llama3.1:8b-instruct-q8_0 para testes MCKP).
#   --pull-models      Baixa (ollama pull) qualquer tag ausente antes do preflight.
#   --with-g0-models   Inclui qwen2.5:7b e qwen3.6:35b-mlx junto do modo pull.
#   --output-root DIR  Pasta de saidas FORA de tests/ (padrao: $HOME/mckp-icml-testes). Nunca sobrescreve tests/.
#   --examples N       Exemplos por benchmark no smoke (padrao 10). Na geometry, use para encurtar (padrao 20).
#   --python-exec PY   Interpretador Python (padrao: .venv-icml/bin/python dentro do repo, criado se faltar).
#   --skip-unit        Pula testes pytest offline.
#   --skip-preflight   Pula preflight pesado de compressores (NAO recomendado: sem sentence_transformers notas zeram).
#   --skip-deps        Nao instala pacotes Python que faltarem (aborta em vez de instalar).
#   --dry-run          Roda testes unitarios offline e valida planos de benchmark sem chamar Ollama/LLM.
# Compativel com Bash 3.2 do macOS. Nao modifica mckp/config.json nem apaga resultados antigos.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="smoke"
MODELS_ARG=""
PULL_MODELS=0
WITH_G0=0
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/mckp-icml-testes}"
EXAMPLES=10
EXAMPLES_SET=0
PY_EXEC="${PYTHON_BIN:-}"
SKIP_UNIT=0
SKIP_PREFLIGHT=0
SETUP_DEPS=1
DRY_RUN=0

HISTORICAL_TAGS="llama3.1:8b-instruct-q8_0,gemma4:26b-mlx,qwen3:30b-a3b,deepseek-r1:32b,gpt-oss:20b"
G0_EXTRA_TAGS="qwen2.5:7b,qwen3.6:35b-mlx"
SMOKE_STRATEGIES="${SMOKE_STRATEGIES:-raw_tokens,mckp,mckp_uniform_control,greedy}"
SMOKE_BENCHMARKS="${SMOKE_BENCHMARKS:-longbench}"
ALL_7_BENCHMARKS="longbench,zeroscrolls,naturalquestions,triviaqa,hotpotqa,musique,meeting_summarization"

need_two() { if [ "$2" -lt 2 ]; then echo "ERRO: opcao $1 exige um valor" >&2; exit 2; fi; }

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) need_two "$1" $#; MODE="$2"; shift 2 ;;
    --models) need_two "$1" $#; MODELS_ARG="$2"; shift 2 ;;
    --output-root) need_two "$1" $#; OUTPUT_ROOT="$2"; shift 2 ;;
    --examples) need_two "$1" $#; EXAMPLES="$2"; EXAMPLES_SET=1; shift 2 ;;
    --python-exec) need_two "$1" $#; PY_EXEC="$2"; shift 2 ;;
    --pull-models) PULL_MODELS=1; shift ;;
    --with-g0-models) WITH_G0=1; shift ;;
    --skip-unit) SKIP_UNIT=1; shift ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    --skip-deps) SETUP_DEPS=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "Opcao desconhecida: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  pull|unit|smoke|geometry|minrate|all|g0) ;;
  *) echo "ERRO: modo invalido '$MODE'" >&2; exit 2 ;;
esac

export PYTHONDONTWRITEBYTECODE=1
SYS_PY="${PYTHON_BIN_SYS:-python3}"
if [ -z "$PY_EXEC" ]; then PY_EXEC="$REPO_DIR/.venv-icml/bin/python"; fi

ensure_venv_and_py() {
  case "$PY_EXEC" in
    "$REPO_DIR/.venv-icml"/*)
      if [ ! -x "$PY_EXEC" ]; then
        echo "[venv] Criando ambiente isolado em $REPO_DIR/.venv-icml (nao toca .venv existente)..."
        if ! command -v python3 >/dev/null 2>&1; then
          echo "ERRO: python3 nao encontrado. Instale Python 3.10+ (ex.: brew install python@3.12)." >&2
          exit 4
        fi
        python3 -m venv "$REPO_DIR/.venv-icml"
      fi
      ;;
    *)
      if [ ! -x "$PY_EXEC" ] && ! command -v "$PY_EXEC" >/dev/null 2>&1; then
        echo "ERRO: interpretador Python informado nao existe: $PY_EXEC" >&2
        exit 4
      fi
      ;;
  esac
}

pip_install() {
  if [ "$SETUP_DEPS" = "0" ]; then
    echo "ERRO: dependencias ausentes e --skip-deps ativo. Instale manualmente com: $PY_EXEC -m pip install $*" >&2
    exit 4
  fi
  "$PY_EXEC" -m pip install --upgrade pip >/dev/null 2>&1 || true
  "$PY_EXEC" -m pip install "$@"
}

ensure_unit_deps() {
  if ! "$PY_EXEC" -c "import numpy, scipy, pytest, dotenv, tiktoken" >/dev/null 2>&1; then
    echo "[deps] Instalando numpy, scipy, pytest, python-dotenv, tiktoken para testes offline..."
    pip_install numpy scipy "pytest>=7.0" python-dotenv tiktoken
  fi
  "$PY_EXEC" -c "import numpy, scipy, pytest, dotenv, tiktoken" >/dev/null 2>&1 || {
    echo "ERRO: nao consegui importar numpy/scipy/pytest/dotenv/tiktoken em $PY_EXEC" >&2; exit 4; }
}

ensure_full_deps() {
  if ! "$PY_EXEC" -c "import torch, sentence_transformers, transformers, llmlingua, tiktoken, dotenv, numpy, scipy; import importlib.metadata as m; assert m.version('transformers')=='4.46.3', m.version('transformers'); assert m.version('llmlingua')=='0.2.2'" >/dev/null 2>&1; then
    if [ "$DRY_RUN" = "1" ]; then return 0; fi
    echo "[deps] Instalando requirements.txt completo no ambiente isolado (inclui torch, sentence_transformers, llmlingua)..."
    if [ "$SETUP_DEPS" = "0" ]; then
      echo "ERRO: dependencias completas ausentes e --skip-deps ativo. Rode: $PY_EXEC -m pip install -r $REPO_DIR/requirements.txt" >&2
      exit 4
    fi
    (cd "$REPO_DIR" && "$PY_EXEC" -m pip install -r requirements.txt)
  fi
  "$PY_EXEC" -c "import sentence_transformers, tiktoken, torch; print('[deps] OK sentence_transformers', __import__('importlib.metadata').metadata.version('sentence-transformers'), 'transformers', __import__('importlib.metadata').metadata.version('transformers'))"
}

# Valida output-root fora de tests/ e cria diretorio de log antes do tee.
check_out_root() {
  "$SYS_PY" - "$REPO_DIR" "$OUTPUT_ROOT" <<'PY'
import sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).expanduser().resolve()
tests = (repo / "tests").resolve()
if out == repo or out == tests or tests in out.parents:
    sys.stderr.write(f"RECUSADO: --output-root {out} esta dentro de tests/ ou e a raiz do repo. Use pasta fora de tests/.\n")
    raise SystemExit(2)
print(out)
PY
}

stage_unit() {
  if [ "$SKIP_UNIT" = "1" ]; then return 0; fi
  echo "=== ETAPA UNIT (pytest offline, sem LLM) ==="
  ensure_unit_deps
  (cd "$REPO_DIR" && "$PY_EXEC" -B -m pytest -p no:cacheprovider -q \
    01-context-extension-comparison/mckp/tests/test_mckp_solver.py \
    01-context-extension-comparison/mckp/tests/test_mckp_greedy_and_config.py \
    pacote_mckp/stats/test_stats_tools.py \
    pacote_mckp/runner/test_runner.py \
    pacote_mckp/anon/test_empacotar_anonimo.py)
}

check_ollama_tags() {
  tags_csv="$1"
  set +e
  missing=$("$PY_EXEC" - "$tags_csv" <<'PY'
import json, shutil, subprocess, sys, urllib.request
raw_base = __import__("os").environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
base = raw_base.removesuffix("/v1").rstrip("/")
if not base.startswith("http"):
    base = "http://" + base
tags = [t.strip().removeprefix("ollama/") for t in sys.argv[1].split(",") if t.strip()]
if not shutil.which("ollama"):
    sys.stderr.write("ERRO: binario ollama nao encontrado. Instale Ollama em https://ollama.com/download/mac\n")
    raise SystemExit(10)
try:
    with urllib.request.urlopen(base + "/api/version", timeout=5) as r:
        json.loads(r.read().decode())
except Exception as exc:
    sys.stderr.write(f"ERRO: servidor Ollama inacessivel em {base} ({exc}). Abra o Ollama.app ou rode 'ollama serve'.\n")
    raise SystemExit(10)
r = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30)
names = set()
for line in r.stdout.splitlines()[1:]:
    parts = line.split()
    if parts:
        names.add(parts[0])
missing = []
for t in tags:
    last = t.split("/")[-1]
    cands = [t] if ":" in last else [t, t + ":latest"]
    if not any(c in names for c in cands):
        missing.append(t)
print(" ".join(missing))
raise SystemExit(4 if missing else 0)
PY
)
  rc=$?
  set -e
  if [ "$rc" -eq 10 ]; then
    echo "$missing" >&2 || true
    exit 4
  fi
  if [ -n "$missing" ]; then
    if [ "$PULL_MODELS" = "1" ]; then
      for t in $missing; do
        echo "[ollama] Baixando tag ausente: ollama pull $t"
        ollama pull "$t"
      done
      # revalida
      set +e
      missing=$("$PY_EXEC" - "$tags_csv" <<'PY'
import subprocess, sys
tags = [t.strip().removeprefix("ollama/") for t in sys.argv[1].split(",") if t.strip()]
r = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30)
names = {line.split()[0] for line in r.stdout.splitlines()[1:] if line.split()}
out = []
for t in tags:
    last = t.split("/")[-1]
    cands = [t] if ":" in last else [t, t + ":latest"]
    if not any(c in names for c in cands):
        out.append(t)
print(" ".join(out))
PY
)
      set -e
    fi
  fi
  if [ -n "$missing" ]; then
    echo "ERRO: tags Ollama ausentes no 'ollama list': $missing" >&2
    echo "Baixe antes com:" >&2
    for t in $missing; do echo "  ollama pull $t" >&2; done
    echo "Ou rode de novo com --pull-models." >&2
    exit 4
  fi
  echo "[ollama] Servidor acessivel e todas as tags presentes: $tags_csv"
}

stage_preflight_real() {
  tags_csv="$1"
  check_ollama_tags "$tags_csv"
  if [ "$SKIP_PREFLIGHT" = "1" ]; then
    echo "[preflight] AVISO: --skip-preflight ativo (arriscado se faltar sentence_transformers)."
    return 0
  fi
  echo "=== PREFLIGHT REAL (pacotes fixados, datasets, compressores CPC e LLMLingua-2) ==="
  (cd "$REPO_DIR" && "$PY_EXEC" -B scripts/preflight_mckp.py --minimum-examples 3)
}

run_and_verify_stage() {
  # $1 = nome do estagio; $2.. = argumentos para runner_mckp.py (sem --output-root)
  st_name="$1"
  shift
  st_out="$OUTPUT_ROOT/$st_name"
  mkdir -p "$st_out"
  set +e
  "$PY_EXEC" -B "$REPO_DIR/pacote_mckp/runner/runner_mckp.py" --repo-root "$REPO_DIR" --python-exec "$PY_EXEC" --output-root "$st_out" --skip-completed "$@"
  rrc=$?
  set -e
  if [ "$DRY_RUN" = "1" ]; then
    if [ "$rrc" -ne 0 ]; then
      echo "ERRO: dry-run do estagio $st_name falhou (codigo $rrc). Veja $st_out/preflight_report.json" >&2
      return "$rrc"
    fi
    echo "[DRY-RUN] Estagio $st_name validado em --dry-run (nenhum modelo chamado). Manifestos em $st_out"
    return 0
  fi
  # Mesmo se o wrapper retornar erro, imprime resumo antes de falhar.
  set +e
  "$PY_EXEC" -B "$REPO_DIR/pacote_mckp/integracao/verificar_resultados.py" "$st_out/runs"
  vrc=$?
  "$PY_EXEC" -B "$REPO_DIR/pacote_mckp/integracao/resumo_testes_mac.py" "$st_out/runs" --out-dir "$st_out/resumo"
  src=$?
  set -e
  if [ "$rrc" -ne 0 ] || [ "$vrc" -ne 0 ] || [ "$src" -ne 0 ]; then
    echo "FALHA no estagio $st_name (runner=$rrc, verificador_erros=$vrc, resumo=$src)." >&2
    echo "Veja $st_out/resumo/resumo_testes.md e $st_out/runs para diagnosticos antes de reaproveitar numeros." >&2
    return 1
  fi
  echo "SUCESSO no estagio $st_name: 0 linhas com erro e 0 estouros de orcamento nos CSVs. Resumo: $st_out/resumo/resumo_testes.md"
}

make_mock_ollama_fixture() {
  tags_csv="$1"
  out="$OUTPUT_ROOT/mock_ollama_dryrun.json"
  mkdir -p "$OUTPUT_ROOT"
  "$SYS_PY" - "$tags_csv" "$out" <<'PY'
import json, sys
tags = [t.strip().removeprefix("ollama/") for t in sys.argv[1].split(",") if t.strip()]
data = {
    "version": "dry-run-mock",
    "models": [
        {"name": t, "id": "0" * 12, "digest": "sha256:" + "a" * 64, "quantization": "mock", "context_length": 262144}
        for t in tags
    ],
}
open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(data, indent=2) + "\n")
print(sys.argv[2])
PY
}

write_geom_plan() {
  # $1 = arquivo de saida; $2 = modo ("geometry" ou "minrate"); $3 = modelos; $4 = exemplos; $5 = benchmarks
  plan_out="$1"; kind="$2"; models_csv="$3"; n_ex="$4"; benches="$5"
  cfg_geom="$REPO_DIR/configs/mckp-icml/geom_grid.json"
  cfg_minr="$REPO_DIR/configs/mckp-icml/geom_grid_minrate012.json"
  "$SYS_PY" - "$plan_out" "$kind" "$models_csv" "$n_ex" "$benches" "$cfg_geom" "$cfg_minr" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
kind, models_csv, n_ex, benches = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
cfg_geom, cfg_minr = sys.argv[6], sys.argv[7]
models = [m.strip() for m in models_csv.split(",") if m.strip()]
jobs = []
for m in models:
    slug = m.replace(":", "-").replace("/", "_").replace(".", "")
    if kind == "geometry":
        jobs.append({
            "label": f"geom_v9fixed_{slug}",
            "model": m, "num_ctx": 2048,
            "strategies": ["mckp", "mckp_uniform_control"],
            "benchmarks": benches.split(","),
            "examples_per_benchmark": n_ex,
            "mckp_config": cfg_geom,
        })
    elif kind == "minrate":
        jobs.append({
            "label": f"geom_minrate012_{slug}",
            "model": m, "num_ctx": 2048,
            "strategies": ["mckp", "mckp_uniform_control"],
            "benchmarks": benches.split(","),
            "examples_per_benchmark": n_ex,
            "mckp_config": cfg_minr,
        })
    # raw por tokens (mesmo orcamento de contexto) como referencia limpa no mesmo regime
    jobs.append({
        "label": f"raw_tokens_ref_{kind}_{slug}",
        "model": m, "num_ctx": 2048,
        "strategies": ["raw_tokens"],
        "benchmarks": benches.split(","),
        "examples_per_benchmark": n_ex,
    })
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"name": f"Mac {kind} com margem corrigida", "jobs": jobs}, indent=2) + "\n", encoding="utf-8")
print(out)
PY
}

run_geom_or_minrate() {
  kind="$1"
  models_csv="${MODELS_ARG:-llama3.1:8b-instruct-q8_0}"
  n_ex="$EXAMPLES"
  if [ "$kind" = "geometry" ] && [ "$EXAMPLES_SET" = "0" ]; then n_ex=20; fi
  benches="${GEOM_BENCHMARKS:-$ALL_7_BENCHMARKS}"
  plan="$OUTPUT_ROOT/plans/${kind}.json"
  write_geom_plan "$plan" "$kind" "$models_csv" "$n_ex" "$benches"
  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] Validando plano $plan"
    run_and_verify_stage "$kind" --plan "$plan" --dry-run --mock-ollama-json "$(make_mock_ollama_fixture "$models_csv")"
  else
    echo "Estimativa da rodada $kind (latencias historicas v9 do Mac: MCKP media 70.9 s, uniforme 4.9 s por caso; real pode variar):"
    "$SYS_PY" - "$models_csv" "$benches" "$n_ex" "$kind" <<'PY'
import sys
models = len([m for m in sys.argv[1].split(",") if m.strip()])
nb = len([b for b in sys.argv[2].split(",") if b.strip()])
nc = models * nb * int(sys.argv[3])
secs = nc * (70.89 + 4.94 + (4.93 if True else 0))
print(f"  casos modelos={nc}; estimativa grosseira para 2 estrategias MCKP/uniform + raw_tokens ~ {secs/3600:.2f} h (sem somar descarga/carga de modelo).")
PY
    stage_preflight_real "$models_csv"
    run_and_verify_stage "$kind" --plan "$plan"
  fi
}

run_g0_stage() {
  models_csv="${MODELS_ARG:-llama3.1:8b-instruct-q8_0}"
  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] Pulando download de pool novo e Ollama ao vivo; validando runner/plans de unidade em unit."
    return 0
  fi
  stage_preflight_real "$models_csv"
  pool_dir="$OUTPUT_ROOT/pool_novo"
  freeze_out="$OUTPUT_ROOT/casos_congelados"
  echo "=== Congelando casos novos com tiktoken real (fora de repo/data) ==="
  (cd "$REPO_DIR" && "$PY_EXEC" -B scripts/download_benchmark_datasets.py \
    --output-dir "$pool_dir" \
    --benchmarks longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization \
    --limit 800)
  "$PY_EXEC" -B "$REPO_DIR/pacote_mckp/stats/congelar_casos.py" \
    --repo-root "$REPO_DIR" --pool-dir "$pool_dir" --require-exact-tokens \
    --target-per-benchmark 50 --min-per-benchmark 30 --num-ctx 2048 \
    --out-dir "$freeze_out"
  status=$("$PY_EXEC" -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$freeze_out/casos_novos_manifesto.json")
  echo "Status do congelamento: $status"
  if [ "$status" != "complete_all_targets_met" ] && [ "${ALLOW_PARTIAL_FREEZE:-0}" != "1" ]; then
    echo "ABORTADO antes da matriz G0: congelamento nao fechou 300 casos (status=$status). Para aceitar piso 180 aprovado pelo orientador, rode com ALLOW_PARTIAL_FREEZE=1." >&2
    exit 5
  fi
  export NEW_FROZEN_DIR="$freeze_out/frozen_datasets"
  export REPO_ROOT="$REPO_DIR"
  export PYTHON_BIN="$PY_EXEC"
  export OUTPUT_ROOT
  export RAW_TOKENS_STRATEGY="raw_tokens"
  if [ "${SKIP_UNIT_G0:-1}" = "0" ]; then :; fi
  echo "=== Rodando matriz G0 por prioridade (checkpoint --skip-completed) ==="
  (cd "$REPO_DIR/pacote_mckp/runner" && ./run_matrix_prioridade.sh)
  "$PY_EXEC" -B "$REPO_DIR/pacote_mckp/integracao/verificar_resultados.py" "$OUTPUT_ROOT/runs"
  "$PY_EXEC" -B "$REPO_DIR/pacote_mckp/integracao/resumo_testes_mac.py" "$OUTPUT_ROOT/runs" --out-dir "$OUTPUT_ROOT/resumo_g0"
}

stage_pull() {
  tags="${MODELS_ARG:-$HISTORICAL_TAGS}"
  if [ "$WITH_G0" = "1" ]; then tags="$tags,$G0_EXTRA_TAGS"; fi
  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] Rodaria ollama pull para: $tags"
    return 0
  fi
  if ! command -v ollama >/dev/null 2>&1; then
    echo "ERRO: comando 'ollama' nao encontrado. Instale em https://ollama.com/download/mac" >&2
    exit 4
  fi
  for t in $(echo "$tags" | tr ',' ' '); do
    [ -z "$t" ] && continue
    echo "[ollama] ollama pull $t"
    ollama pull "$t"
  done
  echo "Download concluido. Confira com: ollama list"
}

main() {
  set -e
  ensure_venv_and_py
  mkdir -p "$OUTPUT_ROOT"
  echo "Inicio: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Repo: $REPO_DIR | Modo: $MODE | Python: $PY_EXEC | Saida: $OUTPUT_ROOT | Dry-run: $DRY_RUN"

  case "$MODE" in
    pull)
      stage_pull
      ;;
    unit)
      stage_unit
      ;;
    smoke)
      stage_unit
      if [ "$DRY_RUN" = "1" ]; then
        models_csv="${MODELS_ARG:-llama3.1:8b-instruct-q8_0}"
        run_and_verify_stage "smoke" --models "$models_csv" --contexts 2048 --strategies "$SMOKE_STRATEGIES" --benchmarks "$SMOKE_BENCHMARKS" --examples-per-benchmark "$EXAMPLES" --label "smoke_${EXAMPLES}" --dry-run --mock-ollama-json "$(make_mock_ollama_fixture "$models_csv")"
      else
        ensure_full_deps
        models_csv="${MODELS_ARG:-llama3.1:8b-instruct-q8_0}"
        stage_preflight_real "$models_csv"
        run_and_verify_stage "smoke" --models "$models_csv" --contexts 2048 --strategies "$SMOKE_STRATEGIES" --benchmarks "$SMOKE_BENCHMARKS" --examples-per-benchmark "$EXAMPLES" --label "smoke_${EXAMPLES}"
      fi
      ;;
    geometry)
      stage_unit
      run_geom_or_minrate geometry
      ;;
    minrate)
      stage_unit
      run_geom_or_minrate minrate
      ;;
    all)
      stage_unit
      if [ "$DRY_RUN" = "1" ]; then
        for kind in smoke geometry minrate; do
          if [ "$kind" = "smoke" ]; then
            models_csv="${MODELS_ARG:-llama3.1:8b-instruct-q8_0}"
            run_and_verify_stage "smoke" --models "$models_csv" --contexts 2048 --strategies "$SMOKE_STRATEGIES" --benchmarks "$SMOKE_BENCHMARKS" --examples-per-benchmark "$EXAMPLES" --label "smoke_${EXAMPLES}" --dry-run --mock-ollama-json "$(make_mock_ollama_fixture "$models_csv")"
          else
            run_geom_or_minrate "$kind"
          fi
        done
      else
        ensure_full_deps
        models_csv="${MODELS_ARG:-llama3.1:8b-instruct-q8_0}"
        stage_preflight_real "$models_csv"
        run_and_verify_stage "smoke" --models "$models_csv" --contexts 2048 --strategies "$SMOKE_STRATEGIES" --benchmarks "$SMOKE_BENCHMARKS" --examples-per-benchmark "$EXAMPLES" --label "smoke_${EXAMPLES}"
        run_geom_or_minrate geometry
        run_geom_or_minrate minrate
      fi
      ;;
    g0)
      stage_unit
      ensure_full_deps
      run_g0_stage
      ;;
  esac
  echo "Fim OK: $(date -u +%Y-%m-%dT%H:%M:%SZ). Resultados em $OUTPUT_ROOT"
}

# Resolve SYS_PY para a validacao pre-log (nunca cria pasta em output-root invalido).
if ! command -v python3 >/dev/null 2>&1; then
  if [ ! -x "$PY_EXEC" ] && ! command -v "$PY_EXEC" >/dev/null 2>&1; then
    echo "ERRO: python3 nao encontrado para validar --output-root." >&2
    exit 4
  fi
  SYS_PY="$PY_EXEC"
fi
RESOLVED_OUT="$(check_out_root)" || exit $?
OUTPUT_ROOT="$RESOLVED_OUT"
LOG_DIR="$OUTPUT_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run-test-deploy.log"
set +e
main "$@" 2>&1 | tee -a "$LOG_FILE"
rc=$?
set -e
exit "$rc"
