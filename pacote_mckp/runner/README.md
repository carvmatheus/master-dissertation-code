# Runner reproduzível MCKP (Mac/Colab) — preflight, checkpoint, manifesto e `--dry-run`

Pacote autossuficiente (stdlib Python) para rodar `run_benchmarks.py` via Ollama sem editar `repo/` nem sobrescrever resultados antigos. Os modelos são chamados **via Ollama HTTP** (tags `ollama/<tag>` passadas ao script do repo), não por MLX direto em Python.

## Arquivos principais

- `runner_mckp.py` — preflight + wrapper de execução + manifestos.
- `run_benchmarks_launcher.py` — lançador fino que carrega `run_benchmarks.py` alvo, aplica leitura de JSONLs congelados (`MCKP_FROZEN_DATA_DIR`) e `think:false` (`MCKP_OLLAMA_THINK=off`) em memória e chama `main()`.
- `configs/*.json` — overrides MCKP prontos (greedy, H2 `w=0.75/0.25/0`, H3 `μ=0`, pesos `1/3` cada, `μ=0.3`). Nunca alteram `mckp/config.json`.
- `plans/g0_linha*.json` — planos das 6 linhas aprovadas no Gate G0 (`plano/decisoes-orientador.md`).
- `run_preflight.sh`, `run_smoke.sh`, `run_matrix_linha1.sh`…`run_matrix_linha6.sh`, `run_matrix_prioridade.sh` — comandos prontos (compatíveis com Bash 3.2 do macOS).
- `test_runner.py` — 6 testes pytest executados e passando (`ollama` real simulado por CLI+HTTP local, tag ausente, output-root inválido, skip sem sobrescrever, execução real com benchmark simulado e scripts G0 em dry-run).
- `evidencia/` — saídas reais de `--dry-run` salvadas: `dry_run_ok/` (tag `ollama/gemma4:26b-mlx` presente + `--mckp-config` ainda ausente no `repo/` de referência, rc=0 com aviso) e `tag_ausente/` (`ollama/qwen3.6:35b-mlx` ausente, rc=2, manifesto de falha gravado, benchmark nunca chamado). Ver `resumo_evidencias.json`.

## 1. Por que `mckp/config.json` diz `budget_tokens: 4000`, mas o orçamento é ~1.250 em 2.048

Em `run_benchmarks.py:474` (`create_mckp_strategy`), `config.model_context_tokens` recebe `OLLAMA_NUM_CTX` (ex.: 2.048). Com `model_context_tokens` definido, `mckp/strategy.py:79-91` calcula o orçamento efetivo da contexto como:

`budget = model_context_tokens - (tokens(build_ollama_prompt("", query)) + output_tokens + token_safety_margin)`

onde `output_tokens=500` e `token_safety_margin=256` (`config.json`). Como o número de tokens do prompt-template sem contexto varia com a pergunta, `mckp_budget_tokens` no CSV variou de **1.220 a 1.256** em 2.048 (e ficou em torno de 7.367–7.400 em 8.192). O `budget_tokens: 4000` só valeria se `model_context_tokens` fosse `None`.

## 2. Compatibilidade com J.A.R.V.I.S. (`--mckp-config`, `greedy`, Raw por tokens)

- **`--mckp-config`**: o `repo/` de referência (`ae5357b8...`) **ainda não tem** essa flag (`run_benchmarks.py` lê `mckp/config.json` e só aceita `--mckp-mu`, `--mckp-distance`, `--mckp-budget-bucket`). O runner aceita `mckp_config` (arquivo JSON ou dicionário inline no plano):
  - em `--dry-run`: executa a validação completa, grava a config efetiva mesclada + sha256 e emite aviso `dry-run_only_unintegrated_flag` (retorna código 0 se o resto estiver ok);
  - em execução **real**: aborta no preflight se o script alvo não tiver a flag, evitando que pesos/μ sejam ignorados silenciosamente. Depois que J.A.R.V.I.S./integração adicionar `--mckp-config` (e propagação na matriz), passa normalmente.
- **`greedy`**: no desenho R5/R6, greedy é um **valor de `selection_mode`** dentro do MCKP (`mckp_greedy.json` = `{"selection_mode": "greedy"}`) usado com a estratégia `mckp` em `--strategies`. O runner também aceita `greedy` diretamente em `--strategies` **se** a integração o registrar em `strategy_factories` de `run_benchmarks.py` (o preflight lê `strategy_factories` via AST para conferir). Em `--dry-run`, estratégia ainda não integrada gera aviso; em real, aborta.
- **Raw por tokens (R4)**: a variável `RAW_TOKENS_STRATEGY` (padrão `raw_tokens`) define o nome da estratégia Raw cortada por tokens. Se J.A.R.V.I.S. corrigir a própria estratégia `raw` para truncar por tokens, exporte `RAW_TOKENS_STRATEGY=raw`. Preflight recusa nome que não esteja em `strategy_factories` na execução real.
- **`greedy` e `mckp` nos resultados**: rodadas com configs diferentes usam pastas separadas por `label` (`runs/<modelo>/ctx-2048/<label>/`), mesmo quando o nome da estratégia no CSV é `mckp_<modelo>` nas duas (ex.: MCKP padrão e greedy). Ao analisar, separe pelos diretórios de run / manifestos (`mckp_config_sha256`), não só pelo nome cru da coluna `strategy`.
- **`mckp_uniform_control`**: em `run_benchmarks.py:704-711`, essa estratégia força internamente `mu=0.0, distance="none", budget_bucket=1` e `selection_mode="uniform_control"`; por isso pode rodar junto com `mckp` na mesma invocação (linha 2) sem quebrar μ do MCKP (a config efetiva do job no manifesto documenta o override base e o CSV separa os `strategy`).

## 3. Preflight e manifesto (R9)

O preflight aborta (código 2) **antes** de chamar qualquer benchmark se:
- `--output-root` faltar, apontar para dentro de `<repo>/tests` ou para a raiz do repo;
- `ollama` não existir, `ollama list` falhar ou o servidor HTTP Ollama estiver inacessível (`/api/version` e `/api/tags`);
- qualquer tag exata estiver ausente (aceita `ollama/<tag>` e `ollama/<tag>` com `:latest` implícito); opcionalmente confere `expected_digest` e `num_ctx <= context_length` de `/api/show`;
- disco livre abaixo de `--min-free-disk-gb` (padrão 2 GiB);
- já existir `benchmark_results.json` na pasta da run sem `--skip-completed` (nunca sobrescreve);
- em run real, faltar flag/estratégia pedida no script alvo, ou `--frozen-data-dir` tiver contexto sobreposto aos antigos quando `dataset_role="new_cases"`.

Cada run grava `run_manifest.json` (no dry-run também grava em caso de falha de preflight) com: modelo completo e tag, digest completo (`/api/tags`) e ID curto de `ollama list`, quantização (API ou inferida do sufixo da tag, com origem indicada), versão Ollama (CLI e API), modo thinking (`fixed_off` por padrão — fixa thinking desligado nos Qwen via `think:false`), temperatura 0 e seed 42 (lididos do código do `run_benchmarks.py` alvo), `num_ctx`, `mckp_budget_tokens` (preenchido do CSV após run real + min/mediana/máx), sha256 do `mckp/config.json` base, do JSON de override `--mckp-config` e da **config efetiva** mesclada (`mckp_effective_config_sha256`), commit (git / `REVISION_INFO.json` / `--commit-sha`) + sha256 dos arquivos-chave de código, hardware (OS, CPU, RAM, Python, sem hostname por privacidade), timestamps ISO e duração real do subprocesso (`benchmark_duration_seconds`). Em `--dry-run`, `benchmark_executed=false` e duração mede só o preflight — nunca confundir com latência de modelo.

**Checkpoint**: `--skip-completed` pula runs concluídos **sem gravar nada dentro da pasta da run concluída** (grava o registro em `<output_root>/checkpoint_skips/`). Se houver `run_manifest.json` schema 2 com `mckp_effective_config_sha256` diferente da config pedida, o preflight aborta em vez de reutilizar resultado de outra configuração.

## 4. Casos congelados (300 novos e 115 antigos)

`../stats/congelar_casos.py` grava:
- `old_115_frozen_datasets/` — já gerado e verificado localmente (exatos 115 antigos binding, contagens 20/20/20/15/20/20 nos 6 benchmarks com binding; TriviaQA fora).
- `frozen_datasets/<benchmark>.jsonl` — os casos novos (50/benchmark = 300 quando o pool ampliado existir). **Localmente os JSONLs do repo só têm os 20 antigos por benchmark**, então `selected_total=0` (`status="incomplete_insufficient_pool"`): os 300 novos precisam ser gerados no Mac com pool ampliado e `tiktoken` real (comandos exatos no `RELATORIO.md` e dentro de `casos_novos_manifesto.json`).

No launcher (`--executor launcher`, padrão), `--frozen-data-dir <pasta>` usa os JSONLs dessa pasta em vez de `repo/data/benchmarks` e nomeia `test_case` como `metadata.frozen_case_id` (`<bench>_novo_<i>`), evitando colisão de IDs posicionais e o problema de `--limit` mudar a ordem de LongBench/ZeroSCROLLS. O runner passa automaticamente `--examples-per-benchmark <máximo de linhas entre os arquivos>` (o leitor para no fim de cada arquivo, então cada benchmark executa exatamente seu conjunto congelado).

## 5. Comandos prontos no Mac

Pré-requisitos: Ollama instalado e rodando (`ollama serve`), venv do repo ativa com dependências (`requirements.txt`), tags puxadas (`ollama pull <tag>` — confirmar com `ollama list`). Exporte caminhos explícitos:

```bash
export REPO_ROOT=/caminho/para/repo-integrado
export PYTHON_BIN="$REPO_ROOT/.venv/bin/python"   # ou caminho do venv com deps
export OUTPUT_ROOT="$HOME/mckp-icml-runs"         # fora de repo/tests

cd work-friday/runner

# 1) Preflight de tags/servidor/disco (não chama modelo). Opcional: RUN_REPO_PREFLIGHT=1 testa compressores.
MODELS="llama3.1:8b-instruct-q8_0,qwen3.6:35b-mlx" ./run_preflight.sh
# Tags Qwen alternativas se as tags 35B/7B não existirem no `ollama list`:
# export QWEN35B_TAG=qwen3:30b-a3b   (reserva aprovada no G0)
# export QWEN7B_TAG=qwen2.5:7b       # ajuste para a tag Qwen 7B real do seu `ollama list`

# 2) Congelar os casos novos no Mac (pool ampliado fora de repo/data):
"$PYTHON_BIN" "$REPO_ROOT/scripts/download_benchmark_datasets.py" \
  --output-dir "$HOME/mckp-pool-novo" \
  --benchmarks longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization \
  --limit 800
"$PYTHON_BIN" ../stats/congelar_casos.py \
  --pool-dir "$HOME/mckp-pool-novo" --require-exact-tokens \
  --target-per-benchmark 50 --min-per-benchmark 30 --num-ctx 2048 \
  --out-dir "$HOME/mckp-casos-congelados"
export NEW_FROZEN_DIR="$HOME/mckp-casos-congelados/frozen_datasets"
# Exigir status complete_all_targets_met (300) ou aprovação do orientador se partial_minimum_met_target_not_reached (>=180).

# 3) Smoke de 10 exemplos por modelo (padrão: 10 no longbench; dry-run primeiro):
DRY_RUN=1 NEW_FROZEN_DIR="$NEW_FROZEN_DIR" ./run_smoke.sh
MODELS="llama3.1:8b-instruct-q8_0" STRATEGIES="mckp,mckp_uniform_control" ./run_smoke.sh
# Com Raw por tokens quando integrado:
# export STRATEGIES="${RAW_TOKENS_STRATEGY},mckp,mckp_uniform_control"

# 4) Matriz do Gate G0: primeiro dry-run para validar flags integradas, depois real.
DRY_RUN=1 ./run_matrix_linha1.sh
DRY_RUN=1 ./run_matrix_linha2.sh
./run_matrix_prioridade.sh    # 1 -> 2 -> 3 -> 5 (Qwen7B) -> 4 (sensib. 115) -> 6 (35B); --skip-completed já ligado
```

**Sobre `--executor matrix`** (opcional): chama `scripts/run_ollama_benchmark_matrix.py` com `--output-root <output_root>/matrix_roots/<label>` e `--skip-completed`, gravando `runner_run_manifest.json` por fora sem tocar o `run_manifest.json` interno do script. Para casos congelados e `think:false`, use o `--executor launcher` (padrão), que é o caminho testado com esses recursos.

## 6. Testes e evidências locais

```bash
cd /home/matheus/OpenBot/Shared/mckp-icml
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider work-friday/runner/test_runner.py -v
```
Resultado real: **6 passed**. Evidências em disco em `runner/evidencia/resumo_evidencias.json`.
