# Relatório T004 / T011 — Reanálise estatística, overhead da DP, casos congelados, runner reprodutível e pacote anônimo

Autora: F.R.I.D.A.Y. (`agent-43c76d9b-1b19-4c1b-8b73-193dab19c348`).  
Referência consultada SOMENTE LEITURA: `/home/matheus/OpenBot/Shared/mckp-icml/repo`, commit `ae5357b8c0abc4eb39e9dc2c409952c04f17553e` (`REVISION_INFO.json`).  
Escrita exclusiva em `/home/matheus/OpenBot/Shared/mckp-icml/work-friday/`.

## Verificação de integridade, custo e limites

- **`repo/` intacto**: comando `find repo -type f -newermt '2026-12-28 23:35:00'` retornou **0 arquivos**; `find repo -name '__pycache__' -o -name '*.pyc'` retornou **0 arquivos** (todos os scripts usam `sys.dont_write_bytecode = True` ou `python -B` e `PYTHONDONTWRITEBYTECODE=1`). `mckp/config.json` teve seu sha256 original preservado (`1eb63f3cf177a00300751436930f8df6a33f1faa78e168761369cc33538a8d72`).
- **Nenhum LLM real executado**, nenhuma chamada paga de API, nenhum modelo baixado, nada publicado online, gasto = **US$ 0**. Não instalei `torch` nem `tiktoken`.
- Python usado em todas as execuções: `/home/matheus/OpenBot/Shared/mckp-icml/.venv/bin/python` (Python 3.14.4, NumPy 2.6.0, SciPy 1.18.1, pytest 9.2.0).
- **Suíte pytest consolidada final**: **14 passed** (`stats`: 5 testes; `runner`: 6 testes; `anon`: 3 testes), comando real:
  ```bash
  cd /home/matheus/OpenBot/Shared/mckp-icml
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider \
    work-friday/stats/test_stats_tools.py work-friday/runner/test_runner.py work-friday/anon/test_empacotar_anonimo.py -q
  # Saída: 14 passed in 11.32s (e 14 passed na rodada anterior também)
  ```

---

## 1. Estatística exata e auditoria da regra *binding* (`stats/`)

Arquivos: `stats/reanalisar.py`, `stats/resultados_2048.json`, `stats/resultados_2048.md`, `stats/resultados_comparacoes.csv`, `stats/resultados_8192.md`, `stats/test_stats_tools.py`.  
Comando real: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/reanalisar.py` (10.000 reamostras, semente fixa `42` via `SeedSequence(42).spawn(...)`).

### 1.1 Regra exata `is_binding` e o fallback de 1.250

- Regra auditada de `scripts/paired_significance.py`: para cada chave `(benchmark, test_case)`, `original = max(cost_original_tokens não nulos entre as estratégias)`; `budget = primeiro mckp_budget_tokens não nulo` (ordem das linhas no CSV); fallback `1250` só se todos nulos; **binding iff `original > budget`** (estritamente maior).
- **Por que `mckp_budget_tokens` varia e onde é vazio**: o orçamento efetivo vem de `strategy.py:79-91` = `num_ctx - (tokens(prompt_sem_contexto) + output_tokens=500 + token_safety_margin=256)`. A parte de tokens do prompt-template sem contexto varia com a pergunta, então `mckp_budget_tokens` varia de **1.220 a 1.256** (min/mediana/máx). No CSV n=20:
  - `mckp_uniform_control`: **140/140** linhas com `mckp_budget_tokens` preenchido;
  - `mckp`: **139/140** (vazio só em `meeting_summarization_5`, que abortou antes de registrar orçamento/custo);
  - `raw`: **0/140** (raw não roda o solver MCKP).
- Como `uniform_control` sempre tem orçamento não nulo, o fallback `1250` do script antigo é usado em **0 casos**! O primeiro não-nulo vem do uniforme (ou do MCKP na mesma magnitude).
- **O conjunto de 115 binding é exatamente o mesmo** com a regra do script (115 casos), com orçamento fixo 1.250 (115) ou com fixo 1.228 (115) — diferença simétrica = 0 nos três. A regra por caso `cost_original_tokens > mckp_budget_tokens` bate com os 115.
- Única divergência de `cost_original_tokens` por estratégia: `meeting_summarization_5` — MCKP falhou com erro `"prompt final e reservas excederam a janela: 2049 > 2048 tokens"` (campo `cost_original_tokens` e `mckp_budget_tokens` vazios, `score = 0.0`), enquanto `raw` e `uniform` registram **15.542** tokens originais (`> 1.253`, logo continua binding). O `max` do script usa 15.542.

### 1.2 Amostra final n=20/benchmark — 115 binding (Llama 3.1 8B, 2.048)

Médias reproduzidas exatamente: **MCKP = 0,376322**, **uniforme = 0,325421**, **Raw = 0,294258** (arredondadas **0,3763 / 0,3254 / 0,2943** → 0,376 / 0,325 / 0,294). Nos 140 casos totais: 0,4573 / 0,4155 / 0,3971.

Parâmetros do Wilcoxon (`scipy.stats.wilcoxon`): principal usa `zero_method='wilcox'`, `correction=False`, `alternative='two-sided'`, `method='auto'`. Como há diferenças zero (65/115 contra uniforme; 57/115 contra Raw), `method='auto'` resolve para **`approx`** (distribuição normal com correção de empates e **sem** correção de continuidade). `exact` usa `method='exact'` (também descartando zeros por `zero_method='wilcox'`).

| Comparação | n pares | Δ média (A−B) | V / E / D | W | p approx (`auto`, = tese) | p approx c/ continuidade | p exact (`exact`) | Holm approx (família 2) | Holm exact (família 2) | IC95% bootstrap pareado | IC95% bootstrap cluster por doc. | r bisserial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| MCKP vs uniforme | 115 | +0,050901 | 32 / 65 / 18 | 436,5 | **0,052220** | 0,052808 | **0,052990** | **0,052220** | 0,052990 | [−0,0058; +0,1101] | [−0,0095; +0,1139] | +0,315 |
| MCKP vs Raw (antigo) | 115 | +0,082064 | 37 / 57 / 21 | 542,5 | **0,015265** | 0,015428 | **0,014923** | **0,030529** | 0,029845 | [+0,0113; +0,1506] | [+0,0084; +0,1541] | +0,366 |

- **Explicação da diferença de 0,052**: `0,052` na tese é o arredondamento de **0,052220** (aproximado padrão SciPy); o exato dá **0,052990** (diferença absoluta de ~0,00077). **Ambos são ≥ 0,05**: contra o uniforme, a diferença **não é estatisticamente significativa a α = 0,05** (com e sem Holm), e o IC95% cruza zero tanto no bootstrap pareado quanto no agrupado por documento.
- Bootstrap: 10.000 reamostras, IC de percentil 2,5/97,5. O IC agrupado por documento usa `context_sha256` do `mckp_audit.jsonl` mapeado para 139/140 casos (139 mapeados por impressão digital única orçamento+nº partições+valor da solução; fallback por `dataset_id` para o caso que falhou), resampleando documentos/clusters com reposição.
- **Raw desigual em tokens**: em 114 pares comparáveis, o Raw antigo enviou **menos** tokens de contexto que o MCKP em **112/114** casos; razão Raw/MCKP mediana = **0,7140** (71,4% dos tokens). Medianas de `cost_compressed_tokens`: Raw **872**, uniforme **1.097**, MCKP **1.238** (médias 882, 957 e 1.232). Causa no código: `run_benchmarks.py:125` corta Raw em caracteres (`(num_ctx - 500 - 256) * 3` chars). Logo **`p = 0,015` (Holm 0,0305) contra o Raw antigo não é evidência limpa de ganho real** — reforça a exigência do Gate G0 de um **Raw por tokens**.

### 1.3 Separação obrigatória: piloto (58), posteriores (57) e n=20 (`v7` vs `n20_v8`)

| Amostra | n | MCKP / uniforme / Raw | MCKP−uniforme Δ (p approx; p exact) | IC95% pareado | MCKP−Raw Δ (p approx) |
|---|---:|---|---|---|---|
| Piloto `v7` — 58 binding | 58 | 0,415855 / 0,346581 / 0,306493 | **+0,069275** (p=0,010622; exact 0,009016) | [+0,0204; +0,1297] | +0,1094 (p=0,0209) |
| Mesmos 58 dentro de `n20_v8` | 58 | idêntico acima | idêntico acima (0 divergências de score) | [+0,0204; +0,1297] | idêntico |
| **57 posteriores da ampliação** | 57 | 0,336095 / 0,303890 / 0,281808 | **+0,032205** (**p=0,509111**; exact 0,522131) | [−0,0671; +0,1363] | +0,0543 (p=0,2643) |
| Piloto `v7` — todos 70 casos | 70 | 0,4874 / 0,4300 / 0,4111 | +0,0574 (p=0,010622) | [+0,0165; +0,1093] | +0,0763 (p=0,0491) |

- Os **58 binding do CSV `benchmark_mckp_ctx2048_v7` estão 100% contidos nos 115 finais**; as notas nos 70 casos compartilhados entre `v7` e `n20_v8` são **idênticas em todas as 3 estratégias** (verificado por comparação direta, 0 divergências). Logo a ampliação n=10 → n=20 **não é uma confirmação independente**.
- Os **0,416 / 0,347 / 0,307** são as médias *binding* do piloto (58 casos), não os 70 casos do `v7` (0,487 / 0,430 / 0,411) e não os 115 finais. `Conclusion.tex:13` mistura essas médias do piloto com p-values dos 115 finais.
- Confirmação numérica exata do relato do PM: nos **57 posteriores**, a diferença contra uniforme cai para **+0,0322 com p = 0,5091** (Holm familial-2 = 0,5286). Poder para o teste principal em **300 casos novos congelados** é essencial.
- Análises complementares (em `resultados_2048.json` / `.md`):
  - Excluindo os **13 casos de contexto vazio no uniforme** (`mckp_actual_context_tokens == 0`, ex.: `longbench_0`), restam 102 pares: Δ = **+0,0598**, p approx = **0,0562** (continua não significativo). Esses 13 casos não precisam ser escondidos, mas devem ser declarados.
  - Excluindo o caso com falha/estouro (`meeting_summarization_5`), restam 114: MCKP 0,3796 / uniforme 0,3282, Δ = +0,0514, p approx = **0,052284** (exato 0,053089). Com a regra de falha = 0 do G0, a falha já está contando como nota 0 no cálculo principal.
  - Tamanhos de efeito (correlação *rank-biserial*): 115 binding MCKP vs uniforme = **0,315**, piloto 58 = **0,636**, posteriores 57 = **0,140**.

### 1.4 Casos novos e somado no script estatístico

`reanalisar.py` aceita `--new-csv <caminho>` (repetível) para rodar quando o Mac devolver resultados: filtra como `novos` apenas casos cujo `dataset_id` E hash de contexto não pertençam aos antigos, calcula a fatia `novos` **sem Holm no par MCKP vs uniforme** (teste principal pré-registrado: MCKP vs uniforme só nos novos) e `somado_antigos_115_mais_novos` (separado, com Holm nas secundárias). Esse caminho foi testado em pytest com CSV sintético (`n_novos=60`, `n_somado=175` passaram). **Sem `--new-csv`, as entradas `novos` têm `n=0` e status `not_measured_sem_csv_de_casos_novos_fornecidos` — nenhum número de caso novo foi inventado.**

### 1.5 8.192 tokens: o que existe de verdade (cobertura não inventada)

- **`benchmark_mckp_ctx8192_n20_v8` NÃO tem `benchmark_results.csv` nem `.json`** — só `driver.log`, `run.log`, `models/...json` e `run_manifest.json` (planejava 7 benchmarks × 20 casos × 3 estratégias em `num_ctx=8192`).
- O log termina na **primeira** estratégia (`raw`), no 5º caso do LongBench: últimas linhas `[4/20] longbench_3: score 0.08 | 23936ms` e `[5/20] longbench_4: score 0.20 | 17709ms`. Existem só 5 notas de `raw` (0,48 / 0,00 / 0,40 / 0,08 / 0,20), **sem nenhum par de MCKP ou uniforme**. Não é possível fazer teste pareado em 8.192 a partir dessa pasta, e nenhum dado foi extrapolado dela.
- **Origem real dos números 8.192 da tese**: `tests/ollama-local/benchmark_mckp_v6/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` (210 linhas = 70 casos × 3 estratégias; **21 binding** pela mesma regra). Reproduzido do CSV:
  - Agregado (70): Raw **0,5154**, uniforme **0,5013**, MCKP **0,4940** (Raw−uniforme−MCKP na ordem da tese: Raw 0,515 / uniforme 0,501 / MCKP 0,494).
  - Nos **21 binding**: uniforme **0,3188** (0,319) > MCKP **0,2945** (0,295) > Raw **0,2390** (0,239).
  - MCKP vs uniforme nos 21: Δ = **−0,0243** (favorável ao uniforme), p approx = **0,177114**, p exact = **0,193726**, IC95% pareado = **[−0,1276; +0,1044]** (4 vitórias MCKP, 7 empates, 10 derrotas). Não significativo, e ponto estimado desfavorável ao MCKP: **não há vantagem do MCKP em 8.192**.
- Inventário completo de **todos** os CSVs `ctx-8192` do repo está em `resultados_8192.md` e `resultados_2048.json` (`other_ctx_8192_csv_inventory`): `smoke_v4` tem 1 caso, `smoke_v5` tem 7 casos, `benchmark_mckp_artigo` tem 22 linhas só com `mckp` (incompleto); demais pastas em 8.192 (`calibration_ampla`, `compressor_downstream_v6`, `matrix_artigo`, `matrix_compressores`) usam outras estratégias/compressores da triagem, não o trio MCKP/uniforme/Raw.

---

## 2. Seleção congelada de casos novos (`stats/congelar_casos.py` + manifesto)

Arquivos: `stats/congelar_casos.py`, `stats/casos_novos_manifesto.json`, `stats/casos_novos_manifesto.sha256`, `stats/old_115_frozen_datasets/` (JSONLs congelados + `old_115_manifest.json`).

### O que existe localmente e por que os 300 novos ainda não foram extraídos

- `repo/data/benchmarks/*.jsonl` têm **exatamente 20 linhas cada** (7 arquivos × 20 = **140 linhas no total, que são exatamente a amostra antiga**). Os carregadores `real_world.py` (`JsonlBenchmark`) leem as primeiras N linhas desse JSONL, não o HuggingFace diretamente.
- Para não fingir cobertura, rodei `congelar_casos.py` no pool local: `status = "incomplete_insufficient_pool"`, **`selected_total = 0`** (0 em cada um dos 6 benchmarks). Todo candidato binding presente nos arquivos locais foi excluído por sobreposição de ID e/ou hash com os 140 antigos (interseção com antigos = 0 por construção). Manifesto tem `manifest_sha256_canonical_without_field` verificado (recomputei: bate) e sha256 do arquivo `c64f5df6...`.
- **Também não é seguro só aumentar `--limit`**: `scripts/download_benchmark_datasets.py` usa `per_task = limit // len(tasks) + 1` para LongBench e ZeroSCROLLS — mudar `limit` muda a mistura de subtarefas e a ordem das linhas, e `test_case` (`<bench>_<i>`) é posicional. Por isso `congelar_casos.py` casa casos antigos por **`id` (`dataset_id`) + sha256 do contexto completo + sha256(contexto+pergunta)**, nunca por posição.

### Como completar os 300 casos novos no Mac (sem tocar `repo/data/`)

1. Baixar pool ampliado **para fora de `repo/data/benchmarks`** com o downloader oficial do repo (que já tem `--output-dir` e `--limit`):
   ```bash
   python scripts/download_benchmark_datasets.py \
     --output-dir /CAMINHO/fora/do/repo/pool_novo \
     --benchmarks longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization \
     --limit 800
   ```
   (TriviaQA excluído de propósito — não tem binding. Se algum benchmark tiver poucos docs binding em 800, aumentar `--limit` desse pool externo.)
2. Rodar seleção com **tokens exatos** do contador do próprio MCKP (`validators.cost.count_tokens` = `tiktoken` `o200k_base`) e orçamento efetivo por pergunta:
   ```bash
   python work-friday/stats/congelar_casos.py \
     --pool-dir /CAMINHO/fora/do/repo/pool_novo \
     --require-exact-tokens \
     --target-per-benchmark 50 --min-per-benchmark 30 \
     --num-ctx 2048 --seed 42 \
     --out-dir /CAMINHO/fora/do/repo/casos_congelados
   ```
   - Nesta máquina Linux `tiktoken` não está instalado, então a auditoria local usou o contador de estimativa declarado no manifesto (`ESTIMATIVA_len_div_4_NAO_EXATA`) — inofensivo aqui porque 0 casos novos foram selecionados, mas proibido na seleção final pelo flag `--require-exact-tokens` (testado em pytest que levanta `RuntimeError` se tentar usar estimativa com esse flag).
   - Algoritmo: filtra `original_tokens > effective_budget_tokens` (estritamente `>`), exclui qualquer ID ou hash de documento/caso presente nos 140 antigos, deduplica por **`context_sha256`** (1 caso por documento — trata os documentos repetidos do ZeroSCROLLS), ordena deterministicamente por `sha256(f"{seed}|{bench}|{context_sha256}|{case_sha256}")` e toma até 50 por benchmark. Grava `frozen_datasets/<benchmark>.jsonl` e relatório de interseção (zero com 140 antigos, 115 binding, 58 piloto e 57 posteriores) + sha256 de cada JSONL congelado. Verificação em `pytest` com pool sintético de 6 benchmarks provou 50/benchmark = 300 únicos, determinismo com mesma seed e zero overlap.
   - Aceite: `status == "complete_all_targets_met"` (300) — ou `partial_minimum_met_target_not_reached` (piso 30/benchmark, ≥180) somente com aprovação do orientador.

### Os 115 antigos já estão congelados para a Linha 1 do G0

Como os 140 antigos existem nos JSONLs locais e verificamos que `test_case = <bench>_<índice_da_linha>` casa com a linha `i` do JSONL (140/140; o único `dataset_id` vazio no CSV era da linha com falha `meeting_summarization_5`), exportei exatamente os **115 casos antigos binding** para `stats/old_115_frozen_datasets/<benchmark>.jsonl`, com contagens **20 (longbench) + 20 (zeroscrolls) + 20 (naturalquestions) + 15 (hotpotqa) + 20 (musique) + 20 (meeting_summarization) = 115**, cada linha com `metadata.frozen_case_id` e sha256 registrado em `old_115_manifest.json`. Isso permite rodar a Linha 1 (Raw por tokens nos mesmos 115 antigos) com identidade exata de casos.

---

## 3. Overhead real da DP em CPU (`overhead/`)

Arquivos: `overhead/bench_solver.py`, `overhead/resultados.csv`, `overhead/resultados.json` (inclui `times_ms_all_reps` brutos), `overhead/resultados.md`.  
Comando real: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/overhead/bench_solver.py` (18 configurações × **12 repetições** + 2 warmups, duração total da grade = **87,5 s**).

- **Escopo medido**: somente `MCKPSolver.solve(options, budget)` (código real importado de `repo/01-context-extension-comparison/mckp/solver.py`), com `mu=0.1` e `distance="compressor_family"` (valores de `mckp/config.json`). Geração das opções feita fora do cronômetro. Nenhum LLM, compressor, tokenizer ou cálculo de importância foi executado. `OMP/OPENBLAS/MKL_NUM_THREADS=1`.
- **Parâmetros representativos do audit real**: em `mckp_audit.jsonl` (n20 em 2.048), partições por contexto têm min/p10/**mediana 9**/p90 58,2/máx **384**; opções por partição tipicamente 8 (o `option_set` base) a 12 (com taxas adaptativas). Orçamento efetivo medido no CSV: ~1.248 em 2.048 e ~7.390 em 8.192.
- **Isolamento e RAM**: cada configuração rodou num **subprocesso Python limpo** com `OMP...=1`. Pico de RAM medido por `VmHWM` + amostragem de `VmRSS` a cada 1 ms durante as repetições e `ru_maxrss`. Reportamos o pico total do processo (incluindo interpretador/NumPy) e o acréscimo sobre o RSS após warmup. `B_t = budget_tokens // budget_bucket` é o comprimento efetivo da tabela.

Hardware da medição: x86_64 Linux (kernel Ubuntu 7.0), CPU Intel com 8 threads lógicos, ~7,2 GiB RAM (host compartilhado com outros agentes durante a execução — por isso algumas IQRs maiores refletem disputa de CPU; reportadas sem filtrar outlier).

| Configuração | n part. | m op. | Orçamento | bucket | B_t | Exato? | Mediana (ms) | IQR (ms) | min–max (ms) | Pico RSS proc. (MB) | Δ RSS s/ base (MB) | `parents` int64 (MB, conta) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| G2048_n004_bucket1 | 4 | 8 | 1.248 | 1 | 1.248 | sim | **3,73** | 0,50 | 3.3–4.6 | 38,0 | +0,7 | 0,2 |
| **G2048_n009 (típico mediana)** | 9 | 8 | 1.248 | 1 | 1.248 | sim | **9,03** | 0,67 | 8.7–10.4 | **38,3** | +0,9 | 0,4 |
| G2048_n032 | 32 | 8 | 1.248 | 1 | 1.248 | sim | 33,81 | 1,29 | 32.3–36.1 | 40,1 | +2,8 | 1,2 |
| G2048_n064 | 64 | 8 | 1.248 | 1 | 1.248 | sim | 76,73 | 10,65 | 71.0–176.1 | 42,4 | +5,2 | 2,5 |
| G2048_n128 | 128 | 8 | 1.248 | 1 | 1.248 | sim | 301,18 | 169,21 | 133.0–347.0 | 47,6 | +10,1 | 5,0 |
| G2048_n256 | 256 | 8 | 1.248 | 1 | 1.248 | sim | 394,34 | 338,78 | 266.9–652.5 | 57,5 | +19,9 | 9,8 |
| G2048_n384 (máx do audit) | 384 | 8 | 1.248 | 1 | 1.248 | sim | 740,34 | 538,96 | 395.5–972.2 | 67,6 | +29,6 | 14,8 |
| G8192_n016 | 16 | 8 | 7.390 | 1 | 7.390 | sim | 81,43 | 10,20 | 78.3–168.9 | 46,9 | +9,6 | 4,5 |
| G8192_n032 | 32 | 8 | 7.390 | 1 | 7.390 | sim | 228,85 | 191,00 | 155.1–415.3 | 54,1 | +16,8 | 9,1 |
| G8192_n064 | 64 | 8 | 7.390 | 1 | 7.390 | sim | 349,83 | 368,83 | 332.2–782.5 | 68,5 | +31,3 | 18,1 |
| G8192_n128 | 128 | 8 | 7.390 | 1 | 7.390 | sim | 1.441,26 | 383,82 | 702.4–1524.3 | 97,6 | +60,2 | 36,2 |
| G8192_n192 | 192 | 8 | 7.390 | 1 | 7.390 | sim | 1.704,21 | 721,06 | 1004.9–2250.1 | 126,6 | +89,0 | 54,3 |
| G8192_n064_bucket8 | 64 | 8 | 7.390 | 8 | 923 | não | 142,79 | 14,90 | 125.9–165.0 | 41,2 | +3,6 | 2,3 |
| G8192_n064_bucket16 | 64 | 8 | 7.390 | 16 | 461 | não | 81,62 | 12,14 | 72.6–102.6 | 39,1 | +1,5 | 1,1 |
| G8192_n192_bucket16 | 192 | 8 | 7.390 | 16 | 461 | não | 96,25 | 4,77 | 93.7–105.0 | 43,0 | +5,3 | 3,4 |
| G8192_n064_bucket64 | 64 | 8 | 7.390 | 64 | 115 | não | 15,33 | 0,67 | 14.3–16.3 | 37,6 | +0,2 | 0,3 |
| G2048_n064_bucket1_m12 | 64 | 12 | 1.250 | 1 | 1.250 | sim | 256,16 | 86,81 | 111.5–270.0 | 45,3 | +7,9 | 3,8 |
| G8192_n064_bucket4_m12 | 64 | 12 | 7.390 | 4 | 1.847 | não | 162,01 | 7,65 | 157.5–287.6 | 48,9 | +11,6 | 7,1 |

(Valores min–max por linha completos em `overhead/resultados.md` e CSV/JSON; valores acima lidos diretamente da saída real da execução. Todos os `solve` retornaram solução viável com `len(chosen)==n` e `total_cost <= budget`, verificado por `assert` em cada repetição.)

**Leitura e ordem de grandeza**:
- Na configuração típica de 2.048 (9 partições, exata `budget_bucket=1`), a DP leva **9,03 ms** de mediana (IQR 0,67 ms) e incremental de RAM de **~0,9 MB**.
- Referência externa **medida no Mac** (não nesta máquina) lida do CSV real `n20_v8`: latência ponta a ponta mediana = **24.138 ms** (~24,1 s) para MCKP e **4.303 ms** para Raw (`latency_ms` mediano). A DP típica representa ~**0,037%** dessa latência mediana — ou seja, o gargalo de tempo é compressão/LLM, não a programação dinâmica. Aumentar m de 8 para 12 custa mais caro (`m²` na distância de transição: 76,7 ms → 256,2 ms em n=64) do que aumentar moderadamente B_t em 2.048.
- Em **8.192 exato** (`bucket=1`), `B_t` salta de ~1.250 para ~7.390 (5,9×), encarecendo fortemente `n` grande (64 partições: ~350 ms de mediana; 128: ~1.441 ms; incremental de RAM ~60 MB para n=128). Como o G0 **cortou matriz nova em 8.192**, isso fica como evidência de por que `budget_bucket` existe para contextos grandes: com `bucket=16`, n=192 cai de ~1.704 ms para **96,25 ms** (IQR 4,77 ms) e pico de RAM de 126,6 MB para **43,0 MB** — com a ressalva registrada de que `budget_bucket > 1` quantiza custos (arredondamento para cima) e deixa de ser a DP exata (`mckp_exact=0`).

---

## 4. Runner reproduzível (`runner/`) — preflight, manifesto, checkpoint e `--dry-run`

Pacote em `work-friday/runner/` (documentação completa em `runner/README.md`):
- `runner_mckp.py` (stdlib-only, Bash 3.2 compatível nos `.sh`), `run_benchmarks_launcher.py`, `configs/` (5 JSONs prontos de override), `plans/` (6 planos das linhas do Gate G0), scripts `run_preflight.sh`, `run_smoke.sh`, `run_matrix_linha1.sh` … `run_matrix_linha6.sh`, `run_matrix_prioridade.sh`.
- Testes: `runner/test_runner.py` → **6/6 passando** (`ollama` CLI + servidor HTTP simulados de verdade em localhost, fixtures JSON só permitidas com `--dry-run`, script sentinel que falha o teste se for chamado em `--dry-run` ou preflight reprovado).

### Verificações reais executadas nos testes e em `runner/evidencia/`

- **`--output-root` obrigatório e seguro**: ausência da flag → exit ≠ 0 (argparse). Caminho dentro de `repo/tests/...` ou raiz do repo → exit 2 **sem criar pasta e sem chamar benchmark**.
- **Preflight Ollama**: verifica binário `ollama`/`ollama list`, servidor HTTP `/api/version` e `/api/tags`, tag exata (aceita `ollama/<tag>` e `:latest` implícito), digest completo da API e ID curto de `ollama list`, quantização (`details.quantization_level` ou sufixo inferido com origem rotulada), versão do Ollama, `context_length` via `/api/show` contra `num_ctx`, digest esperado opcional e disco livre (`--min-free-disk-gb`). Aborta com exit 2 se faltar tag ou servidor — testado tanto com fixture quanto com `ollama list` real simulado e porta HTTP fechada (`127.0.0.1:1`).
- **Caso 1 (tag presente + `--mckp-config` ainda inexistente no `repo/` de referência)** — salvo em `runner/evidencia/dry_run_ok/`:
  - Comando com `ollama/gemma4:26b-mlx` e `configs/mckp_greedy.json`: retornou **exit 0**, manifesto `status="dry_run_ok"` completo (`temperature=0`, `seed=42`, `num_ctx=2048`, digest `sha256:bbbb...`, `mckp_config_sha256 = fe4616df...`, commit, hardware, duração) e aviso explícito `dry-run_only_unintegrated_flag`. Em execução **real** essa flag ausente abortaria o preflight (proteção contra config ignorada silenciosamente). Marcador sentinel de chamada de benchmark: **0 execuções**, 0 `benchmark_results.csv` criados.
- **Caso 2 (tag ausente `ollama/qwen3.6:35b-mlx`)** — salvo em `runner/evidencia/tag_ausente/`:
  - Retornou **exit 2**, `preflight_report.json` com `model_tag_missing: tag 'qwen3.6:35b-mlx' ausente no Ollama`, manifesto `status="dry_run_preflight_failed"` gravado com todos os campos obrigatórios, `benchmark_called=false` e marcador sentinel **ausente** (benchmark nunca disparado). Resumo verificável em `runner/evidencia/resumo_evidencias.json`.
- **Manifesto por run em execução real (testado com benchmark simulado de 0,25 s, sem LLM)**: status `running` → `completed`, mede `benchmark_duration_seconds` real (~0,25 s + overhead), lê `mckp_budget_tokens` do CSV (min/mediana/máx e mediana por estratégia de tokens enviados), registra sha256 da config efetiva e do JSON `--mckp-config`, commit (git ou `REVISION_INFO.json`), hashes dos arquivos de código, `think` desligado (`fixed_off` via `think:false` injetado no launcher), hardware sem hostname e duração. Se o script terminar rc=0 mas faltar estratégia no CSV (o repo apenas dá `AVISO` quando registro de estratégia falha!), o runner marca `failed_missing_strategies` e devolve código 1 em vez de fingir sucesso.
- **Checkpoint `--skip-completed`**: testado que pula run já concluído **sem chamar o script e sem alterar um único byte de `run_manifest.json` ou `benchmark_results.csv`** (registro do pulo vai para `<output_root>/checkpoint_skips/`). Sem `--skip-completed`, aborta com exit 2 sem sobrescrever. Se o manifesto schema 2 da pasta existente tiver `mckp_effective_config_sha256` diferente, aborta por conflito de config (também testado). Em `--executor matrix` opcional, usa `<output_root>/matrix_roots/<label>` e grava `runner_run_manifest.json` fora sem tocar o `run_manifest.json` do script do repo.
- **Scripts prontos de smoke e matriz mínima aprovada**:
  - `run_smoke.sh`: smoke de **10 exemplos por modelo** por padrão (`SMOKE_BENCHMARKS=longbench`, `SMOKE_EXAMPLES=10`, configuráveis), imprime projeção de tempo a partir das durações medidas nos manifestos apenas quando NÃO é dry-run.
  - Linhas 1–6 exatas do Gate G0 (`plano/decisoes-orientador.md`):
    1. Raw por tokens no Llama (115 antigos congelados + casos novos congelados);
    2. MCKP + uniforme padrão no Llama em casos novos (**teste principal**);
    3. Greedy (`selection_mode: "greedy"`), H2 sem posição (`w = 0,75/0,25/0`, corrigido conforme G0) e H3 sem transição (`μ = 0`) no Llama em casos novos;
    4. Pesos `1/3` cada e `μ = 0,3` no Llama nos **115 antigos** (só sensibilidade);
    5. Qwen 7B (`RAW_TOKENS_STRATEGY`, uniforme, MCKP, greedy) nos casos novos;
    6. Qwen ~35B (idem) nos casos novos (tag candidata `qwen3.6:35b-mlx` a confirmar por `ollama list` — preflight aborta se ausente — ou reserva `QWEN35B_TAG=qwen3:30b-a3b`; Qwen 7B `qwen2.5:7b` também é candidata a confirmar).
  - `run_matrix_prioridade.sh` executa na ordem `1 → 2 → 3 → 5 → 4 → 6`, de modo que parar por falta de tempo implementa a ordem de corte do G0 (`35B` → `linha 4` → `Qwen 7B`), sempre com `--skip-completed` ativo por padrão. Todos esses scripts foram testados de verdade em `--dry-run` dentro de pytest com o servidor Ollama simulado.

### Pontos para T014 (integração) e para o Mac

1. **Flags novas**: runner aceita `mckp_config` e `extra_args` sem assumir que `--mckp-config` já está no `repo/` (em dry-run emite aviso e passa; em real exige suporte no script alvo). Para Raw por tokens, ajustar `RAW_TOKENS_STRATEGY` para o nome decidido na integração (`raw_tokens` ou `raw` corrigido) — o preflight confere em `strategy_factories` via AST antes de rodar de verdade.
2. **Greedy**: no plano G0 usamos `mckp` em `--strategies` + `--mckp-config mckp_greedy.json` (`selection_mode="greedy"`), conforme R6. Se T014 registrar `greedy` direto como chave de `strategy_factories`, o runner também aceita `greedy` em `--strategies` (checagem via AST). Como `mckp` e `greedy` têm coluna `strategy` de mesmo prefixo, a análise deve separar por `run_dir`/`label` e `mckp_config_sha256` do manifesto (cada config tem sua própria subpasta, sem colisão).
3. **Modo thinking**: o launcher injeta `"think": false` em `/api/chat` e `/api/generate` quando `--thinking off` (padrão) — funciona mesmo sem nova flag CLI. No `--executor matrix` (opcional, chama `scripts/run_ollama_benchmark_matrix.py` com `--output-root` e `--skip-completed`) o suporte a `frozen_data_dir` não se aplica; recomenda-se manter `--executor launcher` (padrão).
4. **Compatibilidade com orquestração**: o wrapper chama `run_benchmarks.py` diretamente por job (`--executor launcher`) para isolar por config/label e usar JSONLs congelados sem editar `repo/`; também oferece `--executor matrix` para o script `scripts/run_ollama_benchmark_matrix.py` citado no texto de T011.

---

## 5. Anonimizador e pacote limpo (`anon/`)

Arquivos: `anon/empacotar_anonimo.py`, `anon/test_empacotar_anonimo.py` (**3/3 passando**), pacote real de código gerado em `anon/pacote_codigo_anonimo/` (55 arquivos) e relatório **fora** do pacote em `anon/relatorio-anonimato-pacote-codigo.json`.

### Comportamento (R10)

- Exclui por padrão `.git/`, caches/`__pycache__`/`.venv`, `ref_docs/` e `MASTER_THESIS_REVISADA/`, e **todos os PDFs** (incluindo PDFs com nome de autor no nome do arquivo ou no conteúdo).
- Remove inteiros: manifestos (`*manifest*` json/yaml/toml) contendo `/Users/` ou tokens de autoria; `.log` com `/Users/` ou tokens; arquivos binários não-UTF-8 contendo identificadores (testado com `b"\xff\xfe\x00Matheus carvmatheus..."`).
- Renomeia arquivos e pastas cujos nomes têm identificadores (ex.: `dados_matheus/README_Cardoso.md` → `dados_anonymous/README_anonymous.md`).
- Sanitiza textos restantes: `/Users/<usuario>` → `<HOME>` (e qualquer `/Users/` residual eliminado), e substituições case-insensitive consistentes em todos os arquivos (`carvmatheus`, `mathcardoso`, `matheus`, `cardoso` → `anonymous`; `pesc`, `coppe`, `ufrj` → `institution`). Conferi que `pesc|coppe|ufrj` não aparecem em nenhum `.py` do repo, então identificadores Python não quebram; teste importou e executou `soma()` do `config.py` sanitizado com sucesso.
- Relatório `relatorio-anonimato.json` contém listas dos caminhos removidos (com nomes reais!) — por isso o script **exige que o relatório fique fora da pasta do pacote** (levanta `ValueError` se passarem `report_path` dentro de `dst`) e só termina com código 0 quando a varredura final de bytes e de nomes de arquivo/pasta acha **zero** ocorrências.

### Evidências executadas

- **Teste pytest com fixture**: inclui `'Matheus'`, `'Cardoso'`, `'carvmatheus'`, `'mathcardoso'`, `'/Users/mathcardoso/...'` (com espaços no caminho), `'PESC'`, `'COPPE'`, `'UFRJ'`, `.git/config` com nome, PDF com nome do autor, manifesto com `/Users/`, PDF/binário/remoções e arquivo limpo preservado. Prova independente (lendo bytes brutos sem função do script) de **0 ocorrências** nos arquivos e nos nomes, ausência de PDFs/`ref_docs`/`.git`, e relatório registrando removidos/sanitizados/renomeados. Inclui ainda teste do scanner streaming com token cruzando a fronteira exata de 4 MB (contagem exata, sem duplicar nem perder).
- **Execução real sobre `repo/`** (escopo de código `--include 01-context-extension-comparison,scripts,requirements.txt,REVISION_INFO.json,.gitignore`, saída em `work-friday/anon/pacote_codigo_anonimo`):
  - Origem inteira (`repo/`) tinha 2.056 ocorrências de substrings de tokens antes da limpeza (principalmente manifests em `tests/`); no escopo incluído havia 2 ocorrências de substrings (o mesmo `carvmatheus` contém `matheus`) num único arquivo (`REVISION_INFO.json`), sanitizado para `anonymous`.
  - Resultado: **`anonimato_zero_comprovado: true`**, `after_content_occurrences = 0`, `after_path_occurrences = 0`, `after_pdf_count = 0`, 55 arquivos no pacote, relatório em `work-friday/anon/relatorio-anonimato-pacote-codigo.json`. Nada foi publicado online.
  - Para pacote completo ou outro recorte: rodar `empacotar_anonimo.py SRC DST` sem `--include` (ele também remove manifests de `tests/` com `/Users/` e PDFs de `ref_docs/`).

---

## 6. O que NÃO está verificado / fica para o Mac ou para integração (declaração explícita)

1. **Não executei nenhum modelo real nem benchmark no Mac/Colab** — nem smoke real, nem 300 casos novos, nem `run_ollama_benchmark_matrix.py` com LLM (proibido nesta máquina e nesta tarefa). Os testes do runner usaram Ollama simulado local + benchmark script simulado (`mock`), e estão rotulados como tais nos manifestos (`benchmark_executed=false` em dry-run).
2. **Os 300 casos novos ainda não existem extraídos**: os JSONLs versionados em `repo/data/benchmarks/` só têm os 20 antigos por benchmark. O script determinístico e os comandos exatos para gerá-los no Mac com `tiktoken` real estão prontos e testados em pytest (seleção, dedup por hash, piso 30/meta 50, zero overlap e recusa de estimativa com `--require-exact-tokens`), mas **só rodarão de verdade quando o pool ampliado for baixado no Mac**. Não aleguei cobertura que não existe.
3. **Dependências pesadas não testadas aqui**: `.venv` local não tem `torch`, `llmlingua`, `transformers`, `tiktoken` nem `dotenv` — portanto `run_benchmarks.py` e `scripts/preflight_mckp.py` originais não foram importados/executados aqui (o runner e os JSONLs congelados foram testados via launcher/sentinel). T014 precisa validar `--help`, `--mckp-config`, `strategy_factories` de Raw por tokens e `greedy` na cópia integrada; nosso runner já rejeita execução real se as flags pedidas faltarem no alvo.
4. **Pacote anônimo de código não é publicação pronta**: falta escolher **LICENSE** (repo original não tem), revisar README gerado/limpo para remover referências residuais a caminhos pessoais ou informações que permitam identificar o autor (o script remove todos os tokens configurados, não semântica de contexto) e ter OK do Matheus para publicação. Não criei conta nem link anonimizador externo.

## 7. Índice rápido de arquivos entregues

- `work-friday/RELATORIO.md` (este arquivo)
- `work-friday/stats/`: `reanalisar.py`, `resultados_2048.json`, `resultados_2048.md`, `resultados_comparacoes.csv`, `resultados_8192.md`, `congelar_casos.py`, `casos_novos_manifesto.json`, `casos_novos_manifesto.sha256`, `old_115_frozen_datasets/`, `test_stats_tools.py`
- `work-friday/overhead/`: `bench_solver.py`, `resultados.csv`, `resultados.json`, `resultados.md`
- `work-friday/runner/`: `runner_mckp.py`, `run_benchmarks_launcher.py`, `README.md`, `configs/` (5 JSONs), `plans/` (6 planos G0), `run_preflight.sh`, `run_smoke.sh`, `run_matrix_linha1.sh`–`run_matrix_linha6.sh`, `run_matrix_prioridade.sh`, `test_runner.py`, `evidencia/` (`resumo_evidencias.json`, `dry_run_ok/`, `tag_ausente/`)
- `work-friday/anon/`: `empacotar_anonimo.py`, `test_empacotar_anonimo.py`, `pacote_codigo_anonimo/`, `relatorio-anonimato-pacote-codigo.json`
