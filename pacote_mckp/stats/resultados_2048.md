# Reanálise estatística exata — 2.048 tokens (e decomposição exigida pelo Gate G0)

Gerado em `2026-12-29T06:09:01.655862+00:00` por `stats/reanalisar.py`. Python 3.14.4, NumPy 2.6.0, SciPy 1.18.1. Nenhum modelo foi executado.

## 1. Parâmetros exatos dos testes

- **Wilcoxon (`scipy.stats.wilcoxon`)**: comparação principal (igual à tese) usa `zero_method='wilcox'`, `correction=False`, `alternative='two-sided'`, `method='auto'`. Como há diferenças zero (65/115 contra uniforme), `method='auto'` cai em **`approx`** (normal com correção de empates, sem correção de continuidade). O parâmetro `exato` usa `method='exact'` (também com `zero_method='wilcox'`).
- **Bootstrap**: `10000` reamostras, semente fixa `42` via `numpy.random.SeedSequence(42).spawn(...)` e `default_rng`. IC de percentil 2,5/97,5. Versão 1: reamostragem pareada por caso. Versão 2: agrupada por documento (`document_hash` = `context_sha256` do audit, com fallback `(benchmark, dataset_id)`), somando diferenças e dividindo pelo total reamostrado de observações nos clusters sorteados.
- **Holm**: família secundária declarada de 2 pares (`MCKP vs uniforme` e `MCKP vs Raw`), passo a passo `min(1, max_acum((m-i)*p_i))`.
- **Falhas**: nota 0 registrada para a estratégia que falhou; também reportamos análise excluindo casos com erro.
- **Regra do script principal pré-registrado futuro** (SPEC R7): o único teste principal será MCKP vs uniforme nos casos NOVOS (não incluídos aqui porque ainda não foram rodados), com Wilcoxon pareado e IC por bootstrap agrupado por documento, sem Holm. Os pares abaixo dos dados históricos são secundários/exploratórios.

## 2. Auditoria da regra `is_binding` (fallback 1250 do script antigo)

- Regra exata: original = max(cost_original_tokens não nulos entre as estratégias da chave (benchmark, test_case)); budget = primeiro mckp_budget_tokens não nulo na ordem de inserção (uniform_control 140/140 presentes; mckp 139/140; raw 0/140) ou 1250 se todos nulos; binding iff original > budget (estritamente >).
- Casos totais: 140; **binding: 115** (esperado 115 — reproduzido).
- Orçamento efetivo por caso (`mckp_budget_tokens` de uniforme/MCKP) varia entre **1220 e 1256 tokens**, pois a reserva do template de prompt depende da pergunta (`strategy.py:_budget` subtrai `prompt_without_context` + `output_tokens=500` + `token_safety_margin=256` de 2.048).
- Fallback `1250` do script antigo é usado em **0 casos**, porque `mckp_uniform_control` tem `mckp_budget_tokens` preenchido em 140/140 linhas. `mckp` tem 139/140 (vazio no caso que estourou) e `raw` tem 0/140 (raw não usa esse campo do solver).
- O conjunto de 115 é **idêntico** ao obtido com orçamento fixo 1.250 e com fixo 1.228 (diff simétrica = 0). `cost_original_tokens` só falta/diverge em: ['meeting_summarization/meeting_summarization_5'] (`meeting_summarization_5`: MCKP abortou com `2049 > 2048` antes de gravar custo, mas `raw` e `uniform` registram 15.542 tokens >> orçamento).
- Diferença de p (`0,052` vs `0,052990`): na tese, `0,052` é o arredondamento de **0,052220** (`method='auto'` -> `approx`). O Wilcoxon **exato** dá **0,052990**; com correção de continuidade dá 0,052808. Todos ficam ≥ 0,05: **MCKP vs uniforme NÃO é significativo a α = 0,05**. Contra Raw antigo: aproximado **0,015265**, exato **0,014923**.

## 3. Tabelas por amostra (medidas, sem misturar piloto e final)

### 3.1 Amostra final n=20/benchmark — 115 binding (a tabela principal da tese)

Médias: **MCKP 0,3763 / uniforme 0,3254 / Raw 0,2943** (todos 140: MCKP 0,4573 / uniforme 0,4155 / Raw 0,3971).

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 115 | 0.3763 / 0.3254 | +0.0509 | 32/65/18 | 0.052220 | 0.052990 | 0.052220 | 0.052990 | [-0.0058, +0.1101] | [-0.0095, +0.1139] | 0.315 |
| mckp vs raw | 115 | 0.3763 / 0.2943 | +0.0821 | 37/57/21 | 0.015265 | 0.014923 | 0.030529 | 0.029845 | [+0.0113, +0.1506] | [+0.0084, +0.1541] | 0.366 |

### 3.2 Piloto n=10 (58 binding) separado da amostra n=20

No CSV `v7` há 70 casos totais: média global 0,4874/0,4300/0,4111 e 58 binding com **0,4159/0,3466/0,3065** (arredondados 0,416/0,347/0,307). Os 58 *binding* do piloto estão todos contidos nos 115 da rodada final; as notas nos 70 casos compartilhados entre `v7` e `n20_v8` são **exatamente iguais** (0 divergências).

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 58 | 0.4159 / 0.3466 | +0.0693 | 16/37/5 | 0.010622 | 0.009016 | 0.021245 | 0.018032 | [+0.0204, +0.1297] | [+0.0186, +0.1315] | 0.636 |
| mckp vs raw | 58 | 0.4159 / 0.3065 | +0.1094 | 21/24/13 | 0.020906 | 0.020585 | 0.021245 | 0.020585 | [+0.0223, +0.2025] | [+0.0212, +0.2026] | 0.454 |

Conferência independente direto do CSV `benchmark_mckp_ctx2048_v7` (58 binding):

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 58 | 0.4159 / 0.3466 | +0.0693 | 16/37/5 | 0.010622 | 0.009016 | 0.021245 | 0.018032 | [+0.0201, +0.1303] | [+0.0192, +0.1304] | 0.636 |
| mckp vs raw | 58 | 0.4159 / 0.3065 | +0.1094 | 21/24/13 | 0.020906 | 0.020585 | 0.021245 | 0.020585 | [+0.0205, +0.2043] | [+0.0195, +0.2048] | 0.454 |

### 3.3 Os 57 posteriores da ampliação (115 menos os 58 do piloto)

São o pedaço genuinamente novo da ampliação n=10 → n=20, mas **não** são amostra independente do experimento inteiro. A diferença contra uniforme cai de +0,0693 para **+0,0322**, com **p approx = 0,509111** e **p exact = 0,522131**.

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 57 | 0.3361 / 0.3039 | +0.0322 | 16/28/13 | 0.509111 | 0.522131 | 0.528555 | 0.553631 | [-0.0671, +0.1363] | [-0.0760, +0.1462] | 0.140 |
| mckp vs raw | 57 | 0.3361 / 0.2818 | +0.0543 | 16/33/8 | 0.264277 | 0.276815 | 0.528555 | 0.553631 | [-0.0504, +0.1601] | [-0.0590, +0.1700] | 0.260 |

### 3.4 Todos os 140 casos (incluindo os 25 que já cabem) e sensibilidades

Todos os 140:

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 140 | 0.4573 / 0.4155 | +0.0418 | 32/90/18 | 0.052220 | 0.052990 | 0.059004 | 0.058539 | [-0.0050, +0.0915] | [-0.0071, +0.0945] | 0.315 |
| mckp vs raw | 140 | 0.4573 / 0.3971 | +0.0603 | 37/81/22 | 0.029502 | 0.029269 | 0.059004 | 0.058539 | [+0.0014, +0.1202] | [+0.0008, +0.1219] | 0.325 |

Excluindo os 13 casos em que o uniforme mandou contexto vazio (restam 102; a diferença sobe para +0,0598, mas o p sobe levemente para 0,0562 por perda de pares):

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 102 | 0.3922 / 0.3324 | +0.0598 | 28/58/16 | 0.056199 | 0.057382 | 0.056199 | 0.057382 | [-0.0020, +0.1233] | [-0.0052, +0.1285] | 0.330 |
| mckp vs raw | 102 | 0.3922 / 0.2881 | +0.1041 | 35/48/19 | 0.006208 | 0.005679 | 0.012416 | 0.011358 | [+0.0293, +0.1791] | [+0.0271, +0.1824] | 0.428 |

Excluindo casos com falha/erro (`meeting_summarization_5` removido; restam 114):

| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| mckp vs mckp_uniform_control | 114 | 0.3796 / 0.3282 | +0.0514 | 32/65/17 | 0.052284 | 0.053089 | 0.052284 | 0.053089 | [-0.0071, +0.1102] | [-0.0097, +0.1153] | 0.318 |
| mckp vs raw | 114 | 0.3796 / 0.2958 | +0.0838 | 37/57/20 | 0.012783 | 0.012399 | 0.025567 | 0.024797 | [+0.0157, +0.1549] | [+0.0100, +0.1576] | 0.379 |

Análise complementar excluindo falhas apenas nos pares (mesmo conjunto de 114) para MCKP vs uniforme e Raw:

{
  "mckp__vs__mckp_uniform_control": {
    "n_pairs": 114,
    "mean_delta": 0.051433518122791164,
    "p_approx": 0.05228363779790302
  },
  "mckp__vs__raw": {
    "n_pairs": 114,
    "mean_delta": 0.08381599763687375,
    "p_approx": 0.012783311593633712
  }
}

### 3.5 Casos novos e conjunto somado (estado real: ainda não medidos)

- Status de `novos`: **not_measured_sem_csv_de_casos_novos_fornecidos**, n = 0. Passar `--new-csv <caminho>` quando o Mac produzir resultados preencherá `novos` (excluindo por ID `dataset_id` e hash de documento qualquer caso antigo) e `somado_antigos_115_mais_novos` com teste principal sem Holm.
- Nenhum valor de casos novos foi inventado.

## 4. Tokens enviados, falhas e desigualdade do Raw antigo

| Amostra | Estratégia | Score médio | Mediana `cost_compressed_tokens` | Média `cost_compressed_tokens` | Mediana `ollama_prompt_eval_count` | n erros | n estouros/janela |
|---|---|---:|---:|---:|---:|---:|---:|
| antigos_n20_binding_115 | mckp_uniform_control | 0.3254 | 1097 | 956.6 | 1173 | 0 | 0 |
| antigos_n20_binding_115 | mckp | 0.3763 | 1238 | 1232.1 | 1314 | 1 | 1 |
| antigos_n20_binding_115 | raw | 0.2943 | 872 | 882.1 | 941 | 0 | 0 |
| piloto_58_dentro_n20 | mckp_uniform_control | 0.3466 | 1120 | 1045.8 | 1194 | 0 | 0 |
| piloto_58_dentro_n20 | mckp | 0.4159 | 1235 | 1230.0 | 1310 | 1 | 1 |
| piloto_58_dentro_n20 | raw | 0.3065 | 838 | 838.9 | 914 | 0 | 0 |
| posteriores_57_dentro_n20 | mckp_uniform_control | 0.3039 | 1063 | 865.8 | 1146 | 0 | 0 |
| posteriores_57_dentro_n20 | mckp | 0.3361 | 1239 | 1234.1 | 1319 | 0 | 0 |
| posteriores_57_dentro_n20 | raw | 0.2818 | 905 | 925.9 | 972 | 0 | 0 |

- **Raw antigo cortado por caracteres**: em 114 pares comparáveis, recebeu menos tokens de contexto que o MCKP em **112/114** casos, com razão Raw/MCKP mediana de **0.7140** (71,4%). Causa no código: `run_benchmarks.py:125` usa `char_limit = (num_ctx - 500 - 256) * 3` caracteres. Logo `p = 0,015` contra o Raw antigo **não é prova limpa** e não pode ser o claim central.
- **Uniforme com contexto vazio**: **13/115** casos binding. Mesmo sem eles o efeito é +0,0598 e continua não significativo (p approx 0,0562).
- **Falha/estouro de 1 token do MCKP**: `meeting_summarization_5` (`prompt final e reservas excederam a janela: 2049 > 2048 tokens`), nota 0 no CSV; com a correção de margem do pacote novo isso precisa ser declarado.

## 5. 8.192 tokens (origem real e cobertura)

- Fonte real dos números da tese em 8.192: `tests/ollama-local/benchmark_mckp_v6/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` (210 linhas = 70 casos × 3 estratégias, 21 binding).
- Nos 21 binding: uniforme 0,3188 > MCKP 0,2945 > Raw 0,2390. MCKP vs uniforme: p approx = 0,177114, p exact = 0,193726 (não significativo; direção favorável ao uniforme).
- A rodada `benchmark_mckp_ctx8192_n20_v8` está **incompleta**: não tem CSV nem JSON; o log para no 5º exemplo de `longbench` (`[5/20] longbench_4`), na primeira estratégia (`raw`), após ~17–25 s por exemplo. Não existe cobertura n=20 em 8.192.
- Detalhes e inventário completo de CSVs em `ctx-8192` estão em `resultados_8192.md` e na seção `results_8192` de `resultados_2048.json`.

## 6. Como reexecutar

```bash
cd /home/matheus/OpenBot/Shared/mckp-icml
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/reanalisar.py
# Com CSV novo do Mac:
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/reanalisar.py --new-csv /caminho/benchmark_results.csv --out-dir /pasta/saida
```

Arquivos gerados: `resultados_2048.json`, `resultados_comparacoes.csv`, `resultados_2048.md`, `resultados_8192.md`.
