# Análise de 8.192 tokens — cobertura real, incompletos e origem dos números

## 1. `benchmark_mckp_ctx8192_n20_v8` (rodada n=20 pretendida em 8.192)

- CSV presente? **False**; JSON presente? **False**.
- Manifesto planejava: `num_ctx=8192`, `examples_per_benchmark=20`, 7 benchmarks e estratégias raw, mckp, uniform.
- O log terminou após estas linhas:
```text
     [1/20] longbench_0: score 0.48 | 22834ms
WARNING __main__: [ollama/llama3.1:8b-instruct-q8_0] Contexto truncado: 134214 -> 22308 chars (num_ctx=8192)
     [2/20] longbench_1: score 0.00 | 24775ms
WARNING __main__: [ollama/llama3.1:8b-instruct-q8_0] Contexto truncado: 33711 -> 22308 chars (num_ctx=8192)
     [3/20] longbench_2: score 0.40 | 21160ms
WARNING __main__: [ollama/llama3.1:8b-instruct-q8_0] Contexto truncado: 35668 -> 22308 chars (num_ctx=8192)
     [4/20] longbench_3: score 0.08 | 23936ms
     [5/20] longbench_4: score 0.20 | 17709ms
```
- Entradas concluídas registradas no log: `[{'seq': 1, 'of': 20, 'test_case': 'longbench_0', 'score': 0.48}, {'seq': 2, 'of': 20, 'test_case': 'longbench_1', 'score': 0.0}, {'seq': 3, 'of': 20, 'test_case': 'longbench_2', 'score': 0.4}, {'seq': 4, 'of': 20, 'test_case': 'longbench_3', 'score': 0.08}, {'seq': 5, 'of': 20, 'test_case': 'longbench_4', 'score': 0.2}]` (todas da estratégia `raw`; média dessas 5 notas cruas = 0.2320, sem par de MCKP/uniforme — não usar como resultado do benchmark).
- **Conclusão:** INCOMPLETO: interrompido na 1ª estratégia (raw), após 5/20 casos de longbench; não existe benchmark_results.csv nem .json. Nenhuma análise pareada de 8.192 pode ser feita com esta pasta.

## 2. Fonte real da Tabela de 8.192 da tese: `benchmark_mckp_v6` (n=10/benchmark, 21 binding)

CSV: `tests/ollama-local/benchmark_mckp_v6/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` (sha256 `67a81365e3f51b5edb1259713a9075ae82a7e404e526b834b41f1fc6fc573382`).
Binding audit: 21 casos.

| Fatia | Par | n | Média A / B | Δ | V/E/D | p approx | p exact | IC95 pareado | IC95 cluster doc |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| todos 70 | mckp vs mckp_uniform_control | 70 | 0.4940 / 0.5013 | -0.0073 | 4/56/10 | 0.177114 | 0.193726 | [-0.0398, +0.0325] | [-0.0399, +0.0314] |
| todos 70 | mckp vs raw | 70 | 0.4940 / 0.5154 | -0.0214 | 8/50/12 | 0.537156 | 0.570597 | [-0.0921, +0.0505] | [-0.1063, +0.0527] |
| binding 21 | mckp vs mckp_uniform_control | 21 | 0.2945 / 0.3188 | -0.0243 | 4/7/10 | 0.177114 | 0.193726 | [-0.1276, +0.1044] | [-0.1272, +0.1090] |
| binding 21 | mckp vs raw | 21 | 0.2945 / 0.2390 | +0.0555 | 7/7/7 | 0.777511 | 0.807739 | [-0.0951, +0.2318] | [-0.0948, +0.2252] |

Origem real de Results.tex (0,515/0,501/0,494 no agregado; 0,239/0,319/0,295 nos 21 binding). Uniforme supera MCKP nos binding (0,3188 vs 0,2945, p aprox 0,177, IC95 bootstrap cruza 0); sem vantagem do MCKP em 8.192.

## 3. Inventário real de todos os `benchmark_results.csv` em `ctx-8192`

| Pasta relativa | Linhas | Casos distintos | Estratégias base | Tem MCKP+uniform+Raw? | n binding (se houver coluna) |
|---|---:|---:|---|---|---:|
| `tests/ollama-local/benchmark_calibration_ampla/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 740 | 49 | parallel_window_llama3.1-8b-instruct-q8, raw, rig_llama3.1-8b-instruct-q8, rsaw_llama3.1-8b-instruct-q8, sliding_window_llama3.1-8b-instruct-q8 | False | 16 |
| `tests/ollama-local/benchmark_compressor_downstream_v6/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 210 | 70 | cpc_llama3.1-8b-instruct-q8, llmlingua2_llama3.1-8b-instruct-q8, raw | False | 58 |
| `tests/ollama-local/benchmark_matrix_artigo/runs/deepseek-r1-32b/ctx-8192/benchmark_results.csv` | 110 | 22 | parallel_window_deepseek-r1-32b, raw, rig_deepseek-r1-32b, semantic_compression_deepseek-r1-32b, sliding_window_deepseek-r1-32b | False | 11 |
| `tests/ollama-local/benchmark_matrix_artigo/runs/gemma4-26b-mlx/ctx-8192/benchmark_results.csv` | 110 | 22 | parallel_window_gemma4-26b-mlx, raw, rig_gemma4-26b-mlx, semantic_compression_gemma4-26b-mlx, sliding_window_gemma4-26b-mlx | False | 11 |
| `tests/ollama-local/benchmark_matrix_artigo/runs/gpt-oss-20b/ctx-8192/benchmark_results.csv` | 110 | 22 | parallel_window_gpt-oss-20b-ollama, raw, rig_gpt-oss-20b-ollama, semantic_compression_gpt-oss-20b-ollama, sliding_window_gpt-oss-20b-ollama | False | 11 |
| `tests/ollama-local/benchmark_matrix_artigo/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 110 | 22 | parallel_window_llama3.1-8b-instruct-q8, raw, rig_llama3.1-8b-instruct-q8, semantic_compression_llama3.1-8b-instruct-q8, sliding_window_llama3.1-8b-instruct-q8 | False | 11 |
| `tests/ollama-local/benchmark_matrix_artigo/runs/qwen3-30b-a3b/ctx-8192/benchmark_results.csv` | 110 | 22 | parallel_window_qwen3:30b-a3b, raw, rig_qwen3:30b-a3b, semantic_compression_qwen3:30b-a3b, sliding_window_qwen3:30b-a3b | False | 11 |
| `tests/ollama-local/benchmark_matrix_compressores/runs/deepseek-r1-32b/ctx-8192/benchmark_results.csv` | 88 | 22 | cpc_deepseek-r1-32b, llmlingua2_deepseek-r1-32b, llmlingua_deepseek-r1-32b, selective_context_deepseek-r1-32b | False | 11 |
| `tests/ollama-local/benchmark_matrix_compressores/runs/gemma4-26b-mlx/ctx-8192/benchmark_results.csv` | 88 | 22 | cpc_gemma4-26b-mlx, llmlingua2_gemma4-26b-mlx, llmlingua_gemma4-26b-mlx, selective_context_gemma4-26b-mlx | False | 11 |
| `tests/ollama-local/benchmark_matrix_compressores/runs/gpt-oss-20b/ctx-8192/benchmark_results.csv` | 88 | 22 | cpc_gpt-oss-20b-ollama, llmlingua2_gpt-oss-20b-ollama, llmlingua_gpt-oss-20b-ollama, selective_context_gpt-oss-20b-ollama | False | 11 |
| `tests/ollama-local/benchmark_matrix_compressores/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 88 | 22 | cpc_llama3.1-8b-instruct-q8, llmlingua2_llama3.1-8b-instruct-q8, llmlingua_llama3.1-8b-instruct-q8, selective_context_llama3.1-8b-instruct-q8 | False | 11 |
| `tests/ollama-local/benchmark_matrix_compressores/runs/qwen3-30b-a3b/ctx-8192/benchmark_results.csv` | 88 | 22 | cpc_qwen3:30b-a3b, llmlingua2_qwen3:30b-a3b, llmlingua_qwen3:30b-a3b, selective_context_qwen3:30b-a3b | False | 11 |
| `tests/ollama-local/benchmark_mckp_artigo/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 22 | 22 | mckp | False | 5 |
| `tests/ollama-local/benchmark_mckp_smoke_v4/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 3 | 1 | mckp, mckp_uniform_control, raw | True | 1 |
| `tests/ollama-local/benchmark_mckp_smoke_v5/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 21 | 7 | mckp, mckp_uniform_control, raw | True | 2 |
| `tests/ollama-local/benchmark_mckp_v6/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 210 | 70 | mckp, mckp_uniform_control, raw | True | 21 |
| `tests/ollama-local/ollama_benchmark_runs/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv` | 22 | 22 | raw | False | — |

benchmark_mckp_artigo (ctx-8192) tem só 22 linhas e apenas mckp (interrompido); smoke_v4 tem 1 caso e smoke_v5 tem 7 casos; demais CSVs em ctx-8192 são triagem de compressores/estratégias sem as 3 estratégias MCKP/uniforme/raw juntas.
