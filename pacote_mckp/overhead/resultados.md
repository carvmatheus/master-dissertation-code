# Overhead da programação dinâmica (`MCKPSolver.solve`) medido em CPU

Medição real local em 2026-12-29T06:00:02.155085+00:00. Script: `overhead/bench_solver.py`.

## 1. Hardware, escopo e parâmetros

- CPU: Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz (8 threads lógicos); RAM do host: 7.16 GiB.
- Python 3.14.4, NumPy 2.6.0, variáveis `OMP/OPENBLAS/MKL_NUM_THREADS=1`. Commit de referência: `ae5357b8c0abc4eb39e9dc2c409952c04f17553e`.
- **O que é medido**: apenas `solver.solve(options, budget)` (construção das tabelas DP + recorrência O(n·B_t·m²) com distância de família + backtracking). Opções materializadas antes do timer. Sem compressores, tokenizer, embeddings ou LLM.
- **Parâmetros do solver**: `mu=0.1`, `distance='compressor_family'` (mesmos do `mckp/config.json`); m=8 opções (o `option_set` padrão) e 2 configs com m=12 (com opções adaptativas extras).
- **Por que `budget` é ~1.248 e ~7.390**: o orçamento efetivo não é o `budget_tokens=4000` do arquivo, mas a janela (`num_ctx` 2.048 ou 8.192) menos prompt/reservas; nos CSVs reais o `mckp_budget_tokens` medido foi 1.220–1.256 em 2.048 e ~7.367–7.400 em 8.192.
- **Repetições**: 12 por configuração (+ 2 warmups descartados), mediana e IQR (Q75−Q25). Cada configuração rodou em subprocesso Python limpo e sem sobrescrever nada em `repo/`.
- **Pico de RAM**: RSS do processo (em MB, 1 MB = 1024 KiB) medido por `VmHWM` + amostragem de `VmRSS` a cada 1 ms e `ru_maxrss`. Reportamos o pico absoluto do processo Python (incluindo interpretador + NumPy, tipicamente ~30–40 MB de base) e o incremento sobre o RSS após warmup. A coluna `parents (int64, conta)` é a conta teórica das tabelas de backtracking `n × (B_t+1) × m × 8 bytes`, que ficam todas retidas durante o `solve` (as matrizes `D` são sobrepostas e só 2 ficam ativas de uma vez, além de temporários por coluna).

## 2. Resultados medidos

| Configuração | Grupo | n partições | m opções | Orçamento | bucket | B_t = orç/bucket | Exato? | Mediana (ms) | IQR (ms) | min–max (ms) | Pico RSS proc (MB) | Δ RSS vs base (MB) | parents (int64, MB, conta) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| `G2048_n004_bucket1` | 2.048 exato (bucket=1) | 4 | 8 | 1248 | 1 | 1248 | sim | 3.73 | 0.50 | 3.34–4.65 | 38.0 | +0.7 | 0.3 |
| `G2048_n009_bucket1_mediana_particoes` | 2.048 exato (bucket=1) | 9 | 8 | 1248 | 1 | 1248 | sim | 9.03 | 0.67 | 8.66–10.44 | 38.3 | +0.9 | 0.7 |
| `G2048_n032_bucket1` | 2.048 exato (bucket=1) | 32 | 8 | 1248 | 1 | 1248 | sim | 33.81 | 1.29 | 32.25–36.13 | 40.1 | +2.8 | 2.4 |
| `G2048_n064_bucket1` | 2.048 exato (bucket=1) | 64 | 8 | 1248 | 1 | 1248 | sim | 76.73 | 10.65 | 71.03–176.06 | 42.4 | +5.2 | 4.9 |
| `G2048_n128_bucket1` | 2.048 exato (bucket=1) | 128 | 8 | 1248 | 1 | 1248 | sim | 301.18 | 169.21 | 133.00–346.96 | 47.6 | +10.1 | 9.8 |
| `G2048_n256_bucket1` | 2.048 exato (bucket=1) | 256 | 8 | 1248 | 1 | 1248 | sim | 394.34 | 338.78 | 266.88–652.50 | 57.5 | +19.9 | 19.5 |
| `G2048_n384_bucket1_max_audit` | 2.048 exato (bucket=1) | 384 | 8 | 1248 | 1 | 1248 | sim | 740.34 | 538.96 | 395.54–972.23 | 67.6 | +29.6 | 29.3 |
| `G8192_n016_bucket1` | 8.192 exato (bucket=1) | 16 | 8 | 7390 | 1 | 7390 | sim | 81.43 | 10.20 | 78.33–168.92 | 46.9 | +9.6 | 7.2 |
| `G8192_n032_bucket1` | 8.192 exato (bucket=1) | 32 | 8 | 7390 | 1 | 7390 | sim | 228.85 | 191.00 | 155.14–415.34 | 54.1 | +16.8 | 14.4 |
| `G8192_n064_bucket1` | 8.192 exato (bucket=1) | 64 | 8 | 7390 | 1 | 7390 | sim | 349.83 | 368.83 | 332.15–782.48 | 68.5 | +31.3 | 28.9 |
| `G8192_n128_bucket1` | 8.192 exato (bucket=1) | 128 | 8 | 7390 | 1 | 7390 | sim | 1441.26 | 383.82 | 702.39–1524.28 | 97.6 | +60.2 | 57.7 |
| `G8192_n192_bucket1` | 8.192 exato (bucket=1) | 192 | 8 | 7390 | 1 | 7390 | sim | 1704.21 | 721.06 | 1004.87–2250.09 | 126.6 | +89.0 | 86.6 |
| `G8192_n064_bucket8` | 8.192 quantizado (bucket>1) | 64 | 8 | 7390 | 8 | 923 | não (quantizado) | 142.79 | 14.90 | 125.88–164.95 | 41.2 | +3.6 | 3.6 |
| `G8192_n064_bucket16` | 8.192 quantizado (bucket>1) | 64 | 8 | 7390 | 16 | 461 | não (quantizado) | 81.62 | 12.14 | 72.64–102.59 | 39.1 | +1.5 | 1.8 |
| `G8192_n192_bucket16` | 8.192 quantizado (bucket>1) | 192 | 8 | 7390 | 16 | 461 | não (quantizado) | 96.25 | 4.77 | 93.71–105.00 | 43.0 | +5.3 | 5.4 |
| `G8192_n064_bucket64` | 8.192 quantizado (bucket>1) | 64 | 8 | 7390 | 64 | 115 | não (quantizado) | 15.33 | 0.67 | 14.35–16.31 | 37.6 | +0.2 | 0.5 |
| `G2048_n064_bucket1_m12` | 2.048 cardápio ampliado (m=12) | 64 | 12 | 1250 | 1 | 1250 | sim | 256.16 | 86.81 | 111.55–270.02 | 45.3 | +7.9 | 7.3 |
| `G8192_n064_bucket4_m12` | 8.192 m=12 com bucket=4 | 64 | 12 | 7390 | 4 | 1847 | não (quantizado) | 162.01 | 7.65 | 157.52–287.59 | 48.9 | +11.6 | 10.8 |

## 3. Comparação de ordem de grandeza com a latência ponta a ponta

- **Mediana do `solve` na configuração típica de 2.048** (n=9 partições, mediana real do audit; orçamento 1.248; bucket=1 exato): **9.03 ms** (IQR 0.67 ms).
- **Referência externa (medida no Mac, não nesta máquina)**: latência ponta a ponta mediana do MCKP no CSV `n20_v8` = **24138.2 ms** (~24.1 s) por caso; Raw = 4303.2 ms. Essa latência inclui tokenização, compressores (CPC-MiniLM/LLMLingua-2), montagem de prompt e geração do LLM.
- Ordem de grandeza: a DP pura na configuração típica representa cerca de **0.04%** dessa latência de referência (razão entre duas medições em máquinas distintas, apenas para mostrar que a DP não domina o tempo total). Mesmo em casos extremos da grade (n=128–384, B=1.250), a DP fica em dezenas/centenas de ms, enquanto o LLM+compressão leva segundos.
- **Custo real do orçamento 8.192 sem bucket**: como a tabela cresce linearmente em `B_t = budget // bucket`, passar de B≈1.250 para B≈7.390 multiplica tempo e RAM da tabela por ~5,9× (ex.: n=64 sobe de dezenas de ms para centenas de ms). Com `budget_bucket` 8 ou 16, `B_t` cai para ~923/461 e o tempo e a memória voltam a patamares próximos aos de 2.048 — ao custo de quantizar custos (`mckp_exact=0` quando `budget_bucket != 1`, pois arredonda custo para cima e pode subutilizar tokens).

## 4. Reprodutibilidade

```bash
cd /home/matheus/OpenBot/Shared/mckp-icml
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/overhead/bench_solver.py
```
Dados brutos de cada repetição (`times_ms_all_reps`) estão preservados em `resultados.json`.
