#!/usr/bin/env python3
"""Microbenchmark real em CPU da DP MCKPSolver.solve (R8, sem LLM/compressores).

Cada configuração roda em subprocesso isolado para medir pico de RAM limpo por
configuração (VmHWM e ru_maxrss) e tempo somente de solver.solve(options, budget).
A geração das opções ocorre fora do cronômetro. Imprime e salva CSV/JSON com
mediana, IQR (Q75-Q25), min/max e pico de memória.

Uso:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/overhead/bench_solver.py
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import gc
import json
import math
import os
import platform
import resource
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_DEFAULT = HERE.parents[1]

RATIOS_12 = [1.0, 0.7, 0.5, 0.3, 0.7, 0.5, 0.3, 0.0, 0.2, 0.15, 0.1, 0.05]
COMPS_12 = [
    "identity", "cpc_minilm", "cpc_minilm", "cpc_minilm",
    "llmlingua2", "llmlingua2", "llmlingua2", "omission",
    "cpc_minilm", "llmlingua2", "cpc_minilm", "llmlingua2",
]


def read_rss_kb() -> float | None:
    status = Path("/proc/self/status")
    if not status.exists():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1])
    return None


def read_hwm_kb() -> float | None:
    status = Path("/proc/self/status")
    if not status.exists():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmHWM:"):
            return float(line.split()[1])
    return None


def ru_maxrss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux: kB; macOS: bytes
    return val / (1024 * 1024) if sys.platform == "darwin" else val / 1024.0


def make_options(n: int, m: int, budget: int, bucket: int):
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parents[2] / "repo" / "01-context-extension-comparison") if False else os.environ["MCKP_PROJ_DIR"])
    from mckp.models import CompressionOption  # type: ignore

    ratios = RATIOS_12[:m]
    comps = COMPS_12[:m]
    # Escala realista: custo total da identidade supera o orçamento por fator ~1.8
    # (caso típico binding; omissão custo 0 garante viabilidade).
    part_tok = max(1, int(round((budget * 1.8) / n)))
    options = []
    for j in range(n):
        imp = 0.5 + 0.4 * ((j % 7) / 7.0)
        opts = []
        for o in range(m):
            r = ratios[o]
            # Custos já na grade do bucket para respeitar custo inteiro; DP quantiza ceil(cost/bucket).
            tc = 0 if r == 0 else max(1, math.ceil(part_tok * r / bucket) * bucket)
            opts.append(
                CompressionOption(
                    partition_index=j,
                    compressor=comps[o],
                    param=r,
                    text="",
                    token_cost=tc,
                    fidelity=round(0.2 + 0.8 * r, 6),
                    importance=round(imp, 6),
                )
            )
        options.append(opts)
    return options


def run_worker(spec: dict) -> dict:
    sys.path.insert(0, os.environ["MCKP_PROJ_DIR"])
    from mckp.solver import MCKPSolver  # type: ignore

    n, m, budget, bucket = spec["n_partitions"], spec["m_options"], spec["budget_tokens"], spec["budget_bucket"]
    reps = spec["repetitions"]
    warmup = spec["warmup"]

    options = make_options(n, m, budget, bucket)
    solver = MCKPSolver(mu=spec["mu"], distance=spec["distance"], budget_bucket=bucket)

    for _ in range(warmup):
        solver.solve(options, budget)
    gc.collect()

    rss_before = read_rss_kb()
    hwm_before = read_hwm_kb()
    rss_peak = rss_before or 0.0
    stop_flag = threading.Event()

    def monitor():
        nonlocal rss_peak
        while not stop_flag.is_set():
            cur = read_rss_kb()
            if cur is not None and cur > rss_peak:
                rss_peak = cur
            stop_flag.wait(0.001)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()

    times_ms = []
    gc.disable()
    try:
        for _ in range(reps):
            t0 = time.perf_counter()
            sol = solver.solve(options, budget)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert len(sol.chosen) == n, "nº de escolhas diferente de n"
            assert sol.total_cost <= budget, f"custo {sol.total_cost} estourou orçamento {budget}"
            times_ms.append(dt_ms)
    finally:
        gc.enable()
        stop_flag.set()
        mon.join(timeout=1.0)

    rss_after = read_rss_kb()
    hwm_after = read_hwm_kb()
    rss_peak = max([x for x in (rss_peak, rss_after, hwm_after) if x is not None] or [0.0])
    rss_base = rss_before if rss_before is not None else 0.0
    baseline_mb = rss_base / 1024.0
    peak_total_mb = rss_peak / 1024.0
    peak_delta_mb = max(0.0, peak_total_mb - baseline_mb)
    ru_mb = ru_maxrss_mb()

    arr = np.asarray(times_ms, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    # Tabelas `parents` ficam todas em memória até o backtracking (int64, 8 B/célula);
    # D usa 2 matrizes correntes (float64, 8 B/célula) + temporários por coluna.
    b_table = budget // bucket
    analytic_parents_mb = n * (b_table + 1) * m * 8 / (1024.0 * 1024.0)
    peak_process_mb = max(peak_total_mb, ru_mb)

    return {
        **spec,
        "b_table_budget_over_bucket": b_table,
        "exact_dp_bucket_1": bucket == 1,
        "times_ms_all_reps": times_ms,
        "time_ms_median": float(med),
        "time_ms_iqr": float(q75 - q25),
        "time_ms_q25": float(q25),
        "time_ms_q75": float(q75),
        "time_ms_mean": float(arr.mean()),
        "time_ms_std": float(arr.std(ddof=1)),
        "time_ms_min": float(arr.min()),
        "time_ms_max": float(arr.max()),
        "time_ms_p95": float(np.percentile(arr, 95)),
        "rss_baseline_after_warmup_mb": baseline_mb,
        "rss_peak_process_mb": peak_process_mb,
        "rss_incremental_peak_over_baseline_mb": peak_delta_mb,
        "rss_maxrss_ru_mb": ru_mb,
        "memory_method": (
            "VmRSS/VmHWM de /proc/self/status amostrados a 1 ms em thread + ru_maxrss em subprocesso isolado por config"
            if Path("/proc/self/status").exists()
            else "resource.getrusage(RUSAGE_SELF).ru_maxrss (unidades ajustadas por OS) em subprocesso isolado"
        ),
        "analytic_parents_tables_mb_formula": analytic_parents_mb,
        "solution_cost_first_rep_check": int(sol.total_cost),
        "mu": spec["mu"],
        "distance": spec["distance"],
    }


CONFIGS = [
    # id, grupo, n_partitions, budget_tokens, budget_bucket, m_options
    ("G2048_n004_bucket1", "2.048 exato (bucket=1)", 4, 1248, 1, 8),
    ("G2048_n009_bucket1_mediana_particoes", "2.048 exato (bucket=1)", 9, 1248, 1, 8),
    ("G2048_n032_bucket1", "2.048 exato (bucket=1)", 32, 1248, 1, 8),
    ("G2048_n064_bucket1", "2.048 exato (bucket=1)", 64, 1248, 1, 8),
    ("G2048_n128_bucket1", "2.048 exato (bucket=1)", 128, 1248, 1, 8),
    ("G2048_n256_bucket1", "2.048 exato (bucket=1)", 256, 1248, 1, 8),
    ("G2048_n384_bucket1_max_audit", "2.048 exato (bucket=1)", 384, 1248, 1, 8),
    ("G8192_n016_bucket1", "8.192 exato (bucket=1)", 16, 7390, 1, 8),
    ("G8192_n032_bucket1", "8.192 exato (bucket=1)", 32, 7390, 1, 8),
    ("G8192_n064_bucket1", "8.192 exato (bucket=1)", 64, 7390, 1, 8),
    ("G8192_n128_bucket1", "8.192 exato (bucket=1)", 128, 7390, 1, 8),
    ("G8192_n192_bucket1", "8.192 exato (bucket=1)", 192, 7390, 1, 8),
    ("G8192_n064_bucket8", "8.192 quantizado (bucket>1)", 64, 7390, 8, 8),
    ("G8192_n064_bucket16", "8.192 quantizado (bucket>1)", 64, 7390, 16, 8),
    ("G8192_n192_bucket16", "8.192 quantizado (bucket>1)", 192, 7390, 16, 8),
    ("G8192_n064_bucket64", "8.192 quantizado (bucket>1)", 64, 7390, 64, 8),
    ("G2048_n064_bucket1_m12", "2.048 cardápio ampliado (m=12)", 64, 1250, 1, 12),
    ("G8192_n064_bucket4_m12", "8.192 m=12 com bucket=4", 64, 7390, 4, 12),
]


def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def total_ram_gb() -> float:
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    except Exception:
        return float("nan")


def reference_latency_from_csv(repo: Path) -> dict:
    path = repo / "tests/ollama-local/benchmark_mckp_ctx2048_n20_v8/runs/llama3.1-8b-instruct-q8_0/ctx-2048/benchmark_results.csv"
    out = {}
    if path.exists():
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        vals = {}
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["strategy"].startswith("mckp_") and not r["strategy"].startswith("mckp_uniform") and r.get("latency_ms"):
                    vals.setdefault("mckp", []).append(float(r["latency_ms"]))
                elif r["strategy"].startswith("raw") and r.get("latency_ms"):
                    vals.setdefault("raw", []).append(float(r["latency_ms"]))
        for k, v in vals.items():
            out[f"{k}_end_to_end_latency_ms_median_mac_csv"] = float(np.median(v))
    out["provenance"] = (
        "Latência ponta a ponta (compressão + chamada LLM + avaliação) registrada no CSV real "
        "benchmark_mckp_ctx2048_n20_v8, medida originalmente no Mac. NÃO medida nesta máquina "
        "e não inclui a mesma fração de trabalho de solver.solve (que é só a DP)."
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=REPO_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--repetitions", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    proj = repo / "01-context-extension-comparison"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Se chamado como worker (uso interno), executa um único spec via stdin.
    if os.environ.get("MCKP_BENCH_WORKER") == "1":
        spec = json.loads(sys.stdin.read())
        sys.path.insert(0, str(proj))
        os.environ["MCKP_PROJ_DIR"] = str(proj)
        print(json.dumps(run_worker(spec)))
        return 0

    results = []
    t_start = time.perf_counter()
    for cid, group, n, budget, bucket, m in CONFIGS:
        spec = {
            "config_id": cid,
            "group": group,
            "n_partitions": n,
            "m_options": m,
            "budget_tokens": budget,
            "budget_bucket": bucket,
            "mu": 0.1,
            "distance": "compressor_family",
            "repetitions": args.repetitions,
            "warmup": args.warmup,
        }
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MCKP_BENCH_WORKER="1", MCKP_PROJ_DIR=str(proj))
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[v] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve())],
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"worker falhou em {cid}: {proc.stderr[-2000:]}")
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(row)
        print(
            f"{cid}: med={row['time_ms_median']:.2f} ms IQR={row['time_ms_iqr']:.2f} ms "
            f"RSS_pico={row['rss_peak_process_mb']:.1f} MB (+{row['rss_incremental_peak_over_baseline_mb']:.1f} MB)"
        )

    total_elapsed = time.perf_counter() - t_start
    fieldnames = [
        "config_id", "group", "n_partitions", "m_options", "budget_tokens", "budget_bucket",
        "b_table_budget_over_bucket", "exact_dp_bucket_1", "mu", "distance", "repetitions", "warmup",
        "time_ms_median", "time_ms_iqr", "time_ms_q25", "time_ms_q75", "time_ms_mean", "time_ms_std",
        "time_ms_min", "time_ms_max", "time_ms_p95", "rss_baseline_after_warmup_mb",
        "rss_peak_process_mb", "rss_incremental_peak_over_baseline_mb",
        "analytic_parents_tables_mb_formula", "solution_cost_first_rep_check",
    ]
    csv_path = out_dir / "resultados.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    json_doc = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_and_environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": cpu_model_name(),
            "cpu_count_logical": os.cpu_count(),
            "ram_total_gb": round(total_ram_gb(), 2),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "threads_env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "repo_commit": json.loads((repo / "REVISION_INFO.json").read_text())["commit_sha"] if (repo / "REVISION_INFO.json").exists() else None,
            "repo_mckp_solver_path": str(proj / "mckp" / "solver.py"),
        },
        "measurement_scope": (
            "Mede exclusivamente MCKPSolver.solve(options, budget) em CPU (geração/validação das opções fora do timer). "
            "Não chama LLM, não roda compressores, tokenizer ou ImportanceScorer. Subprocesso isolado por configuração."
        ),
        "audit_partitions_source": {
            "file": "repo/tests/ollama-local/benchmark_mckp_ctx2048_n20_v8/.../mckp_audit.jsonl",
            "n_partitions_min_p10_median_p90_max": [1, 3, 9, 58.2, 384],
            "note": "9 é a mediana de partições por chamada MCKP no audit real; 384 é o máximo observado; options por partição tipicamente 8–12.",
        },
        "reference_external_end_to_end_latency": reference_latency_from_csv(repo),
        "total_grid_wall_time_seconds": total_elapsed,
        "results": results,
    }
    json_path = out_dir / "resultados.json"
    json_path.write_text(json.dumps(json_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = out_dir / "resultados.md"
    md_path.write_text(render_md(json_doc), encoding="utf-8")
    print(f"Concluído em {total_elapsed:.1f} s -> {csv_path}, {json_path}, {md_path}")
    return 0


def render_md(doc: dict) -> str:
    hw = doc["hardware_and_environment"]
    lines = [
        "# Overhead da programação dinâmica (`MCKPSolver.solve`) medido em CPU\n",
        f"Medição real local em {doc['generated_at_utc']}. Script: `overhead/bench_solver.py`.\n",
        "## 1. Hardware, escopo e parâmetros\n",
        f"- CPU: {hw['cpu_model']} ({hw['cpu_count_logical']} threads lógicos); RAM do host: {hw['ram_total_gb']} GiB.",
        f"- Python {hw['python_version']}, NumPy {hw['numpy_version']}, variáveis `OMP/OPENBLAS/MKL_NUM_THREADS=1`. Commit de referência: `{hw['repo_commit']}`.",
        "- **O que é medido**: apenas `solver.solve(options, budget)` (construção das tabelas DP + recorrência O(n·B_t·m²) com distância de família + backtracking). Opções materializadas antes do timer. Sem compressores, tokenizer, embeddings ou LLM.",
        f"- **Parâmetros do solver**: `mu=0.1`, `distance='compressor_family'` (mesmos do `mckp/config.json`); m=8 opções (o `option_set` padrão) e 2 configs com m=12 (com opções adaptativas extras).",
        "- **Por que `budget` é ~1.248 e ~7.390**: o orçamento efetivo não é o `budget_tokens=4000` do arquivo, mas a janela (`num_ctx` 2.048 ou 8.192) menos prompt/reservas; nos CSVs reais o `mckp_budget_tokens` medido foi 1.220–1.256 em 2.048 e ~7.367–7.400 em 8.192.",
        f"- **Repetições**: {doc['results'][0]['repetitions']} por configuração (+ {doc['results'][0]['warmup']} warmups descartados), mediana e IQR (Q75−Q25). Cada configuração rodou em subprocesso Python limpo e sem sobrescrever nada em `repo/`.",
        "- **Pico de RAM**: RSS do processo (em MB, 1 MB = 1024 KiB) medido por `VmHWM` + amostragem de `VmRSS` a cada 1 ms e `ru_maxrss`. Reportamos o pico absoluto do processo Python (incluindo interpretador + NumPy, tipicamente ~30–40 MB de base) e o incremento sobre o RSS após warmup. A coluna `parents (int64, conta)` é a conta teórica das tabelas de backtracking `n × (B_t+1) × m × 8 bytes`, que ficam todas retidas durante o `solve` (as matrizes `D` são sobrepostas e só 2 ficam ativas de uma vez, além de temporários por coluna).\n",
        "## 2. Resultados medidos\n",
        "| Configuração | Grupo | n partições | m opções | Orçamento | bucket | B_t = orç/bucket | Exato? | Mediana (ms) | IQR (ms) | min–max (ms) | Pico RSS proc (MB) | Δ RSS vs base (MB) | parents (int64, MB, conta) |\n|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in doc["results"]:
        lines.append(
            f"| `{r['config_id']}` | {r['group']} | {r['n_partitions']} | {r['m_options']} | {r['budget_tokens']} | {r['budget_bucket']} | {r['b_table_budget_over_bucket']} | {'sim' if r['exact_dp_bucket_1'] else 'não (quantizado)'} | {r['time_ms_median']:.2f} | {r['time_ms_iqr']:.2f} | {r['time_ms_min']:.2f}–{r['time_ms_max']:.2f} | {r['rss_peak_process_mb']:.1f} | +{r['rss_incremental_peak_over_baseline_mb']:.1f} | {r['analytic_parents_tables_mb_formula']:.1f} |"
        )
    ref = doc["reference_external_end_to_end_latency"]
    med_mckp_lat = ref.get("mckp_end_to_end_latency_ms_median_mac_csv")
    typ = next(r for r in doc["results"] if r["config_id"] == "G2048_n009_bucket1_mediana_particoes")
    lines += [
        "",
        "## 3. Comparação de ordem de grandeza com a latência ponta a ponta\n",
        f"- **Mediana do `solve` na configuração típica de 2.048** (n=9 partições, mediana real do audit; orçamento 1.248; bucket=1 exato): **{typ['time_ms_median']:.2f} ms** (IQR {typ['time_ms_iqr']:.2f} ms).",
        f"- **Referência externa (medida no Mac, não nesta máquina)**: latência ponta a ponta mediana do MCKP no CSV `n20_v8` = **{med_mckp_lat:.1f} ms** (~{med_mckp_lat/1000:.1f} s) por caso; Raw = {ref.get('raw_end_to_end_latency_ms_median_mac_csv', float('nan')):.1f} ms. Essa latência inclui tokenização, compressores (CPC-MiniLM/LLMLingua-2), montagem de prompt e geração do LLM.",
        f"- Ordem de grandeza: a DP pura na configuração típica representa cerca de **{100 * typ['time_ms_median'] / med_mckp_lat:.2f}%** dessa latência de referência (razão entre duas medições em máquinas distintas, apenas para mostrar que a DP não domina o tempo total). Mesmo em casos extremos da grade (n=128–384, B=1.250), a DP fica em dezenas/centenas de ms, enquanto o LLM+compressão leva segundos.",
        "- **Custo real do orçamento 8.192 sem bucket**: como a tabela cresce linearmente em `B_t = budget // bucket`, passar de B≈1.250 para B≈7.390 multiplica tempo e RAM da tabela por ~5,9× (ex.: n=64 sobe de dezenas de ms para centenas de ms). Com `budget_bucket` 8 ou 16, `B_t` cai para ~923/461 e o tempo e a memória voltam a patamares próximos aos de 2.048 — ao custo de quantizar custos (`mckp_exact=0` quando `budget_bucket != 1`, pois arredonda custo para cima e pode subutilizar tokens).",
        "",
        "## 4. Reprodutibilidade\n",
        "```bash",
        "cd /home/matheus/OpenBot/Shared/mckp-icml",
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/overhead/bench_solver.py",
        "```",
        "Dados brutos de cada repetição (`times_ms_all_reps`) estão preservados em `resultados.json`.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
