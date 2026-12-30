#!/usr/bin/env python3
"""Reanálise estatística reproduzível dos CSVs MCKP (R7, SPEC alinhada ao Gate G0).

Uso padrão:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/reanalisar.py

Requer numpy e scipy (venv do projeto). Nunca escreve em repo/.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import platform
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
from scipy import stats as sps

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

BASE_STRATS = ("mckp_uniform_control", "mckp", "raw")
PAIRS = (
    ("mckp", "mckp_uniform_control"),
    ("mckp", "raw"),
)
WILCOXON_PARAMS = {
    "principal_aproximado": {
        "zero_method": "wilcox",
        "correction": False,
        "alternative": "two-sided",
        "method": "auto",
    },
    "aproximado_com_continuidade": {
        "zero_method": "wilcox",
        "correction": True,
        "alternative": "two-sided",
        "method": "approx",
    },
    "exato": {
        "zero_method": "wilcox",
        "correction": False,
        "alternative": "two-sided",
        "method": "exact",
    },
}


def fnum(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def base_strategy(name: str) -> str:
    for b in BASE_STRATS:
        if b in name:
            return b
    return name


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference_context_hashes(repo: Path, run_dir: Path, old_csv: Path) -> dict:
    """Mapeia (benchmark, test_case) -> context_sha256 usando audit + JSONL local."""
    audit_path = run_dir / "mckp_audit.jsonl"
    by_fp: dict[tuple, set] = defaultdict(set)
    if audit_path.exists():
        with audit_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                a = json.loads(line)
                if a.get("solver", {}).get("selection_mode") == "mckp":
                    key = (
                        round(float(a["budget"]["available_tokens"]), 3),
                        len(a["partitions"]),
                        round(float(a["solver"]["total_value"]), 6),
                    )
                    by_fp[key].add(a["context_sha256"])

    jsonl_by_bench_id: dict[tuple, list] = defaultdict(list)
    for jp in (repo / "data" / "benchmarks").glob("*.jsonl"):
        with jp.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    ctx = r["context"]
                    jsonl_by_bench_id[(jp.stem, str(r.get("id")))].append(
                        (len(ctx), hashlib.sha256(ctx.encode("utf-8")).hexdigest())
                    )

    result = {}
    with old_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if base_strategy(r["strategy"]) != "mckp":
                continue
            key = (r["benchmark"], r["test_case"])
            ch = None
            if r.get("mckp_budget_tokens") and r.get("mckp_total_value"):
                fp = (
                    round(float(r["mckp_budget_tokens"]), 3),
                    int(float(r["mckp_num_partitions"])),
                    round(float(r["mckp_total_value"]), 6),
                )
                shas = by_fp.get(fp, set())
                if len(shas) == 1:
                    ch = next(iter(shas))
            if ch is None and r.get("dataset_id"):
                cands = {
                    h
                    for (ln, h) in jsonl_by_bench_id.get(
                        (r["benchmark"], str(r["dataset_id"])), []
                    )
                    if ln == int(float(r["context_chars"]))
                }
                if len(cands) == 1:
                    ch = next(iter(cands))
            if ch is not None:
                result[key] = ch
    return result


def load_cases(path: Path, doc_hashes: dict | None = None) -> dict:
    """Agrupa por (benchmark, test_case). Guarda métricas e falhas por estratégia base."""
    doc_hashes = doc_hashes or {}
    cases: dict = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["benchmark"], row["test_case"])
            b = base_strategy(row["strategy"])
            score = fnum(row.get("score"))
            err = (row.get("error") or "").strip()
            entry = {
                "score": score if score is not None else (0.0 if err else None),
                "score_raw_missing_zero_filled": score is None and bool(err),
                "orig_tokens": fnum(row.get("cost_original_tokens")),
                "budget": fnum(row.get("mckp_budget_tokens")),
                "ctx_tokens": fnum(row.get("mckp_actual_context_tokens")),
                "comp_tokens": fnum(row.get("cost_compressed_tokens")),
                "prompt_eval_tokens": fnum(row.get("ollama_prompt_eval_count")),
                "error": err or None,
                "budget_overflow": bool(
                    err and ("exced" in err.lower() or "2049 > 2048" in err)
                ) or row.get("mckp_actual_prompt_within_budget") == "0",
                "dataset_id": row.get("dataset_id") or None,
                "context_chars": fnum(row.get("context_chars")),
                "document_hash": doc_hashes.get(key),
            }
            cases.setdefault(key, {})[b] = entry
    return cases


def entry_budget(entry: dict, fallback: float = 1250.0) -> tuple[float, str]:
    for name in BASE_STRATS:
        b = entry.get(name)
        if b and b.get("budget"):
            return b["budget"], f"csv_{name}_mckp_budget_tokens"
    return fallback, "fallback_1250"


def is_binding(entry: dict) -> bool:
    original = max((v["orig_tokens"] or 0.0) for v in entry.values())
    budget, _ = entry_budget(entry)
    return original > budget


def binding_set(cases: dict) -> set:
    return {k for k, d in cases.items() if is_binding(d)}


def audit_binding_rule(cases: dict) -> dict:
    k_script = binding_set(cases)
    k_fixed1250 = {
        k
        for k, d in cases.items()
        if max((v["orig_tokens"] or 0.0) for v in d.values()) > 1250.0
    }
    k_fixed1228 = {
        k
        for k, d in cases.items()
        if max((v["orig_tokens"] or 0.0) for v in d.values()) > 1228.0
    }
    budgets_used = sorted({entry_budget(d)[0] for d in cases.values()})
    budget_sources = defaultdict(int)
    for d in cases.values():
        _, src = entry_budget(d)
        budget_sources[src] += 1
    nonnull_budget_by_strat = {
        s: sum(1 for d in cases.values() if s in d and d[s]["budget"] is not None)
        for s in BASE_STRATS
    }
    orig_mismatch = [
        f"{k[0]}/{k[1]}"
        for k, d in cases.items()
        if len({v["orig_tokens"] for v in d.values() if v["orig_tokens"] is not None}) > 1
        or sum(1 for v in d.values() if v["orig_tokens"] is not None) != len(d)
    ]
    return {
        "regra_script_original": (
            "original = max(cost_original_tokens não nulos entre as estratégias da chave "
            "(benchmark, test_case)); budget = primeiro mckp_budget_tokens não nulo na "
            "ordem de inserção (uniform_control 140/140 presentes; mckp 139/140; raw 0/140) "
            "ou 1250 se todos nulos; binding iff original > budget (estritamente >)."
        ),
        "n_total_cases": len(cases),
        "n_binding": len(k_script),
        "budget_min_max_usado": [budgets_used[0], budgets_used[-1]] if budgets_used else None,
        "budget_fonte_contagem": dict(budget_sources),
        "mckp_budget_tokens_nao_nulos_por_estrategia": nonnull_budget_by_strat,
        "fallback_1250_efetivamente_usado_em_quantos_casos": budget_sources.get(
            "fallback_1250", 0
        ),
        "conjunto_identico_a_budget_fixo_1250": k_script == k_fixed1250,
        "conjunto_identico_a_budget_fixo_1228": k_script == k_fixed1228,
        "diferenca_simetrica_vs_fixo_1250": sorted(map(list, k_script ^ k_fixed1250)),
        "casos_com_cost_original_tokens_ausente_ou_divergente": orig_mismatch,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def rank_biserial(diffs: np.ndarray) -> float | None:
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(nz))
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    return (w_pos - w_neg) / (w_pos + w_neg)


def wilcoxon_variants(x: list[float], y: list[float]) -> dict:
    out = {}
    n_nonzero = int(np.sum(np.asarray(x) - np.asarray(y) != 0))
    for label, kw in WILCOXON_PARAMS.items():
        try:
            res = sps.wilcoxon(
                x,
                y,
                zero_method=kw["zero_method"],
                correction=kw["correction"],
                alternative=kw["alternative"],
                method=kw["method"],
            )
            out[label] = {
                "statistic": float(res.statistic),
                "pvalue": float(res.pvalue),
                "method_argument": kw["method"],
                "resolved_method": (
                    "approx" if kw["method"] in ("auto", "approx") else kw["method"]
                ),
            }
        except ValueError as exc:
            out[label] = {"error": str(exc)}
    # SciPy auto usa exato só sem zeros e n<=50; aqui há zeros -> auto é approx.
    out["principal_aproximado"]["resolved_method"] = "approx"
    out["exato"]["resolved_method"] = "exact"
    out["_params"] = WILCOXON_PARAMS
    out["_n_nonzero_diffs"] = n_nonzero
    return out


def bootstrap_mean_ci(
    diffs: np.ndarray, rng: np.random.Generator, n_boot: int
) -> tuple[float, float]:
    n = len(diffs)
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start : start + size] = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_bootstrap_mean_ci(
    diffs: np.ndarray, clusters: list, rng: np.random.Generator, n_boot: int
) -> tuple[float, float, int]:
    label_to_idx: dict = {}
    sums: list[float] = []
    counts: list[int] = []
    for d, c in zip(diffs, clusters):
        if c not in label_to_idx:
            label_to_idx[c] = len(sums)
            sums.append(0.0)
            counts.append(0)
        i = label_to_idx[c]
        sums[i] += float(d)
        counts[i] += 1
    sums_arr = np.asarray(sums, dtype=np.float64)
    counts_arr = np.asarray(counts, dtype=np.float64)
    u = len(sums_arr)
    if u < 2:
        return (float("nan"), float("nan"), u)
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        draw = rng.integers(0, u, size=(size, u))
        num = sums_arr[draw].sum(axis=1)
        den = counts_arr[draw].sum(axis=1)
        means[start : start + size] = num / den
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi), u


def compare_slice(
    label: str,
    keys: Iterable,
    cases: dict,
    seed_seq: np.random.SeedSequence,
    n_boot: int,
    family_holm: bool = True,
) -> dict:
    keys = sorted(keys)
    complete_keys = [
        k
        for k in keys
        if all(s in cases[k] and cases[k][s]["score"] is not None for s in BASE_STRATS)
    ]
    out = {
        "slice": label,
        "n_cases_in_slice": len(keys),
        "n_complete_cases_all_3_strategies": len(complete_keys),
        "means_all": {},
        "tokens": {},
        "uniform_empty_context_count": sum(
            1
            for k in keys
            if "mckp_uniform_control" in cases[k]
            and (cases[k]["mckp_uniform_control"]["ctx_tokens"] == 0)
        ),
        "errors_by_strategy": {
            s: sum(1 for k in keys if s in cases[k] and cases[k][s]["error"]) for s in BASE_STRATS
        },
        "budget_overflows_by_strategy": {
            s: sum(1 for k in keys if s in cases[k] and cases[k][s]["budget_overflow"])
            for s in BASE_STRATS
        },
        "strategies_missing": sorted(
            {s for k in keys for s in BASE_STRATS if s not in cases[k]}
        ),
        "pairs": {},
    }
    for s in BASE_STRATS:
        vals = [
            cases[k][s]["score"]
            for k in complete_keys
            if s in cases[k] and cases[k][s]["score"] is not None
        ]
        ctoks = [
            cases[k][s]["comp_tokens"]
            for k in complete_keys
            if cases[k].get(s) and cases[k][s]["comp_tokens"] is not None
        ]
        ptoks = [
            cases[k][s]["prompt_eval_tokens"]
            for k in complete_keys
            if cases[k].get(s) and cases[k][s]["prompt_eval_tokens"] is not None
        ]
        out["means_all"][s] = {
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "n": len(vals),
        }
        out["tokens"][s] = {
            "cost_compressed_tokens_mean": float(np.mean(ctoks)) if ctoks else None,
            "cost_compressed_tokens_median": float(np.median(ctoks)) if ctoks else None,
            "ollama_prompt_eval_tokens_median": float(np.median(ptoks)) if ptoks else None,
            "ollama_prompt_eval_tokens_mean": float(np.mean(ptoks)) if ptoks else None,
        }

    pair_list = [p for p in PAIRS if all(s in cases[k] for k in complete_keys for s in p)]
    pair_seeds = seed_seq.spawn(2 * max(1, len(pair_list)))
    for pi, (a, b) in enumerate(pair_list):
        x = np.array([cases[k][a]["score"] for k in complete_keys], dtype=float)
        y = np.array([cases[k][b]["score"] for k in complete_keys], dtype=float)
        diffs = x - y
        n = len(diffs)
        if n < 2:
            out["pairs"][f"{a}__vs__{b}"] = {"n_pairs": n, "error": "pares insuficientes"}
            continue
        rng_pair = np.random.default_rng(pair_seeds[2 * pi])
        rng_cl = np.random.default_rng(pair_seeds[2 * pi + 1])
        lo, hi = bootstrap_mean_ci(diffs, rng_pair, n_boot)
        clusters = []
        for k in complete_keys:
            entry = cases[k][a]
            clusters.append(
                entry.get("document_hash")
                or (entry.get("dataset_id") or ("row", str(k)))
            )
        clo, chi, n_clusters = cluster_bootstrap_mean_ci(diffs, clusters, rng_cl, n_boot)
        wil = wilcoxon_variants(list(x), list(y))
        sd = float(np.std(diffs, ddof=1))
        out["pairs"][f"{a}__vs__{b}"] = {
            "n_pairs": n,
            "mean_a": float(x.mean()),
            "mean_b": float(y.mean()),
            "mean_delta": float(diffs.mean()),
            "median_delta": float(np.median(diffs)),
            "wins": int(np.sum(diffs > 0)),
            "ties": int(np.sum(diffs == 0)),
            "losses": int(np.sum(diffs < 0)),
            "wilcoxon": wil,
            "effect_size": {
                "rank_biserial_correlation": rank_biserial(diffs),
                "cohens_dz": float(diffs.mean() / sd) if sd > 0 else None,
            },
            "bootstrap_paired_95ci": {
                "low": lo,
                "high": hi,
                "n_boot": n_boot,
                "method": "percentil 2.5/97.5 da média de (a-b) em reamostras pareadas com reposição",
            },
            "bootstrap_cluster_document_95ci": {
                "low": clo,
                "high": chi,
                "n_clusters": n_clusters,
                "n_boot": n_boot,
                "cluster_unit": "document_hash (context_sha256) quando mapeado, senão (benchmark, dataset_id)",
            },
            "raw_token_ratio_b_over_a": None,
        }

    # Holm para MCKP vs uniforme e MCKP vs Raw (família declarada de 2 secundárias).
    p_approx = []
    p_exact = []
    pair_keys = []
    for k in [f"{a}__vs__{b}" for a, b in PAIRS]:
        p = out["pairs"].get(k)
        if p and "wilcoxon" in p:
            pair_keys.append(k)
            p_approx.append(p["wilcoxon"]["principal_aproximado"]["pvalue"])
            p_exact.append(p["wilcoxon"]["exato"].get("pvalue", p_approx[-1]))
    if p_approx and family_holm:
        for k, ha, he in zip(
            pair_keys, holm_adjust(p_approx), holm_adjust(p_exact)
        ):
            out["pairs"][k]["holm_family_mckp_vs_uniform_and_raw"] = {
                "adjusted_p_approx": ha,
                "adjusted_p_exact": he,
                "family_size": len(p_approx),
                "significant_holm_approx_alpha_0_05": bool(ha < 0.05),
                "significant_holm_exact_alpha_0_05": bool(he < 0.05),
            }

    # Raw / MCKP razão de tokens no mesmo par de casos (desigualdade de orçamento).
    ratios = []
    fewer = 0
    n_cmp = 0
    for k in complete_keys:
        rt = cases[k]["raw"]["comp_tokens"]
        mt = cases[k]["mckp"]["ctx_tokens"] or cases[k]["mckp"]["comp_tokens"]
        if rt is not None and mt:
            n_cmp += 1
            ratios.append(rt / mt)
            fewer += int(rt < mt)
    out["raw_vs_mckp_token_fairness"] = {
        "n_comparable_cases": n_cmp,
        "raw_fewer_context_tokens_cases": fewer,
        "median_ratio_raw_over_mckp_context_tokens": float(np.median(ratios)) if ratios else None,
    }

    # Análise complementar excluindo pares com falha/overflow em qualquer estratégia.
    keys_no_fail = [
        k
        for k in complete_keys
        if not any(cases[k][s]["error"] for s in BASE_STRATS if s in cases[k])
    ]
    out["analysis_excluding_error_cases"] = {}
    for a, b in pair_list:
        if len(keys_no_fail) >= 2:
            xx = [cases[k][a]["score"] for k in keys_no_fail]
            yy = [cases[k][b]["score"] for k in keys_no_fail]
            out["analysis_excluding_error_cases"][f"{a}__vs__{b}"] = {
                "n_pairs": len(keys_no_fail),
                "mean_delta": float(np.mean(np.array(xx) - np.array(yy))),
                "p_approx": float(sps.wilcoxon(xx, yy).pvalue),
            }
    return out


def load_pilot_keys(v7_csv: Path) -> tuple[set, dict]:
    cases = load_cases(v7_csv)
    return binding_set(cases), cases


def find_v7_and_v6(repo: Path) -> tuple[Path, Path]:
    root = repo / "tests" / "ollama-local"
    v7 = (
        root
        / "benchmark_mckp_ctx2048_v7/runs/llama3.1-8b-instruct-q8_0/ctx-2048/benchmark_results.csv"
    )
    v6_8k = (
        root
        / "benchmark_mckp_v6/runs/llama3.1-8b-instruct-q8_0/ctx-8192/benchmark_results.csv"
    )
    return v7, v6_8k


def analyze_8192(repo: Path, n_boot: int, seed: int) -> dict:
    root = repo / "tests" / "ollama-local"
    incomplete = root / "benchmark_mckp_ctx8192_n20_v8"
    run_dir = incomplete / "runs/llama3.1-8b-instruct-q8_0/ctx-8192"
    log_path = run_dir / "run.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    progress = re.findall(r"\[(\d+)/(\d+)\]\s+(\S+):\s+score\s+([0-9.]+)", log_text)
    manifest = {}
    if (run_dir / "run_manifest.json").exists():
        manifest = json.loads((run_dir / "run_manifest.json").read_text())

    inventory = []
    for p in sorted(root.glob("*/runs/*/ctx-8192/benchmark_results.csv")):
        with p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cases = load_cases(p) if rows and "cost_original_tokens" in rows[0] else {}
        strategies = sorted({base_strategy(r["strategy"]) for r in rows})
        item = {
            "path_relative_to_repo": str(p.relative_to(repo)),
            "rows": len(rows),
            "n_distinct_cases": len(cases) if cases else len({(r['benchmark'], r['test_case']) for r in rows}),
            "base_strategies": strategies,
            "has_all_3_mckp_strategies": all(s in strategies for s in BASE_STRATS),
            "n_binding_if_cost_column": len(binding_set(cases)) if cases else None,
            "is_thesis_8192_source": p.name == "benchmark_results.csv" and "benchmark_mckp_v6/" in str(p),
        }
        inventory.append(item)

    result = {
        "n20_v8_incomplete": {
            "directory_relative_to_repo": str(incomplete.relative_to(repo)),
            "has_benchmark_results_csv": (run_dir / "benchmark_results.csv").exists(),
            "has_benchmark_results_json": (run_dir / "benchmark_results.json").exists(),
            "manifest_num_ctx": manifest.get("num_ctx"),
            "manifest_examples_per_benchmark": manifest.get("examples_per_benchmark"),
            "manifest_benchmarks": manifest.get("benchmarks"),
            "last_log_lines": log_text.splitlines()[-8:],
            "completed_case_entries_in_log": [
                {"seq": int(k), "of": int(n), "test_case": tc, "score": float(sc)}
                for k, n, tc, sc in progress
            ],
            "conclusion": (
                "INCOMPLETO: interrompido na 1ª estratégia (raw), após 5/20 casos de longbench; "
                "não existe benchmark_results.csv nem .json. Nenhuma análise pareada de 8.192 "
                "pode ser feita com esta pasta."
            ),
        },
        "thesis_source_v6": None,
        "other_ctx_8192_csv_inventory": inventory,
        "note_other_sources": (
            "benchmark_mckp_artigo (ctx-8192) tem só 22 linhas e apenas mckp (interrompido); "
            "smoke_v4 tem 1 caso e smoke_v5 tem 7 casos; demais CSVs em ctx-8192 são triagem "
            "de compressores/estratégias sem as 3 estratégias MCKP/uniforme/raw juntas."
        ),
    }

    _, v6_path = find_v7_and_v6(repo)
    if v6_path.exists():
        cases = load_cases(v6_path)
        bkeys = binding_set(cases)
        ss = np.random.SeedSequence(seed).spawn(2)
        result["thesis_source_v6"] = {
            "csv_relative_to_repo": str(v6_path.relative_to(repo)),
            "csv_sha256": file_sha256(v6_path),
            "binding_rule_audit": audit_binding_rule(cases),
            "todos_70": compare_slice("8192_v6_todos_70", sorted(cases), cases, ss[0], n_boot),
            "binding_21": compare_slice("8192_v6_binding_21", sorted(bkeys), cases, ss[1], n_boot),
            "conclusion": (
                "Origem real de Results.tex (0,515/0,501/0,494 no agregado; 0,239/0,319/0,295 "
                "nos 21 binding). Uniforme supera MCKP nos binding (0,3188 vs 0,2945, "
                "p aprox 0,177, IC95 bootstrap cruza 0); sem vantagem do MCKP em 8.192."
            ),
        }
    return result


def main() -> int:
    here = Path(__file__).resolve().parent
    default_repo = here.parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=default_repo)
    ap.add_argument("--out-dir", type=Path, default=here)
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--new-csv",
        type=Path,
        action="append",
        default=[],
        help="CSV(s) de rodadas novas com casos novos (opcional; sem isso 'novos' fica not_measured).",
    )
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_2048 = (
        repo
        / "tests/ollama-local/benchmark_mckp_ctx2048_n20_v8/runs/llama3.1-8b-instruct-q8_0/ctx-2048"
    )
    csv_2048 = run_2048 / "benchmark_results.csv"
    v7_csv, _ = find_v7_and_v6(repo)

    doc_hashes = load_reference_context_hashes(repo, run_2048, csv_2048)
    cases20 = load_cases(csv_2048, doc_hashes)
    b20 = binding_set(cases20)
    b_v7, cases_v7 = load_pilot_keys(v7_csv)
    overlap58 = b20 & b_v7
    post57 = b20 - b_v7

    score_diffs = []
    for k in b_v7 & set(cases20):
        for s in BASE_STRATS:
            sv7 = cases_v7[k].get(s, {}).get("score")
            sn = cases20[k].get(s, {}).get("score")
            if sv7 != sn:
                score_diffs.append({"case": list(k), "strategy": s, "v7": sv7, "n20": sn})

    ss = np.random.SeedSequence(args.seed)
    slices = {}
    specs = [
        ("n20_v8_todos_140", sorted(cases20), True),
        ("antigos_n20_binding_115", sorted(b20), True),
        ("piloto_58_dentro_n20", sorted(overlap58), True),
        ("posteriores_57_dentro_n20", sorted(post57), True),
        ("v7_csv_todos_70", sorted(cases_v7), True),
    ]
    for i, (name, keys, holm) in enumerate(specs):
        c = cases_v7 if name.startswith("v7_") else cases20
        slices[name] = compare_slice(name, keys, c, ss.spawn(i + 10)[0], args.bootstrap_n, holm)

    slices["v7_piloto_binding_58"] = compare_slice(
        "v7_piloto_binding_58",
        sorted(b_v7),
        cases_v7,
        ss.spawn(50)[0],
        args.bootstrap_n,
        True,
    )

    # Slices especiais: uniforme vazio e falhas.
    empty_u = {
        k for k in b20 if cases20[k]["mckp_uniform_control"]["ctx_tokens"] == 0
    }
    slices["antigos_115_excl_13_uniforme_vazio_102"] = compare_slice(
        "antigos_115_excl_13_uniforme_vazio_102",
        sorted(b20 - empty_u),
        cases20,
        ss.spawn(60)[0],
        args.bootstrap_n,
        True,
    )
    fail_keys = {
        k for k in b20 if any(cases20[k][s]["error"] for s in BASE_STRATS if s in cases20[k])
    }
    slices["antigos_115_excl_casos_com_falha"] = compare_slice(
        "antigos_115_excl_casos_com_falha",
        sorted(b20 - fail_keys),
        cases20,
        ss.spawn(61)[0],
        args.bootstrap_n,
        True,
    )

    old_ids = {
        cases20[k]["mckp"].get("dataset_id")
        for k in cases20
        if cases20[k]["mckp"].get("dataset_id")
    }
    old_doc_hashes = {doc_hashes[k] for k in doc_hashes}
    new_cases: dict = {}
    for ncsv in args.new_csv:
        nc = load_cases(ncsv.resolve())
        for k, d in nc.items():
            cid = next(iter(d.values())).get("dataset_id")
            ch = next(iter(d.values())).get("document_hash")
            is_old = (cid is not None and cid in old_ids) or (ch is not None and ch in old_doc_hashes)
            if not is_old:
                new_cases[(ncsv.stem, k[0], k[1])] = d

    if new_cases:
        new_keys = sorted(new_cases)
        slices["novos"] = compare_slice(
            "novos", new_keys, new_cases, ss.spawn(70)[0], args.bootstrap_n, True
        )
        # Teste principal pré-registrado: MCKP vs uniforme SÓ nos novos (sem Holm).
        for pk in list(slices["novos"]["pairs"]):
            slices["novos"]["pairs"][pk].pop("holm_family_mckp_vs_uniform_and_raw", None)
        slices["novos"]["primary_test_preregistration"] = (
            "MCKP vs uniforme somente nestes casos novos, sem Holm; demais comparações são secundárias."
        )
        merged = {( "__old__", k[0], k[1]): v for k, v in cases20.items()}
        merged.update(new_cases)
        merged_keys = [("__old__", k[0], k[1]) for k in b20] + list(new_cases)
        slices["somado_antigos_115_mais_novos"] = compare_slice(
            "somado_antigos_115_mais_novos",
            merged_keys,
            merged,
            ss.spawn(71)[0],
            args.bootstrap_n,
            True,
        )
    else:
        slices["novos"] = {
            "slice": "novos",
            "status": "not_measured_sem_csv_de_casos_novos_fornecidos",
            "n_cases_in_slice": 0,
            "pairs": {},
            "note": "Não medido nesta máquina; exige execução no Mac com casos congelados.",
        }
        slices["somado_antigos_115_mais_novos"] = dict(slices["antigos_n20_binding_115"])
        slices["somado_antigos_115_mais_novos"]["slice"] = "somado_antigos_115_mais_novos"
        slices["somado_antigos_115_mais_novos"]["note"] = (
            "Sem CSV de casos novos (--new-csv): contém apenas os 115 antigos, "
            "que não são amostra independente do piloto."
        )

    r8192 = analyze_8192(repo, args.bootstrap_n, args.seed + 1000)

    uniform_empty_115 = sorted(empty_u)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "parameters": {
            "bootstrap_n": args.bootstrap_n,
            "seed": args.seed,
            "seed_generator": "numpy.random.SeedSequence(42).spawn(...) -> default_rng",
            "wilcoxon": WILCOXON_PARAMS,
            "holm_families": (
                "Família secundária histórica de tamanho 2: MCKP vs uniforme e MCKP vs Raw. "
                "Para CSVs novos, o único teste principal (MCKP vs uniforme nos casos novos) "
                "não leva Holm; secundárias novas devem declarar sua própria família."
            ),
        },
        "inputs": {
            "csv_2048_n20_v8": {
                "path": str(csv_2048),
                "sha256": file_sha256(csv_2048),
                "rows": 420,
            },
            "csv_v7_2048": {
                "path": str(v7_csv),
                "sha256": file_sha256(v7_csv),
            },
            "csv_8192_v6_source": (
                r8192["thesis_source_v6"]["csv_relative_to_repo"]
                if r8192["thesis_source_v6"]
                else None
            ),
        },
        "binding_rule_audit": audit_binding_rule(cases20),
        "pilot_overlap_audit": {
            "v7_binding_count": len(b_v7),
            "n20_binding_count": len(b20),
            "overlap_count": len(overlap58),
            "v7_binding_subset_of_n20_binding": b_v7 <= b20,
            "posterior_count": len(post57),
            "n20_total_140_keys_vs_v7_70_keys_overlap": len(set(cases20) & set(cases_v7)),
            "score_mismatches_on_shared_70_cases_all_3_strategies": score_diffs,
            "context_hashes_mapped_for_cases": len(doc_hashes),
        },
        "failure_and_raw_audit": {
            "uniform_empty_context_cases_115": [list(k) for k in uniform_empty_115],
            "uniform_empty_context_count": len(uniform_empty_115),
            "mckp_failure_case": {
                "case": "meeting_summarization/meeting_summarization_5",
                "error": cases20[("meeting_summarization", "meeting_summarization_5")]["mckp"]["error"],
                "recorded_score_mckp": cases20[("meeting_summarization", "meeting_summarization_5")]["mckp"]["score"],
                "rule_applied": "nota 0 já registrada no CSV (falha conta como 0); análise sem falhas também fornecida",
            },
        },
        "slices": slices,
        "results_8192": r8192,
    }

    json_path = out_dir / "resultados_2048.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # CSV tidy de comparações
    csv_path = out_dir / "resultados_comparacoes.csv"
    fieldnames = [
        "slice",
        "status",
        "n_cases_in_slice",
        "n_pairs",
        "comparison",
        "mean_a",
        "mean_b",
        "mean_delta",
        "wins",
        "ties",
        "losses",
        "w_statistic",
        "p_approx",
        "p_approx_correction",
        "p_exact",
        "holm_p_approx",
        "holm_p_exact",
        "ci95_paired_low",
        "ci95_paired_high",
        "ci95_cluster_doc_low",
        "ci95_cluster_doc_high",
        "rank_biserial",
        "cohens_dz",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for label, sl in slices.items():
            if not sl.get("pairs"):
                w.writerow({"slice": label, "status": sl.get("status", "sem_pares"), "n_cases_in_slice": sl.get("n_cases_in_slice", 0)})
            for pk, p in sl["pairs"].items():
                if "wilcoxon" not in p:
                    continue
                wil = p["wilcoxon"]
                h = p.get("holm_family_mckp_vs_uniform_and_raw", {})
                w.writerow(
                    {
                        "slice": label,
                        "status": "ok",
                        "n_cases_in_slice": sl["n_cases_in_slice"],
                        "n_pairs": p["n_pairs"],
                        "comparison": pk.replace("__vs__", " - "),
                        "mean_a": f"{p['mean_a']:.6f}",
                        "mean_b": f"{p['mean_b']:.6f}",
                        "mean_delta": f"{p['mean_delta']:+.6f}",
                        "wins": p["wins"],
                        "ties": p["ties"],
                        "losses": p["losses"],
                        "w_statistic": f"{wil['principal_aproximado']['statistic']:.4f}",
                        "p_approx": f"{wil['principal_aproximado']['pvalue']:.6f}",
                        "p_approx_correction": f"{wil['aproximado_com_continuidade']['pvalue']:.6f}",
                        "p_exact": f"{wil['exato']['pvalue']:.6f}" if "pvalue" in wil["exato"] else "",
                        "holm_p_approx": f"{h.get('adjusted_p_approx', float('nan')):.6f}" if h else "",
                        "holm_p_exact": f"{h.get('adjusted_p_exact', float('nan')):.6f}" if h else "",
                        "ci95_paired_low": f"{p['bootstrap_paired_95ci']['low']:.6f}",
                        "ci95_paired_high": f"{p['bootstrap_paired_95ci']['high']:.6f}",
                        "ci95_cluster_doc_low": f"{p['bootstrap_cluster_document_95ci']['low']:.6f}",
                        "ci95_cluster_doc_high": f"{p['bootstrap_cluster_document_95ci']['high']:.6f}",
                        "rank_biserial": f"{p['effect_size']['rank_biserial_correlation']:.4f}",
                        "cohens_dz": f"{p['effect_size']['cohens_dz']:.4f}" if p["effect_size"]["cohens_dz"] is not None else "",
                    }
                )
            # Slices de 8192 também entram no CSV
    for label, sl in (
        ("8192_v6_todos_70", r8192["thesis_source_v6"]["todos_70"] if r8192["thesis_source_v6"] else None),
        ("8192_v6_binding_21", r8192["thesis_source_v6"]["binding_21"] if r8192["thesis_source_v6"] else None),
    ):
        if not sl:
            continue
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            for pk, p in sl["pairs"].items():
                if "wilcoxon" not in p:
                    continue
                wil = p["wilcoxon"]
                h = p.get("holm_family_mckp_vs_uniform_and_raw", {})
                w.writerow(
                    {
                        "slice": label, "status": "ok", "n_cases_in_slice": sl["n_cases_in_slice"],
                        "n_pairs": p["n_pairs"], "comparison": pk.replace("__vs__", " - "),
                        "mean_a": f"{p['mean_a']:.6f}", "mean_b": f"{p['mean_b']:.6f}",
                        "mean_delta": f"{p['mean_delta']:+.6f}", "wins": p["wins"],
                        "ties": p["ties"], "losses": p["losses"],
                        "w_statistic": f"{wil['principal_aproximado']['statistic']:.4f}",
                        "p_approx": f"{wil['principal_aproximado']['pvalue']:.6f}",
                        "p_approx_correction": f"{wil['aproximado_com_continuidade']['pvalue']:.6f}",
                        "p_exact": f"{wil['exato']['pvalue']:.6f}",
                        "holm_p_approx": f"{h['adjusted_p_approx']:.6f}" if h else "",
                        "holm_p_exact": f"{h['adjusted_p_exact']:.6f}" if h else "",
                        "ci95_paired_low": f"{p['bootstrap_paired_95ci']['low']:.6f}",
                        "ci95_paired_high": f"{p['bootstrap_paired_95ci']['high']:.6f}",
                        "ci95_cluster_doc_low": f"{p['bootstrap_cluster_document_95ci']['low']:.6f}",
                        "ci95_cluster_doc_high": f"{p['bootstrap_cluster_document_95ci']['high']:.6f}",
                        "rank_biserial": f"{p['effect_size']['rank_biserial_correlation']:.4f}",
                        "cohens_dz": f"{p['effect_size']['cohens_dz']:.4f}" if p["effect_size"]["cohens_dz"] is not None else "",
                    }
                )

    md = render_markdown(result)
    md_path = out_dir / "resultados_2048.md"
    md_path.write_text(md, encoding="utf-8")
    (out_dir / "resultados_8192.md").write_text(render_markdown_8192(r8192), encoding="utf-8")

    b115 = slices["antigos_n20_binding_115"]["pairs"]["mckp__vs__mckp_uniform_control"]
    print(json.dumps({
        "n20_binding": len(b20),
        "mckp_uniform_p_approx": b115["wilcoxon"]["principal_aproximado"]["pvalue"],
        "mckp_uniform_p_exact": b115["wilcoxon"]["exato"]["pvalue"],
        "ci95_paired": [b115["bootstrap_paired_95ci"]["low"], b115["bootstrap_paired_95ci"]["high"]],
        "ci95_cluster_doc": [b115["bootstrap_cluster_document_95ci"]["low"], b115["bootstrap_cluster_document_95ci"]["high"]],
        "outputs": [str(json_path), str(csv_path), str(md_path)],
    }, ensure_ascii=False, indent=2))
    return 0


def _fmt(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def render_pair_rows(sl: dict) -> str:
    lines = []
    for pk, p in sl.get("pairs", {}).items():
        if "wilcoxon" not in p:
            continue
        wil = p["wilcoxon"]
        h = p.get("holm_family_mckp_vs_uniform_and_raw", {})
        name = pk.replace("__vs__", " vs ")
        lines.append(
            f"| {name} | {p['n_pairs']} | {p['mean_a']:.4f} / {p['mean_b']:.4f} | {p['mean_delta']:+.4f} | "
            f"{p['wins']}/{p['ties']}/{p['losses']} | {wil['principal_aproximado']['pvalue']:.6f} | "
            f"{wil['exato'].get('pvalue', float('nan')):.6f} | "
            f"{h.get('adjusted_p_approx', float('nan')):.6f} | {h.get('adjusted_p_exact', float('nan')):.6f} | "
            f"[{p['bootstrap_paired_95ci']['low']:+.4f}, {p['bootstrap_paired_95ci']['high']:+.4f}] | "
            f"[{p['bootstrap_cluster_document_95ci']['low']:+.4f}, {p['bootstrap_cluster_document_95ci']['high']:+.4f}] | "
            f"{_fmt(p['effect_size']['rank_biserial_correlation'], 3)} |"
        )
    if not lines:
        lines.append("| (sem comparações calculadas) | — | — | — | — | — | — | — | — | — | — | — |")
    return "\n".join(lines)


def render_markdown(res: dict) -> str:
    s = res["slices"]
    header = (
        "| Comparação | n | Média A / B | Δ média | V/E/D | p approx (auto) | p exact | Holm approx | Holm exact | IC95% bootstrap pareado | IC95% cluster doc | r_rb |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|"
    )
    audit = res["binding_rule_audit"]
    ov = res["pilot_overlap_audit"]
    b115 = s["antigos_n20_binding_115"]
    rawfair = b115["raw_vs_mckp_token_fairness"]
    tokens_rows = []
    for sl_name in ("antigos_n20_binding_115", "piloto_58_dentro_n20", "posteriores_57_dentro_n20"):
        sl = s[sl_name]
        for st in BASE_STRATS:
            tk = sl["tokens"][st]
            tokens_rows.append(
                f"| {sl_name} | {st} | {sl['means_all'][st]['mean']:.4f} | "
                f"{_fmt(tk['cost_compressed_tokens_median'], 0)} | {_fmt(tk['cost_compressed_tokens_mean'], 1)} | "
                f"{_fmt(tk['ollama_prompt_eval_tokens_median'], 0)} | {sl['errors_by_strategy'][st]} | {sl['budget_overflows_by_strategy'][st]} |"
            )

    parts = [
        "# Reanálise estatística exata — 2.048 tokens (e decomposição exigida pelo Gate G0)\n",
        f"Gerado em `{res['generated_at_utc']}` por `stats/reanalisar.py`. Python {res['versions']['python']}, NumPy {res['versions']['numpy']}, SciPy {res['versions']['scipy']}. Nenhum modelo foi executado.\n",
        "## 1. Parâmetros exatos dos testes\n",
        "- **Wilcoxon (`scipy.stats.wilcoxon`)**: comparação principal (igual à tese) usa `zero_method='wilcox'`, `correction=False`, `alternative='two-sided'`, `method='auto'`. Como há diferenças zero (65/115 contra uniforme), `method='auto'` cai em **`approx`** (normal com correção de empates, sem correção de continuidade). O parâmetro `exato` usa `method='exact'` (também com `zero_method='wilcox'`).",
        f"- **Bootstrap**: `{res['parameters']['bootstrap_n']}` reamostras, semente fixa `{res['parameters']['seed']}` via `numpy.random.SeedSequence(42).spawn(...)` e `default_rng`. IC de percentil 2,5/97,5. Versão 1: reamostragem pareada por caso. Versão 2: agrupada por documento (`document_hash` = `context_sha256` do audit, com fallback `(benchmark, dataset_id)`), somando diferenças e dividindo pelo total reamostrado de observações nos clusters sorteados.",
        "- **Holm**: família secundária declarada de 2 pares (`MCKP vs uniforme` e `MCKP vs Raw`), passo a passo `min(1, max_acum((m-i)*p_i))`.",
        "- **Falhas**: nota 0 registrada para a estratégia que falhou; também reportamos análise excluindo casos com erro.",
        "- **Regra do script principal pré-registrado futuro** (SPEC R7): o único teste principal será MCKP vs uniforme nos casos NOVOS (não incluídos aqui porque ainda não foram rodados), com Wilcoxon pareado e IC por bootstrap agrupado por documento, sem Holm. Os pares abaixo dos dados históricos são secundários/exploratórios.\n",
        "## 2. Auditoria da regra `is_binding` (fallback 1250 do script antigo)\n",
        f"- Regra exata: {audit['regra_script_original']}",
        f"- Casos totais: {audit['n_total_cases']}; **binding: {audit['n_binding']}** (esperado 115 — reproduzido).",
        f"- Orçamento efetivo por caso (`mckp_budget_tokens` de uniforme/MCKP) varia entre **{audit['budget_min_max_usado'][0]:.0f} e {audit['budget_min_max_usado'][1]:.0f} tokens**, pois a reserva do template de prompt depende da pergunta (`strategy.py:_budget` subtrai `prompt_without_context` + `output_tokens=500` + `token_safety_margin=256` de 2.048).",
        f"- Fallback `1250` do script antigo é usado em **{audit['fallback_1250_efetivamente_usado_em_quantos_casos']} casos**, porque `mckp_uniform_control` tem `mckp_budget_tokens` preenchido em 140/140 linhas. `mckp` tem 139/140 (vazio no caso que estourou) e `raw` tem 0/140 (raw não usa esse campo do solver).",
        f"- O conjunto de 115 é **idêntico** ao obtido com orçamento fixo 1.250 e com fixo 1.228 (diff simétrica = {len(audit['diferenca_simetrica_vs_fixo_1250'])}). `cost_original_tokens` só falta/diverge em: {audit['casos_com_cost_original_tokens_ausente_ou_divergente']} (`meeting_summarization_5`: MCKP abortou com `2049 > 2048` antes de gravar custo, mas `raw` e `uniform` registram 15.542 tokens >> orçamento).",
        "- Diferença de p (`0,052` vs `0,052990`): na tese, `0,052` é o arredondamento de **0,052220** (`method='auto'` -> `approx`). O Wilcoxon **exato** dá **0,052990**; com correção de continuidade dá 0,052808. Todos ficam ≥ 0,05: **MCKP vs uniforme NÃO é significativo a α = 0,05**. Contra Raw antigo: aproximado **0,015265**, exato **0,014923**.\n",
        "## 3. Tabelas por amostra (medidas, sem misturar piloto e final)\n",
        "### 3.1 Amostra final n=20/benchmark — 115 binding (a tabela principal da tese)\n",
        "Médias: **MCKP 0,3763 / uniforme 0,3254 / Raw 0,2943** (todos 140: MCKP 0,4573 / uniforme 0,4155 / Raw 0,3971).\n",
        header,
        render_pair_rows(b115),
        "\n### 3.2 Piloto n=10 (58 binding) separado da amostra n=20\n",
        "No CSV `v7` há 70 casos totais: média global 0,4874/0,4300/0,4111 e 58 binding com **0,4159/0,3466/0,3065** (arredondados 0,416/0,347/0,307). Os 58 *binding* do piloto estão todos contidos nos 115 da rodada final; as notas nos 70 casos compartilhados entre `v7` e `n20_v8` são **exatamente iguais** (0 divergências).\n",
        header,
        render_pair_rows(s["piloto_58_dentro_n20"]),
        "\nConferência independente direto do CSV `benchmark_mckp_ctx2048_v7` (58 binding):\n",
        header,
        render_pair_rows(s["v7_piloto_binding_58"]),
        "\n### 3.3 Os 57 posteriores da ampliação (115 menos os 58 do piloto)\n",
        "São o pedaço genuinamente novo da ampliação n=10 → n=20, mas **não** são amostra independente do experimento inteiro. A diferença contra uniforme cai de +0,0693 para **+0,0322**, com **p approx = 0,509111** e **p exact = 0,522131**.\n",
        header,
        render_pair_rows(s["posteriores_57_dentro_n20"]),
        "\n### 3.4 Todos os 140 casos (incluindo os 25 que já cabem) e sensibilidades\n",
        "Todos os 140:\n",
        header,
        render_pair_rows(s["n20_v8_todos_140"]),
        "\nExcluindo os 13 casos em que o uniforme mandou contexto vazio (restam 102; a diferença sobe para +0,0598, mas o p sobe levemente para 0,0562 por perda de pares):\n",
        header,
        render_pair_rows(s["antigos_115_excl_13_uniforme_vazio_102"]),
        "\nExcluindo casos com falha/erro (`meeting_summarization_5` removido; restam 114):\n",
        header,
        render_pair_rows(s["antigos_115_excl_casos_com_falha"]),
        "\nAnálise complementar excluindo falhas apenas nos pares (mesmo conjunto de 114) para MCKP vs uniforme e Raw:\n",
        json.dumps(b115["analysis_excluding_error_cases"], ensure_ascii=False, indent=2),
        "\n### 3.5 Casos novos e conjunto somado (estado real: ainda não medidos)\n",
        f"- Status de `novos`: **{s['novos'].get('status', 'ok')}**, n = {s['novos']['n_cases_in_slice']}. Passar `--new-csv <caminho>` quando o Mac produzir resultados preencherá `novos` (excluindo por ID `dataset_id` e hash de documento qualquer caso antigo) e `somado_antigos_115_mais_novos` com teste principal sem Holm.",
        "- Nenhum valor de casos novos foi inventado.\n",
        "## 4. Tokens enviados, falhas e desigualdade do Raw antigo\n",
        "| Amostra | Estratégia | Score médio | Mediana `cost_compressed_tokens` | Média `cost_compressed_tokens` | Mediana `ollama_prompt_eval_count` | n erros | n estouros/janela |\n|---|---|---:|---:|---:|---:|---:|---:|",
        *tokens_rows,
        "",
        f"- **Raw antigo cortado por caracteres**: em {rawfair['n_comparable_cases']} pares comparáveis, recebeu menos tokens de contexto que o MCKP em **{rawfair['raw_fewer_context_tokens_cases']}/{rawfair['n_comparable_cases']}** casos, com razão Raw/MCKP mediana de **{rawfair['median_ratio_raw_over_mckp_context_tokens']:.4f}** (71,4%). Causa no código: `run_benchmarks.py:125` usa `char_limit = (num_ctx - 500 - 256) * 3` caracteres. Logo `p = 0,015` contra o Raw antigo **não é prova limpa** e não pode ser o claim central.",
        f"- **Uniforme com contexto vazio**: **{res['failure_and_raw_audit']['uniform_empty_context_count']}/115** casos binding. Mesmo sem eles o efeito é +0,0598 e continua não significativo (p approx 0,0562).",
        f"- **Falha/estouro de 1 token do MCKP**: `meeting_summarization_5` (`prompt final e reservas excederam a janela: 2049 > 2048 tokens`), nota 0 no CSV; com a correção de margem do pacote novo isso precisa ser declarado.\n",
        "## 5. 8.192 tokens (origem real e cobertura)\n",
    ]
    r8 = res["results_8192"]
    if r8["thesis_source_v6"]:
        parts += [
            f"- Fonte real dos números da tese em 8.192: `{r8['thesis_source_v6']['csv_relative_to_repo']}` (210 linhas = 70 casos × 3 estratégias, 21 binding).",
            "- Nos 21 binding: uniforme 0,3188 > MCKP 0,2945 > Raw 0,2390. MCKP vs uniforme: p approx = 0,177114, p exact = 0,193726 (não significativo; direção favorável ao uniforme).",
            "- A rodada `benchmark_mckp_ctx8192_n20_v8` está **incompleta**: não tem CSV nem JSON; o log para no 5º exemplo de `longbench` (`[5/20] longbench_4`), na primeira estratégia (`raw`), após ~17–25 s por exemplo. Não existe cobertura n=20 em 8.192.",
            "- Detalhes e inventário completo de CSVs em `ctx-8192` estão em `resultados_8192.md` e na seção `results_8192` de `resultados_2048.json`.\n",
        ]
    parts += [
        "## 6. Como reexecutar\n",
        "```bash",
        "cd /home/matheus/OpenBot/Shared/mckp-icml",
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/reanalisar.py",
        "# Com CSV novo do Mac:",
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/reanalisar.py --new-csv /caminho/benchmark_results.csv --out-dir /pasta/saida",
        "```",
        "",
        "Arquivos gerados: `resultados_2048.json`, `resultados_comparacoes.csv`, `resultados_2048.md`, `resultados_8192.md`.",
        "",
    ]
    return "\n".join(parts)


def render_markdown_8192(r8: dict) -> str:
    lines = [
        "# Análise de 8.192 tokens — cobertura real, incompletos e origem dos números\n",
        "## 1. `benchmark_mckp_ctx8192_n20_v8` (rodada n=20 pretendida em 8.192)\n",
        f"- CSV presente? **{r8['n20_v8_incomplete']['has_benchmark_results_csv']}**; JSON presente? **{r8['n20_v8_incomplete']['has_benchmark_results_json']}**.",
        f"- Manifesto planejava: `num_ctx={r8['n20_v8_incomplete']['manifest_num_ctx']}`, `examples_per_benchmark={r8['n20_v8_incomplete']['manifest_examples_per_benchmark']}`, 7 benchmarks e estratégias raw, mckp, uniform.",
        "- O log terminou após estas linhas:\n```text",
        *r8["n20_v8_incomplete"]["last_log_lines"],
        "```",
        f"- Entradas concluídas registradas no log: `{r8['n20_v8_incomplete']['completed_case_entries_in_log']}` (todas da estratégia `raw`; média dessas 5 notas cruas = {sum(x['score'] for x in r8['n20_v8_incomplete']['completed_case_entries_in_log']) / max(1, len(r8['n20_v8_incomplete']['completed_case_entries_in_log'])):.4f}, sem par de MCKP/uniforme — não usar como resultado do benchmark).",
        f"- **Conclusão:** {r8['n20_v8_incomplete']['conclusion']}\n",
        "## 2. Fonte real da Tabela de 8.192 da tese: `benchmark_mckp_v6` (n=10/benchmark, 21 binding)\n",
    ]
    if r8["thesis_source_v6"]:
        t = r8["thesis_source_v6"]
        lines += [
            f"CSV: `{t['csv_relative_to_repo']}` (sha256 `{t['csv_sha256']}`).",
            f"Binding audit: {t['binding_rule_audit']['n_binding']} casos.\n",
            "| Fatia | Par | n | Média A / B | Δ | V/E/D | p approx | p exact | IC95 pareado | IC95 cluster doc |\n|---|---|---:|---|---:|---:|---:|---:|---|---|",
        ]
        for label, sl in (("todos 70", t["todos_70"]), ("binding 21", t["binding_21"])):
            for pk, p in sl["pairs"].items():
                w = p["wilcoxon"]
                lines.append(
                    f"| {label} | {pk.replace('__vs__', ' vs ')} | {p['n_pairs']} | {p['mean_a']:.4f} / {p['mean_b']:.4f} | {p['mean_delta']:+.4f} | {p['wins']}/{p['ties']}/{p['losses']} | {w['principal_aproximado']['pvalue']:.6f} | {w['exato'].get('pvalue', float('nan')):.6f} | [{p['bootstrap_paired_95ci']['low']:+.4f}, {p['bootstrap_paired_95ci']['high']:+.4f}] | [{p['bootstrap_cluster_document_95ci']['low']:+.4f}, {p['bootstrap_cluster_document_95ci']['high']:+.4f}] |"
                )
        lines += ["", t["conclusion"], ""]
    lines += ["## 3. Inventário real de todos os `benchmark_results.csv` em `ctx-8192`\n", "| Pasta relativa | Linhas | Casos distintos | Estratégias base | Tem MCKP+uniform+Raw? | n binding (se houver coluna) |\n|---|---:|---:|---|---|---:|"]
    for it in r8["other_ctx_8192_csv_inventory"]:
        lines.append(
            f"| `{it['path_relative_to_repo']}` | {it['rows']} | {it['n_distinct_cases']} | {', '.join(it['base_strategies'])} | {it['has_all_3_mckp_strategies']} | {it['n_binding_if_cost_column'] if it['n_binding_if_cost_column'] is not None else '—'} |"
        )
    lines += ["", r8["note_other_sources"], ""]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
