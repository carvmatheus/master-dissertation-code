#!/usr/bin/env python3
"""Resume benchmark_results.csv de rodadas MCKP/greedy/raw_tokens no Mac.

Uso:
  PYTHONDONTWRITEBYTECODE=1 python -B resumo_testes_mac.py <pasta_ou_csv> [...] --out-dir DIR

Calcula medias (nota registrada com falha=0 e media so de validos), contagens de erro e
estouro de orcamento, tokens enviados, Wilcoxon pareado (approx e exact) e IC 95% por
bootstrap pareado (semente fixa) nos casos binding. Nao chama modelo.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sps

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

PREFIXES = [
    ("mckp_uniform_control", "mckp_uniform_control"),
    ("mckp_greedy", "greedy"),
    ("greedy", "greedy"),
    ("raw_tokens", "raw_tokens"),
    ("raw", "raw"),
    ("mckp", "mckp"),
]


def base_strategy(name: str) -> str:
    for pref, key in PREFIXES:
        if name == pref or name.startswith(pref + "_") or name == key:
            return key
    return name


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def seed_for(label: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"resumo-mac:{seed}:{label}".encode()).digest()[:8], "big") % (2**32)


def stable_boot_ci(diffs: np.ndarray, B: int, seed: int) -> list:
    if len(diffs) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(B, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def find_csvs(inputs: list[Path]) -> list[Path]:
    out = []
    for p in inputs:
        p = p.resolve()
        if p.is_dir():
            out.extend(sorted(p.rglob("benchmark_results.csv")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"Caminho de entrada informado nao existe: {p}")
    return sorted(set(out))


def load_groups(inputs: list[Path]) -> dict:
    groups = defaultdict(dict)  # group_label -> {case: {strat_base: entry}}
    collisions = 0
    res_inputs = [p.resolve() for p in inputs]
    for csv_path in find_csvs(inputs):
        # Identidade do lote: o caminho de entrada passado que contem este CSV.
        owner = next((p for p in res_inputs if p in csv_path.parents or p == csv_path), csv_path.parent)
        if owner.is_dir():
            batch = owner.name
        else:
            # CSV avulso: chave de lote pelo caminho completo da pasta para nunca colidir com outro benchmark_results.csv
            batch = "csv_" + hashlib.sha256(str(owner.parent.resolve()).encode()).hexdigest()[:8]
        manifest_path = csv_path.parent / "run_manifest.json"
        model_label = None
        num_ctx = None
        label = csv_path.parent.name
        if manifest_path.exists():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                model_label = m.get("model_tag") or (str(m.get("model") or "").removeprefix("ollama/")) or None
                num_ctx = m.get("num_ctx")
                label = m.get("label") or label
            except Exception:
                pass
        if not model_label:
            # runs/<model_slug>/ctx-<n>/...
            for anc in csv_path.parents:
                if anc.name.startswith("ctx-"):
                    num_ctx = int(anc.name.split("-")[1])
                    model_label = anc.parent.name
                    break
        if num_ctx is None:
            num_ctx = "unknown"
        gkey = f"{batch}::{model_label or 'model'}__ctx{num_ctx}"
        with csv_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ck = (r.get("benchmark"), r.get("test_case"))
                sb = base_strategy(r.get("strategy") or "")
                err = (r.get("error") or "").strip()
                score = fnum(r.get("score"))
                entry = {
                    "score": score if score is not None else (0.0 if err else None),
                    "score_is_error_zero": score is None and bool(err),
                    "error": err or None,
                    "overrun": bool((err and "exced" in err.lower()) or r.get("mckp_actual_prompt_within_budget") == "0"),
                    "orig_tokens": fnum(r.get("cost_original_tokens")),
                    "budget_tokens": fnum(r.get("mckp_budget_tokens")),
                    "ctx_tokens": fnum(r.get("mckp_actual_context_tokens")),
                    "comp_tokens": fnum(r.get("cost_compressed_tokens")),
                    "prompt_eval": fnum(r.get("ollama_prompt_eval_count")),
                    "latency_s": (fnum(r.get("latency_ms")) / 1000.0) if r.get("latency_ms") not in (None, "") else None,
                    "source_csv": str(csv_path),
                    "job_label": label,
                }
                dest = groups[gkey].setdefault(ck, {})
                if sb in dest:
                    collisions += 1
                    # Mesma estrategia base repetida na mesma chave: guarda apenas se preferir sem erro
                    if dest[sb]["error"] and not entry["error"]:
                        dest[sb] = entry
                else:
                    dest[sb] = entry
    return groups, collisions


def summarize_group(gkey: str, cases_dict: dict, B: int, seed: int, collisions: int) -> dict:
    all_keys = sorted(cases_dict.keys())
    binding_keys = []
    budgets_used = []
    for k in all_keys:
        d = cases_dict[k]
        orig = max((v["orig_tokens"] or 0.0) for v in d.values())
        bud = next((v["budget_tokens"] for v in d.values() if v["budget_tokens"]), None) or 1250.0
        budgets_used.append(bud)
        if orig > bud:
            binding_keys.append(k)

    strat_names = sorted({s for d in cases_dict.values() for s in d})
    strat_summary = {}
    for s in strat_names:
        rows_b = [cases_dict[k][s] for k in binding_keys if s in cases_dict[k]]
        rows_all = [cases_dict[k][s] for k in all_keys if s in cases_dict[k]]
        def agg(rs):
            if not rs:
                return None
            scores_all = [r["score"] for r in rs if r["score"] is not None]
            scores_val = [r["score"] for r in rs if r["score"] is not None and not r["error"]]
            ct = [r["ctx_tokens"] for r in rs if r["ctx_tokens"] is not None]
            ctc = [r["comp_tokens"] for r in rs if r["comp_tokens"] is not None]
            lat = [r["latency_s"] for r in rs if r["latency_s"] is not None]
            return {
                "n_rows": len(rs),
                "n_valid_no_error": len(scores_val),
                "n_error": sum(1 for r in rs if r["error"]),
                "n_budget_overrun": sum(1 for r in rs if r["overrun"]),
                "mean_score_failure_zero": round(float(np.mean(scores_all)), 6) if scores_all else None,
                "mean_score_valid_only": round(float(np.mean(scores_val)), 6) if scores_val else None,
                "median_latency_s": round(float(np.median(lat)), 3) if lat else None,
                "median_context_tokens": float(np.median(ct if ct else ctc)) if (ct or ctc) else None,
            }
        strat_summary[s] = {"binding": agg(rows_b), "all": agg(rows_all)}

    pair_specs = [
        ("mckp", "mckp_uniform_control"),
        ("greedy", "mckp_uniform_control"),
        ("mckp", "greedy"),
        ("mckp", "raw_tokens"),
        ("mckp", "raw"),
        ("greedy", "raw_tokens"),
    ]
    pairs_out = {}
    for a, b in pair_specs:
        keys = [k for k in binding_keys if a in cases_dict[k] and b in cases_dict[k]
                and cases_dict[k][a]["score"] is not None and cases_dict[k][b]["score"] is not None]
        if len(keys) < 2:
            continue
        for mode in ("failure_zero", "valid_only"):
            ks = keys if mode == "failure_zero" else [k for k in keys if not cases_dict[k][a]["error"] and not cases_dict[k][b]["error"]]
            if len(ks) < 2:
                continue
            x = np.array([cases_dict[k][a]["score"] for k in ks], dtype=float)
            y = np.array([cases_dict[k][b]["score"] for k in ks], dtype=float)
            diffs = x - y
            all_ties = bool(np.all(diffs == 0))
            p_ap = p_ex = None
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if not all_ties:
                        p_ap = float(sps.wilcoxon(x, y, zero_method="wilcox", method="approx").pvalue)
                        try:
                            p_ex = float(sps.wilcoxon(x, y, zero_method="wilcox", method="exact").pvalue)
                        except ValueError:
                            p_ex = None
                except ValueError:
                    pass
            out_key = f"{a}__vs__{b}__{mode}"
            pairs_out[out_key] = {
                "a": a, "b": b, "mode": mode, "n_pairs": len(ks), "n_cases": len(ks),
                "mean_a": round(float(x.mean()), 6), "mean_b": round(float(y.mean()), 6),
                "mean_delta": round(float(diffs.mean()), 6),
                "wins": int((diffs > 0).sum()), "ties": int((diffs == 0).sum()), "losses": int((diffs < 0).sum()),
                "wilcoxon_p_approx": round(p_ap, 6) if p_ap is not None else None,
                "wilcoxon_p_exact": round(p_ex, 6) if p_ex is not None else None,
                "bootstrap_ci95_delta": stable_boot_ci(diffs, B, seed_for(out_key + gkey, seed)),
                "all_ties": all_ties,
            }

    total_overruns_all = sum(
        (v["all"]["n_budget_overrun"] or 0) for v in strat_summary.values() if v.get("all")
    )
    total_errors_binding = sum(
        (v["binding"]["n_error"] or 0) for v in strat_summary.values() if v.get("binding")
    )
    return {
        "group": gkey,
        "n_cases_total": len(all_keys),
        "n_cases_binding": len(binding_keys),
        "binding_budget_min_max": [min(budgets_used), max(budgets_used)] if budgets_used else None,
        "strategies": strat_summary,
        "paired_on_binding": pairs_out,
        "total_errors_in_binding_rows": total_errors_binding,
        "total_budget_overruns_all_rows": total_overruns_all,
        "total_budget_overruns_in_binding_rows": sum(
            (v["binding"]["n_budget_overrun"] or 0) for v in strat_summary.values() if v.get("binding")
        ),
        "pass_zero_budget_overrun_check": (total_overruns_all == 0),
        "collision_rows_resolved": collisions,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    groups, collisions = load_groups(args.inputs)
    if not groups:
        print("Nenhum benchmark_results.csv encontrado nos caminhos informados.", file=sys.stderr)
        return 2

    out_dir = args.out_dir.resolve() if args.out_dir else (args.inputs[0].resolve() if args.inputs[0].is_dir() else args.inputs[0].resolve().parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = {gk: summarize_group(gk, cases, args.bootstrap, args.seed, collisions) for gk, cases in sorted(groups.items())}
    doc = {"bootstrap_replicates": args.bootstrap, "seed": args.seed, "groups": summaries}
    (out_dir / "resumo_testes.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = ["# Resumo das rodadas de teste no Mac (calculado dos CSVs, sem modelo)", ""]
    any_overrun = False
    any_error = False
    for gk, s in summaries.items():
        md.append(f"## {gk} — {s['n_cases_total']} casos ({s['n_cases_binding']} binding)")
        md.append("")
        md.append("| Estratégia | n rows (binding) | n válidos | erros | estouros orçamento | nota média (falha=0) | nota média (só válidos) | latência med. s | tokens contexto med. |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for st, d in sorted(s["strategies"].items()):
            b = d["binding"] or {}
            if not b:
                continue
            if b["n_budget_overrun"]:
                any_overrun = True
            if b["n_error"]:
                any_error = True
            md.append(f"| {st} | {b['n_rows']} | {b['n_valid_no_error']} | {b['n_error']} | {b['n_budget_overrun']} | "
                      f"{b['mean_score_failure_zero']} | {b['mean_score_valid_only']} | {b['median_latency_s']} | {b['median_context_tokens']} |")
        md.append("")
        md.append("Pareados binding (W/(E)/D = vitórias/empates/derrotas de A contra B):")
        md.append("")
        md.append("| Par e modo | n pares | Δ médio | V/E/D | Wilcoxon p (approx / exact) | IC95% bootstrap |")
        md.append("|---|---:|---:|---|---|---|")
        for pk, p in sorted(s["paired_on_binding"].items()):
            p_ap = f"{p['wilcoxon_p_approx']:.4f}" if p["wilcoxon_p_approx"] is not None else "n/a"
            p_ex = f"{p['wilcoxon_p_exact']:.4f}" if p["wilcoxon_p_exact"] is not None else "n/a"
            md.append(f"| {p['a']} vs {p['b']} ({p['mode']}) | {p['n_pairs']} | {p['mean_delta']:+.4f} | {p['wins']}/{p['ties']}/{p['losses']} | {p_ap} / {p_ex} | {p['bootstrap_ci95_delta']} |")
        md.append("")
    (out_dir / "resumo_testes.md").write_text("\n".join(md), encoding="utf-8")

    print(f"Resumo salvo em: {out_dir / 'resumo_testes.md'}")
    print(f"Erros em linhas binding: {sum(s['total_errors_in_binding_rows'] for s in summaries.values())}; estouros de orçamento (todas as linhas): {sum(s['total_budget_overruns_all_rows'] for s in summaries.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
