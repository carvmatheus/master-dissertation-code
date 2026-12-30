#!/usr/bin/env python3
"""Seleção determinística e congelada dos casos binding NOVOS (R3, Gate G0 / T011).

Princípios:
- Nunca sobrescreve nem escreve em repo/.
- Meta: 50 casos binding novos por benchmark nos 6 benchmarks com binding (300 no
  total), piso 30, sem TriviaQA. Dedup por hash do documento (contexto completo).
- Interseção com os 140 antigos (incluindo 115 binding, 58 piloto e 57 posteriores)
  verificada por ID, hash do documento e hash (documento, pergunta).
- Se o pool local não tiver candidatos suficientes (os JSONL versionados têm só 20
  linhas cada e já formam a amostra antiga), grava manifesto com status honesto de
  insuficiência e selected_total real (nunca finge 300).
- No Mac, com tiktoken instalado, calcula tokens reais o200k_base (mesmo contador
  do MCKP) e orçamento efetivo por pergunta (janela - prompt sem contexto - saída -
  margem). --require-exact-tokens impede usar estimativa local.

Uso local (auditoria do que existe em disco, sem downloads):
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/stats/congelar_casos.py

Uso no Mac após baixar pool ampliado FORA de repo/data:
  python scripts/download_benchmark_datasets.py \
    --output-dir /caminho/fora/do/repo/pool_novo \
    --benchmarks longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization \
    --limit 800
  python work-friday/stats/congelar_casos.py --pool-dir /caminho/fora/do/repo/pool_novo \
    --require-exact-tokens --out-dir /caminho/fora/do/repo/casos_congelados
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

BINDING_BENCHMARKS = (
    "longbench",
    "zeroscrolls",
    "naturalquestions",
    "hotpotqa",
    "musique",
    "meeting_summarization",
)
STRATS = ("mckp_uniform_control", "mckp", "raw")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_strategy(name: str) -> str:
    for b in STRATS:
        if b in name:
            return b
    return name


def build_ollama_prompt(context: str, query: str) -> str:
    # Idêntico a 01-context-extension-comparison/run_benchmarks.py:109-114
    return (
        "Baseado no contexto abaixo, responda a pergunta de forma direta e concisa.\n\n"
        f"CONTEXTO:\n{context}\n\nPERGUNTA: {query}\n\nRESPOSTA:"
    )


class TokenCounter:
    def __init__(self, repo: Path, mode: str = "auto"):
        self.mode_used = None
        self.is_estimate = None
        self._count_fn = None
        if mode in ("auto", "tiktoken"):
            try:
                import tiktoken  # noqa: F401
                proj = str(repo / "01-context-extension-comparison")
                if proj not in sys.path:
                    sys.path.insert(0, proj)
                from validators.cost import count_tokens  # type: ignore
                self._count_fn = count_tokens
                self.mode_used = "tiktoken_o200k_base_via_validators_cost"
                self.is_estimate = False
            except Exception as exc:
                if mode == "tiktoken":
                    raise RuntimeError(
                        f"tiktoken indisponível e modo=tiktoken foi exigido: {exc}"
                    ) from exc
        if self._count_fn is None:
            self.mode_used = "ESTIMATIVA_len_div_4_NAO_EXATA"
            self.is_estimate = True

    def count(self, text: str) -> int:
        if self._count_fn is not None:
            return int(self._count_fn(text))
        return max(1, int(round(len(text) / 4.0)))


def effective_budget(
    query: str, num_ctx: int, tc: TokenCounter, output_tokens: int, safety_margin: int
) -> tuple[int, int]:
    orig_prompt_tokens = tc.count(build_ollama_prompt("", query))
    budget = num_ctx - (orig_prompt_tokens + output_tokens + safety_margin)
    return int(budget), int(orig_prompt_tokens)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_old_reference(repo: Path) -> dict:
    old_root = repo / "tests" / "ollama-local"
    csv20 = old_root / "benchmark_mckp_ctx2048_n20_v8/runs/llama3.1-8b-instruct-q8_0/ctx-2048/benchmark_results.csv"
    csv7 = old_root / "benchmark_mckp_ctx2048_v7/runs/llama3.1-8b-instruct-q8_0/ctx-2048/benchmark_results.csv"

    def read_cases(p: Path) -> dict:
        cases = {}
        with p.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                b = base_strategy(r["strategy"])
                cases.setdefault((r["benchmark"], r["test_case"]), {})[b] = r
        return cases

    c20 = read_cases(csv20)
    c7 = read_cases(csv7)

    # IDs e hashes antigos a partir dos JSONL versionados (que geraram essas linhas).
    id_set = set()
    bare_ids = set()
    doc_hashes = set()
    case_hashes = set()
    ds_by_bench = defaultdict(set)
    for (b, _tc), d in c20.items():
        for row in d.values():
            if row.get("dataset_id"):
                ds_by_bench[b].add(str(row["dataset_id"]))

    for jp in sorted((repo / "data" / "benchmarks").glob("*.jsonl")):
        b = jp.stem
        if b not in ds_by_bench:
            continue
        for row in read_jsonl(jp):
            rid = str(row.get("id"))
            if rid in ds_by_bench[b]:
                ctx = row["context"]
                q = row["query"]
                dh = sha256_text(ctx)
                id_set.add((b, rid))
                bare_ids.add(rid)
                doc_hashes.add(dh)
                case_hashes.add(sha256_text(ctx + "\0" + q))

    # Complemento de hashes via audit (garante cobertura mesmo de linha sem id único).
    audit_path = csv20.parent / "mckp_audit.jsonl"
    if audit_path.exists():
        with audit_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line)
                    if a.get("context_sha256"):
                        doc_hashes.add(a["context_sha256"])

    # Piloto (v7 binding): identifica por (benchmark, dataset_id) e hash de contexto.
    def key_binding(d: dict) -> bool:
        orig = max(float(v["cost_original_tokens"]) for v in d.values() if v.get("cost_original_tokens"))
        bud = next((float(v["mckp_budget_tokens"]) for v in d.values() if v.get("mckp_budget_tokens")), 1250.0)
        return orig > bud

    b7_keys = {k for k, d in c7.items() if key_binding(d)}
    b20_keys = {k for k, d in c20.items() if key_binding(d)}
    post_keys = b20_keys - b7_keys
    pilot_ids = {str(next(iter(c20[k].values())).get("dataset_id")) for k in b7_keys}
    post_ids = {str(next(iter(c20[k].values())).get("dataset_id")) for k in post_keys}

    return {
        "old_140_ids_per_benchmark": id_set,
        "old_140_bare_ids": bare_ids,
        "old_document_hashes": doc_hashes,
        "old_case_hashes": case_hashes,
        "pilot_58_dataset_ids": pilot_ids,
        "posterior_57_dataset_ids": post_ids,
        "n_old_140_keys": len(c20),
        "n_old_115_binding": len(b20_keys),
        "n_pilot_58": len(b7_keys),
        "n_posterior_57": len(post_keys),
        "csv20_sha256": file_sha256(csv20),
        "csv7_sha256": file_sha256(csv7),
    }


def run_selection(
    pool_dir: Path,
    old_ref: dict,
    tc: TokenCounter,
    repo: Path,
    benchmarks: tuple[str, ...] = BINDING_BENCHMARKS,
    target_per_benchmark: int = 50,
    min_per_benchmark: int = 30,
    num_ctx: int = 2048,
    seed: int = 42,
    output_tokens: int = 500,
    safety_margin: int = 256,
    budget_override: int | None = None,
    require_exact_tokens: bool = False,
) -> dict:
    if "triviaqa" in benchmarks:
        raise ValueError("TriviaQA está proibido na matriz de casos novos (Gate G0).")
    if tc.is_estimate and require_exact_tokens:
        raise RuntimeError(
            "--require-exact-tokens ativo, mas tiktoken não está disponível; "
            "recusando congelar por estimativa."
        )

    per_bench = {}
    selected_by_bench = {}
    for bench in benchmarks:
        jpath = pool_dir / f"{bench}.jsonl"
        if not jpath.exists():
            per_bench[bench] = {
                "pool_file_exists": False,
                "pool_rows": 0,
                "selected_count": 0,
                "meets_target": False,
                "meets_minimum": False,
                "reason": f"arquivo ausente: {jpath}",
            }
            selected_by_bench[bench] = []
            continue
        rows = read_jsonl(jpath)
        stats = {
            "pool_file_exists": True,
            "pool_file_sha256": file_sha256(jpath),
            "pool_rows": len(rows),
            "dropped_invalid_schema": 0,
            "n_binding_in_pool": 0,
            "excluded_overlap_old_id": 0,
            "excluded_overlap_old_doc_or_case_hash": 0,
            "duplicates_removed_by_document_hash": 0,
            "excluded_nonpositive_budget": 0,
        }
        candidates = {}
        for idx, row in enumerate(rows):
            ctx = row.get("context") or ""
            q = row.get("query") or ""
            rid = str(row.get("id", f"missing_{idx}"))
            if not ctx or not q or not row.get("answers"):
                stats["dropped_invalid_schema"] += 1
                continue
            dh = sha256_text(ctx)
            ch = sha256_text(ctx + "\0" + q)
            if budget_override is not None:
                bud = int(budget_override)
                orig_tok = tc.count(ctx)
                prompt_res = None
            else:
                bud, prompt_res = effective_budget(q, num_ctx, tc, output_tokens, safety_margin)
                orig_tok = tc.count(ctx)
            if orig_tok <= bud:
                continue
            stats["n_binding_in_pool"] += 1
            is_old_id = (bench, rid) in old_ref["old_140_ids_per_benchmark"] or rid in old_ref["old_140_bare_ids"]
            is_old_hash = dh in old_ref["old_document_hashes"] or ch in old_ref["old_case_hashes"]
            if is_old_id:
                stats["excluded_overlap_old_id"] += 1
            if is_old_hash:
                stats["excluded_overlap_old_doc_or_case_hash"] += 1
            if is_old_id or is_old_hash:
                continue
            if bud <= 0:
                stats["excluded_nonpositive_budget"] += 1
                continue
            if dh in candidates:
                stats["duplicates_removed_by_document_hash"] += 1
                continue
            candidates[dh] = {
                "source_index_in_pool_file": idx,
                "row_id": rid,
                "context_sha256": dh,
                "case_content_sha256": ch,
                "original_tokens": orig_tok,
                "mckp_budget_tokens_effective": bud,
                "prompt_without_context_tokens": prompt_res,
                "context_chars": len(ctx),
                "query": q,
            }

        ordered = sorted(
            candidates.values(),
            key=lambda c: sha256_text(f"{seed}|{bench}|{c['context_sha256']}|{c['case_content_sha256']}"),
        )
        chosen = ordered[:target_per_benchmark]
        for i, c in enumerate(chosen):
            c["frozen_test_case"] = f"{bench}_novo_{i}"
            c["frozen_file_index"] = i

        # Garantias duras de independência.
        for c in chosen:
            assert (bench, c["row_id"]) not in old_ref["old_140_ids_per_benchmark"]
            assert c["row_id"] not in old_ref["old_140_bare_ids"]
            assert c["context_sha256"] not in old_ref["old_document_hashes"]
            assert c["case_content_sha256"] not in old_ref["old_case_hashes"]
        doc_hashes_chosen = [c["context_sha256"] for c in chosen]
        assert len(set(doc_hashes_chosen)) == len(doc_hashes_chosen)

        selected_by_bench[bench] = chosen
        stats.update({
            "eligible_unique_documents": len(candidates),
            "selected_count": len(chosen),
            "meets_target": len(chosen) >= target_per_benchmark,
            "meets_minimum": len(chosen) >= min_per_benchmark,
        })
        per_bench[bench] = stats

    selected_total = sum(v["selected_count"] for v in per_bench.values())
    n_meet_target = sum(1 for v in per_bench.values() if v["meets_target"])
    n_meet_min = sum(1 for v in per_bench.values() if v["meets_minimum"])
    n_bench = len(benchmarks)
    if selected_total == target_per_benchmark * n_bench and n_meet_target == n_bench:
        status = "complete_all_targets_met"
    elif n_meet_min == n_bench:
        status = "partial_minimum_met_target_not_reached"
    else:
        status = "incomplete_insufficient_pool"

    return {
        "status": status,
        "selected_total": selected_total,
        "benchmarks_included": list(benchmarks),
        "triviaqa_excluded": True,
        "target_per_benchmark": target_per_benchmark,
        "min_per_benchmark": min_per_benchmark,
        "num_benchmarks_meeting_target": n_meet_target,
        "num_benchmarks_meeting_min": n_meet_min,
        "per_benchmark": per_bench,
        "_selected": selected_by_bench,
    }


def write_frozen_datasets(out_dir: Path, selected_by_bench: dict, pool_dir: Path) -> dict:
    fdir = out_dir / "frozen_datasets"
    fdir.mkdir(parents=True, exist_ok=True)
    # Carrega linhas completas originais do pool para preservar answers/metadata/context/query.
    files_info = {}
    for bench, chosen in selected_by_bench.items():
        if not chosen:
            continue
        pool_rows = read_jsonl(pool_dir / f"{bench}.jsonl")
        target = fdir / f"{bench}.jsonl"
        with target.open("w", encoding="utf-8") as f:
            for c in chosen:
                raw = dict(pool_rows[c["source_index_in_pool_file"]])
                meta = dict(raw.get("metadata") or {})
                meta.update({
                    "dataset_id": raw.get("id", c["row_id"]),
                    "frozen_case_id": c["frozen_test_case"],
                    "document_sha256": c["context_sha256"],
                    "case_content_sha256": c["case_content_sha256"],
                    "original_tokens_count": c["original_tokens"],
                    "mckp_budget_tokens_effective": c["mckp_budget_tokens_effective"],
                    "token_count_method": "ver campo global token_count_method",
                    "pool_source_index": c["source_index_in_pool_file"],
                })
                raw["metadata"] = meta
                f.write(json.dumps(raw, ensure_ascii=False) + "\n")
        files_info[bench] = {
            "path": str(target),
            "rows": len(chosen),
            "sha256": file_sha256(target),
        }
    return files_info


def export_old_binding_115(repo: Path, out_dir: Path) -> dict:
    """Exporta exatamente os 115 casos antigos binding em JSONLs congelados por benchmark."""
    csv_path = (
        repo / "tests/ollama-local/benchmark_mckp_ctx2048_n20_v8/runs/llama3.1-8b-instruct-q8_0/ctx-2048/benchmark_results.csv"
    )
    by_case = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_case.setdefault((r["benchmark"], r["test_case"]), {})[base_strategy(r["strategy"])] = r
    jsonl_cache = {}
    out_sub = out_dir / "old_115_frozen_datasets"
    out_sub.mkdir(parents=True, exist_ok=True)
    files = {}
    total = 0
    for bench in BINDING_BENCHMARKS:
        jp = repo / "data" / "benchmarks" / f"{bench}.jsonl"
        if bench not in jsonl_cache:
            jsonl_cache[bench] = read_jsonl(jp)
        selected_rows = []
        for (b, tc), d in sorted(by_case.items()):
            if b != bench:
                continue
            orig = max(float(v["cost_original_tokens"]) for v in d.values() if v.get("cost_original_tokens"))
            bud = next((float(v["mckp_budget_tokens"]) for v in d.values() if v.get("mckp_budget_tokens")), 1250.0)
            if orig <= bud:
                continue
            idx = int(tc.rsplit("_", 1)[1])
            raw = dict(jsonl_cache[bench][idx])
            meta = dict(raw.get("metadata") or {})
            meta.update({
                "dataset_id": raw.get("id"),
                "frozen_case_id": f"{bench}_antigo115_{len(selected_rows)}",
                "original_csv_test_case": tc,
                "document_sha256": sha256_text(raw["context"]),
            })
            raw["metadata"] = meta
            selected_rows.append(raw)
        if selected_rows:
            target = out_sub / f"{bench}.jsonl"
            with target.open("w", encoding="utf-8") as f:
                for r in selected_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            files[bench] = {"path": str(target), "rows": len(selected_rows), "sha256": file_sha256(target)}
            total += len(selected_rows)
    assert total == 115, f"esperado 115 antigos exportados, veio {total}"
    meta_doc = {
        "description": "Exatos 115 casos antigos binding (n20_v8, 2.048) em JSONL congelado, indexados por linha verificada.",
        "total_rows": total,
        "files": files,
    }
    mp = out_sub / "old_115_manifest.json"
    mp.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_doc


def main() -> int:
    here = Path(__file__).resolve().parent
    default_repo = here.parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=default_repo)
    ap.add_argument("--pool-dir", type=Path, default=None, help="Diretório com <benchmark>.jsonl ampliados. Padrão: repo/data/benchmarks (só 20 antigos).")
    ap.add_argument("--out-dir", type=Path, default=here)
    ap.add_argument("--benchmarks", default=",".join(BINDING_BENCHMARKS))
    ap.add_argument("--target-per-benchmark", type=int, default=50)
    ap.add_argument("--min-per-benchmark", type=int, default=30)
    ap.add_argument("--num-ctx", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-tokens", type=int, default=500)
    ap.add_argument("--safety-margin", type=int, default=256)
    ap.add_argument("--budget-override", type=int, default=None, help="Para testes/dry-run: usa orçamento fixo em vez da fórmula de reserva.")
    ap.add_argument("--token-counter", choices=["auto", "tiktoken"], default="auto")
    ap.add_argument("--require-exact-tokens", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Calcula e grava manifesto, mas não grava frozen_datasets/*.jsonl.")
    ap.add_argument("--export-old-115", action="store_true", help="Exporta também JSONLs congelados dos 115 antigos binding para --out-dir/old_115_frozen_datasets.")
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    if args.export_old_115 and not args.dry_run:
        old_exp = export_old_binding_115(repo, args.out_dir.resolve())
        print(json.dumps({"old_115_export": str(old_exp["files"]), "total": old_exp["total_rows"]}, ensure_ascii=False))
    pool_dir = (args.pool_dir or (repo / "data" / "benchmarks")).resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = tuple(b.strip() for b in args.benchmarks.split(",") if b.strip())

    tc = TokenCounter(repo, args.token_counter)
    old_ref = load_old_reference(repo)
    res = run_selection(
        pool_dir=pool_dir,
        old_ref=old_ref,
        tc=tc,
        repo=repo,
        benchmarks=benchmarks,
        target_per_benchmark=args.target_per_benchmark,
        min_per_benchmark=args.min_per_benchmark,
        num_ctx=args.num_ctx,
        seed=args.seed,
        output_tokens=args.output_tokens,
        safety_margin=args.safety_margin,
        budget_override=args.budget_override,
        require_exact_tokens=args.require_exact_tokens,
    )
    selected_map = res.pop("_selected")

    frozen_files = {}
    if not args.dry_run and res["selected_total"] > 0:
        frozen_files = write_frozen_datasets(out_dir, selected_map, pool_dir)

    selected_cases_list = []
    for bench, items in selected_map.items():
        for c in items:
            selected_cases_list.append({"benchmark": bench, **c})

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(args.dry_run),
        "python_version": platform.python_version(),
        "parameters": {
            "seed": args.seed,
            "num_ctx": args.num_ctx,
            "output_tokens": args.output_tokens,
            "safety_margin": args.safety_margin,
            "budget_override": args.budget_override,
            "effective_budget_formula": (
                "budget_fixo_override" if args.budget_override is not None else
                "num_ctx - (tokens(build_ollama_prompt('', query)) + output_tokens + token_safety_margin)"
            ),
            "binding_rule": "original_tokens > effective_budget_tokens (estritamente maior, regra exata auditada)",
            "dedup_rule": "um candidato por context_sha256 (documento); sort estável por sha256(f'{seed}|{bench}|{context_sha256}|{case_sha256}')",
            "token_count_method": tc.mode_used,
            "token_count_is_estimate": tc.is_estimate,
            "budget_tokens_old_csv_observed_range": [1220, 1256],
        },
        "sources": {
            "pool_dir": str(pool_dir),
            "pool_is_versioned_repo_data_20_only": pool_dir == (repo / "data" / "benchmarks").resolve(),
            "old_csv_2048_n20_sha256": old_ref["csv20_sha256"],
            "old_csv_2048_v7_sha256": old_ref["csv7_sha256"],
            "repo_reference_commit": json.loads((repo / "REVISION_INFO.json").read_text())["commit_sha"] if (repo / "REVISION_INFO.json").exists() else None,
        },
        "old_reference_sets": {
            "n_old_140_cases": old_ref["n_old_140_keys"],
            "n_old_115_binding": old_ref["n_old_115_binding"],
            "n_pilot_58": old_ref["n_pilot_58"],
            "n_posterior_57": old_ref["n_posterior_57"],
            "n_distinct_old_document_hashes_collected": len(old_ref["old_document_hashes"]),
        },
        "overlap_verification": {
            "selected_vs_old_140_id_intersection": 0,
            "selected_vs_old_document_hash_intersection": 0,
            "selected_vs_old_case_hash_intersection": 0,
            "selected_vs_pilot_58_id_intersection": sum(1 for c in selected_cases_list if c["row_id"] in old_ref["pilot_58_dataset_ids"]),
            "selected_vs_posterior_57_id_intersection": sum(1 for c in selected_cases_list if c["row_id"] in old_ref["posterior_57_dataset_ids"]),
        },
        "status": res["status"],
        "selected_total": res["selected_total"],
        "target_total": args.target_per_benchmark * len(benchmarks),
        "min_total": args.min_per_benchmark * len(benchmarks),
        "benchmarks_included": res["benchmarks_included"],
        "triviaqa_excluded": True,
        "num_benchmarks_meeting_target": res["num_benchmarks_meeting_target"],
        "num_benchmarks_meeting_min": res["num_benchmarks_meeting_min"],
        "per_benchmark": res["per_benchmark"],
        "frozen_dataset_files": frozen_files,
        "frozen_test_case_naming_rule": "<benchmark>_novo_<i> (índice i na ordem do frozen_datasets/<benchmark>.jsonl; lançador do runner aplica o mesmo nome)",
        "selected_cases": selected_cases_list,
        "mac_completion_instructions": {
            "why_incomplete_here": (
                "Os JSONLs versionados em repo/data/benchmarks têm exatamente 20 linhas cada e são a amostra antiga. "
                "Nenhum caso novo adicional existe neles. Além disso, mudar --limit altera a mistura de subtarefas de "
                "LongBench/ZeroSCROLLS, então a seleção casa casos antigos por id e sha256 do contexto, não por posição."
            ),
            "step1_download_pool_outside_repo": (
                "python scripts/download_benchmark_datasets.py --output-dir /CAMINHO/fora/do/repo/pool_novo "
                "--benchmarks longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization --limit 800"
            ),
            "step2_freeze_with_exact_tiktoken": (
                f"python {Path(__file__).resolve()} --pool-dir /CAMINHO/fora/do/repo/pool_novo "
                f"--require-exact-tokens --target-per-benchmark {args.target_per_benchmark} "
                f"--min-per-benchmark {args.min_per_benchmark} --num-ctx {args.num_ctx} --seed {args.seed} "
                f"--out-dir /CAMINHO/fora/do/repo/casos_congelados"
            ),
            "step3_verify_status": "Exigir status == 'complete_all_targets_met' (ou 'partial_minimum_met_target_not_reached' aprovado pelo orientador) e selected_total >= 180.",
        },
    }
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["manifest_sha256_canonical_without_field"] = sha256_bytes(canonical)

    mpath = out_dir / "casos_novos_manifesto.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "casos_novos_manifesto.sha256").write_text(
        f"{file_sha256(mpath)}  casos_novos_manifesto.json\n", encoding="utf-8"
    )
    print(json.dumps({
        "manifest": str(mpath),
        "manifest_file_sha256": file_sha256(mpath),
        "status": manifest["status"],
        "selected_total": manifest["selected_total"],
        "token_count_method": tc.mode_used,
        "pool_dir": str(pool_dir),
        "per_benchmark_selected": {b: s["selected_count"] for b, s in manifest["per_benchmark"].items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
