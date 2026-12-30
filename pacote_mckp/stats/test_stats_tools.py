from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import csv
import json
import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import reanalisar as ra
import congelar_casos as cc

N20_REL = Path("tests/ollama-local/benchmark_mckp_ctx2048_n20_v8/runs/llama3.1-8b-instruct-q8_0/ctx-2048/benchmark_results.csv")


def find_test_repo_root() -> Path:
    env_root = os.environ.get("MCKP_TEST_REPO_ROOT")
    cands = []
    if env_root:
        cands.append(Path(env_root).resolve())
    for p in [HERE] + list(HERE.parents):
        cands.append(p)
        # work-friday/stats ou pacote_mckp/stats dentro de layout com repo/ irmao
        if len(p.parents) >= 1:
            cands.append(p.parent / "repo")
            cands.append(p / "repo")
    for c in cands:
        if (c / N20_REL).exists():
            return c
    pytest.skip("CSV benchmark_mckp_ctx2048_n20_v8 nao encontrado para reanalisar.py (defina MCKP_TEST_REPO_ROOT)")


class FakeCounter:
    is_estimate = True
    mode_used = "fake_estimate_for_test"

    def count(self, text: str) -> int:
        return max(1, len(text) // 4)


def test_holm_known_values():
    assert ra.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ra.holm_adjust([0.2, 0.2]) == pytest.approx([0.4, 0.4])


def test_real_n20_results_match_spec_r7(tmp_path):
    repo = find_test_repo_root()
    out_dir = tmp_path / "re_out"
    r = subprocess.run(
        [sys.executable, "-B", str(HERE / "reanalisar.py"), "--repo-root", str(repo), "--out-dir", str(out_dir), "--bootstrap-n", "200"],
        capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=120,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    d = json.loads((out_dir / "resultados_2048.json").read_text(encoding="utf-8"))
    assert d["binding_rule_audit"]["n_binding"] == 115
    assert d["binding_rule_audit"]["conjunto_identico_a_budget_fixo_1250"] is True
    assert d["pilot_overlap_audit"]["overlap_count"] == 58
    assert d["pilot_overlap_audit"]["posterior_count"] == 57
    assert d["pilot_overlap_audit"]["score_mismatches_on_shared_70_cases_all_3_strategies"] == []

    b115 = d["slices"]["antigos_n20_binding_115"]["pairs"]
    mu = b115["mckp__vs__mckp_uniform_control"]
    mr = b115["mckp__vs__raw"]
    assert mu["mean_a"] == pytest.approx(0.3763, abs=1e-4)
    assert mu["mean_b"] == pytest.approx(0.3254, abs=1e-4)
    assert mr["mean_b"] == pytest.approx(0.2943, abs=1e-4)
    assert mu["wilcoxon"]["principal_aproximado"]["pvalue"] == pytest.approx(0.052220, abs=1e-6)
    assert mu["wilcoxon"]["exato"]["pvalue"] == pytest.approx(0.052990, abs=1e-6)
    assert mu["holm_family_mckp_vs_uniform_and_raw"]["adjusted_p_approx"] == pytest.approx(0.052220, abs=1e-6)
    assert mr["holm_family_mckp_vs_uniform_and_raw"]["adjusted_p_approx"] == pytest.approx(0.030529, abs=1e-6)

    p57 = d["slices"]["posteriores_57_dentro_n20"]["pairs"]["mckp__vs__mckp_uniform_control"]
    assert p57["mean_delta"] == pytest.approx(0.0322, abs=1e-4)
    assert p57["wilcoxon"]["principal_aproximado"]["pvalue"] == pytest.approx(0.509111, abs=1e-6)

    assert d["slices"]["novos"]["n_cases_in_slice"] == 0
    b21 = d["results_8192"]["thesis_source_v6"]["binding_21"]
    assert b21["n_cases_in_slice"] == 21
    assert b21["means_all"]["mckp"]["mean"] == pytest.approx(0.2945, abs=1e-4)
    assert b21["means_all"]["mckp_uniform_control"]["mean"] == pytest.approx(0.3188, abs=1e-4)
    assert d["results_8192"]["n20_v8_incomplete"]["has_benchmark_results_csv"] is False


def _synthetic_pool(tmp_path: Path, rows_per_bench: int = 110):
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    old_ref = {
        "old_140_ids_per_benchmark": set(),
        "old_140_bare_ids": set(),
        "old_document_hashes": set(),
        "old_case_hashes": set(),
        "pilot_58_dataset_ids": {"p0"},
        "posterior_57_dataset_ids": {"p1"},
    }
    for b in cc.BINDING_BENCHMARKS:
        lines = []
        for i in range(rows_per_bench):
            ctx = f"documento {b} {i} " + ("conteúdo longo para passar do orçamento " * 400)
            if i in (80, 81):
                ctx = f"documento {b} 79 " + ("conteúdo longo para passar do orçamento " * 400)
            row = {
                "id": f"{b}_id_{i}",
                "context": ctx,
                "query": f"Qual a pergunta {i}?",
                "answers": ["resposta"],
                "metadata": {"source": "synthetic_fixture"},
            }
            if i == 0:
                old_ref["old_140_ids_per_benchmark"].add((b, row["id"]))
                old_ref["old_140_bare_ids"].add(row["id"])
                old_ref["old_document_hashes"].add(cc.sha256_text(ctx))
                old_ref["old_case_hashes"].add(cc.sha256_text(ctx + "\0" + row["query"]))
            lines.append(json.dumps(row, ensure_ascii=False))
        (pool_dir / f"{b}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pool_dir, old_ref


def test_freeze_selects_300_unique_new_and_zero_overlap(tmp_path):
    pool_dir, old_ref = _synthetic_pool(tmp_path)
    out1 = tmp_path / "out1"
    out1.mkdir()
    kw = dict(
        pool_dir=pool_dir,
        old_ref=old_ref,
        tc=FakeCounter(),
        repo=find_test_repo_root(),
        target_per_benchmark=50,
        min_per_benchmark=30,
        budget_override=1200,
        seed=42,
    )
    r1 = cc.run_selection(**kw)
    r2 = cc.run_selection(**kw)
    assert r1["status"] == "complete_all_targets_met"
    assert r1["selected_total"] == 300
    for b in cc.BINDING_BENCHMARKS:
        assert r1["per_benchmark"][b]["selected_count"] == 50
        assert [c["row_id"] for c in r1["_selected"][b]] == [c["row_id"] for c in r2["_selected"][b]]

    files = cc.write_frozen_datasets(out1, r1["_selected"], pool_dir)
    assert len(files) == 6
    for b, info in files.items():
        rows = cc.read_jsonl(Path(info["path"]))
        assert len(rows) == 50
        assert info["sha256"] == cc.file_sha256(Path(info["path"]))

    pool_small = tmp_path / "pool_small"
    pool_small.mkdir()
    for b in cc.BINDING_BENCHMARKS:
        lines = (pool_dir / f"{b}.jsonl").read_text(encoding="utf-8").splitlines()[:20]
        (pool_small / f"{b}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    r_small = cc.run_selection(
        pool_dir=pool_small, old_ref=old_ref, tc=FakeCounter(), repo=kw["repo"],
        target_per_benchmark=50, min_per_benchmark=30, budget_override=1200,
    )
    assert r_small["status"] == "incomplete_insufficient_pool"
    assert r_small["selected_total"] < 300

    with pytest.raises(RuntimeError):
        cc.run_selection(
            pool_dir=pool_dir, old_ref=old_ref, tc=FakeCounter(), repo=kw["repo"],
            budget_override=1200, require_exact_tokens=True,
        )


def test_old_115_exported_frozen_integrity():
    out = HERE / "old_115_frozen_datasets"
    files = list(out.glob("*.jsonl"))
    assert files
    total = 0
    for fp in files:
        rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        total += len(rows)
        assert all(r.get("metadata", {}).get("frozen_case_id") for r in rows)
    assert total == 115
    assert not (out / "triviaqa.jsonl").exists()


def test_reanalisar_com_new_csv_separa_novos_e_somado(tmp_path):
    repo = find_test_repo_root()
    out = tmp_path / "out_new"
    new_csv = tmp_path / "new_results.csv"
    rows = []
    for b in cc.BINDING_BENCHMARKS:
        for i in range(10):
            for s in ("raw", "mckp", "mckp_uniform_control"):
                rows.append({
                    "benchmark": b,
                    "test_case": f"{b}_{i}",
                    "strategy": f"{s}_llama_test",
                    "score": "0.6" if s == "mckp" else "0.4",
                    "cost_original_tokens": "5000",
                    "mckp_budget_tokens": "1240" if s != "raw" else "",
                    "mckp_actual_context_tokens": "1200" if s != "raw" else "",
                    "cost_compressed_tokens": "1200",
                    "dataset_id": f"NEW-{b}-{i}",
                    "context_chars": "20000",
                    "error": "",
                    "mckp_actual_prompt_within_budget": "1",
                    "mckp_num_partitions": "9",
                    "mckp_total_value": "12.5",
                })
    with new_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    r = subprocess.run(
        [sys.executable, "-B", str(HERE / "reanalisar.py"), "--repo-root", str(repo), "--new-csv", str(new_csv), "--out-dir", str(out), "--bootstrap-n", "50"],
        capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=120,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    d = json.loads((out / "resultados_2048.json").read_text(encoding="utf-8"))
    assert d["slices"]["novos"]["n_cases_in_slice"] == 60
    assert d["slices"]["somado_antigos_115_mais_novos"]["n_cases_in_slice"] == 175
    p_novos = d["slices"]["novos"]["pairs"]["mckp__vs__mckp_uniform_control"]
    assert "holm_family_mckp_vs_uniform_and_raw" not in p_novos
