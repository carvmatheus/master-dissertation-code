from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import empacotar_anonimo as ea

ALL_TOKENS = ["matheus", "cardoso", "carvmatheus", "mathcardoso", "pesc", "coppe", "ufrj", "/users/"]


def build_fixture(src: Path) -> None:
    (src / "ref_docs").mkdir(parents=True)
    (src / "ref_docs" / "referencia.pdf").write_bytes(b"%PDF-1.4 fake com Matheus Cardoso")
    (src / "ref_docs" / "bibliografia_completa.bib").write_text("@article{a, author={Matheus Cardoso}}")

    (src / "MASTER_THESIS_REVISADA").mkdir()
    (src / "MASTER_THESIS_REVISADA" / "Conclusion.tex").write_text("\\author{Matheus Cardoso} PESC/COPPE/UFRJ")

    (src / "pdfs").mkdir()
    (src / "pdfs" / "Master_Thesis_Matheus_Cardoso.pdf").write_bytes(b"%PDF-1.4 /Author (Matheus Cardoso)")

    (src / "runs" / "r1").mkdir(parents=True)
    (src / "runs" / "r1" / "run_manifest.json").write_text(json.dumps({
        "model": "llama3.1:8b-instruct-q8_0",
        "command": ["/Users/matheus.cardoso/Mobile Documents/matheus/repo/python", "run.py"],
        "github": "https://github.com/carvmatheus/master-dissertation-code",
    }))
    # Manifesto limpo DEVE ser preservado e continuar JSON válido.
    (src / "runs" / "r1" / "clean_manifest.json").write_text(json.dumps({"model": "ok", "num_ctx": 2048}))

    (src / "logs").mkdir()
    (src / "logs" / "run.log").write_text("Running from /Users/mathcardoso/Documents/projetos\n")
    (src / "logs" / "clean.log").write_text("Running step 1 OK\n")

    (src / "scripts").mkdir()
    (src / "scripts" / "config.py").write_text(
        "# Autor: Matheus Cardoso\n"
        "GITHUB = 'https://github.com/carvmatheus/master-dissertation-code'\n"
        "HOME_DIR = '/Users/mathcardoso/Library/Mobile Documents/Documentos de matheus'\n"
        "INST = 'PESC/COPPE/UFRJ'\n"
        "def soma(a, b):\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    (src / "dados_matheus").mkdir()
    (src / "dados_matheus" / "README_Cardoso.md").write_text("# Manual de Matheus — repo carvmatheus", encoding="utf-8")

    (src / "bin").mkdir()
    (src / "bin" / "blob_com_nome.bin").write_bytes(b"\xff\xfe\x00Matheus carvmatheus \x80\x81")

    (src / ".git").mkdir()
    (src / ".git" / "config").write_text("[user]\n name = Matheus Cardoso\n")


def test_fixture_pacote_com_zero_ocorrencias(tmp_path):
    src = tmp_path / "fonte"
    dst = tmp_path / "pacote_anonimo"
    src.mkdir()
    build_fixture(src)
    report_path = tmp_path / "relatorio-anonimato.json"

    report = ea.empacotar(src, dst, report_path=report_path)
    assert report["anonimato_zero_comprovado"] is True

    # Relatório fora do pacote e contém evidências antes > 0 e depois == 0.
    assert report_path.exists()
    assert not ea.is_inside_path(report_path, dst)
    assert report["antes_varredura_na_origem"]["total_content_occurrences"] > 0
    assert report["depois_varredura_no_pacote"]["total_content_occurrences"] == 0
    assert report["depois_varredura_no_pacote"]["total_path_occurrences"] == 0
    assert report["depois_varredura_no_pacote"]["pdf_files_count"] == 0
    assert report["depois_varredura_no_pacote"]["git_dirs_found"] == []

    # Scan independente e simples (sem usar a função do script) byte por byte e em nomes.
    all_names = []
    for p in dst.rglob("*"):
        all_names.append(str(p.relative_to(dst)).lower())
        if p.is_file():
            raw = p.read_bytes().lower()
            for tok in ALL_TOKENS:
                assert tok.encode("ascii") not in raw, f"token {tok} encontrado em {p.relative_to(dst)}"
    joined_names = "\n".join(all_names)
    for tok in ALL_TOKENS:
        assert tok not in joined_names, f"token {tok} em nome de arquivo/pasta"

    # Exclusões exigidas
    assert not (dst / "ref_docs").exists()
    assert not (dst / "MASTER_THESIS_REVISADA").exists()
    assert not (dst / ".git").exists()
    assert list(dst.rglob("*.pdf")) == []
    assert not (dst / "runs/r1/run_manifest.json").exists(), "manifesto com /Users/ e autoria deveria ter sido removido"
    assert not (dst / "bin/blob_com_nome.bin").exists(), "binário com identificadores deveria ter sido removido"
    assert not (dst / "dados_matheus").exists()
    assert (dst / "dados_anonymous" / "README_anonymous.md").exists(), "rename de pasta e arquivo com autoria falhou"

    # Preservação de arquivos limpos e funcionalidade do código sanitizado
    clean_manifest = json.loads((dst / "runs/r1/clean_manifest.json").read_text())
    assert clean_manifest == {"model": "ok", "num_ctx": 2048}
    assert (dst / "logs/clean.log").exists()
    assert not (dst / "logs/run.log").exists()

    cfg_path = dst / "scripts/config.py"
    spec = importlib.util.spec_from_file_location("anon_config", cfg_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.soma(2, 3) == 5
    assert mod.HOME_DIR.startswith("<HOME>")

    # Relatório lista os itens removidos e não está dentro do pacote
    removed_paths = [x["path"] for x in report["acoes_realizadas"]["arquivos_removidos_ou_nao_copiados"]]
    assert any("run_manifest.json" in p for p in removed_paths)
    assert any("Master_Thesis_Matheus_Cardoso.pdf" in p for p in removed_paths)
    assert len(report["acoes_realizadas"]["caminhos_renomeados"]) >= 1
    assert {r["to"] for r in report["acoes_realizadas"]["caminhos_renomeados"]} == {"dados_anonymous/README_anonymous.md"}


def test_relatorio_dentro_do_pacote_rejeitado_e_cli(tmp_path):
    src = tmp_path / "src2"
    src.mkdir()
    build_fixture(src)
    dst = tmp_path / "dst2"
    with pytest.raises(ValueError):
        ea.empacotar(src, dst, report_path=dst / "relatorio.json")

    # CLI real via subprocesso
    dst_cli = tmp_path / "dst_cli"
    rep_cli = tmp_path / "rep_cli.json"
    r = subprocess.run(
        [sys.executable, "-B", str(HERE / "empacotar_anonimo.py"), str(src), str(dst_cli), "--report-path", str(rep_cli)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert rep_cli.exists()
    out_json = json.loads(r.stdout)
    assert out_json["anonimato_zero_comprovado"] is True
    assert out_json["after_content_occurrences"] == 0
    assert out_json["after_path_occurrences"] == 0


def test_scan_streaming_conta_token_cruzando_fronteira_de_4mb(tmp_path):
    chunk = 4 * 1024 * 1024
    p = tmp_path / "grande.csv"
    # Coloca "Matheus" começando exatamente 3 bytes antes do corte de 4 MB e outro em carvmatheus logo após
    prefix = b"x" * (chunk - 3)
    middle = b"Matheus"  # 4 bytes na janela anterior e 3 no próximo pedaço de leitura
    suffix = b"y" * 10 + b"CARVMATHEUS" + b"z" * (4 * 1024 * 1024)
    p.write_bytes(prefix + middle + suffix)
    expected = p.read_bytes().lower().count(b"matheus")
    res = ea.scan_file_occurrences(p)
    # "carvmatheus" também contém a substring "matheus"; contamos substring como o verificador.
    assert res.get("matheus", 0) == expected == 2
    assert res.get("carvmatheus", 0) == 1
