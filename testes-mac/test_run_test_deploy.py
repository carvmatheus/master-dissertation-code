"""Testes do run-test-deploy.sh com um `ollama` e um Python de mentira."""
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from ollama_de_mentira import MODELOS, Mentira

RAIZ = Path(__file__).resolve().parent.parent
OLLAMA = r"""#!/bin/sh
echo "$*" >> "$CAIXA/chamadas"
case "$1" in
  list) echo "NAME ID"; sed 's/$/ abc/' "$CAIXA/tags" ;;
  pull) if [ -f "$CAIXA/sem-rede" ]; then exit 1; fi; echo "$2" >> "$CAIXA/tags" ;;
esac
"""
DISCO = """#!/bin/sh
echo cabecalho
echo "disco 1 1 $(cat "$CAIXA/livre") 1% /"
"""
PYTHON = r"""#!/bin/sh
case "$*" in *--checar-compressores*) [ -n "$KMP_DUPLICATE_LIB_OK" ] && exit 0; exit 134 ;; esac
echo "$*" >> "$CAIXA/python"
case "$*" in *rodar_cenarios.py*) exit "$(cat "$CAIXA/codigo")" ;; esac
"""


@pytest.fixture
def caixa(tmp_path):
    repo = tmp_path / "repo com espaço"
    (repo / "testes-mac").mkdir(parents=True)
    shutil.copy(RAIZ / "run-test-deploy.sh", repo)
    shutil.copy(RAIZ / "testes-mac/requirements.txt", repo / "testes-mac")
    bins = tmp_path / "bin"
    venv = repo / ".venv-testes-mac"
    (venv / "bin").mkdir(parents=True)
    bins.mkdir()
    for alvo, texto in ((bins / "ollama", OLLAMA), (venv / "bin/python", PYTHON), (bins / "sleep", "#!/bin/sh\n"), (bins / "df", DISCO)):
        alvo.write_text(texto)
        alvo.chmod(0o755)
    marca = subprocess.run(["cksum"], stdin=open(RAIZ / "testes-mac/requirements.txt"), capture_output=True, text=True)
    (venv / ".pronto").write_text(marca.stdout)
    (tmp_path / "tags").write_text("")
    (tmp_path / "codigo").write_text("0")
    (tmp_path / "livre").write_text(str(200 * 1024 * 1024))
    s = Mentira()
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def rodar(*args):
        env = {**os.environ, "CAIXA": str(tmp_path), "SEM_ALERTA": "1", "OLLAMA_BASE_URL": s.url,
               "PATH": f"{bins}:{os.environ['PATH']}", "HOME": str(tmp_path)}
        r = subprocess.run([str(repo / "run-test-deploy.sh"), *args], env=env, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=60)
        return r.returncode, r.stdout + r.stderr

    yield tmp_path, rodar
    s.shutdown()
    s.server_close()


def baixados(pasta):
    return [x.split()[1] for x in (pasta / "chamadas").read_text().splitlines() if x.startswith("pull")]


def test_baixa_os_cinco_uma_vez_so(caixa):
    pasta, rodar = caixa
    assert rodar("--baixar")[0] == 0
    assert sorted(baixados(pasta)) == sorted(MODELOS)
    assert not (pasta / "python").exists()  # só baixou, não testou
    assert rodar("--baixar")[0] == 0
    assert len(baixados(pasta)) == 5


def test_um_modelo_so_baixa_o_dele_e_repassa_a_opcao(caixa):
    pasta, rodar = caixa
    assert rodar("--modelo", "gpt-oss:20b", "--max", "2")[0] == 0
    assert baixados(pasta) == ["gpt-oss:20b"]
    assert "--modelo gpt-oss:20b --max 2" in (pasta / "python").read_text()


@pytest.mark.parametrize("codigo", [0, 3, 130])
def test_devolve_o_codigo_do_programa_e_solta_os_modelos(caixa, codigo):
    pasta, rodar = caixa
    (pasta / "codigo").write_text(str(codigo))
    assert rodar()[0] == codigo
    chamadas = (pasta / "chamadas").read_text()
    assert all(f"stop {m}" in chamadas for m in MODELOS)


def test_download_que_falha_para_com_explicacao(caixa):
    pasta, rodar = caixa
    (pasta / "sem-rede").touch()
    codigo, texto = rodar()
    assert codigo == 4 and "continua de onde parou" in texto
    assert len(baixados(pasta)) == 3 and not (pasta / "python").exists()


def test_disco_cheio_para_antes_de_baixar(caixa):
    pasta, rodar = caixa
    (pasta / "livre").write_text(str(50 * 1024 * 1024))
    codigo, texto = rodar("--baixar")
    assert codigo == 4 and "50 GB livres" in texto
    assert baixados(pasta) == []


def test_opcao_errada(caixa):
    assert caixa[1]("--nada")[0] == 4
    assert caixa[1]("--modelo")[0] == 4


def test_queda_do_programa_e_explicada(caixa):
    pasta, rodar = caixa
    (pasta / "codigo").write_text("139")
    codigo, texto = rodar()
    assert codigo == 4 and "--pular" in texto


def test_queda_na_preparacao_tenta_com_uma_thread(caixa):
    pasta, rodar = caixa
    venv = pasta / "repo com espaço/.venv-testes-mac"
    (venv / ".pronto").unlink()
    assert rodar("--baixar")[0] == 0
    assert "OMP_NUM_THREADS=1" in (venv / ".ajuste").read_text()
    assert (venv / ".pronto").exists()
