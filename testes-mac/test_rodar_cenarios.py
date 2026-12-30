"""Testes do rodar_cenarios.py. Usam um Ollama de mentira: nenhum modelo é chamado."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rodar_cenarios as rc  # noqa: E402
from ollama_de_mentira import Mentira  # noqa: E402

DADOS = json.loads(rc.CENARIOS.read_text(encoding="utf-8"))
LEVES = [c for c in DADOS["cenarios"]
         if c["estrategia"] == "raw" and c["modelo"] in ("qwen3:30b-a3b", "gpt-oss:20b")]
LLAMA = "llama3.1:8b-instruct-q8_0"


@pytest.fixture
def ollama(monkeypatch):
    s = Mentira()
    rc.threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_BASE_URL", s.url)
    monkeypatch.setenv("SEM_ALERTA", "1")
    yield s
    s.shutdown()
    s.server_close()


@pytest.fixture
def curto(tmp_path, monkeypatch):
    """Cinco cenários sem compressor pesado: três do qwen3 e dois do gpt-oss."""
    qwen = [c for c in LEVES if c["modelo"].startswith("qwen3")][:3]
    gpt = [c for c in LEVES if c["modelo"].startswith("gpt-oss")][:2]
    assert len(qwen) == 3 and len(gpt) == 2
    arq = tmp_path / "cenarios.json"
    arq.write_text(json.dumps({**DADOS, "cenarios": qwen + gpt}), encoding="utf-8")
    monkeypatch.setattr(rc, "CENARIOS", arq)
    antes = {s: signal.getsignal(s) for s in rc.SINAIS}
    yield tmp_path / "saida", qwen + gpt
    for s, f in antes.items():
        signal.signal(s, f)


def chamar(saida, *args):
    return rc.main(["--saida", str(saida), *args])


def linhas(saida):
    return [json.loads(x) for x in (saida / "estado.jsonl").read_text().splitlines()]


# --- lista fechada


def test_lista_tem_so_os_513_cenarios_com_problema():
    por_modelo = rc.Counter(c["modelo"] for c in DADOS["cenarios"])
    assert por_modelo == {LLAMA: 11, "gpt-oss:20b": 74, "qwen3:30b-a3b": 199,
                          "gemma4:26b-mlx": 181, "deepseek-r1:32b": 48}
    ids = [c["id"] for c in DADOS["cenarios"]]
    assert len(set(ids)) == len(ids) == 513
    assert all(c["problema"] and c["caso"] in DADOS["casos"] for c in DADOS["cenarios"])


# --- retomada


def test_roda_tudo_e_na_segunda_vez_nao_chama_o_modelo(ollama, curto):
    saida, cenarios = curto
    assert chamar(saida) == 0
    assert len(ollama.pedidos) == 5
    assert chamar(saida) == 0
    assert len(ollama.pedidos) == 5
    assert (saida / "resultados-mac.zip").exists()


def test_para_no_problema_salva_e_retoma_do_ponto(ollama, curto):
    saida, cenarios = curto
    ollama.regra = lambda corpo, n: {"http": 500, "erro": "falta de memoria"} if n == 3 else {}
    assert chamar(saida) == rc.SAIU_PROBLEMA
    assert [x["status"] for x in linhas(saida)] == ["ok", "ok", "problema"]
    assert "falta de memoria" in (saida / "ULTIMO-ALERTA.txt").read_text()
    ollama.pedidos.clear()
    ollama.regra = lambda corpo, n: {}
    assert chamar(saida) == 0
    assert len(ollama.pedidos) == 3  # o que parou e os dois que nem tinham começado
    assert [x["id"] for x in linhas(saida) if x["status"] == "ok"] == [c["id"] for c in cenarios]


def test_pular_segue_sem_repetir_e_pulados_volta_neles(ollama, curto):
    saida, cenarios = curto
    ollama.regra = lambda corpo, n: {"http": 500} if n == 1 else {}
    assert chamar(saida) == rc.SAIU_PROBLEMA
    assert chamar(saida, "--pular") == 0
    assert len(ollama.pedidos) == 5
    assert chamar(saida) == 0  # o pulado não volta sozinho
    assert len(ollama.pedidos) == 5
    assert chamar(saida, "--pulados") == 0
    assert len(ollama.pedidos) == 6
    assert linhas(saida)[-1]["id"] == cenarios[0]["id"]


def test_max_e_modelo(ollama, curto):
    saida, cenarios = curto
    assert chamar(saida, "--modelo", "gpt-oss:20b", "--max", "1") == 0
    assert [x["id"] for x in linhas(saida)] == [cenarios[3]["id"]]


def test_status_nao_chama_o_ollama(curto, capsys, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    assert chamar(curto[0], "--status") == 0
    assert "TOTAL" in capsys.readouterr().out


# --- estado em disco


def test_ok_nunca_e_rebaixado(tmp_path):
    e = rc.Estado(tmp_path)
    e.gravar({"id": "a", "status": "ok"})
    e.gravar({"id": "a", "status": "problema"})
    assert rc.Estado(tmp_path).status("a") == "ok"


def test_linha_cortada_no_fim_e_descartada(tmp_path):
    e = rc.Estado(tmp_path)
    e.gravar({"id": "a", "status": "ok"})
    with e.arquivo.open("a") as f:
        f.write('{"id": "b", "sta')
    novo = rc.Estado(tmp_path)
    assert (novo.status("a"), novo.status("b")) == ("ok", "falta")
    novo.gravar({"id": "b", "status": "ok"})
    assert rc.Estado(tmp_path).status("b") == "ok"


def test_linha_ruim_no_meio_para_sem_apagar_nada(tmp_path):
    arq = tmp_path / "estado.jsonl"
    arq.write_text('{"id": "a", "status": "ok"}\nlixo\n{"id": "b", "status": "ok"}\n')
    antes = arq.read_bytes()
    with pytest.raises(rc.Problema):
        rc.Estado(tmp_path)
    assert arq.read_bytes() == antes


def test_duas_rodadas_ao_mesmo_tempo(ollama, curto):
    with rc.trava(curto[0]):
        assert chamar(curto[0]) == rc.SAIU_AMBIENTE
    assert ollama.pedidos == []


# --- detecção de problema


@pytest.mark.parametrize("regra, tipo", [
    ({"cair": True}, "erro_ollama"),
    ({"http": 404, "erro": "model not found"}, "erro_ollama"),
    ({"prompt": 100_000, "saida": 300}, "janela_estourada"),
])
def test_tipos_de_problema(ollama, curto, regra, tipo):
    ollama.regra = lambda corpo, n: regra
    assert chamar(curto[0], "--modelo", "qwen3:30b-a3b") == rc.SAIU_PROBLEMA
    assert linhas(curto[0])[-1]["problema"] == tipo


def test_tempo_esgotado(ollama, curto):
    ollama.regra = lambda corpo, n: {"dormir": 3}
    assert chamar(curto[0], "--espera", "1") == rc.SAIU_PROBLEMA
    assert linhas(curto[0])[-1]["problema"] == "tempo_esgotado"


def test_vazia_tenta_sem_raciocinio_e_anota(ollama, curto):
    ollama.regra = lambda corpo, n: {} if "think" in corpo else {"texto": "", "saida": 4096, "fim": "length"}
    assert chamar(curto[0]) == 0
    assert all(x["config"] == "limite_4096_sem_raciocinio" for x in linhas(curto[0]))
    niveis = {p["model"]: p["think"] for p in ollama.pedidos if "think" in p}
    assert niveis == {"qwen3:30b-a3b": False, "gpt-oss:20b": "low"}


def test_vazia_nas_duas_tentativas_para(ollama, curto):
    ollama.regra = lambda corpo, n: {"texto": " ", "saida": 4096, "fim": "length"}
    assert chamar(curto[0]) == rc.SAIU_PROBLEMA
    assert len(ollama.pedidos) == 2
    assert linhas(curto[0])[-1]["problema"] == "resposta_vazia"


def test_modelo_que_falta_para_antes_de_rodar(ollama, curto):
    ollama.modelos = [LLAMA]
    assert chamar(curto[0]) == rc.SAIU_AMBIENTE
    assert ollama.pedidos == []


def test_parametros_enviados(ollama, curto):
    assert chamar(curto[0], "--max", "1") == 0
    p = ollama.pedidos[0]
    assert p["shift"] is False and "think" not in p
    assert (p["options"]["num_predict"], p["options"]["temperature"], p["options"]["seed"]) == (4096, 0, 42)
    assert p["options"]["num_ctx"] == curto[1][0]["ctx"]


def test_mckp_mantem_a_configuracao_original():
    plano = rc.tentativas(LLAMA, "mckp")
    assert len(plano) == 1 and plano[0]["limite"] == 500 and plano[0]["pensar"] is None


# --- interrupção


def test_ctrl_c_sai_logo_e_guarda_o_que_terminou(ollama, tmp_path):
    ollama.regra = lambda corpo, n: {"dormir": 30} if n >= 3 else {}
    p = subprocess.Popen(
        [sys.executable, str(rc.AQUI / "rodar_cenarios.py"), "--saida", str(tmp_path),
         "--modelo", "qwen3:30b-a3b"],
        env=dict(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fim = time.time() + 90
    while len(ollama.pedidos) < 3 and time.time() < fim and p.poll() is None:
        time.sleep(0.2)
    p.send_signal(signal.SIGINT)
    assert p.wait(timeout=10) == rc.SAIU_INTERROMPIDO
    guardados = [x["id"] for x in linhas(tmp_path)]
    assert guardados and all(x["status"] == "ok" for x in linhas(tmp_path))
    assert len(set(guardados)) == len(guardados)


def test_queda_no_meio_fica_anotada_e_pode_ser_pulada(ollama, curto):
    saida, cenarios = curto
    saida.mkdir()
    (saida / "em-andamento.txt").write_text(cenarios[0]["id"])
    assert chamar(saida, "--pular") == 0
    assert len(ollama.pedidos) == 4
    assert linhas(saida)[0]["problema"] == "programa_caiu"
    assert not (saida / "em-andamento.txt").exists()
