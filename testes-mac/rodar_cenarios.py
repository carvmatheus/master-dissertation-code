#!/usr/bin/env python3
"""Roda de novo, um por um, só os cenários que deram problema nas rodadas originais.

- A lista fechada está em cenarios.json (texto, pergunta e resposta esperada de cada caso).
- Cada resultado bom é gravado em disco na hora. Quem já está "ok" nunca roda de novo.
- No primeiro problema o programa grava o estado, avisa e para (código de saída 3).

Uso normal: ./run-test-deploy.sh na raiz do repositório.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import http.client
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
PROJETO = RAIZ / "01-context-extension-comparison"
CENARIOS = AQUI / "cenarios.json"
GRADE_GEOMETRICA = AQUI / "grade_geometrica.json"
SAIDA_PADRAO = RAIZ / "resultados-mac"

SINAIS = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
SAIU_OK, SAIU_USO, SAIU_PROBLEMA, SAIU_AMBIENTE, SAIU_INTERROMPIDO = 0, 2, 3, 4, 130

# O texto enviado é montado com a mesma reserva de 500 tokens das rodadas originais.
# Só o teto de geração muda: é ele que esvaziava as respostas.
RESERVA_ORIGINAL = 500
LIMITE_NOVO = 4096
ESPERA_SEGUNDOS = 3600

ESTRATEGIAS_COM_COMPRESSAO_FIXA = {
    "raw", "sliding_window", "parallel_window", "rig", "cpc",
    "llmlingua", "llmlingua2", "selective_context",
}


class Problema(Exception):
    """Falha que precisa de atenção. `tipo` é curto; `detalhe` é para pessoas."""

    def __init__(self, tipo: str, detalhe: str, dados: dict | None = None):
        super().__init__(detalhe)
        self.tipo, self.detalhe, self.dados = tipo, detalhe, dados or {}


# --------------------------------------------------------------------------- estado


class Estado:
    """Diário em JSONL: uma linha por tentativa, gravada e sincronizada na hora."""

    def __init__(self, pasta: Path):
        self.pasta = pasta
        self.arquivo = pasta / "estado.jsonl"
        self.ultimo: dict[str, dict] = {}
        pasta.mkdir(parents=True, exist_ok=True)
        self._ler()

    def _ler(self) -> None:
        if not self.arquivo.exists():
            return
        bruto = self.arquivo.read_bytes()
        bons = 0
        for linha in bruto.splitlines(keepends=True):
            try:
                if not linha.endswith(b"\n"):
                    raise ValueError("linha incompleta")
                registro = json.loads(linha)
                chave, status = registro["id"], registro["status"]
            except (ValueError, KeyError, TypeError):
                if bons + len(linha) >= len(bruto):  # queda de energia no meio da gravação
                    (self.pasta / "estado-linha-incompleta.txt").write_bytes(linha)
                    with self.arquivo.open("r+b") as f:
                        f.truncate(bons)
                    print("AVISO: a última linha do estado estava incompleta e foi descartada.")
                    return
                raise Problema(
                    "estado_corrompido",
                    f"{self.arquivo} tem uma linha ilegível no meio. Nada foi alterado.",
                )
            bons += len(linha)
            # Um "ok" é definitivo: nenhuma linha posterior o rebaixa.
            if self.ultimo.get(chave, {}).get("status") != "ok" or status == "ok":
                self.ultimo[chave] = registro

    def status(self, chave: str) -> str:
        return self.ultimo.get(chave, {}).get("status", "falta")

    def gravar(self, registro: dict) -> None:
        linha = json.dumps(registro, ensure_ascii=False, default=str) + "\n"
        # Ctrl+C espera a gravação terminar.
        antes = signal.pthread_sigmask(signal.SIG_BLOCK, SINAIS)
        try:
            with self.arquivo.open("a", encoding="utf-8") as f:
                f.write(linha)
                f.flush()
                os.fsync(f.fileno())
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, antes)
        self.ultimo[registro["id"]] = registro


def anotar_queda(estado: Estado) -> None:
    """Se o programa morreu no meio de um cenário, registra isso para que --pular funcione."""
    marca = estado.pasta / "em-andamento.txt"
    if not marca.exists():
        return
    chave = marca.read_text(encoding="utf-8").strip()
    if chave and estado.status(chave) != "ok":
        estado.gravar({"id": chave, "status": "problema", "problema": "programa_caiu",
                       "detalhe": "O programa foi encerrado no meio deste teste.",
                       "quando": datetime.now().isoformat(timespec="seconds")})
        print(f"AVISO: na última vez o programa caiu durante {chave}.")
    marca.unlink()


def trava(pasta: Path):
    """Impede duas rodadas ao mesmo tempo. Some sozinha se o processo morrer."""
    pasta.mkdir(parents=True, exist_ok=True)
    f = (pasta / ".trava").open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise Problema("ja_rodando", "Já existe outra rodada em andamento neste computador.")
    return f


# --------------------------------------------------------------------------- Ollama


def base_ollama() -> str:
    url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return url.removesuffix("/v1").rstrip("/")


def ollama_get(caminho: str) -> dict:
    with urllib.request.urlopen(base_ollama() + caminho, timeout=10) as r:
        return json.loads(r.read().decode())


class Interceptador:
    """Fica entre o código original e o Ollama.

    Ajusta teto de geração, raciocínio e espera, e anota cada chamada. Assim o
    código das estratégias continua o mesmo das rodadas originais.
    """

    def __init__(self, espera: int = ESPERA_SEGUNDOS):
        self.original = urllib.request.urlopen
        self.espera = espera
        self.limite: int | None = None
        self.pensar: bool | str | None = None
        self.chamadas: list[dict] = []
        self._trava = threading.Lock()

    def instalar(self) -> None:
        urllib.request.urlopen = self

    def remover(self) -> None:
        urllib.request.urlopen = self.original

    def comecar(self, limite: int | None, pensar: bool | str | None) -> None:
        self.limite, self.pensar, self.chamadas = limite, pensar, []

    def __call__(self, pedido, *args, **kwargs):
        url = getattr(pedido, "full_url", pedido)
        if not str(url).endswith("/api/chat"):
            return self.original(pedido, *args, **kwargs)
        corpo = json.loads(pedido.data.decode())
        opcoes = corpo.setdefault("options", {})
        final = "num_predict" in opcoes  # a compressão por LLM não define teto
        if final and self.limite:
            opcoes["num_predict"] = self.limite
        if self.pensar is not None:
            corpo["think"] = self.pensar
        corpo["shift"] = False  # nunca descartar o começo do texto ao encher a janela
        novo = urllib.request.Request(
            url, data=json.dumps(corpo).encode(), headers=dict(pedido.headers), method="POST"
        )
        nota = {"tipo": "resposta" if final else "compressao", "num_ctx": opcoes.get("num_ctx")}
        with self._trava:
            self.chamadas.append(nota)
        inicio = time.time()
        try:
            with self.original(novo, timeout=self.espera) as r:
                bruto = r.read()
            dados = json.loads(bruto.decode())
        except urllib.error.HTTPError as exc:
            nota["erro"] = f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:400]}"
            nota["codigo"] = exc.code
            raise urllib.error.URLError(nota["erro"]) from exc
        except (OSError, ValueError, http.client.HTTPException) as exc:
            motivo = getattr(exc, "reason", exc)
            nota["erro"] = f"{type(motivo).__name__}: {motivo}"
            nota["tempo_esgotado"] = isinstance(motivo, TimeoutError)
            raise
        msg = dados.get("message") or {}
        nota.update(
            segundos=round(time.time() - inicio, 1),
            tokens_prompt=dados.get("prompt_eval_count"),
            tokens_saida=dados.get("eval_count"),
            motivo_fim=dados.get("done_reason"),
            vazia=not (msg.get("content") or "").strip(),
            chars_raciocinio=len(msg.get("thinking") or ""),
        )
        return _Resposta(bruto)


class _Resposta:
    def __init__(self, bruto: bytes):
        self._bruto = bruto

    def read(self) -> bytes:
        return self._bruto

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


# --------------------------------------------------------------------------- execução


def tentativas(modelo: str, estrategia: str) -> list[dict]:
    """Configurações, em ordem. A segunda só roda se a primeira voltar vazia."""
    if estrategia.startswith("mckp"):
        # Aqui a janela de 2.048 é o próprio experimento: nada muda além do código corrigido.
        return [{"limite": RESERVA_ORIGINAL, "pensar": None, "nome": "original_com_janela_corrigida"}]
    # gpt-oss não desliga o raciocínio; "low" é o nível mais baixo que ele aceita.
    desligado = "low" if modelo.startswith("gpt-oss") else False
    return [
        {"limite": LIMITE_NOVO, "pensar": None, "nome": "limite_4096"},
        {"limite": LIMITE_NOVO, "pensar": desligado, "nome": "limite_4096_sem_raciocinio"},
    ]


class Motor:
    """Liga os cenários às estratégias e às notas do código original."""

    def __init__(self):
        sys.path.insert(0, str(PROJETO))
        os.environ["OLLAMA_MAX_OUTPUT_TOKENS"] = str(RESERVA_ORIGINAL)
        os.environ.pop("MCKP_AUDIT_LOG", None)
        import run_benchmarks as rb
        from benchmarks.base import TestCase
        from benchmarks.longbench import LongBenchTasks
        from benchmarks.runner import BenchmarkRunner

        self.rb, self.TestCase = rb, TestCase
        self.longbench_interno = LongBenchTasks()
        # BenchmarkRunner cria a pasta de saída; aqui só interessam os avaliadores.
        self.avaliadores = BenchmarkRunner(output_dir=str(SAIDA_PADRAO)).benchmarks
        self._grupo, self._fns, self._opcoes_mckp = None, {}, {}

    def estrategia(self, c: dict):
        grupo = (c["modelo"], c["ctx"])
        if grupo != self._grupo:
            self._grupo, self._fns = grupo, {}
        chave = (c["estrategia"], c["rodada"])
        if chave not in self._fns:
            os.environ["OLLAMA_NUM_CTX"] = str(c["ctx"])
            modelo = "ollama/" + c["modelo"]
            nome = c["estrategia"]
            if nome == "mckp":
                grade = GRADE_GEOMETRICA if c["rodada"] == "mckp_grade_geometrica" else None
                cache = self._opcoes_mckp.setdefault(c["rodada"], {})
                fn = self.rb.create_mckp_strategy(
                    modelo, mu=0.1, budget_bucket=1, mckp_config=grade, option_cache=cache
                )
            else:
                fn = getattr(self.rb, f"create_{nome}_strategy")(modelo)
            self._fns[chave] = fn
        return self._fns[chave]

    def avaliar(self, c: dict, caso: dict) -> dict:
        av = (
            self.longbench_interno
            if caso["avaliador"] == "longbench_interno"
            else self.avaliadores[caso["benchmark"]]
        )
        tc = self.TestCase(
            name=caso["nome"], context=caso["context"], query=caso["query"],
            expected=caso["expected"], metadata=dict(caso["metadata"]),
        )
        guardado: dict = {}
        fn = self.estrategia(c)

        def com_resposta_inteira(contexto, pergunta):
            saida = fn(contexto, pergunta)
            guardado["resposta"] = getattr(saida, "answer", saida) or ""
            guardado["contexto_enviado"] = getattr(saida, "compressed_context", None)
            return saida

        r = av.run_single(tc, com_resposta_inteira, c["estrategia"])
        return {"score": r.score, "latencia_s": round(r.latency_ms / 1000, 1),
                "detalhes": r.details, **guardado}

    def descarregar(self, modelo: str) -> None:
        try:
            self.rb.set_ollama_model_loaded("ollama/" + modelo, 2048, loaded=False)
        except Exception:
            pass


def conferir(r: dict, chamadas: list[dict], ctx: int) -> tuple[str, str] | None:
    """Diz se o resultado tem problema. None quer dizer que está bom."""
    for ch in chamadas:
        if ch.get("erro"):
            if ch.get("tempo_esgotado"):
                return "tempo_esgotado", f"O modelo não respondeu a tempo ({ch['erro']})."
            return "erro_ollama", f"O Ollama devolveu erro: {ch['erro']}"
    d = r["detalhes"]
    if d.get("error"):
        tipo = "janela_estourada" if "janela" in str(d["error"]) else "erro_no_codigo"
        return tipo, str(d["error"])
    if not chamadas:
        return "sem_chamada", "Nenhuma chamada chegou ao Ollama."
    if d.get("mckp_num_compressor_failures"):
        return "compressor_falhou", f"Falha em compressor do MCKP: {d.get('mckp_compressor_failures')}"
    for ch in chamadas:
        usados = (ch.get("tokens_prompt") or 0) + (ch.get("tokens_saida") or 0)
        if ch.get("num_ctx") and usados > ch["num_ctx"]:
            return "janela_estourada", f"Prompt e resposta usaram {usados} tokens numa janela de {ch['num_ctx']}."
        if ch["tipo"] == "compressao" and ch.get("vazia"):
            return "resposta_vazia", "O modelo devolveu vazia a compressão do texto."
    if d.get("mckp_actual_prompt_within_budget") == 0:
        return "janela_estourada", "O prompt real passou do espaço reservado na janela."
    resposta = str(r.get("resposta") or "").strip()
    if not resposta:
        fim = chamadas[-1]
        return "resposta_vazia", (
            f"Resposta vazia depois de {fim.get('tokens_saida')} tokens "
            f"(motivo do fim: {fim.get('motivo_fim')})."
        )
    if resposta.startswith("[Erro"):
        return "erro_ollama", resposta[:300]
    return None


def pode_tentar_sem_raciocinio(tipo: str, detalhe: str) -> bool:
    return tipo == "resposta_vazia" or (tipo == "erro_ollama" and "context" in detalhe.lower())


def rodar_um(motor: Motor, rede: Interceptador, c: dict, caso: dict) -> dict:
    historico = []
    planos = tentativas(c["modelo"], c["estrategia"])
    for i, plano in enumerate(planos):
        rede.comecar(plano["limite"], plano["pensar"])
        r = motor.avaliar(c, caso)
        falha = conferir(r, rede.chamadas, c["ctx"])
        resumo = {"config": plano["nome"], "chamadas": list(rede.chamadas),
                  "latencia_s": r["latencia_s"]}
        if falha:
            resumo["problema"], resumo["detalhe"] = falha
        historico.append(resumo)
        if falha is None:
            break
        if i + 1 < len(planos) and pode_tentar_sem_raciocinio(*falha):
            print(f"      {falha[1]} Tentando com o raciocínio reduzido...", flush=True)
            continue
        raise Problema(falha[0], falha[1], {"tentativas": historico})

    fim = rede.chamadas[-1]
    detalhes = {k: v for k, v in r["detalhes"].items()
                if k.startswith(("cost_", "quality_", "mckp_", "parallel_", "validator_"))
                and k not in ("mckp_audit_record", "mckp_evaluated_option_set")}
    avisos = []
    if fim.get("motivo_fim") == "length":
        avisos.append("resposta_no_limite")
    if any(ch.get("vazia") for ch in rede.chamadas):
        avisos.append("resposta_parcial_vazia")
    antigo, novo = c["antes"].get("tokens_contexto"), detalhes.get("cost_compressed_tokens")
    if c["estrategia"] in ESTRATEGIAS_COM_COMPRESSAO_FIXA and antigo and novo and antigo != novo:
        avisos.append(f"contexto_mudou_{antigo}_para_{novo}_tokens")
    if detalhes.get("validator_error"):
        avisos.append("medidas_de_qualidade_falharam")
    return {
        "config": plano["nome"], "score": r["score"], "latencia_s": r["latencia_s"],
        "resposta": r["resposta"], "tentativas": historico, "avisos": avisos, "detalhes": detalhes,
    }


# --------------------------------------------------------------------------- avisos e relatórios


def avisar(titulo: str, texto: str) -> None:
    """Notificação e som no Mac. Em outros sistemas só toca o sino do terminal."""
    print("\a", end="", flush=True)
    if platform.system() != "Darwin" or os.environ.get("SEM_ALERTA"):
        return
    roteiro = ("on run a\n display notification (item 2 of a) with title (item 1 of a) "
               'sound name "Sosumi"\nend run')
    try:
        subprocess.run(["osascript", "-e", roteiro, titulo, texto[:200]], timeout=10, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["afplay", "/System/Library/Sounds/Sosumi.aiff"], timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def quadro(cenarios: list[dict], estado: Estado) -> str:
    linhas = [f"{'modelo':<28}{'total':>7}{'ok':>7}{'falta':>7}{'problema':>10}{'pulado':>8}"]
    soma: Counter = Counter()
    for m in dict.fromkeys(c["modelo"] for c in cenarios):
        n = Counter(estado.status(c["id"]) for c in cenarios if c["modelo"] == m)
        soma += n
        linhas.append(f"{m:<28}{sum(n.values()):>7}{n['ok']:>7}{n['falta']:>7}{n['problema']:>10}{n['pulado']:>8}")
    linhas.append(f"{'TOTAL':<28}{sum(soma.values()):>7}{soma['ok']:>7}{soma['falta']:>7}{soma['problema']:>10}{soma['pulado']:>8}")
    return "\n".join(linhas)


def relatorio(cenarios: list[dict], estado: Estado, ambiente: dict | None = None) -> None:
    pasta = estado.pasta
    with (pasta / "resumo.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rodada", "modelo", "janela", "estrategia", "caso", "problema_original",
                    "status", "config", "score_antes", "score_agora", "latencia_s", "avisos"])
        for c in cenarios:
            r = estado.ultimo.get(c["id"], {})
            w.writerow([c["id"], c["rodada"], c["modelo"], c["ctx"], c["estrategia"],
                        c["id"].rsplit("/", 1)[1], c["problema"], estado.status(c["id"]),
                        r.get("config", ""), c["antes"]["score"], r.get("score", ""),
                        r.get("latencia_s", ""), ";".join(r.get("avisos", []))])
    if ambiente:
        (pasta / "ambiente.json").write_text(json.dumps(ambiente, ensure_ascii=False, indent=2))
    alvo = pasta / "resultados-mac.zip"
    with zipfile.ZipFile(alvo, "w", zipfile.ZIP_DEFLATED) as z:
        for nome in ("estado.jsonl", "resumo.csv", "ambiente.json"):
            if (pasta / nome).exists():
                z.write(pasta / nome, nome)


def ler_ambiente(modelos: list[str]) -> dict:
    """Confere Ollama e modelos. Devolve versões e digests para o registro."""
    try:
        versao = ollama_get("/api/version").get("version")
        tags = {m["name"]: m for m in ollama_get("/api/tags").get("models", [])}
    except (OSError, ValueError) as exc:
        raise Problema("ollama_fora_do_ar", f"Não consegui falar com o Ollama em {base_ollama()}: {exc}")
    faltam = [m for m in modelos if m not in tags]
    if faltam:
        raise Problema("modelo_ausente", "Faltam modelos no Ollama: " + ", ".join(faltam)
                       + ". Rode ./run-test-deploy.sh --baixar")
    return {
        "ollama": versao, "sistema": platform.system(), "processador": platform.machine(),
        "python": platform.python_version(),
        "cenarios_sha256": hashlib.sha256(CENARIOS.read_bytes()).hexdigest(),
        "modelos": {m: {"digest": tags[m].get("digest"),
                        "quantizacao": (tags[m].get("details") or {}).get("quantization_level")}
                    for m in modelos},
    }


def tempo(segundos: float) -> str:
    h, m = divmod(int(segundos // 60), 60)
    return f"{h}h{m:02d}" if h else f"{m} min"


def rodar(args, dados: dict, cenarios: list[dict], estado: Estado) -> int:
    alvo = {"pulado"} if args.pulados else {"falta", "problema"}
    fila = [c for c in cenarios if estado.status(c["id"]) in alvo]
    if args.max:
        fila = fila[: args.max]
    prontos = sum(estado.status(c["id"]) == "ok" for c in cenarios)
    print(f"{prontos} de {len(cenarios)} já estão ok e não rodam de novo. Vou rodar {len(fila)} agora.")
    if not fila:
        relatorio(cenarios, estado)
        print(quadro(cenarios, estado))
        return SAIU_OK

    ambiente = ler_ambiente(list(dict.fromkeys(c["modelo"] for c in fila)))
    motor, rede = Motor(), Interceptador(args.espera)
    rede.instalar()
    modelo_atual, codigo, gastos = None, SAIU_OK, {}

    marca = estado.pasta / "em-andamento.txt"

    def interrompido(*_):
        # Sai na hora, sem esperar uma resposta que pode levar minutos: cada resultado já está em disco.
        print("\nInterrompido. O que já terminou está salvo; é só rodar de novo para continuar.", flush=True)
        marca.unlink(missing_ok=True)
        relatorio(cenarios, estado, ambiente)
        os._exit(SAIU_INTERROMPIDO)

    for sinal in SINAIS:
        signal.signal(sinal, interrompido)
    try:
        for n, c in enumerate(fila, 1):
            if c["modelo"] != modelo_atual:
                if modelo_atual:
                    motor.descarregar(modelo_atual)
                modelo_atual = c["modelo"]
                print(f"\n== {modelo_atual} ==", flush=True)
            print(f"[{n}/{len(fila)}] {c['id']}", flush=True)
            marca.write_text(c["id"], encoding="utf-8")
            base = {"id": c["id"], "quando": datetime.now().isoformat(timespec="seconds")}
            try:
                r = rodar_um(motor, rede, c, dados["casos"][c["caso"]])
            except Problema as p:
                estado.gravar({**base, "status": "problema", "problema": p.tipo,
                               "detalhe": p.detalhe, **p.dados})
                alertar_parada(c, p, estado, cenarios)
                codigo = SAIU_PROBLEMA
                break
            estado.gravar({**base, "status": "ok", "ollama": ambiente["ollama"],
                           "digest": ambiente["modelos"][modelo_atual]["digest"], **r})
            gastos.setdefault(modelo_atual, []).append(r["latencia_s"])
            media = sum(gastos[modelo_atual]) / len(gastos[modelo_atual])
            resta = sum(x["modelo"] == modelo_atual for x in fila[n:])
            aviso = f" | avisos: {', '.join(r['avisos'])}" if r["avisos"] else ""
            print(f"      ok | nota {c['antes']['score']:.2f} -> {r['score']:.2f} | {r['latencia_s']:.0f} s"
                  f" | faltam {resta} neste modelo, cerca de {tempo(media * resta)}{aviso}", flush=True)
    finally:
        rede.remover()
        marca.unlink(missing_ok=True)
        if modelo_atual:
            motor.descarregar(modelo_atual)
        relatorio(cenarios, estado, ambiente)
    if codigo == SAIU_OK:
        print("\n" + quadro(cenarios, estado))
        if not args.max:
            avisar("Testes MCKP", "Terminou sem problema.")
        print(f"\nArquivo para enviar: {estado.pasta / 'resultados-mac.zip'}")
    return codigo


def alertar_parada(c: dict, p: Problema, estado: Estado, cenarios: list[dict]) -> None:
    texto = "\n".join([
        "", "=" * 66, "PAROU: UM TESTE DEU PROBLEMA", "=" * 66,
        f"Cenário:  {c['id']}", f"Problema: {p.tipo}", f"Detalhe:  {p.detalhe}", "",
        quadro(cenarios, estado), "",
        f"Tudo que deu certo está salvo em {estado.arquivo}",
        "Para tentar este de novo e continuar:   ./run-test-deploy.sh",
        "Para deixar este de lado e continuar:   ./run-test-deploy.sh --pular", "=" * 66,
    ])
    print(texto, flush=True)
    (estado.pasta / "ULTIMO-ALERTA.txt").write_text(texto + "\n", encoding="utf-8")
    avisar("Testes MCKP pararam", f"{c['modelo']}: {p.detalhe}")


def pular(cenarios: list[dict], estado: Estado) -> int:
    parados = [c for c in cenarios if estado.status(c["id"]) == "problema"]
    if not parados:
        print("Não há cenário parado para pular.")
        return SAIU_OK
    for c in parados:
        anterior = estado.ultimo[c["id"]]
        estado.gravar({"id": c["id"], "status": "pulado", "quando": datetime.now().isoformat(timespec="seconds"),
                       "problema": anterior.get("problema"), "detalhe": anterior.get("detalhe")})
        print(f"Deixado de lado: {c['id']} ({anterior.get('problema')})")
    return SAIU_OK


def checar_compressores() -> int:
    """Baixa (na primeira vez) e exercita os compressores de texto, sem LLM."""
    sys.path.insert(0, str(PROJETO))
    from context_strategies import RIGStrategy
    from mckp.compressors import SentenceExtractiveCompressor
    from prompt_compression import LLMLingua2Compressor, LLMLinguaCompressor, SelectiveContextCompressor

    texto = ("Paris is the capital of France. It is known for the Eiffel Tower. "
             "Brasilia is the capital of Brazil. Brazil is in South America. ") * 8
    pergunta = "What is the capital of France?"
    provas = {
        "CPC-MiniLM": lambda: SentenceExtractiveCompressor(embedding_model="all-MiniLM-L6-v2").compress(texto, 0.5, pergunta),
        "RIG": lambda: "\n".join(RIGStrategy().process(texto, pergunta)),
        "LLMLingua": lambda: LLMLinguaCompressor(model_name="gpt2", device_map="cpu").compress(texto, 0.5),
        "Selective Context": lambda: SelectiveContextCompressor().compress(texto, 0.5),
        "LLMLingua-2": lambda: LLMLingua2Compressor(device_map="cpu").compress(texto, 0.5),
    }
    for nome, prova in provas.items():
        saida = prova()
        if not saida or (nome != "RIG" and len(saida) >= len(texto)):
            raise Problema("compressor_falhou", f"{nome} não comprimiu o texto de prova.")
        print(f"  {nome}: ok ({len(texto)} -> {len(saida)} caracteres)", flush=True)
    return SAIU_OK


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Refaz só os cenários que deram problema.")
    acao = p.add_mutually_exclusive_group()
    acao.add_argument("--status", action="store_true", help="mostra o andamento e sai")
    acao.add_argument("--listar", action="store_true", help="lista os cenários e sai")
    acao.add_argument("--pular", action="store_true", help="deixa de lado o cenário parado e continua")
    acao.add_argument("--pulados", action="store_true", help="roda só os que foram deixados de lado")
    acao.add_argument("--checar-compressores", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--modelo", action="append", help="só este modelo (pode repetir)")
    p.add_argument("--max", type=int, default=0, help="para depois de N cenários")
    p.add_argument("--espera", type=int, default=ESPERA_SEGUNDOS, help="segundos por resposta")
    p.add_argument("--saida", type=Path, default=SAIDA_PADRAO, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    try:
        if args.checar_compressores:
            return checar_compressores()
        dados = json.loads(CENARIOS.read_text(encoding="utf-8"))
        cenarios = dados["cenarios"]
        if args.modelo:
            errados = set(args.modelo) - set(dados["modelos"])
            if errados:
                p.error(f"modelo desconhecido: {', '.join(errados)}. Opções: {', '.join(dados['modelos'])}")
            cenarios = [c for c in cenarios if c["modelo"] in args.modelo]
        if args.status or args.listar:
            estado = Estado(args.saida)
            if args.listar:
                for c in cenarios:
                    print(f"{estado.status(c['id']):<9}{c['problema']:<18}{c['id']}")
            print(quadro(cenarios, estado))
            return SAIU_OK
        with trava(args.saida):
            estado = Estado(args.saida)
            anotar_queda(estado)
            if args.pular:
                pular(cenarios, estado)
            return rodar(args, dados, cenarios, estado)
    except Problema as exc:
        print(f"\nPAROU: {exc.detalhe}", file=sys.stderr)
        avisar("Testes MCKP pararam", exc.detalhe)
        return SAIU_AMBIENTE


if __name__ == "__main__":
    raise SystemExit(main())
