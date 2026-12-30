"""Servidor que imita o Ollama, só para testar o script sem modelo nenhum."""
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELOS = ["llama3.1:8b-instruct-q8_0", "gpt-oss:20b", "qwen3:30b-a3b", "gemma4:26b-mlx", "deepseek-r1:32b"]


class Mentira(ThreadingHTTPServer):
    """`regra(corpo, n)` decide a resposta da n-ésima chamada de chat."""

    daemon_threads = True

    def __init__(self, porta=0, regra=None, modelos=None):
        super().__init__(("127.0.0.1", porta), Tratador)
        self.regra = regra or (lambda corpo, n: {})
        self.modelos = MODELOS if modelos is None else modelos
        self.pedidos, self.trava = [], threading.Lock()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class Tratador(BaseHTTPRequestHandler):
    def _json(self, corpo, codigo=200):
        dados = json.dumps(corpo).encode()
        self.send_response(codigo)
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        if self.path == "/api/version":
            return self._json({"version": "0.0.0-teste"})
        self._json({"models": [{"name": m, "digest": "teste"} for m in self.server.modelos]})

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path != "/api/chat":
            return self._json({"done": True})
        with self.server.trava:
            self.server.pedidos.append(corpo)
            n = len(self.server.pedidos)
        r = self.server.regra(corpo, n)
        if r.get("dormir"):
            time.sleep(r["dormir"])
        if r.get("cair"):
            return self.connection.close()
        if r.get("http"):
            return self._json({"error": r.get("erro", "falha")}, r["http"])
        texto = " ".join(m["content"] for m in corpo["messages"])
        self._json({
            "message": {"role": "assistant", "content": r.get("texto", "resposta de teste"), "thinking": ""},
            "prompt_eval_count": r.get("prompt", len(re.findall(r"\S+", texto)) // 4),
            "eval_count": r.get("saida", 3), "done_reason": r.get("fim", "stop"),
        })

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    Mentira(int(sys.argv[1]) if len(sys.argv) > 1 else 11434).serve_forever()
