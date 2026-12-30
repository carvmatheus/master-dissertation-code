from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import json
import os
import stat
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = str(REPO.parents[0] / ".venv" / "bin" / "python")
if not Path(PY).exists():
    PY = sys.executable
RUNNER = HERE / "runner_mckp.py"

LLAMA = "llama3.1:8b-instruct-q8_0"
LLAMA_DIGEST = "sha256:" + "a" * 64

REQUIRED_MANIFEST_FIELDS = [
    "model", "model_tag", "digest", "quantization", "ollama_version",
    "temperature", "seed", "num_ctx", "mckp_effective_config_sha256",
    "commit", "hardware", "duration_seconds", "status",
]


@pytest.fixture(scope="module")
def fake_ollama_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fake_ollama_env")
    models_api = [
        {
            "name": LLAMA,
            "model": LLAMA,
            "digest": LLAMA_DIGEST,
            "size": 4900000000,
            "details": {"quantization_level": "Q8_0"},
        },
        {
            "name": "gemma4:26b-mlx",
            "model": "gemma4:26b-mlx",
            "digest": "sha256:" + "b" * 64,
            "size": 18000000000,
            "details": {"quantization_level": "Q4_K_M"},
        },
        {
            "name": "qwen3:30b-a3b",
            "model": "qwen3:30b-a3b",
            "digest": "sha256:" + "c" * 64,
            "size": 19000000000,
            "details": {"quantization_level": "Q4_K_M"},
        },
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/version":
                self._send({"version": "0.12.99-test"})
            elif self.path == "/api/tags":
                self._send({"models": models_api})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/api/show":
                self._send({
                    "model_info": {"llama.context_length": 131072},
                    "details": {"quantization_level": "Q8_0"},
                })
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    ollama_bin = tmp / "ollama"
    ollama_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == '--version':\n"
        "    print('ollama version is 0.12.99-test')\n"
        "    sys.exit(0)\n"
        "if args and args[0] == 'list':\n"
        "    print('NAME                          ID              SIZE      MODIFIED')\n"
        "    print('llama3.1:8b-instruct-q8_0      46e0c10c039e    4.9 GB    1 month ago')\n"
        "    print('gemma4:26b-mlx                 111122223333    18 GB     3 days ago')\n"
        "    print('qwen3:30b-a3b                  aaaa11112222    19 GB     5 days ago')\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    ollama_bin.chmod(ollama_bin.stat().st_mode | stat.S_IXUSR)

    yield {"base_url": f"http://127.0.0.1:{port}", "ollama_bin": str(ollama_bin), "tmp": tmp}
    server.shutdown()


@pytest.fixture()
def sentinel_script(tmp_path):
    """Script que NUNCA deveria ser executado quando preflight falha ou em --dry-run."""
    script = tmp_path / "sentinel_benchmark.py"
    marker = tmp_path / "BENCHMARK_WAS_CALLED.marker"
    script.write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['SENTINEL_MARKER']).write_text('CALLED ' + ' '.join(sys.argv))\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    return script, marker


def make_env(base_extra=None):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(base_extra or {})
    return env


def run_runner(extra_args, base_extra=None):
    cmd = [PY, "-B", str(RUNNER)] + [str(a) for a in extra_args]
    return subprocess.run(cmd, capture_output=True, text=True, env=make_env(base_extra), timeout=120)


def write_mock_fixture(path: Path, names=(LLAMA, "gemma4:26b-mlx")):
    fixture = {
        "version": "0.12.99-fixture",
        "models": [
            {
                "name": n,
                "id": "abc123def456" if i == 0 else "789abc012def",
                "digest": "sha256:" + ("1" if i == 0 else "2") * 64,
                "quantization": "Q8_0" if i == 0 else "Q4_K_M",
                "context_length": 131072,
            }
            for i, n in enumerate(names)
        ],
    }
    path.write_text(json.dumps(fixture), encoding="utf-8")
    return path


def test_output_root_obrigatorio_e_fora_de_repo_tests(tmp_path, sentinel_script):
    script, marker = sentinel_script
    # Sem --output-root: argparse rejeita com código 2
    r = run_runner(["--dry-run", "--models", LLAMA])
    assert r.returncode != 0

    forbidden = REPO / "tests" / "ollama-local" / "friday_forbidden_test_dir"
    assert not forbidden.exists()
    r = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(forbidden),
        "--models", LLAMA, "--mock-ollama-json", write_mock_fixture(tmp_path / "m.json"),
        "--benchmark-script", script,
    ], {"SENTINEL_MARKER": str(marker)})
    assert r.returncode == 2
    assert "fora de" in (r.stderr + r.stdout) or "RECUSADO" in (r.stderr + r.stdout)
    assert not forbidden.exists()
    assert not marker.exists()

    # Também recusa raiz do repo
    r2 = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(REPO),
        "--models", LLAMA, "--mock-ollama-json", write_mock_fixture(tmp_path / "m2.json"),
    ])
    assert r2.returncode == 2


def test_dry_run_sucesso_manifesto_completo_e_config_override_nao_integrado(tmp_path, sentinel_script):
    script, marker = sentinel_script
    fixture = write_mock_fixture(tmp_path / "fixture_ok.json")
    out = tmp_path / "out_ok"
    cfg_sha_before = __import__("hashlib").sha256((REPO / "01-context-extension-comparison/mckp/config.json").read_bytes()).hexdigest()

    r = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(out),
        "--models", f"{LLAMA},gemma4:26b-mlx", "--contexts", "2048",
        "--mckp-config", str(HERE / "configs" / "mckp_h2_sem_posicao.json"),
        "--mock-ollama-json", str(fixture), "--benchmark-script", str(script),
    ], {"SENTINEL_MARKER": str(marker)})
    assert r.returncode == 0, r.stderr + r.stdout
    assert not marker.exists(), "benchmark foi chamado em --dry-run!"

    manifests = list(out.glob("runs/*/*/*/run_manifest.json"))
    assert len(manifests) == 2
    for mp in manifests:
        m = json.loads(mp.read_text())
        for f in REQUIRED_MANIFEST_FIELDS:
            assert f in m, f"campo ausente no manifesto: {f}"
        assert m["status"] == "dry_run_ok"
        assert m["temperature"] == 0
        assert m["seed"] == 42
        assert m["num_ctx"] == 2048
        assert m["digest"].startswith("sha256:")
        assert m["commit"]
        assert isinstance(m["hardware"], dict) and m["hardware"]["ram_total_bytes"]
        assert m["benchmark_executed"] is False
        eff = json.loads(Path(m["mckp_effective_config_path"]).read_text())
        assert eff["weights"] == {"w_r": 0.75, "w_d": 0.25, "w_p": 0.0}
        # Referência ainda não tem --mckp-config: dry-run passa com aviso explícito.
        assert any("dry-run_only_unintegrated_flag" in w for w in m["preflight_warnings"])
        cmd = m["command"]
        assert "--mckp-config" in cmd
    preflight = json.loads((out / "preflight_report.json").read_text())
    assert preflight["overall_ok"] is True
    cfg_sha_after = __import__("hashlib").sha256((REPO / "01-context-extension-comparison/mckp/config.json").read_bytes()).hexdigest()
    assert cfg_sha_before == cfg_sha_after


def test_tag_ausente_dry_run_retorna_erro_sem_disparar_benchmark(tmp_path, sentinel_script):
    script, marker = sentinel_script
    fixture = write_mock_fixture(tmp_path / "fixture_sem_qwen35b.json")
    out = tmp_path / "out_missing"
    r = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(out),
        "--models", "ollama/qwen3.6:35b-mlx", "--contexts", "2048",
        "--mock-ollama-json", str(fixture), "--benchmark-script", str(script),
    ], {"SENTINEL_MARKER": str(marker)})
    assert r.returncode == 2
    assert not marker.exists()
    preflight = json.loads((out / "preflight_report.json").read_text())
    assert preflight["overall_ok"] is False
    job_errs = list(preflight["jobs_errors"].values())[0]
    assert any("model_tag_missing" in e and "qwen3.6:35b-mlx" in e for e in job_errs)
    manifests = list(out.glob("runs/*/*/*/run_manifest.json"))
    assert len(manifests) == 1
    m = json.loads(manifests[0].read_text())
    assert m["status"] == "dry_run_preflight_failed"
    for f in REQUIRED_MANIFEST_FIELDS:
        assert f in m
    assert m["benchmark_called"] is False
    assert m["benchmark_executed"] is False


def test_live_preflight_ollama_cli_e_http_e_tag_ausente(tmp_path, sentinel_script, fake_ollama_env):
    script, marker = sentinel_script
    base = fake_ollama_env["base_url"]
    obin = fake_ollama_env["ollama_bin"]
    out = tmp_path / "live_ok"
    r = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(out),
        "--models", f"ollama/{LLAMA}", "--ollama-bin", obin, "--ollama-base-url", base,
        "--benchmark-script", str(script),
    ], {"SENTINEL_MARKER": str(marker)})
    assert r.returncode == 0, r.stderr + r.stdout
    assert not marker.exists()
    m = json.loads(list(out.glob("runs/*/*/*/run_manifest.json"))[0].read_text())
    assert m["digest"] == LLAMA_DIGEST
    assert m["quantization"] == "Q8_0"
    assert m["ollama_version"] == "0.12.99-test"
    assert m["ollama_list_digest_id"] == "46e0c10c039e"

    # Tag ausente no caminho live (com servidor vivo): aborta também em --dry-run
    r2 = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(tmp_path / "live_missing"),
        "--models", "tag-inexistente:1b", "--ollama-bin", obin, "--ollama-base-url", base,
        "--benchmark-script", str(script),
    ], {"SENTINEL_MARKER": str(marker)})
    assert r2.returncode == 2
    assert not marker.exists()

    # Servidor Ollama inacessível (porta fechada): preflight falha e não chama benchmark
    r3 = run_runner([
        "--dry-run", "--repo-root", str(REPO), "--output-root", str(tmp_path / "server_down"),
        "--models", LLAMA, "--ollama-bin", obin, "--ollama-base-url", "http://127.0.0.1:1",
        "--benchmark-script", str(script),
    ], {"SENTINEL_MARKER": str(marker)})
    assert r3.returncode == 2
    assert not marker.exists()


def test_real_run_sentinel_manifesto_duracao_e_skip_completed_sem_sobrescrever(tmp_path, fake_ollama_env):
    # Script benchmark mock que escreve CSV/JSON mínimos após 0.25s e toca marker (para provar quando rodou).
    script = tmp_path / "mock_benchmark_ok.py"
    marker = tmp_path / "REAL_RUNS.count"
    script.write_text(
        "import sys, time, json, csv, os\n"
        "from pathlib import Path\n"
        "def _ollama_request(*a, **kw): return {}\n"
        "def main():\n"
        "    args = sys.argv[1:]\n"
        "    out = Path(args[args.index('--output-dir') + 1])\n"
        "    strats = args[args.index('--strategies') + 1].split(',')\n"
        "    time.sleep(0.25)\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    rf = Path(os.environ['RUN_COUNT_FILE'])\n"
        "    prev = int(rf.read_text()) if rf.exists() else 0\n"
        "    rf.write_text(str(prev + 1))\n"
        "    with (out / 'benchmark_results.csv').open('w', newline='') as f:\n"
        "        w = csv.writer(f)\n"
        "        w.writerow(['strategy', 'score', 'mckp_budget_tokens', 'cost_compressed_tokens'])\n"
        "        for s in strats:\n"
        "            w.writerow([s + '_mockmodel', '0.5', '1240', '1100'])\n"
        "            w.writerow([s + '_mockmodel', '0.7', '1245', '1150'])\n"
        "    (out / 'benchmark_results.json').write_text(json.dumps({'results': []}))\n"
        "    return 0\n",
        encoding="utf-8",
    )

    base_env = {
        "RUN_COUNT_FILE": str(marker),
        "OLLAMA_BASE_URL": fake_ollama_env["base_url"],
    }
    out = tmp_path / "real_mock_out"
    args = [
        "--repo-root", str(REPO), "--output-root", str(out),
        "--models", LLAMA, "--strategies", "raw", "--label", "teste_real_mock",
        "--ollama-bin", fake_ollama_env["ollama_bin"],
        "--benchmark-script", str(script), "--skip-completed",
    ]
    r1 = run_runner(args, base_env)
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert marker.read_text() == "1"
    mfiles = list(out.glob("runs/*/*/*/run_manifest.json"))
    assert len(mfiles) == 1
    m1 = json.loads(mfiles[0].read_text())
    assert m1["status"] == "completed"
    assert m1["benchmark_executed"] is True
    assert m1["duration_seconds"] >= 0.2
    assert m1["mckp_budget_tokens"] == 1242.5
    m_bytes_after_1 = mfiles[0].read_bytes()
    csv_bytes_after_1 = (Path(m1["output_dir"]) / "benchmark_results.csv").read_bytes()

    # 2ª chamada com --skip-completed: pula, NÃO chama benchmark e NÃO sobrescreve manifesto nem CSV
    r2 = run_runner(args, base_env)
    assert r2.returncode == 0, r2.stderr + r2.stdout
    assert marker.read_text() == "1"
    assert mfiles[0].read_bytes() == m_bytes_after_1
    assert (Path(m1["output_dir"]) / "benchmark_results.csv").read_bytes() == csv_bytes_after_1
    summ = json.loads((out / "runs_summary.json").read_text())
    assert summ["jobs"][0]["status"] == "skipped_completed"

    # Sem --skip-completed: aborta e continua sem sobrescrever
    args_no_skip = [a for a in args if a != "--skip-completed"]
    r3 = run_runner(args_no_skip, base_env)
    assert r3.returncode == 2
    assert marker.read_text() == "1"
    assert mfiles[0].read_bytes() == m_bytes_after_1

    # 4ª chamada: config muda com mesmo label + --skip-completed -> conflito de sha aborta em vez de pular (testa em manifesto schema 2)
    args_conflict = args + ["--mckp-mu", "0.3"]  # mckp_mu flag existe no script alvo reference run_benchmarks.py
    # Nota: run_dir usa label fixo 'teste_real_mock'; benchmark_script sentinel mudaria sha? inspect é do script alvo passado.
    # Preflight real checa --mckp-mu em benchmark_script fake (não tem flags no código) -> não, mckp_mu não é checado por extra_flags.
    r4 = run_runner(args_conflict, base_env)
    assert r4.returncode == 2, r4.stderr + r4.stdout
    assert marker.read_text() == "1"
    assert mfiles[0].read_bytes() == m_bytes_after_1


def test_shell_scripts_gate_g0_dry_run_com_plans_reais(tmp_path, fake_ollama_env):
    # Cria frozen_data_dir sintético com casos NOVOS (sem overlap com hashes antigos) para testar scripts G0
    new_frz = tmp_path / "new_frozen"
    new_frz.mkdir()
    benches = ["longbench", "zeroscrolls", "naturalquestions", "hotpotqa", "musique", "meeting_summarization"]
    for b in benches:
        with (new_frz / f"{b}.jsonl").open("w", encoding="utf-8") as f:
            for i in range(3):
                row = {
                    "id": f"NOVO-{b}-{i}",
                    "context": f"Documento novo sintetico {b} {i} " + ("texto de teste diferente dos antigos " * 20),
                    "query": f"Pergunta nova {b} {i}?",
                    "answers": ["resp"],
                    "metadata": {"frozen_case_id": f"{b}_novo_{i}"},
                }
                f.write(json.dumps(row) + "\n")

    env = {
        "PATH": str(Path(fake_ollama_env["ollama_bin"]).parent) + ":" + os.environ.get("PATH", ""),
        "OLLAMA_BASE_URL": fake_ollama_env["base_url"],
        "PYTHON_BIN": PY,
        "REPO_ROOT": str(REPO),
        "OUTPUT_ROOT": str(tmp_path / "shell_out"),
        "NEW_FROZEN_DIR": str(new_frz),
        "DRY_RUN": "1",
        "RAW_TOKENS_STRATEGY": "raw",
        "QWEN35B_TAG": "qwen3:30b-a3b",
        "QWEN7B_TAG": "qwen3:30b-a3b",
        "LLAMA_TAG": LLAMA,
    }
    for script_name in ("run_preflight.sh", "run_matrix_linha1.sh", "run_matrix_linha2.sh", "run_matrix_linha3.sh", "run_matrix_linha4.sh", "run_matrix_linha5.sh", "run_matrix_linha6.sh", "run_smoke.sh"):
        r = subprocess.run(["bash", str(HERE / script_name)], capture_output=True, text=True, env=make_env(env), timeout=120)
        assert r.returncode == 0, f"{script_name} falhou:\n{r.stderr}\n{r.stdout}"

    # Greedy/H2/H3 configs distintos geraram sha256 efetivos distintos e corretos
    l3_dirs = list((tmp_path / "shell_out").glob("runs/*/*/*l3_*"))
    assert len(l3_dirs) == 3
    effs = {}
    for d in l3_dirs:
        m = json.loads((d / "run_manifest.json").read_text())
        effs[m["label"]] = json.loads(Path(m["mckp_effective_config_path"]).read_text())
    assert effs["l3_greedy_llama_new"]["selection_mode"] == "greedy"
    assert effs["l3_h2_sem_posicao_llama_new"]["weights"]["w_p"] == 0.0
    assert effs["l3_h3_sem_transicao_llama_new"]["mu"] == 0.0
    assert len({m["mckp_effective_config_sha256"] for d in l3_dirs for m in [json.loads((d / "run_manifest.json").read_text())]}) == 3
