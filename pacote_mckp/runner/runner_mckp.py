#!/usr/bin/env python3
"""Runner reproduzível MCKP para Mac/Colab (R9): preflight + checkpoint + manifesto.

Wrapper stdlib-only que valida antes de qualquer chamada a benchmark:
- `--output-root` obrigatório e FORA de `repo/tests` (e diferente da raiz do repo).
- Servidor Ollama acessível e tags exatas presentes em `ollama list` (e `/api/tags`
  para digest completo/quantização), com digest opcional e limite de contexto.
- Estratégias presentes em `strategy_factories` e suporte às flags pedidas (em
  real run; em `--dry-run`, flags ainda não integradas como `--mckp-config` viram
  avisos explícitos para permitir testar o pacote antes do patch de J.A.R.V.I.S.).
- Checkpoint `--skip-completed`: nunca sobrescreve manifesto/CSV de run concluído;
  se a config sha256 difere da registrada, aborta em vez de pular silenciosamente.
- Manifesto por run com modelo/tag/digest/quantização, versão Ollama, thinking,
  temperatura 0, seed, num_ctx, sha256 config efetiva e do `--mckp-config`, commit,
  hardware, timestamps e duração real do subprocesso.

Não publica nada, não gasta com API. `--dry-run` nunca chama benchmark/modelo.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import ast
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parents[1]
DEFAULT_BENCHMARKS = "longbench,zeroscrolls,naturalquestions,hotpotqa,musique,meeting_summarization"
BASE_STRATS = ("mckp_uniform_control", "mckp", "raw")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    return hashlib.sha256(data).hexdigest(), data


def safe_label(label: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label)).strip("._")
    if not clean or clean.startswith("."):
        raise ValueError(f"label inválido ou inseguro para pasta: {label!r}")
    return clean


def model_slug(model_bare: str) -> str:
    return model_bare.replace("hf.co/", "").replace("/", "_").replace(":", "-")


def bare_model_name(model: str) -> str:
    return model.strip().removeprefix("ollama/")


def base_strategy(name: str) -> str:
    # Ordena do mais específico para o menos: mckp_uniform_control antes de mckp; raw_tokens antes de raw.
    known = sorted(BASE_STRATS, key=len, reverse=True) + ["raw_tokens"]
    for b in sorted(known, key=len, reverse=True):
        if name == b or name.startswith(b + "_"):
            return b
    return name.split("_")[0]


def deep_merge(dst: dict, src: dict) -> dict:
    out = dict(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def is_inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def hardware_info() -> dict:
    cpu_model = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                cpu_model = out.stdout.strip()
        except Exception:
            pass
    ram_bytes = None
    try:
        ram_bytes = int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        pass
    # Não grava hostname/nome da máquina (pode conter nome do autor em "MacBook-de-...").
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "ram_total_bytes": ram_bytes,
        "python_version": platform.python_version(),
        "note": "hostname omitido intencionalmente por privacidade/anonimato",
    }


def commit_and_code_hashes(repo: Path, commit_override: str | None = None) -> dict:
    commit = commit_override
    source = "cli_override" if commit_override else None
    if not commit and (repo / ".git").exists() and shutil.which("git"):
        try:
            r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                commit = r.stdout.strip()
                source = "git rev-parse HEAD"
        except Exception:
            pass
    if not commit and (repo / "REVISION_INFO.json").exists():
        try:
            commit = json.loads((repo / "REVISION_INFO.json").read_text()).get("commit_sha")
            source = "REVISION_INFO.json"
        except Exception:
            pass
    code_hashes = {}
    for rel in (
        "01-context-extension-comparison/run_benchmarks.py",
        "01-context-extension-comparison/mckp/config.json",
        "01-context-extension-comparison/mckp/strategy.py",
        "01-context-extension-comparison/mckp/solver.py",
    ):
        p = repo / rel
        if p.exists():
            code_hashes[rel] = sha256_file(p)
    return {"commit": commit, "commit_source": source, "code_files_sha256": code_hashes}


def http_get_json(base_url: str, path: str, timeout: float = 5.0) -> dict:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(base_url: str, path: str, payload: dict, timeout: float = 15.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_ollama_list_output(text: str) -> list[dict]:
    models = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.upper().startswith("NAME"):
            continue
        m = re.match(r"^(\S+)\s+([0-9a-fA-F]{6,64})\s+(.*)$", s)
        if m:
            rest = m.group(3)
            sz = re.search(r"[\d.]+\s*[KMGT]B", rest, re.I)
            models.append({"name": m.group(1), "id": m.group(2), "size_raw": sz.group(0) if sz else None})
    return models


def normalize_ollama_base_url(args_base: str | None) -> str:
    if args_base:
        b = args_base.strip()
    else:
        b = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if not b.startswith("http://") and not b.startswith("https://"):
        b = "http://" + b
    b = b.rstrip("/")
    return b[:-3] if b.endswith("/v1") else b


def collect_ollama_info(args: argparse.Namespace) -> dict:
    info = {
        "source": "live_ollama_cli_and_http",
        "ollama_bin": args.ollama_bin,
        "base_url": normalize_ollama_base_url(args.ollama_base_url),
        "ollama_version_cli": None,
        "ollama_version_api": None,
        "models_from_ollama_list": [],
        "models_merged": [],
        "list_raw_output": "",
        "errors": [],
        "warnings": [],
    }
    if args.mock_ollama_json:
        if not args.dry_run:
            info["errors"].append("--mock-ollama-json só é permitido em --dry-run")
        data = json.loads(Path(args.mock_ollama_json).read_text(encoding="utf-8"))
        info["source"] = "mock_fixture_dry_run_only"
        info["ollama_version_cli"] = data.get("version")
        info["ollama_version_api"] = data.get("version")
        merged = []
        for m in data.get("models", []):
            entry = {
                "name": m["name"],
                "id": m.get("id") or (m.get("digest") or "")[:12].removeprefix("sha256:"),
                "digest": m.get("digest"),
                "size_raw": m.get("size_raw"),
                "size_bytes": m.get("size_bytes") or m.get("size"),
                "quantization": m.get("quantization"),
                "context_length": m.get("context_length"),
                "in_ollama_list_cli": m.get("in_ollama_list_cli", True),
                "in_api_tags": True,
            }
            merged.append(entry)
            if entry["in_ollama_list_cli"]:
                info["models_from_ollama_list"].append({"name": entry["name"], "id": entry["id"], "size_raw": entry["size_raw"]})
        info["models_merged"] = merged
        return info

    ollama_bin = args.ollama_bin
    resolved_bin = ollama_bin if os.path.sep in ollama_bin else shutil.which(ollama_bin)
    if not resolved_bin or not Path(resolved_bin).exists():
        info["errors"].append(f"binário Ollama não encontrado: {ollama_bin}")
        return info

    try:
        r = subprocess.run([resolved_bin, "list"], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            info["errors"].append(f"`ollama list` retornou código {r.returncode}: {r.stderr.strip()[:300]}")
        else:
            info["list_raw_output"] = r.stdout
            info["models_from_ollama_list"] = parse_ollama_list_output(r.stdout)
    except Exception as exc:
        info["errors"].append(f"falha ao executar `ollama list`: {exc}")

    try:
        rv = subprocess.run([resolved_bin, "--version"], capture_output=True, text=True, timeout=10)
        info["ollama_version_cli"] = (rv.stdout or rv.stderr).strip() or None
    except Exception as exc:
        info["warnings"].append(f"não foi possível ler `ollama --version`: {exc}")

    api_tags = {}
    try:
        ver = http_get_json(info["base_url"], "/api/version", timeout=5)
        info["ollama_version_api"] = ver.get("version")
    except Exception as exc:
        info["errors"].append(f"servidor Ollama inacessível em {info['base_url']} (/api/version): {exc}")

    try:
        tags = http_get_json(info["base_url"], "/api/tags", timeout=10)
        for m in tags.get("models", []):
            nm = m.get("name") or m.get("model")
            det = m.get("details") or {}
            api_tags[nm] = {
                "digest": m.get("digest"),
                "size_bytes": m.get("size"),
                "quantization": det.get("quantization_level") or None,
            }
    except Exception as exc:
        info["errors"].append(f"falha ao consultar /api/tags em {info['base_url']}: {exc}")

    merged_map = {}
    for m in info["models_from_ollama_list"]:
        merged_map[m["name"]] = {
            "name": m["name"], "id": m["id"], "size_raw": m.get("size_raw"),
            "digest": api_tags.get(m["name"], {}).get("digest"),
            "size_bytes": api_tags.get(m["name"], {}).get("size_bytes"),
            "quantization": api_tags.get(m["name"], {}).get("quantization"),
            "context_length": None,
            "in_ollama_list_cli": True, "in_api_tags": m["name"] in api_tags,
        }
    for nm, meta in api_tags.items():
        if nm not in merged_map:
            merged_map[nm] = {
                "name": nm, "id": (meta["digest"] or "")[:12], "size_raw": None,
                "digest": meta["digest"], "size_bytes": meta["size_bytes"],
                "quantization": meta["quantization"], "context_length": None,
                "in_ollama_list_cli": False, "in_api_tags": True,
            }

    # Context length declarado via /api/show quando há candidatos usados (preenchido depois por modelo requisitado)
    info["models_merged"] = sorted(merged_map.values(), key=lambda x: x["name"])
    return info


def enrich_context_length(info: dict, model_bare: str, base_url: str, mock_fixture: dict | None) -> int | None:
    if mock_fixture is not None:
        for m in mock_fixture.get("models", []):
            if m["name"] == model_bare or (m["name"] == model_bare + ":latest"):
                return m.get("context_length")
        return None
    try:
        resp = http_post_json(base_url, "/api/show", {"model": model_bare}, timeout=10)
        mi = resp.get("model_info") or {}
        vals = [v for k, v in mi.items() if k.endswith(".context_length") and isinstance(v, int)]
        return max(vals) if vals else None
    except Exception:
        return None


def infer_quantization(model_bare: str, api_quant: str | None) -> tuple[str | None, str]:
    if api_quant:
        return api_quant, "ollama_api_details.quantization_level"
    last = model_bare.split(":")[-1]
    m = re.search(r"(q\d+(?:_k)?(?:_[msl])?|q8_0|f16|bf16|fp16)", last, re.I)
    if m:
        return m.group(1).upper(), "inferred_from_tag_suffix"
    return None, "unavailable"


def inspect_benchmark_script(script: Path) -> dict:
    src = script.read_text(encoding="utf-8") if script.exists() else ""
    flags = set(re.findall(r"add_argument\(\s*[\"'](--[A-Za-z0-9_-]+)[\"']", src))
    strategies = set()
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "strategy_factories" for t in node.targets) and isinstance(node.value, ast.Dict):
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            strategies.add(k.value)
    except Exception:
        pass
    if not strategies:
        strategies = {"raw", "mckp", "mckp_uniform_control"}
    tm = re.search(r"[\"']temperature[\"']\s*:\s*(\d+)", src)
    sd = re.search(r"[\"']seed[\"']\s*:\s*(\d+)", src)
    return {
        "script_exists": script.exists(),
        "supported_flags": sorted(flags),
        "supported_strategies": sorted(strategies),
        "temperature_literal": int(tm.group(1)) if tm else 0,
        "seed_literal": int(sd.group(1)) if sd else 42,
        "mckp_config_supported": "--mckp-config" in flags,
        "source_sha256": sha256_file(script) if script.exists() else None,
    }


def normalize_plan(args: argparse.Namespace, out_root: Path) -> tuple[list[dict], list[str]]:
    errors = []
    jobs_raw = []
    base_dir = Path.cwd()
    if args.plan:
        plan_path = Path(args.plan).expanduser().resolve()
        base_dir = plan_path.parent
        text = plan_path.read_text(encoding="utf-8")
        for kv in args.set or []:
            if "=" not in kv:
                errors.append(f"--set espera CHAVE=VALOR, recebeu {kv!r}")
                continue
            k, v = kv.split("=", 1)
            text = text.replace("${" + k + "}", v)
        data = json.loads(text)
        jobs_raw = data["jobs"] if isinstance(data, dict) else data
    else:
        if not args.models:
            errors.append("sem --plan é obrigatório informar --models")
            return [], errors
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        contexts = [int(c.strip()) for c in args.contexts.split(",") if c.strip()]
        for m in models:
            for c in contexts:
                jobs_raw.append({
                    "label": args.label if len(models) * len(contexts) == 1 else f"{args.label}__{model_slug(bare_model_name(m))}__ctx{c}",
                    "model": m,
                    "num_ctx": c,
                    "strategies": args.strategies,
                    "benchmarks": args.benchmarks,
                    "mckp_config": args.mckp_config,
                    "examples_per_benchmark": args.examples_per_benchmark,
                    "mckp_mu": args.mckp_mu,
                    "mckp_distance": args.mckp_distance,
                    "mckp_budget_bucket": args.mckp_budget_bucket,
                    "extra_args": shlex.split(args.extra_args) if args.extra_args else [],
                })

    jobs = []
    seen_labels = set()
    for idx, raw in enumerate(jobs_raw):
        try:
            label = safe_label(raw.get("label") or raw.get("id") or f"job_{idx}")
            if label in seen_labels:
                errors.append(f"label duplicado no plano: {label}")
            seen_labels.add(label)
            model_bare = bare_model_name(raw["model"])
            num_ctx = int(raw.get("num_ctx", 2048))
            if num_ctx <= 756:
                errors.append(f"job {label}: num_ctx={num_ctx} inválido (repo exige > 756)")

            def as_list(v, default):
                if v is None:
                    return list(default)
                if isinstance(v, str):
                    return [x.strip() for x in v.split(",") if x.strip()]
                return list(v)

            strategies = as_list(raw.get("strategies"), ["raw", "mckp", "mckp_uniform_control"])
            benchmarks = as_list(raw.get("benchmarks"), DEFAULT_BENCHMARKS.split(","))
            extra_args = as_list(raw.get("extra_args"), [])
            mcfg = raw.get("mckp_config")
            mcfg_path = None
            mcfg_inline = None
            if isinstance(mcfg, dict):
                mcfg_inline = mcfg
            elif isinstance(mcfg, str) and mcfg:
                mcfg_path = Path(mcfg).expanduser()
                if not mcfg_path.is_absolute():
                    mcfg_path = (base_dir / mcfg_path).resolve()
                if not mcfg_path.exists():
                    errors.append(f"job {label}: arquivo mckp_config não existe: {mcfg_path}")
                    mcfg_path = None
            if isinstance(raw.get("mckp_overrides"), dict):
                mcfg_inline = deep_merge(mcfg_inline or {}, raw["mckp_overrides"])

            jobs.append({
                "label": label,
                "model_bare": model_bare,
                "model_full": f"ollama/{model_bare}",
                "num_ctx": num_ctx,
                "strategies": strategies,
                "benchmarks": benchmarks,
                "mckp_config_path": mcfg_path,
                "mckp_config_inline": mcfg_inline,
                "extra_args": extra_args,
                "examples_per_benchmark": raw.get("examples_per_benchmark", args.examples_per_benchmark if not args.plan else None),
                "full": bool(raw.get("full", False)),
                "mckp_mu": raw.get("mckp_mu"),
                "mckp_distance": raw.get("mckp_distance"),
                "mckp_budget_bucket": raw.get("mckp_budget_bucket"),
                "expected_digest": raw.get("expected_digest"),
                "frozen_data_dir": raw.get("frozen_data_dir") or args.frozen_data_dir,
                "dataset_role": raw.get("dataset_role", "custom"),
            })
        except Exception as exc:
            errors.append(f"erro ao normalizar job {idx}: {exc}")
    return jobs, errors


def find_installed_model(ollama_models: list[dict], model_bare: str) -> dict | None:
    last = model_bare.split("/")[-1]
    candidates = [model_bare] if ":" in last else [model_bare, model_bare + ":latest"]
    for m in ollama_models:
        if m["name"] in candidates:
            return m
    return None


def old_local_context_hashes(repo: Path) -> set[str]:
    hashes = set()
    for jp in (repo / "data" / "benchmarks").glob("*.jsonl"):
        try:
            with jp.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        ctx = json.loads(line).get("context")
                        if ctx:
                            hashes.add(hashlib.sha256(ctx.encode("utf-8")).hexdigest())
        except Exception:
            pass
    return hashes


def check_frozen_data(frozen_dir: Path, benchmarks: list[str], dataset_role: str, repo: Path) -> dict:
    out = {"dir": str(frozen_dir), "exists": frozen_dir.is_dir(), "files": {}, "rows_by_bench": {}, "errors": [], "warnings": [], "old_context_hash_overlap_count": None}
    if not out["exists"]:
        out["errors"].append(f"frozen_data_dir inexistente: {frozen_dir}")
        return out
    old_hashes = old_local_context_hashes(repo) if dataset_role in ("new_cases", "custom") else set()
    overlap = 0
    for b in benchmarks:
        fp = frozen_dir / f"{b}.jsonl"
        if not fp.exists():
            out["errors"].append(f"JSONL congelado ausente para {b}: {fp}")
            continue
        n = 0
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    ctx = row.get("context") or ""
                    n += 1
                    if dataset_role in ("new_cases", "custom") and ctx and hashlib.sha256(ctx.encode("utf-8")).hexdigest() in old_hashes:
                        overlap += 1
        out["rows_by_bench"][b] = n
        out["files"][b] = {"path": str(fp), "sha256": sha256_file(fp), "rows": n}
        if n == 0:
            out["errors"].append(f"JSONL congelado vazio: {fp}")
    if dataset_role in ("new_cases", "custom"):
        out["old_context_hash_overlap_count"] = overlap
        if dataset_role == "new_cases" and overlap:
            out["errors"].append(f"dataset_role=new_cases, mas {overlap} linhas têm contexto idêntico a casos antigos")
        elif dataset_role == "custom" and overlap:
            out["warnings"].append(f"frozen_data_dir contém {overlap} contextos iguais aos antigos (dataset_role=custom)")
    if out["rows_by_bench"]:
        counts = set(out["rows_by_bench"].values())
        out["examples_per_benchmark_to_pass"] = max(counts)
    return out


def build_command_and_manifest(args, job, run_dir, manifest_path, repo, benchmark_script, inspect, ollama_info, model_entry, quant, quant_src, eff_cfg, eff_sha, mcfg_file_sha, base_cfg_sha, code_info, frozen_check, started_perf, created_iso) -> tuple[dict, list[str], dict]:
    """Retorna (manifesto_base, comando_benchmark_para_dry_run_or_exec, comando_wrapper_info)."""
    bench_script_args = [
        "--models", job["model_full"],
        "--strategies", ",".join(job["strategies"]),
        "--benchmarks", ",".join(job["benchmarks"]),
        "--ollama-num-ctx", str(job["num_ctx"]),
    ]
    if args.executor == "matrix":
        matrix_root = out_matrix_root(args.output_root_resolved, job["label"])
        out_dir = run_dir
        bench_script_args += ["--output-root", str(matrix_root)]
        if args.skip_completed:
            bench_script_args += ["--skip-completed"]
        if job["full"]:
            bench_script_args += ["--full"]
        else:
            # matrix script usa --quick por padrão quando não --full
            pass
        if job["examples_per_benchmark"] is not None:
            bench_script_args += ["--examples-per-benchmark", str(job["examples_per_benchmark"])]
        elif frozen_check and frozen_check.get("examples_per_benchmark_to_pass"):
            bench_script_args += ["--examples-per-benchmark", str(frozen_check["examples_per_benchmark_to_pass"])]
        if job["mckp_mu"] is not None:
            bench_script_args += ["--mckp-mu", str(job["mckp_mu"])]
        if job["mckp_distance"] is not None:
            bench_script_args += ["--mckp-distance", job["mckp_distance"]]
        if job["mckp_budget_bucket"] is not None:
            bench_script_args += ["--mckp-budget-bucket", str(job["mckp_budget_bucket"])]
        mcfg_arg = job["mckp_config_path"]
        if mcfg_arg is None and job["mckp_config_inline"] is not None:
            mcfg_arg = run_dir / "mckp_config_override.json"
        if mcfg_arg is not None:
            bench_script_args += ["--mckp-config", str(mcfg_arg)]
        bench_script_args += job["extra_args"]
        matrix_script = repo / "scripts" / "run_ollama_benchmark_matrix.py"
        command = [args.python_exec, "-B", str(matrix_script)] + bench_script_args
    else:
        out_dir = run_dir
        bench_script_args += ["--output-dir", str(run_dir)]
        if not job["full"]:
            bench_script_args += ["--quick"]
        if job["examples_per_benchmark"] is not None:
            bench_script_args += ["--examples-per-benchmark", str(job["examples_per_benchmark"])]
        elif frozen_check and frozen_check.get("examples_per_benchmark_to_pass"):
            bench_script_args += ["--examples-per-benchmark", str(frozen_check["examples_per_benchmark_to_pass"])]
        if job["mckp_mu"] is not None:
            bench_script_args += ["--mckp-mu", str(job["mckp_mu"])]
        if job["mckp_distance"] is not None:
            bench_script_args += ["--mckp-distance", job["mckp_distance"]]
        if job["mckp_budget_bucket"] is not None:
            bench_script_args += ["--mckp-budget-bucket", str(job["mckp_budget_bucket"])]
        mcfg_arg = job["mckp_config_path"]
        if mcfg_arg is None and job["mckp_config_inline"] is not None:
            mcfg_arg = run_dir / "mckp_config_override.json"
        if mcfg_arg is not None:
            bench_script_args += ["--mckp-config", str(mcfg_arg)]
        bench_script_args += job["extra_args"]
        launcher = HERE / "run_benchmarks_launcher.py"
        command = [
            args.python_exec, "-B", str(launcher),
            "--launcher-repo-root", str(repo),
            "--launcher-benchmark-script", str(benchmark_script),
        ] + bench_script_args

    quant_val = quant
    quant_origin = quant_src
    manifest = {
        "schema_version": 2,
        "mode": "dry-run" if args.dry_run else "real",
        "status": "pending",
        "label": job["label"],
        "dataset_role": job["dataset_role"],
        "created_at": created_iso,
        "started_at": created_iso,
        "finished_at": None,
        "duration_seconds": None,
        "benchmark_duration_seconds": None,
        "benchmark_executed": False,
        "benchmark_called": False,
        "returncode": None,
        "model": job["model_full"],
        "model_tag": job["model_bare"],
        "tag": job["model_bare"],
        "digest": (model_entry or {}).get("digest"),
        "ollama_list_digest_id": (model_entry or {}).get("id"),
        "digest_source": "ollama /api/tags" if (model_entry or {}).get("digest") and ollama_info["source"].startswith("live") else ("mock_fixture" if (model_entry or {}).get("digest") else "unavailable"),
        "quantization": quant_val,
        "quantization_source": quant_origin,
        "ollama_version": ollama_info.get("ollama_version_api") or ollama_info.get("ollama_version_cli"),
        "ollama_version_cli_raw": ollama_info.get("ollama_version_cli"),
        "ollama_version_api": ollama_info.get("ollama_version_api"),
        "ollama_models_list_count": len(ollama_info.get("models_from_ollama_list", [])),
        "ollama_info_source": ollama_info["source"],
        "thinking_mode": f"fixed_{args.thinking}" if args.thinking in ("off", "on") else "default_unchanged",
        "temperature": inspect["temperature_literal"],
        "seed": inspect["seed_literal"],
        "num_ctx": job["num_ctx"],
        "mckp_budget_tokens": None,
        "mckp_budget_tokens_expected_rule": "num_ctx - (tokens(build_ollama_prompt('', query)) + output_tokens + token_safety_margin); medido no CSV ao final da run real",
        "strategies": job["strategies"],
        "benchmarks": job["benchmarks"],
        "examples_per_benchmark": job["examples_per_benchmark"],
        "full_mode": job["full"],
        "mckp_base_config_sha256": base_cfg_sha,
        "mckp_config_override_arg_path": str(job["mckp_config_path"]) if job["mckp_config_path"] else (str(run_dir / "mckp_config_override.json") if job["mckp_config_inline"] is not None else None),
        "mckp_config_override_sha256": mcfg_file_sha or (sha256_json(job["mckp_config_inline"])[0] if job["mckp_config_inline"] is not None else None),
        "mckp_config_sha256": eff_sha,
        "mckp_effective_config_sha256": eff_sha,
        "mckp_effective_config_path": str(run_dir / "mckp_effective_config.json"),
        "commit": code_info["commit"],
        "commit_sha": code_info["commit"],
        "commit_source": code_info["commit_source"],
        "code_files_sha256": code_info["code_files_sha256"],
        "hardware": hardware_info(),
        "command": command,
        "benchmark_script_args_without_launcher": bench_script_args,
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "skip_completed": bool(args.skip_completed),
        "executor": args.executor,
        "frozen_data_dir": str(frozen_check["dir"]) if frozen_check else None,
        "frozen_files_sha256": {b: f["sha256"] for b, f in frozen_check["files"].items()} if frozen_check else None,
        "frozen_rows_by_benchmark": frozen_check["rows_by_bench"] if frozen_check else None,
        "extra_args": job["extra_args"],
        "preflight_warnings": job.get("warnings", []),
        "preflight_errors": job.get("errors", []),
    }
    return manifest, command, {}


def out_matrix_root(output_root: Path, label: str) -> Path:
    return output_root / "matrix_roots" / label


def save_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def summarize_csv_results(run_dir: Path, strategies: list[str]) -> dict:
    result = {"csv_exists": False, "json_exists": False, "mckp_budget_tokens_min_median_max": None, "strategies_found_in_csv": [], "strategies_missing_from_results": [], "context_tokens_median_by_strategy": {}}
    jpath = run_dir / "benchmark_results.json"
    cpath = run_dir / "benchmark_results.csv"
    result["json_exists"] = jpath.exists()
    result["csv_exists"] = cpath.exists()
    if cpath.exists() and cpath.stat().st_size > 0:
        import csv
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        bud = []
        strat_col = set()
        ctoks = defaultdict(list)
        with cpath.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sname = r.get("strategy", "")
                strat_col.add(sname)
                bval = r.get("mckp_budget_tokens")
                if bval:
                    try:
                        bud.append(float(bval))
                    except ValueError:
                        pass
                for s in strategies:
                    if sname == s or sname.startswith(s + "_"):
                        tv = r.get("cost_compressed_tokens")
                        if tv:
                            try:
                                ctoks[s].append(float(tv))
                            except ValueError:
                                pass
        found = []
        for s in strategies:
            hit = any(x == s or x.startswith(s + "_") for x in strat_col)
            if hit:
                found.append(s)
        result["strategies_found_in_csv"] = sorted(found)
        result["strategies_missing_from_results"] = [s for s in strategies if s not in found]
        result["context_tokens_median_by_strategy"] = {
            s: float(sorted(v)[len(v) // 2]) if v else None for s, v in ctoks.items()
        }
        if bud:
            import statistics
            result["mckp_budget_tokens_min_median_max"] = [min(bud), statistics.median(bud), max(bud)]
    else:
        result["strategies_missing_from_results"] = list(strategies)
    return result


def run_and_tee(command: list[str], cwd: Path, log_path: Path, extra_env: dict) -> int:
    env = os.environ.copy()
    env.update(extra_env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--output-root", type=Path, required=True, help="OBRIGATÓRIO e fora de repo/tests (ex.: ~/mckp-runs/...)")
    ap.add_argument("--python-exec", default=sys.executable)
    ap.add_argument("--executor", choices=["launcher", "matrix"], default="launcher")
    ap.add_argument("--ollama-bin", default="ollama")
    ap.add_argument("--ollama-base-url", default=None)
    ap.add_argument("--benchmark-script", type=Path, default=None, help="Padrão: <repo>/01-context-extension-comparison/run_benchmarks.py (testes podem passar script sentinel).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-completed", action="store_true", help="Pula runs já concluídos sem sobrescrever; confere sha256 da config se houver manifesto.")
    ap.add_argument("--thinking", choices=["off", "on", "default"], default="off", help="off injeta think:false via launcher (fixa modo thinking desligado).")
    ap.add_argument("--min-free-disk-gb", type=float, default=2.0)
    ap.add_argument("--run-repo-preflight", action="store_true", help="Roda scripts/preflight_mckp.py (carrega compressores; só no Mac real).")
    ap.add_argument("--mock-ollama-json", type=Path, default=None, help="Só com --dry-run: JSON simulando ollama list/tags/version.")
    ap.add_argument("--commit-sha", default=None, help="Sobrescreve commit quando .git não está disponível.")

    # Plano ou modo cartesiano simples
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], help="Substitui ${CHAVE} no --plan (ex.: --set RAW_TOKENS_STRATEGY=raw_tokens).")
    ap.add_argument("--models", default=None, help="Tags Ollama separadas por vírgula (com ou sem prefixo ollama/).")
    ap.add_argument("--contexts", default="2048")
    ap.add_argument("--strategies", default="raw,mckp,mckp_uniform_control")
    ap.add_argument("--benchmarks", default=DEFAULT_BENCHMARKS)
    ap.add_argument("--label", default="adhoc")
    ap.add_argument("--mckp-config", default=None, help="Caminho para JSON de override MCKP (passa --mckp-config ao benchmark).")
    ap.add_argument("--mckp-mu", type=float, default=None)
    ap.add_argument("--mckp-distance", default=None)
    ap.add_argument("--mckp-budget-bucket", type=int, default=None)
    ap.add_argument("--examples-per-benchmark", type=int, default=None)
    ap.add_argument("--extra-args", default="", help="Flags extras para run_benchmarks.py (ex.: '--nova-flag valor').")
    ap.add_argument("--frozen-data-dir", default=None, help="Pasta com JSONLs congelados por benchmark (launcher).")
    ap.add_argument("--dataset-role", choices=["old_115", "new_cases", "custom"], default="custom")

    args = ap.parse_args()
    t_global = time.perf_counter()
    created_iso = utcnow()

    repo = args.repo_root.expanduser().resolve()
    out_root = args.output_root.expanduser().resolve()
    args.output_root_resolved = out_root
    args.frozen_data_dir = args.frozen_data_dir

    global_errors = []
    global_warnings = []
    repo_tests = (repo / "tests").resolve()
    if is_inside(out_root, repo_tests):
        msg = f"RECUSADO: --output-root {out_root} está dentro de repo/tests ({repo_tests}). Use pasta fora do repo."
        print(msg, file=sys.stderr)
        return 2
    if out_root == repo:
        print(f"RECUSADO: --output-root não pode ser a raiz do repo: {repo}", file=sys.stderr)
        return 2

    benchmark_script = (args.benchmark_script or (repo / "01-context-extension-comparison/run_benchmarks.py")).expanduser().resolve()
    matrix_script = repo / "scripts" / "run_ollama_benchmark_matrix.py"
    base_cfg_path = repo / "01-context-extension-comparison/mckp/config.json"
    if not base_cfg_path.exists():
        global_errors.append(f"mckp/config.json ausente: {base_cfg_path}")
    if not benchmark_script.exists():
        global_errors.append(f"benchmark script ausente: {benchmark_script}")
    if args.executor == "matrix" and not matrix_script.exists():
        global_errors.append(f"matrix script ausente: {matrix_script}")
    if args.mock_ollama_json and not args.dry_run:
        global_errors.append("--mock-ollama-json não é permitido fora de --dry-run")

    # Criação segura (já sabemos que está fora de repo/tests e != repo)
    out_root.mkdir(parents=True, exist_ok=True)

    jobs, plan_errors = normalize_plan(args, out_root)
    global_errors.extend(plan_errors)
    if args.dataset_role and not args.plan:
        for j in jobs:
            j["dataset_role"] = args.dataset_role

    inspect = inspect_benchmark_script(benchmark_script)
    matrix_inspect_src = matrix_script.read_text(encoding="utf-8") if matrix_script.exists() else ""
    matrix_mckp_config_ok = "--mckp-config" in matrix_inspect_src
    matrix_supported_flags = set(re.findall(r"add_argument\(\s*[\"'](--[A-Za-z0-9_-]+)[\"']", matrix_inspect_src))

    ollama_info = collect_ollama_info(args)
    global_errors.extend(ollama_info.pop("errors"))
    global_warnings.extend(ollama_info.pop("warnings"))
    if ollama_info.get("list_raw_output"):
        (out_root / "ollama_list_raw.txt").write_text(ollama_info["list_raw_output"], encoding="utf-8")

    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8")) if base_cfg_path.exists() else {}
    base_cfg_sha = sha256_file(base_cfg_path) if base_cfg_path.exists() else None
    code_info = commit_and_code_hashes(repo, args.commit_sha)

    # Disco livre
    probe = out_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_bytes = shutil.disk_usage(probe).free
        if free_bytes < args.min_free_disk_gb * (1024 ** 3):
            global_errors.append(f"disco livre insuficiente em {probe}: {free_bytes / 1024**3:.2f} GiB < mínimo {args.min_free_disk_gb} GiB")
    except Exception as exc:
        global_warnings.append(f"não foi possível medir disco livre: {exc}")

    # Preflight opcional pesado do repo (compressores) — só real e explícito
    if args.run_repo_preflight and not args.dry_run and not global_errors:
        rpf = subprocess.run(
            [args.python_exec, str(repo / "scripts" / "preflight_mckp.py"), "--minimum-examples", "3"],
            cwd=str(repo), capture_output=True, text=True, timeout=600,
        )
        (out_root / "repo_preflight_mckp.log").write_text(rpf.stdout + "\n--- STDERR ---\n" + rpf.stderr, encoding="utf-8")
        if rpf.returncode != 0:
            global_errors.append(f"scripts/preflight_mckp.py falhou (código {rpf.returncode}); ver {out_root / 'repo_preflight_mckp.log'}")

    job_results = []
    prepared_jobs = []
    mock_fixture_data = json.loads(Path(args.mock_ollama_json).read_text(encoding="utf-8")) if args.mock_ollama_json else None

    for job in jobs:
        job["errors"] = []
        job["warnings"] = []
        model_bare = job["model_bare"]
        model_entry = find_installed_model(ollama_info["models_merged"], model_bare)
        if model_entry is None:
            available = [m["name"] for m in ollama_info["models_merged"]]
            job["errors"].append(f"model_tag_missing: tag '{model_bare}' ausente no Ollama (tags instaladas: {available[:40]})")
        else:
            if job["expected_digest"]:
                dig = model_entry.get("digest") or model_entry.get("id") or ""
                if not dig.startswith(job["expected_digest"]):
                    job["errors"].append(f"digest divergente para {model_bare}: esperado prefixo {job['expected_digest']}, encontrado {dig}")
            cl = enrich_context_length(ollama_info, model_bare, ollama_info["base_url"], mock_fixture_data)
            model_entry["context_length"] = cl
            if cl is not None and job["num_ctx"] > cl:
                job["errors"].append(f"num_ctx={job['num_ctx']} excede context_length declarado ({cl}) para {model_bare}")

        # Estratégias e flags
        unsupported_strats = [s for s in job["strategies"] if s not in inspect["supported_strategies"]]
        if unsupported_strats:
            msg = f"estratégias não presentes em strategy_factories do script alvo: {unsupported_strats} (greedy também pode ser via mckp_config selection_mode='greedy' com estratégia 'mckp')"
            if args.dry_run:
                job["warnings"].append("dry-run_only_unintegrated_strategy: " + msg)
            else:
                job["errors"].append(msg)

        extra_flags = [a for a in job["extra_args"] if a.startswith("--")]
        missing_extra_flags = [f for f in extra_flags if f not in inspect["supported_flags"]]
        needs_mckp_config_flag = job["mckp_config_path"] is not None or job["mckp_config_inline"] is not None

        if needs_mckp_config_flag:
            if args.executor == "launcher" and not inspect["mckp_config_supported"]:
                msg = "run_benchmarks.py alvo ainda não tem --mckp-config (J.A.R.V.I.S./integração adiciona em paralelo)"
                if args.dry_run:
                    job["warnings"].append("dry-run_only_unintegrated_flag: " + msg)
                else:
                    job["errors"].append(msg)
            elif args.executor == "matrix" and not matrix_mckp_config_ok:
                msg = "scripts/run_ollama_benchmark_matrix.py alvo ainda não propaga --mckp-config"
                if args.dry_run:
                    job["warnings"].append("dry-run_only_unintegrated_flag: " + msg)
                else:
                    job["errors"].append(msg)

        if missing_extra_flags:
            msg = f"flags extras ausentes no run_benchmarks.py alvo: {missing_extra_flags}"
            if args.dry_run:
                job["warnings"].append("dry-run_only_unintegrated_extra_flags: " + msg)
            else:
                job["errors"].append(msg)

        # Config efetiva (sem tocar mckp/config.json em disco)
        eff_cfg = dict(base_cfg)
        override_file_sha = None
        if job["mckp_config_path"] is not None:
            override_data = json.loads(job["mckp_config_path"].read_text(encoding="utf-8"))
            eff_cfg = deep_merge(eff_cfg, override_data)
            override_file_sha = sha256_file(job["mckp_config_path"])
        if job["mckp_config_inline"] is not None:
            eff_cfg = deep_merge(eff_cfg, job["mckp_config_inline"])
        if job["mckp_mu"] is not None:
            eff_cfg["mu"] = job["mckp_mu"]
        if job["mckp_distance"] is not None:
            eff_cfg["distance"] = job["mckp_distance"]
        if job["mckp_budget_bucket"] is not None:
            eff_cfg["budget_bucket"] = job["mckp_budget_bucket"]
        eff_cfg["model_context_tokens"] = job["num_ctx"]
        eff_cfg.setdefault("output_tokens", 500)
        # Uniforme usa mu=0/distance none no próprio script para strategy mckp_uniform_control;
        # manifesto registra a config base efetiva do job (e a config JSON passada por --mckp-config).
        _, eff_bytes = sha256_json(eff_cfg)
        eff_sha = hashlib.sha256(eff_bytes).hexdigest()

        frozen_check = None
        if job["frozen_data_dir"]:
            if args.executor == "matrix":
                msg = "frozen_data_dir com --executor matrix exige --executor launcher (que isola os JSONLs via run_benchmarks_launcher.py)"
                if args.dry_run:
                    job["warnings"].append(msg)
                else:
                    job["errors"].append(msg)
            else:
                frozen_check = check_frozen_data(Path(job["frozen_data_dir"]).expanduser().resolve(), job["benchmarks"], job["dataset_role"], repo)
                job["errors"].extend(frozen_check["errors"])
                job["warnings"].extend(frozen_check["warnings"])

        # Caminhos de saída por run e verificação de checkpoint
        if args.executor == "launcher":
            run_dir = out_root / "runs" / model_slug(model_bare) / f"ctx-{job['num_ctx']}" / job["label"]
            manifest_path = run_dir / "run_manifest.json"
            result_json_path = run_dir / "benchmark_results.json"
            already_complete = result_json_path.exists()
        else:
            mroot = out_matrix_root(out_root, job["label"])
            run_dir = mroot / "runs" / model_slug(model_bare) / f"ctx-{job['num_ctx']}"
            manifest_path = mroot / "runner_run_manifest.json"
            result_json_path = run_dir / "benchmark_results.json"
            already_complete = result_json_path.exists()

        will_skip = False
        if already_complete:
            if args.skip_completed:
                will_skip = True
                # Conferir config sha em manifesto prévio se existir
                prev_manifest = None
                for cand in (manifest_path, run_dir / "runner_run_manifest.json"):
                    if cand.exists() and not already_complete_path_is_outer(cand, run_dir):
                        try:
                            prev_manifest = json.loads(cand.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                prev_sha = None
                if prev_manifest and prev_manifest.get("schema_version") == 2:
                    prev_sha = prev_manifest.get("mckp_effective_config_sha256")
                if prev_sha and prev_sha != eff_sha:
                    job["errors"].append(f"resultado existente tem sha256 de config diferente ({prev_sha} vs {eff_sha}); não será sobrescrito nem pulado silenciosamente")
            else:
                job["errors"].append(f"resultado já existe: {result_json_path}; use --skip-completed ou outro --output-root")

        quant_val, quant_src = infer_quantization(model_bare, (model_entry or {}).get("quantization"))
        manifest, command, _ = build_command_and_manifest(
            args, job, run_dir, manifest_path, repo, benchmark_script, inspect,
            ollama_info, model_entry, (model_entry or {}).get("quantization"), quant_src,
            eff_cfg, eff_sha, override_file_sha, base_cfg_sha, code_info, frozen_check, t_global, created_iso,
        )
        manifest["will_skip_completed"] = will_skip
        manifest["resolved_strategies_note"] = "mckp_uniform_control usa mu=0/distance=none internamente no run_benchmarks.py de referência"

        # Skip nunca grava nada dentro da pasta da run concluída.
        if will_skip and (job["errors"] == []) and (not global_errors):
            skip_dir = out_root / "checkpoint_skips"
            skip_sidecar = skip_dir / f"{job['label']}.json"
            skip_manifest = dict(manifest)
            skip_manifest["status"] = "skipped_completed"
            skip_manifest["finished_at"] = utcnow()
            skip_manifest["duration_seconds"] = round(time.perf_counter() - t_global, 4)
            skip_manifest["preserved_existing_manifest_path"] = str(manifest_path) if manifest_path.exists() else None
            save_json_atomic(skip_sidecar, skip_manifest)
            job_results.append({"label": job["label"], "status": "skipped_completed", "manifest_path": str(skip_sidecar), "output_dir": str(run_dir)})
            continue

        # Escreve JSONs de config override inline e efetiva (nunca toca mckp/config.json do repo)
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json_atomic(run_dir / "mckp_effective_config.json", eff_cfg)
        if job["mckp_config_inline"] is not None and job["mckp_config_path"] is None:
            save_json_atomic(run_dir / "mckp_config_override.json", job["mckp_config_inline"])
            manifest["mckp_config_override_sha256"] = sha256_file(run_dir / "mckp_config_override.json")

        prepared_jobs.append((job, run_dir, manifest_path, manifest, command, eff_bytes))

    # Preflight final
    failed_jobs_pre = [j for j in jobs if j["errors"]]
    preflight_ok = not global_errors and not failed_jobs_pre

    preflight_doc = {
        "generated_at": utcnow(),
        "dry_run": bool(args.dry_run),
        "overall_ok": preflight_ok,
        "repo_root": str(repo),
        "output_root": str(out_root),
        "output_root_outside_repo_tests": not is_inside(out_root, repo_tests),
        "global_errors": global_errors,
        "global_warnings": global_warnings,
        "jobs_errors": {j["label"]: j["errors"] for j in jobs if j["errors"]},
        "jobs_warnings": {j["label"]: j["warnings"] for j in jobs if j["warnings"]},
        "benchmark_script_inspection": {
            "script": str(benchmark_script),
            "mckp_config_supported": inspect["mckp_config_supported"],
            "supported_strategies": inspect["supported_strategies"],
            "supported_flags": inspect["supported_flags"],
        },
        "ollama_preflight": ollama_info,
        "disk_min_free_gb_required": args.min_free_disk_gb,
        "note_dry_run": "Avisos com prefixo dry-run_only_unintegrated_* são permitidos em --dry-run, mas abortam execução real." if args.dry_run else None,
    }
    save_json_atomic(out_root / "preflight_report.json", preflight_doc)

    if not preflight_ok:
        # Grava manifesto completo mesmo em falha de preflight (R9), sem chamar benchmark.
        for job, run_dir, manifest_path, manifest, command, eff_bytes in prepared_jobs:
            manifest["status"] = "dry_run_preflight_failed" if args.dry_run else "preflight_failed"
            manifest["finished_at"] = utcnow()
            manifest["duration_seconds"] = round(time.perf_counter() - t_global, 4)
            manifest["benchmark_executed"] = False
            manifest["benchmark_called"] = False
            manifest["preflight_errors"] = list(job["errors"]) + list(global_errors)
            manifest["preflight_warnings"] = list(job["warnings"])
            # Nunca sobrescreve manifesto de run real existente em caso de falha
            out_m = manifest_path
            if manifest_path.exists() and (run_dir / "benchmark_results.json").exists():
                out_m = run_dir / ("dry_run_preflight_manifest.json" if args.dry_run else "preflight_failed_manifest.json")
            save_json_atomic(out_m, manifest)
            job_results.append({"label": job["label"], "status": manifest["status"], "manifest_path": str(out_m), "output_dir": str(run_dir)})
        save_json_atomic(out_root / "runs_summary.json", {
            "finished_at": utcnow(), "dry_run": bool(args.dry_run), "preflight_ok": False,
            "returncode": 2, "jobs": job_results,
        })
        print(json.dumps({"preflight_ok": False, "returncode": 2, "global_errors": global_errors, "jobs_errors": {j["label"]: j["errors"] for j in failed_jobs_pre}, "preflight_report": str(out_root / "preflight_report.json")}, ensure_ascii=False, indent=2))
        return 2

    failures = 0
    for job, run_dir, manifest_path, manifest, command, eff_bytes in prepared_jobs:
        manifest["command"] = command
        manifest["would_run_command"] = command
        if args.dry_run:
            manifest["status"] = "dry_run_ok"
            manifest["finished_at"] = utcnow()
            manifest["duration_seconds"] = round(time.perf_counter() - t_global, 4)
            manifest["benchmark_duration_seconds"] = None
            manifest["benchmark_executed"] = False
            manifest["benchmark_called"] = False
            save_json_atomic(manifest_path, manifest)
            job_results.append({"label": job["label"], "status": "dry_run_ok", "manifest_path": str(manifest_path), "output_dir": str(run_dir), "warnings": job["warnings"]})
            continue

        manifest["status"] = "running"
        save_json_atomic(manifest_path, manifest)
        t0 = time.perf_counter()
        extra_env = {"MCKP_OLLAMA_THINK": args.thinking if args.thinking in ("off", "on") else ""}
        if job["frozen_data_dir"]:
            extra_env["MCKP_FROZEN_DATA_DIR"] = str(Path(job["frozen_data_dir"]).expanduser().resolve())
        rc = run_and_tee(command, repo, run_dir / "run.log", extra_env)
        dur = time.perf_counter() - t0
        csv_summary = summarize_csv_results(run_dir, job["strategies"])
        if rc == 0 and not csv_summary["strategies_missing_from_results"]:
            status = "completed"
        elif rc == 0:
            status = "failed_missing_strategies"
            failures += 1
        else:
            status = "failed"
            failures += 1
        manifest.update({
            "status": status,
            "finished_at": utcnow(),
            "duration_seconds": round(dur, 6),
            "benchmark_duration_seconds": round(dur, 6),
            "benchmark_executed": True,
            "benchmark_called": True,
            "returncode": rc,
            "mckp_budget_tokens": (csv_summary["mckp_budget_tokens_min_median_max"] or [None, None, None])[1],
            "mckp_budget_tokens_min_median_max": csv_summary["mckp_budget_tokens_min_median_max"],
            "context_tokens_median_by_strategy": csv_summary["context_tokens_median_by_strategy"],
            "csv_results_summary": csv_summary,
        })
        save_json_atomic(manifest_path, manifest)
        job_results.append({"label": job["label"], "status": status, "returncode": rc, "duration_seconds": round(dur, 3), "manifest_path": str(manifest_path), "output_dir": str(run_dir)})
        save_json_atomic(out_root / "runs_summary.json", {
            "finished_at": utcnow(), "dry_run": False, "preflight_ok": True,
            "partial_checkpoint": True, "jobs_so_far": job_results,
        })

    overall_rc = 1 if failures else 0
    save_json_atomic(out_root / "runs_summary.json", {
        "finished_at": utcnow(), "dry_run": bool(args.dry_run), "preflight_ok": True,
        "returncode": overall_rc, "jobs": job_results,
    })
    print(json.dumps({
        "preflight_ok": True, "dry_run": bool(args.dry_run), "returncode": overall_rc,
        "jobs": [{k: j.get(k) for k in ("label", "status", "manifest_path", "warnings") if j.get(k) is not None} for j in job_results],
        "output_root": str(out_root),
    }, ensure_ascii=False, indent=2))
    return overall_rc


def already_complete_path_is_outer(cand: Path, run_dir: Path) -> bool:
    # runner_run_manifest.json fora de run_dir não conflita com inner run_manifest.json do matrix
    return cand.parent != run_dir


if __name__ == "__main__":
    raise SystemExit(main())
