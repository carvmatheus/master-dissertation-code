#!/usr/bin/env python3
"""Lançador fino para run_benchmarks.py sem editar repo/.

Uso (chamado por runner_mckp.py):
  python -B run_benchmarks_launcher.py --repo-root <repo> --benchmark-script <script> \
      [todos os argumentos normais de run_benchmarks.py repassados]

Recursos opcionais via variáveis de ambiente (lidas aqui antes de main()):
- MCKP_FROZEN_DATA_DIR: faz todos os benchmarks JsonlBenchmark lerem os JSONLs
  congelados dessa pasta (em vez de repo/data/benchmarks) e nomeia `test_case`
  como `metadata.frozen_case_id` (ou `<benchmark>_novo_<i>`).
- MCKP_OLLAMA_THINK=off|on: injeta `"think": false` (ou true) nas chamadas HTTP
  `/api/chat` e `/api/generate` feitas por `run_benchmarks._ollama_request`.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import importlib.util
import os
from pathlib import Path


def patch_frozen_data_dir(frozen_dir: Path) -> None:
    proj = os.environ["MCKP_PROJECT_DIR"]
    if proj not in sys.path:
        sys.path.insert(0, proj)
    from benchmarks import real_world as rw  # type: ignore

    frozen_dir = frozen_dir.resolve()

    def patched_init(self, data_dir=None):
        _orig_init(self, data_dir=frozen_dir)

    _orig_init = rw.JsonlBenchmark.__init__
    _orig_gen = rw.JsonlBenchmark.generate_test_cases

    def patched_gen(self, *args, **kwargs):
        cases = _orig_gen(self, *args, **kwargs)
        for i, tc in enumerate(cases):
            fid = (tc.metadata or {}).get("frozen_case_id") or f"{self.name}_novo_{i}"
            tc.name = fid
        return cases

    rw.JsonlBenchmark.__init__ = patched_init
    rw.JsonlBenchmark.generate_test_cases = patched_gen


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"não foi possível carregar módulo: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--launcher-repo-root", required=True)
    ap.add_argument("--launcher-benchmark-script", required=True)
    known, passthrough = ap.parse_known_args()

    repo = Path(known.launcher_repo_root).resolve()
    script = Path(known.launcher_benchmark_script).resolve()
    proj = repo / "01-context-extension-comparison"
    os.environ["MCKP_PROJECT_DIR"] = str(proj)
    if str(proj) not in sys.path:
        sys.path.insert(0, str(proj))

    frozen = os.environ.get("MCKP_FROZEN_DATA_DIR")
    if frozen:
        patch_frozen_data_dir(Path(frozen))

    mod = load_module("mckp_repo_run_benchmarks", script)

    think = os.environ.get("MCKP_OLLAMA_THINK", "").strip().lower()
    if think in ("off", "on"):
        orig_req = mod._ollama_request
        want = think == "on"

        def wrapped_req(path, payload, timeout=900):
            body = dict(payload)
            if path in ("/api/chat", "/api/generate"):
                body["think"] = want
            return orig_req(path, body, timeout=timeout)

        mod._ollama_request = wrapped_req

    sys.argv = [str(script)] + passthrough
    result = mod.main()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
