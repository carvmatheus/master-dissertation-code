"""Testes unitários de greedy (R5), --mckp-config (R6), orçamento efetivo,
correção do estouro de prompt por fronteira de tokens e Raw por tokens (R4).

Sem torch, sentence_transformers, llmlingua, tiktoken, Ollama ou chamadas de LLM:
usa contador de tokens sintético, mocks de particionador/importância/cardápio e
espias sobre MCKPSolver.solve.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_DIR.parent
BASE_CONFIG_PATH = PROJECT_DIR / "mckp" / "config.json"
PRESETS_DIR = REPO_ROOT / "configs" / "mckp"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

if "dotenv" not in sys.modules:
    try:
        import dotenv  # noqa: F401
    except ImportError:
        sys.modules["dotenv"] = types.SimpleNamespace(
            load_dotenv=lambda *args, **kwargs: None
        )

import run_benchmarks  # noqa: E402
from mckp.budget import compute_context_budget, truncate_to_token_budget  # noqa: E402
from mckp.models import CompressionOption, MCKPConfig, Partition, load_mckp_config  # noqa: E402
from mckp.solver import (  # noqa: E402
    InfeasibleMCKPError,
    MCKPSolver,
    UniformControlSolver,
    greedy_select,
)
from mckp.strategy import MCKPStrategy  # noqa: E402


class CharCounter:
    """Contador sintético determinístico (1 caractere = 1 token)."""

    def count(self, text: str) -> int:
        return len(text)


class BoundaryBPECounter:
    """Simula custo de tokens com junção não aditiva na borda do template.

    Cada contexto não vazio embutido no template `build_ollama_prompt` soma
    `extra_tokens` adicionais (efeito de fronteira BPE), enquanto a contagem
    isolada do contexto e do template vazio não paga esse acréscimo.
    """

    def __init__(self, extra_tokens: int = 1):
        self.extra_tokens = extra_tokens

    def count(self, text: str) -> int:
        base = len(text)
        extra = 0
        if "CONTEXTO:\n" in text and "\n\nPERGUNTA:" in text:
            inner = text.split("CONTEXTO:\n", 1)[1].split("\n\nPERGUNTA:", 1)[0]
            if inner:
                extra = self.extra_tokens
        return base + extra


def _opt(j: int, comp: str, cost: int, value: float, param: float = 1.0) -> CompressionOption:
    text = "" if comp == "omission" else ("x" * cost)
    return CompressionOption(
        partition_index=j,
        compressor=comp,
        param=param,
        text=text,
        token_cost=cost,
        fidelity=1.0 if comp != "omission" else 0.0,
        importance=value if comp != "omission" else 0.0,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_stubbed_strategy(
    config: MCKPConfig,
    options,
    counter=None,
    boundary_counter=None,
) -> MCKPStrategy:
    counter = counter or CharCounter()
    strategy = MCKPStrategy(config, token_counter=counter)
    strategy.partitioner = SimpleNamespace(
        partition=lambda text, q: [
            Partition(index=j, text=f"particao-{j}", importance=1.0)
            for j in range(len(options))
        ]
    )
    strategy.importance = SimpleNamespace(score=lambda parts, q: parts)
    generator = SimpleNamespace(
        generate=lambda partitions, q, option_set=None: options,
        failures=[],
        rejections=[],
        adjustments=[],
        cache_hits=0,
        cache_misses=0,
    )
    strategy.option_generator = generator
    return strategy


# ---------------------------------------------------------------------------
# R5: greedy
# ---------------------------------------------------------------------------

def test_greedy_respects_budget_and_menu_random():
    import random

    rng = random.Random(1234)
    for _ in range(60):
        n = rng.randint(1, 8)
        options = []
        for j in range(n):
            m = rng.randint(1, 5)
            cls_opts = []
            for k in range(m):
                cost = rng.choice([0, 1, 3, 5, 8, 12])
                comp = "omission" if cost == 0 and k % 2 == 0 else f"c{k}"
                fid = round(rng.uniform(0.0, 1.0), 3)
                imp = round(rng.uniform(0.1, 1.0), 3)
                opt = CompressionOption(
                    partition_index=j,
                    compressor=comp,
                    param=float(k) / 10.0,
                    text="" if comp == "omission" else ("a" * cost),
                    token_cost=cost,
                    fidelity=fid,
                    importance=imp,
                )
                cls_opts.append(opt)
            options.append(cls_opts)
        budget = rng.randint(0, 45)
        min_cost = sum(min(o.token_cost for o in cls) for cls in options)

        if min_cost > budget:
            with pytest.raises(InfeasibleMCKPError):
                greedy_select(options, budget)
            continue

        sol = greedy_select(options, budget)
        assert sol.total_cost <= budget
        assert sol.total_cost == sum(o.token_cost for o in sol.chosen)
        assert sol.total_value == pytest.approx(sum(o.value for o in sol.chosen))
        assert len(sol.chosen) == n
        for j, chosen in enumerate(sol.chosen):
            assert any(chosen is cand for cand in options[j])


def test_greedy_is_deterministic_across_repetitions():
    options = [
        [_opt(0, "omission", 0, 0.0), _opt(0, "c", 4, 3.2), _opt(0, "identity", 10, 5.0)],
        [_opt(1, "omission", 0, 0.0), _opt(1, "c", 3, 2.4), _opt(1, "identity", 9, 4.5)],
    ]
    runs = [greedy_select(options, 13) for _ in range(5)]
    for sol in runs:
        assert [(o.compressor, o.token_cost, o.value) for o in sol.chosen] == [
            (o.compressor, o.token_cost, o.value) for o in runs[0].chosen
        ]


def test_greedy_tiebreak_partition_and_option_index():
    # Densidade 1.0, mesmo dv e dc em j=0 e j=1: vence a partição de menor índice.
    options = [
        [_opt(0, "omission", 0, 0.0), _opt(0, "a", 4, 4.0)],
        [_opt(1, "omission", 0, 0.0), _opt(1, "b", 4, 4.0)],
    ]
    sol = greedy_select(options, 4)
    assert [o.compressor for o in sol.chosen] == ["a", "omission"]

    # Mesma partição, duas opções com mesmo custo e mesmo valor: menor índice da opção.
    same_cost = [
        [
            _opt(0, "omission", 0, 0.0),
            _opt(0, "primeira", 4, 4.0),
            _opt(0, "segunda", 4, 4.0),
        ]
    ]
    sol2 = greedy_select(same_cost, 4)
    assert sol2.chosen[0].compressor == "primeira"

    # Base de custo mínimo com desempate por maior valor.
    base_tie = [[_opt(0, "zero_barato", 2, 0.5), _opt(0, "zero_rico", 2, 0.9), _opt(0, "caro", 10, 9.0)]]
    sol3 = greedy_select(base_tie, 2)
    assert sol3.chosen[0].compressor == "zero_rico"


def test_greedy_uses_omission_to_fit_small_budget():
    options = [
        [_opt(0, "identity", 10, 10.0), _opt(0, "omission", 0, 0.0)],
        [_opt(1, "identity", 10, 10.0), _opt(1, "omission", 0, 0.0)],
    ]
    sol = greedy_select(options, 0)
    assert [o.compressor for o in sol.chosen] == ["omission", "omission"]
    assert sol.total_cost == 0


def test_greedy_empty_and_invalid_inputs():
    assert greedy_select([], 100).chosen == []
    with pytest.raises(ValueError):
        greedy_select([[_opt(0, "identity", 1, 1.0)]], -1)
    with pytest.raises(ValueError):
        greedy_select([[]], 5)


@pytest.mark.parametrize("mode", ["mckp", "uniform_control", "greedy"])
def test_selection_mode_validation(mode):
    cfg = MCKPConfig(selection_mode=mode)
    assert cfg.selection_mode == mode


@pytest.mark.parametrize("bad_mode", ["mckp_greedy", "gulosa", "dp", "", None])
def test_invalid_selection_mode_rejected(bad_mode):
    with pytest.raises(ValueError, match="selection_mode"):
        MCKPConfig(selection_mode=bad_mode)


def test_greedy_strategy_process_never_instantiates_or_calls_mckp_solver(monkeypatch):
    call_log = []

    def forbidden_solve(self, *args, **kwargs):
        call_log.append("solve")
        raise AssertionError("MCKPSolver.solve ou UniformControlSolver.solve chamado em greedy")

    class ForbiddenMCKPSolver:
        def __init__(self, *args, **kwargs):
            call_log.append("init")
            raise AssertionError("MCKPSolver instanciado em greedy")

        def solve(self, *args, **kwargs):
            call_log.append("solve")
            raise AssertionError("MCKPSolver.solve chamado em greedy")

    monkeypatch.setattr(MCKPSolver, "solve", forbidden_solve)
    monkeypatch.setattr(UniformControlSolver, "solve", forbidden_solve)
    monkeypatch.setattr("mckp.strategy.MCKPSolver", ForbiddenMCKPSolver)

    options = [
        [_opt(0, "identity", 20, 20.0), _opt(0, "omission", 0, 0.0)],
        [_opt(1, "identity", 20, 20.0), _opt(1, "omission", 0, 0.0)],
    ]
    cfg = MCKPConfig(
        selection_mode="greedy",
        budget_tokens=25,
        model_context_tokens=None,
        adaptive_budget_rate=False,
    )
    strategy = _make_stubbed_strategy(cfg, options)
    assert strategy.solver is None

    result = strategy.process("texto de contexto", "pergunta?")
    assert call_log == []
    assert len(result) == 1
    diag = strategy.last_diagnostics
    assert diag["selection_mode"] == "greedy"
    assert diag["solver_cost_tokens"] <= diag["budget_tokens"] == 25
    assert diag["actual_context_tokens"] <= diag["budget_tokens"]
    chosen_names = diag["chosen_compressors"]
    assert len(chosen_names) == 2
    for j, comp_name in enumerate(chosen_names):
        assert comp_name in {o.compressor for o in options[j]}


# ---------------------------------------------------------------------------
# Orçamento efetivo em 2.048 e 8.192 (budget_tokens 4000 vs reserva / num_ctx)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctx", [2048, 8192])
def test_effective_budget_uses_window_reserve_not_config_4000(num_ctx):
    cfg = MCKPConfig(
        budget_tokens=4000,
        model_context_tokens=num_ctx,
        output_tokens=500,
        token_safety_margin=256,
    )
    strategy = MCKPStrategy(cfg, token_counter=CharCounter())
    query = "Qual é a capital da França?"
    overhead = CharCounter().count(strategy.prompt_builder("", query))
    budget = strategy._budget(query)

    assert budget == num_ctx - overhead - 500 - 256
    assert budget != 4000
    assert 0 < budget < num_ctx

    # Paridade exata com o orçamento usado pelo baseline raw_tokens.
    shared = compute_context_budget(
        num_ctx, query, strategy.prompt_builder, CharCounter(), 500, 256, 4000
    )
    assert shared == budget

    # Sem model_context_tokens (uso isolado fora do runner), aí sim usa budget_tokens.
    cfg_isolated = MCKPConfig(budget_tokens=4000, model_context_tokens=None)
    strategy_isolated = MCKPStrategy(cfg_isolated, token_counter=CharCounter())
    assert strategy_isolated._budget(query) == 4000


# ---------------------------------------------------------------------------
# Correção do estouro de 1 token (e de fronteira BPE) no prompt final
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extra_tokens", [1, 9])
@pytest.mark.parametrize("mode", ["mckp", "uniform_control", "greedy"])
def test_prompt_final_never_exceeds_window_reserve_after_boundary_overflow(extra_tokens, mode, monkeypatch):
    counter = BoundaryBPECounter(extra_tokens=extra_tokens)
    output_tokens = 500
    margin = 256
    target_context_budget = 200

    def prompt_builder(context: str, query: str) -> str:
        return f"CONTEXTO:\n{context}\n\nPERGUNTA: {query}\n\nRESPOSTA:"

    l0 = counter.count(prompt_builder("", "pergunta"))
    model_context_tokens = l0 + target_context_budget + output_tokens + margin

    # Identidades com custo serializado 100 cada (separador incluído na 2ª) somam
    # exatamente o orçamento inicial 200. O prompt montado então estoura o teto
    # exatamente por `extra_tokens` devido à junção não aditiva simulada.
    from mckp.reconstructor import serialized_option_cost

    t0, t1 = "a" * 100, "b" * 95
    opt0 = CompressionOption(0, "identity", 1.0, t0, serialized_option_cost(t0, 0, counter), 1.0, 1.0)
    opt1 = CompressionOption(1, "identity", 1.0, t1, serialized_option_cost(t1, 1, counter), 1.0, 1.0)
    assert opt0.token_cost == 100 and opt1.token_cost == 100
    options = [
        [opt0, _opt(0, "omission", 0, 0.0)],
        [opt1, _opt(1, "omission", 0, 0.0)],
    ]
    cfg = MCKPConfig(
        selection_mode=mode,
        model_context_tokens=model_context_tokens,
        output_tokens=output_tokens,
        token_safety_margin=margin,
        adaptive_budget_rate=False,
    )
    strategy = _make_stubbed_strategy(cfg, options, counter=counter)
    strategy.prompt_builder = prompt_builder

    if mode == "greedy":
        spy = MagicMock(side_effect=AssertionError("DP chamado no modo greedy"))
        monkeypatch.setattr(MCKPSolver, "solve", spy)
    else:
        spy = None

    before = counter.count(prompt_builder("x" * 200, "pergunta"))
    assert before + output_tokens + margin > model_context_tokens

    compressed = strategy.process("contexto longo", "pergunta")[0]
    diag = strategy.last_diagnostics

    assert diag["budget_tokens"] == target_context_budget
    assert diag["actual_context_tokens"] <= diag["budget_tokens"]
    assert diag["solver_cost_tokens"] <= diag["budget_tokens"]
    assert counter.count(compressed) <= diag["budget_tokens"]
    assert diag["prompt_tokens"] + output_tokens + margin <= model_context_tokens
    assert diag["budget_repair_iterations"] >= 1
    assert diag["selection_budget_tokens"] <= diag["budget_tokens"]
    assert len(diag["chosen_compressors"]) == 2
    if spy is not None:
        spy.assert_not_called()


def test_normal_additive_case_does_not_trigger_repair():
    counter = CharCounter()
    cfg = MCKPConfig(
        selection_mode="greedy",
        budget_tokens=100,
        model_context_tokens=None,
        adaptive_budget_rate=False,
    )
    options = [[_opt(0, "identity", 40, 40.0), _opt(0, "omission", 0, 0.0)]]
    strategy = _make_stubbed_strategy(cfg, options, counter=counter)
    strategy.process("abc", "q")
    assert strategy.last_diagnostics["budget_repair_iterations"] == 0


# ---------------------------------------------------------------------------
# R6: --mckp-config e propagação na matriz Ollama
# ---------------------------------------------------------------------------

def test_load_mckp_config_override_preserves_disk_and_base_defaults(tmp_path):
    before_sha = _sha256(BASE_CONFIG_PATH)
    override = tmp_path / "override.json"
    override.write_text(
        json.dumps({
            "weights": {"w_r": 0.2, "w_d": 0.3, "w_p": 0.5},
            "mu": 0.42,
            "selection_mode": "greedy",
        }),
        encoding="utf-8",
    )

    base = MCKPConfig.from_json(BASE_CONFIG_PATH)
    cfg = load_mckp_config(BASE_CONFIG_PATH, override_path=override)

    assert cfg.weights == {"w_r": 0.2, "w_d": 0.3, "w_p": 0.5}
    assert cfg.mu == pytest.approx(0.42)
    assert cfg.selection_mode == "greedy"
    assert cfg.distance == base.distance
    assert cfg.budget_bucket == base.budget_bucket
    assert cfg.option_set == base.option_set
    assert _sha256(BASE_CONFIG_PATH) == before_sha

    # Explicit kwargs não None têm precedência sobre o JSON de override.
    cfg2 = load_mckp_config(BASE_CONFIG_PATH, override_path=override, mu=0.05)
    assert cfg2.mu == pytest.approx(0.05)
    assert cfg2.selection_mode == "greedy"


def test_load_mckp_config_rejects_invalid_mode_and_non_object_json(tmp_path):
    before_sha = _sha256(BASE_CONFIG_PATH)
    bad_mode = tmp_path / "bad_mode.json"
    bad_mode.write_text(json.dumps({"selection_mode": "invalido"}), encoding="utf-8")
    with pytest.raises(ValueError, match="selection_mode"):
        load_mckp_config(BASE_CONFIG_PATH, override_path=bad_mode)

    bad_root = tmp_path / "list.json"
    bad_root.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_mckp_config(BASE_CONFIG_PATH, override_path=bad_root)
    assert _sha256(BASE_CONFIG_PATH) == before_sha


def test_run_benchmarks_cli_flag_and_help(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["run_benchmarks.py", "--mckp-config", "/tmp/meu_mckp.json"]
    )
    args = run_benchmarks.parse_args()
    assert args.mckp_config == "/tmp/meu_mckp.json"

    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        run_benchmarks.parse_args()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--mckp-config" in out
    assert "raw_tokens" in out
    assert "greedy" in out


def _import_matrix_module():
    import importlib.util

    path = REPO_ROOT / "scripts" / "run_ollama_benchmark_matrix.py"
    spec = importlib.util.spec_from_file_location("matrix_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matrix_script_forwards_mckp_config_and_records_manifest(tmp_path, monkeypatch):
    matrix = _import_matrix_module()
    override = tmp_path / "meu_config.json"
    override.write_text(json.dumps({"mu": 0.3}), encoding="utf-8")
    out_root = tmp_path / "out"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_ollama_benchmark_matrix.py",
            "--models", "llama3.1:8b-instruct-q8_0",
            "--contexts", "2048",
            "--benchmarks", "longbench",
            "--strategies", "raw_tokens,mckp,greedy",
            "--mckp-config", str(override),
            "--output-root", str(out_root),
        ],
    )
    parsed = matrix.parse_args()
    assert parsed.mckp_config == str(override)

    captured = {}

    monkeypatch.setattr(matrix, "ensure_server", lambda output_root: None)
    monkeypatch.setattr(matrix, "save_model_metadata", lambda model, root: None)
    monkeypatch.setattr(matrix, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0), Popen=None))
    monkeypatch.setattr(matrix, "unload_model", lambda model: None)
    monkeypatch.setattr(matrix, "save_context_comparison", lambda root: root / "context_comparison.csv")

    def fake_run_and_tee(command, cwd, log_path):
        captured["command"] = command
        out_dir = Path(command[command.index("--output-dir") + 1])
        (out_dir / "benchmark_results.json").write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(matrix, "run_and_tee", fake_run_and_tee)
    rc = matrix.main()
    assert rc == 0
    assert "--mckp-config" in captured["command"]
    idx = captured["command"].index("--mckp-config")
    assert captured["command"][idx + 1] == str(override.resolve())

    manifest_path = next(out_root.glob("runs/*/ctx-2048/run_manifest.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["mckp_config_override"] == str(override.resolve())
    assert manifest["mckp_config_override_sha256"] == _sha256(override)
    assert manifest["mckp_config_sha256"] == _sha256(
        matrix.REPO_ROOT / "01-context-extension-comparison" / "mckp" / "config.json"
    )


def test_create_mckp_strategy_applies_json_and_cli_precedence(tmp_path, monkeypatch):
    captured = []

    class FakeMCKPStrategy:
        def __init__(self, config, **kwargs):
            captured.append(config)
            self.last_diagnostics = {"budget_tokens": 10, "prompt_tokens": 20}

        def process(self, context, query):
            return [context]

    monkeypatch.setattr(run_benchmarks, "MCKPStrategy", FakeMCKPStrategy)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
    monkeypatch.setenv("OLLAMA_MAX_OUTPUT_TOKENS", "500")
    base_sha = _sha256(BASE_CONFIG_PATH)

    override = tmp_path / "mckp.json"
    override.write_text(
        json.dumps({
            "weights": {"w_r": 0.75, "w_d": 0.25, "w_p": 0.0},
            "mu": 0.3,
            "selection_mode": "greedy",
            "budget_bucket": 8,
        }),
        encoding="utf-8",
    )

    run_benchmarks.create_mckp_strategy("ollama/m", mckp_config=str(override))
    cfg = captured[-1]
    assert cfg.selection_mode == "greedy"
    assert cfg.mu == pytest.approx(0.3)
    assert cfg.weights == {"w_r": 0.75, "w_d": 0.25, "w_p": 0.0}
    assert cfg.budget_bucket == 8
    assert cfg.model_context_tokens == 2048

    # Flag explícita --mckp-mu vence mu do JSON.
    run_benchmarks.create_mckp_strategy(
        "ollama/m", mckp_config=str(override), mu=0.05
    )
    assert captured[-1].mu == pytest.approx(0.05)

    # Sem override e sem selection_mode explícito, mantém o padrão de mckp/config.json.
    run_benchmarks.create_mckp_strategy("ollama/m")
    default_cfg = captured[-1]
    assert default_cfg.selection_mode == "mckp"
    assert default_cfg.mu == pytest.approx(0.1)

    # Contrato do controle uniforme quando chamado com seus overrides explícitos.
    run_benchmarks.create_mckp_strategy(
        "ollama/m",
        mckp_config=str(override),
        mu=0.0,
        distance="none",
        budget_bucket=1,
        selection_mode="uniform_control",
    )
    uni = captured[-1]
    assert uni.selection_mode == "uniform_control"
    assert uni.mu == 0.0
    assert uni.distance == "none"
    assert uni.budget_bucket == 1
    assert _sha256(BASE_CONFIG_PATH) == base_sha


def test_main_registers_greedy_and_raw_tokens_with_override(tmp_path, monkeypatch):
    configs_by_name = {}
    env_snapshot = dict(os.environ)

    class FakeRunner:
        def __init__(self, output_dir):
            self.output_dir = output_dir
            self.strategies = {}
            self.results = []
            self.registered = {}

        def register_strategy(self, name, fn, desc):
            self.strategies[name] = fn
            self.registered[name] = fn

        def run_all_benchmarks(self, configs):
            pass

        def save_results_csv(self):
            pass

        def save_results_json(self):
            pass

        def save_comparison_table(self):
            pass

        def print_summary(self):
            pass

    captured_strategies = []

    class CaptureMCKP(MCKPStrategy):
        def __init__(self, config, **kwargs):
            super().__init__(config, token_counter=CharCounter(), **kwargs)
            captured_strategies.append(config)

    override = tmp_path / "w.json"
    override.write_text(
        json.dumps({"weights": {"w_r": 0.2, "w_d": 0.3, "w_p": 0.5}, "mu": 0.2}),
        encoding="utf-8",
    )

    monkeypatch.setattr(run_benchmarks, "BenchmarkRunner", FakeRunner)
    monkeypatch.setattr(run_benchmarks, "MCKPStrategy", CaptureMCKP)
    monkeypatch.setattr(run_benchmarks, "set_ollama_model_loaded", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmarks.py",
            "--models", "ollama/llama3.1:8b-instruct-q8_0",
            "--strategies", "mckp,greedy,mckp_uniform_control,raw_tokens",
            "--benchmarks", "longbench",
            "--output-dir", str(tmp_path / "saidas"),
            "--ollama-num-ctx", "2048",
            "--mckp-config", str(override),
        ],
    )
    try:
        run_benchmarks.main()
    finally:
        os.environ.clear()
        os.environ.update(env_snapshot)

    modes = sorted(c.selection_mode for c in captured_strategies)
    assert modes == ["greedy", "mckp", "uniform_control"]
    for c in captured_strategies:
        assert c.weights == {"w_r": 0.2, "w_d": 0.3, "w_p": 0.5}
        assert c.model_context_tokens == 2048


# ---------------------------------------------------------------------------
# JSONs prontos de ablação (Gate G0 / T010)
# ---------------------------------------------------------------------------

def test_gate_g0_preset_jsons_load_cleanly():
    before = _sha256(BASE_CONFIG_PATH)
    expected_weights = {
        "weights_default.json": (0.6, 0.2, 0.2),
        "weights_h2_no_pos.json": (0.75, 0.25, 0.0),
        "weights_thirds.json": (1 / 3, 1 / 3, 1 / 3),
    }
    for fname, (wr, wd, wp) in expected_weights.items():
        cfg = load_mckp_config(BASE_CONFIG_PATH, PRESETS_DIR / fname)
        assert cfg.weights["w_r"] == pytest.approx(wr)
        assert cfg.weights["w_d"] == pytest.approx(wd)
        assert cfg.weights["w_p"] == pytest.approx(wp)
        assert cfg.selection_mode == "mckp"
        assert cfg.mu == pytest.approx(0.1)

    for fname, mu_val in [("mu_0.json", 0.0), ("mu_0.1.json", 0.1), ("mu_0.3.json", 0.3)]:
        cfg = load_mckp_config(BASE_CONFIG_PATH, PRESETS_DIR / fname)
        assert cfg.mu == pytest.approx(mu_val)
        assert cfg.selection_mode == "mckp"

    greedy_cfg = load_mckp_config(BASE_CONFIG_PATH, PRESETS_DIR / "greedy.json")
    assert greedy_cfg.selection_mode == "greedy"
    assert _sha256(BASE_CONFIG_PATH) == before


# ---------------------------------------------------------------------------
# R4: raw_tokens por tokens no mesmo orçamento do MCKP
# ---------------------------------------------------------------------------

def test_truncate_to_token_budget_cases():
    counter = CharCounter()
    assert truncate_to_token_budget("abcdef", 10, counter) == "abcdef"
    assert truncate_to_token_budget("abcdef", 0, counter) == ""
    assert counter.count(truncate_to_token_budget("abcdef", 4, counter)) <= 4

    long_word = "a" * 500
    trunc_word = truncate_to_token_budget(long_word, 37, counter)
    assert counter.count(trunc_word) <= 37

    multi = "alpha beta gamma delta epsilon zeta eta theta"
    t = truncate_to_token_budget(multi, 20, counter)
    assert counter.count(t) <= 20 and len(t) > 0
    assert multi.startswith(t)


@pytest.mark.parametrize("num_ctx", [2048, 8192])
def test_raw_tokens_budget_equals_mckp_budget_and_context_fits(num_ctx, monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", str(num_ctx))
    monkeypatch.setenv("OLLAMA_MAX_OUTPUT_TOKENS", "500")
    calls = []

    def fake_create_ollama(model, truncate_context=True):
        calls.append({"model": model, "truncate_context": truncate_context})

        def base_fn(context, query):
            base_fn.last_call = {"prompt_eval_count": CharCounter().count(context)}
            return "resposta fake"

        base_fn.last_call = {}
        return base_fn

    monkeypatch.setattr(run_benchmarks, "create_ollama_strategy", fake_create_ollama)
    counter = CharCounter()
    strategy = run_benchmarks.create_raw_tokens_strategy(
        "ollama/m", token_counter=counter
    )
    context = "palavra numero 1234. " * 3000
    out = strategy(context, "Qual número?")

    sent = out.compressed_context
    prompt_builder = run_benchmarks.build_ollama_prompt
    expected_budget = compute_context_budget(
        num_ctx, "Qual número?", prompt_builder, counter, 500, 256, num_ctx
    )
    sent_tokens = counter.count(sent)
    assert sent_tokens <= expected_budget
    assert sent_tokens > int(expected_budget * 0.9)
    assert out.details["raw_tokens_budget_tokens"] == expected_budget
    assert out.details["raw_tokens_context_tokens"] == sent_tokens
    assert out.details["raw_tokens_actual_prompt_within_budget"] == 1
    assert calls == [{"model": "ollama/m", "truncate_context": False}]
