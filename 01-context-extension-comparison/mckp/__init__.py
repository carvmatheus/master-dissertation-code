"""
Framework de Compressão Seletiva de Contexto como MCKP.

Reimplementação do método como um problema da mochila de múltipla escolha exato,
resolvido por programação dinâmica com penalização de transição. Substitui a
heurística gulosa do baseline RSAW, que é mantido para comparação.
"""
from .budget import compute_context_budget, truncate_to_token_budget
from .models import (
    CompressionOption,
    MCKPConfig,
    Partition,
    Solution,
    load_mckp_config,
)
from .solver import InfeasibleMCKPError, MCKPSolver, greedy_select
from .strategy import MCKPBudgetError, MCKPStrategy
from .tokenization import TiktokenTokenCounter, TokenCounter

__all__ = [
    "MCKPStrategy",
    "MCKPConfig",
    "MCKPSolver",
    "greedy_select",
    "load_mckp_config",
    "compute_context_budget",
    "truncate_to_token_budget",
    "InfeasibleMCKPError",
    "MCKPBudgetError",
    "TokenCounter",
    "TiktokenTokenCounter",
    "Partition",
    "CompressionOption",
    "Solution",
]
