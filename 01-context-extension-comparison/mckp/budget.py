"""Orçamento efetivo de contexto por reserva e truncamento por tokens.

Política única compartilhada pela estratégia MCKP e pelo baseline `raw_tokens`,
de modo que ambos recebam exatamente o mesmo orçamento de contexto para uma
mesma janela (`model_context_tokens` / `num_ctx`), pergunta e reservas.
"""
from __future__ import annotations

from typing import Callable

from .tokenization import TokenCounter


def compute_context_budget(
    model_context_tokens: int | None,
    query: str,
    prompt_builder: Callable[[str, str], str],
    token_counter: TokenCounter,
    output_tokens: int,
    token_safety_margin: int,
    fallback_budget_tokens: int,
) -> int:
    """Calcula o orçamento de contexto efetivo.

    Com `model_context_tokens` definido (caminho de `run_benchmarks.py`, que usa
    `OLLAMA_NUM_CTX` / `--ollama-num-ctx`), vale a reserva:

      B_contexto = B_modelo - |prompt_builder("", query)| - output_tokens - margem

    Caso contrário, vale `fallback_budget_tokens` (`budget_tokens` do JSON, 4.000
    no `mckp/config.json` padrão).
    """
    if model_context_tokens is not None:
        prompt_without_context = prompt_builder("", query)
        reserved = token_counter.count(prompt_without_context)
        reserved += output_tokens + token_safety_margin
        budget = model_context_tokens - reserved
    else:
        budget = fallback_budget_tokens
    if budget < 0:
        raise ValueError(
            "prompt, saída e margem de segurança excedem a janela do modelo"
        )
    return int(budget)


def truncate_to_token_budget(
    text: str, budget: int, token_counter: TokenCounter
) -> str:
    """Devolve um prefixo de `text` com contagem <= `budget` no contador dado.

    Preserva o contexto intacto se ele já couber. Caso precise cortar, usa busca
    binária determinística tanto por palavras inteiras quanto por caracteres,
    conferindo todos os candidatos com `token_counter.count`, e escolhe o prefixo
    que aproveita mais tokens dentro do teto. Nunca depende de cortar por chars
    cegos por token (problema do baseline `raw` histórico).
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget deve ser um inteiro não negativo")
    if not text or token_counter.count(text) <= budget:
        return text
    if budget == 0:
        return ""

    words = text.split()
    lo, hi = 0, len(words)
    best_words = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if token_counter.count(candidate) <= budget:
            best_words = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    lo_c, hi_c = 0, len(text)
    best_chars = ""
    while lo_c <= hi_c:
        mid_c = (lo_c + hi_c) // 2
        candidate = text[:mid_c]
        if token_counter.count(candidate) <= budget:
            best_chars = candidate
            lo_c = mid_c + 1
        else:
            hi_c = mid_c - 1

    if token_counter.count(best_words) > token_counter.count(best_chars):
        return best_words
    return best_chars
