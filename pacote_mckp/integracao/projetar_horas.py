import argparse

LINHAS = [
    ("1 raw_tokens Llama (115 antigos + 300 novos)", "llama", 115 + 300),
    ("2 mckp + uniform Llama (300 novos)", "llama", 2 * 300),
    ("3 greedy, H2, H3 Llama (300 novos)", "llama", 3 * 300),
    ("5 Qwen 7B, 4 estrategias (300 novos)", "qwen7b", 4 * 300),
    ("4 sensibilidade Llama (115 antigos, 2 configs)", "llama", 2 * 115),
    ("6 Qwen 35B, 4 estrategias (300 novos)", "qwen35b", 4 * 300),
]


def segundos_por_execucao(segundos, execucoes):
    return segundos / execucoes


def main():
    ap = argparse.ArgumentParser()
    for modelo in ("llama", "qwen7b", "qwen35b"):
        ap.add_argument(f"--smoke-segundos-{modelo}", type=float, required=True)
        ap.add_argument(f"--smoke-execucoes-{modelo}", type=int, required=True)
    ap.add_argument("--limite-horas", type=float, default=96.0)
    a = ap.parse_args()
    por_exec = {
        m: segundos_por_execucao(getattr(a, f"smoke_segundos_{m}"), getattr(a, f"smoke_execucoes_{m}"))
        for m in ("llama", "qwen7b", "qwen35b")
    }
    total = 0.0
    print("linha | execucoes caso x estrategia | horas projetadas")
    for nome, modelo, n in LINHAS:
        horas = n * por_exec[modelo] / 3600.0
        total += horas
        print(f"{nome} | {n} | {horas:.1f}")
    print(f"TOTAL projetado: {total:.1f} h (limite {a.limite_horas:.0f} h)")
    print("Dentro do limite" if total <= a.limite_horas else "ACIMA do limite: cortar na ordem 35B, linha 4, Qwen 7B")


if __name__ == "__main__":
    main()
