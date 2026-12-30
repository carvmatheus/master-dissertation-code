import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def varrer(raiz):
    problemas = []
    arquivos = sorted(Path(raiz).rglob("benchmark_results.csv"))
    for arquivo in arquivos:
        with arquivo.open(newline="", encoding="utf-8") as f:
            linhas = list(csv.DictReader(f))
        erros = Counter()
        for linha in linhas:
            if (linha.get("error") or "").strip():
                erros[(linha.get("strategy"), linha["error"].strip()[:120])] += 1
        problemas.append((arquivo, len(linhas), erros))
    return problemas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raiz", type=Path)
    args = ap.parse_args()
    resultado = varrer(args.raiz)
    if not resultado:
        print(f"FALHA: nenhum benchmark_results.csv em {args.raiz}")
        return 2
    falhou = False
    for arquivo, total, erros in resultado:
        if erros:
            falhou = True
            print(f"FALHA {arquivo}: {sum(erros.values())}/{total} linhas com erro")
            for (estrategia, msg), n in erros.most_common(5):
                print(f"  {n}x {estrategia}: {msg}")
        else:
            print(f"OK {arquivo}: {total} linhas sem erro")
    return 1 if falhou else 0


if __name__ == "__main__":
    sys.exit(main())
