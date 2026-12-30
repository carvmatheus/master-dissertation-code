#!/usr/bin/env python3
"""Empacotador anônimo local para revisão cega (R10 / SPEC alinhada). Nunca publica online.

Remove:
- `.git/` (e caches/venvs), `ref_docs/`, `MASTER_THESIS_REVISADA/` (exclusão padrão);
- todos os PDFs por padrão (incluindo PDFs com nome de autor no arquivo ou conteúdo);
- manifestos JSON/YAML com `/Users/...` ou identificadores do autor;
- logs (`.log`) contendo `/Users/...` ou identificadores do autor;
- arquivos binários (não texto) contendo identificadores;
- renomeia arquivos/diretórios cujos nomes contêm identificadores.

Em arquivos de texto restantes, substitui identificadores (nome, sobrenome, usuário
GitHub/Mac, PESC/COPPE/UFRJ) e caminhos `/Users/<usuario>` por placeholders neutros.

Grava `relatorio-anonimato.json` FORA da pasta do pacote (o relatório cita os itens
removidos e portanto contém os próprios identificadores!). Termina com código 0 só
se a varredura pós-empacotamento encontrar ZERO ocorrências nos arquivos e nomes.

Uso:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python work-friday/anon/empacotar_anonimo.py \
      SRC DST [--include 01-context-extension-comparison,scripts] [--report-path X.json]
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Ordem: mais específicos primeiro. Chaves em minúsculas para busca case-insensitive.
TOKEN_REPLACEMENTS = [
    ("carvmatheus", "anonymous"),
    ("mathcardoso", "anonymous"),
    ("matheus cardoso", "anonymous"),
    ("matheus", "anonymous"),
    ("cardoso", "anonymous"),
    ("pesc", "institution"),
    ("coppe", "institution"),
    ("ufrj", "institution"),
]
FORBIDDEN_SUBSTRINGS = sorted({t[0] for t in TOKEN_REPLACEMENTS} | {"mathcardoso"}, key=len, reverse=True)
SCAN_NEEDLES = sorted(set(FORBIDDEN_SUBSTRINGS) | {"/users/"}, key=len, reverse=True)

DEFAULT_EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "node_modules",
    "ref_docs",
    "master_thesis_revisada",
}
TEXT_EXTENSIONS = {
    ".py", ".pyi", ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".tex", ".bib",
    ".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".html", ".htm",
    ".css", ".js", ".ts", ".tsx", ".jsx", ".c", ".h", ".cpp", ".hpp", ".java", ".rs",
    ".R".lower(), ".sql", ".xml", ".svg", ".rst", ".log", ".env", ".gitignore",
}

RE_HOME_USER = re.compile(r"/Users/[A-Za-z0-9._-]+", re.IGNORECASE)


def is_text_bytes(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def count_tokens_in_text_lower(lower_text: str) -> dict[str, int]:
    return {t: lower_text.count(t) for t in SCAN_NEEDLES if lower_text.count(t) > 0}


def scan_file_occurrences(path: Path) -> dict[str, int]:
    """Contador exato por bytes em streaming, sem contagem dupla na fronteira.

    Para cada chunk [offset, offset+L), monta janela com cauda anterior e procura
    ocorrências cuja posição inicial absoluta esteja em [offset, offset+L), com
    exceção do último bloco cujo fim efetivo pode ser menor. Mais simples: janela
    [offset, offset+L + overlap) limitada ao fim do arquivo.
    """
    needles = [n.encode("ascii") for n in SCAN_NEEDLES]
    max_len = max(len(n) for n in needles)
    overlap = max_len - 1
    counts = {n.decode("ascii"): 0 for n in needles}
    size = path.stat().st_size
    offset = 0
    chunk_size = 4 * 1024 * 1024
    with path.open("rb") as f:
        while offset < size:
            read_len = min(chunk_size, size - offset)
            # Lê [offset - overlap, offset + read_len + overlap) para achar matches que começam em [offset, offset+read_len)
            start_read = max(0, offset - overlap)
            end_read = min(size, offset + read_len + overlap)
            f.seek(start_read)
            buf = f.read(end_read - start_read).lower()
            for n in needles:
                pos = 0
                key = n.decode("ascii")
                limit_start_abs = offset + read_len  # início do match precisa ser < offset + read_len
                while True:
                    idx = buf.find(n, pos)
                    if idx < 0:
                        break
                    abs_start = start_read + idx
                    if offset <= abs_start < limit_start_abs:
                        counts[key] += 1
                    pos = idx + 1
            offset += read_len
    return {k: v for k, v in counts.items() if v}


def sanitize_text(text: str) -> tuple[str, dict[str, int]]:
    counts = {}
    # Remove primeiro prefixos /Users/<usuario>
    text, n_home = RE_HOME_USER.subn("<HOME>", text)
    if n_home:
        counts["/users/..."] = n_home
    # Também caminhos Windows com nome (se houver) não obrigatórios; remove residuais /Users/
    for tok, repl in TOKEN_REPLACEMENTS:
        pattern = re.compile(re.escape(tok), re.IGNORECASE)
        text, n = pattern.subn(repl, text)
        if n:
            counts[tok] = counts.get(tok, 0) + n
    # Caso tenha sobrado literal "/Users/" sem nome capturado:
    text, n_u = re.subn(r"/Users/", "<USERS_DIR>/", text, flags=re.IGNORECASE)
    if n_u:
        counts["/users/"] = n_u
    return text, counts


def sanitize_name(name: str) -> tuple[str, bool]:
    new = name
    for tok, repl in TOKEN_REPLACEMENTS:
        new = re.sub(re.escape(tok), repl, new, flags=re.IGNORECASE)
    return new, (new != name)


def scan_tree(root: Path, only_paths: list[Path] | None = None) -> dict:
    """Varre conteúdo de arquivos e nomes de arquivos/pastas (opcionalmente só only_paths)."""
    content_counts = {k: 0 for k in SCAN_NEEDLES}
    files_with_hits = defaultdict(list)
    path_hits = []
    file_count = 0
    pdf_count = 0
    git_dirs = []
    root_res = root.resolve()

    if only_paths is None:
        dir_iter = []
        for dirpath, dirnames, filenames in os.walk(root):
            dir_iter.append((Path(dirpath), list(dirnames), list(filenames)))
    else:
        dir_iter = []
        for p in only_paths:
            if p.is_file():
                dir_iter.append((p.parent, [], [p.name]))
            elif p.is_dir():
                for dirpath, dirnames, filenames in os.walk(p):
                    dir_iter.append((Path(dirpath), list(dirnames), list(filenames)))

    for cur, dirnames, filenames in dir_iter:
        for dn in dirnames:
            full = cur / dn
            rel = str(full.relative_to(root_res))
            if dn == ".git":
                git_dirs.append(rel)
            rel_l = rel.lower()
            bad_in_rel = {t: rel_l.count(t) for t in SCAN_NEEDLES if rel_l.count(t) > 0}
            if bad_in_rel:
                path_hits.append({"path": rel, "hits": bad_in_rel})
        for fn in filenames:
            full = cur / fn
            file_count += 1
            if fn.lower().endswith(".pdf"):
                pdf_count += 1
            rel = str(full.relative_to(root_res))
            rel_l = rel.lower()
            bad_name = {t: rel_l.count(t) for t in SCAN_NEEDLES if rel_l.count(t) > 0}
            if bad_name:
                path_hits.append({"path": rel, "hits": bad_name})
            fc = scan_file_occurrences(full)
            for k, v in fc.items():
                content_counts[k] += v
                files_with_hits[k].append({"path": rel, "count": v})
    return {
        "files_scanned": file_count,
        "content_occurrences_by_token": {k: v for k, v in content_counts.items() if v},
        "total_content_occurrences": sum(content_counts.values()),
        "files_with_occurrences": {k: len(v) for k, v in files_with_hits.items()},
        "path_occurrences": path_hits,
        "total_path_occurrences": sum(sum(p["hits"].values()) for p in path_hits),
        "pdf_files_count": pdf_count,
        "git_dirs_found": git_dirs,
    }


def empacotar(
    src: Path,
    dst: Path,
    report_path: Path | None = None,
    include: list[str] | None = None,
    extra_excluded_dirs: list[str] | None = None,
) -> dict:
    src = src.expanduser().resolve()
    dst = dst.expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"src não é diretório: {src}")
    if dst == src or is_inside_path(dst, src):
        raise ValueError("DST não pode ser igual nem ficar dentro de SRC (evitar recursão)")
    if is_inside_path(src, dst):
        raise ValueError("SRC não pode ficar dentro de DST")

    if report_path is None:
        report_path = dst.parent / f"relatorio-anonimato-{dst.name}.json"
    report_path = report_path.expanduser().resolve()
    if is_inside_path(report_path, dst) or report_path == dst:
        raise ValueError("report_path DEVE ficar fora da pasta do pacote (contém os strings removidos)")

    if dst.exists():
        if any(dst.iterdir()):
            raise FileExistsError(f"DST já existe e não está vazio: {dst}. Use uma pasta nova/vazia.")
    dst.mkdir(parents=True, exist_ok=True)

    excluded_dirs_names = set(DEFAULT_EXCLUDED_DIRS)
    if extra_excluded_dirs:
        excluded_dirs_names.update(d.lower() for d in extra_excluded_dirs)

    removed_dirs = []
    removed_files = []
    sanitized_files = []
    renamed_paths = []

    # Raízes de inclusão relativas
    rel_roots = ["."] if not include else [r.strip() for r in include if r.strip()]
    base_dirs_to_walk = []
    for rel_r in rel_roots:
        rpath = (src / rel_r).resolve()
        if not is_inside_path(rpath, src) and rpath != src:
            raise ValueError(f"include fora de SRC: {rel_r}")
        if rpath.is_dir():
            base_dirs_to_walk.append((rel_r, rpath))
        elif rpath.is_file():
            # Arquivo individual no include
            rel_parent = str(Path(rel_r).parent)
            if rel_parent == ".":
                rel_parent = ""
            base_dirs_to_walk.append(("__FILE__:" + (f"{rel_parent}/" if rel_parent else "") + rpath.name, rpath))
        else:
            removed_files.append({"path": rel_r, "reason": "include_inexistente"})

    seen_files_handled = set()

    def record_out_rel(rel_target: Path) -> Path:
        out_rel = sanitize_rel_path(rel_target)
        if out_rel != rel_target:
            renamed_paths.append({"from": str(rel_target), "to": str(out_rel)})
        return out_rel

    def copy_one_file(src_file: Path, rel_target: Path):
        rel_key = str(rel_target)
        if rel_key in seen_files_handled:
            return
        seen_files_handled.add(rel_key)

        low_name = src_file.name.lower()
        suffix = src_file.suffix.lower()

        if low_name in (".ds_store", ".pyc", ".pyo"):
            removed_files.append({"path": str(src_file.relative_to(src)), "reason": "lixo/cache"})
            return

        # PDFs sempre excluídos no pacote de código
        if suffix == ".pdf":
            removed_files.append({
                "path": str(src_file.relative_to(src)),
                "reason": "pdf_excluido_por_padrao (tese/ref_docs ou nome de autor ou material não anônimo)",
            })
            return

        data = src_file.read_bytes()
        is_text = is_text_bytes(data)

        # Nome de manifesto? (manifest*.json/yaml etc.)
        is_manifest_name = "manifest" in low_name and suffix in {".json", ".yaml", ".yml", ".toml", ".txt"}

        if not is_text:
            low_bytes = data.lower()
            hits = {t: low_bytes.count(t.encode("ascii")) for t in SCAN_NEEDLES if low_bytes.count(t.encode("ascii"))}
            if hits:
                removed_files.append({"path": str(src_file.relative_to(src)), "reason": "arquivo_binario_com_identificadores", "hits": hits})
                return
            out_rel = record_out_rel(rel_target)
            dest_file = dst / out_rel
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_file, dest_file)
            return

        text = data.decode("utf-8")
        lower_t = text.lower()
        has_users = "/users/" in lower_t
        author_hits = {t: lower_t.count(t) for t in FORBIDDEN_SUBSTRINGS if lower_t.count(t) > 0}

        if is_manifest_name and (has_users or author_hits):
            removed_files.append({
                "path": str(src_file.relative_to(src)),
                "reason": "manifesto_com_/Users_ou_autoria (removido inteiro conforme R10)",
                "hits": {"has_/Users/": has_users, **author_hits},
            })
            return

        if suffix == ".log" and (has_users or author_hits):
            removed_files.append({
                "path": str(src_file.relative_to(src)),
                "reason": "log_com_/Users_ou_autoria (removido para não vazar caminhos da máquina do autor)",
            })
            return

        new_text, repl_counts = sanitize_text(text)
        out_rel = record_out_rel(rel_target)
        dest_file = dst / out_rel
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_text(new_text, encoding="utf-8")
        if repl_counts:
            sanitized_files.append({"path_out": str(out_rel), "replacements": repl_counts})

    for tag, rpath in base_dirs_to_walk:
        if tag.startswith("__FILE__:"):
            rel_t = Path(tag[len("__FILE__:"):])
            copy_one_file(rpath, rel_t)
            continue
        for dirpath, dirnames, filenames in os.walk(rpath):
            cur_dir = Path(dirpath)
            rel_cur = cur_dir.relative_to(src)
            # Filtra subdiretórios excluídos no lugar (ordem estável)
            kept_dirs = []
            for dn in sorted(dirnames):
                if dn.lower() in excluded_dirs_names:
                    removed_dirs.append({"path": str((cur_dir / dn).relative_to(src)), "reason": f"diretorio_excluido_por_politica ({dn})"})
                else:
                    kept_dirs.append(dn)
            dirnames[:] = kept_dirs

            for fn in sorted(filenames):
                sf = cur_dir / fn
                # Segue apenas arquivos regulares (ignora symlinks quebrados/fora)
                if sf.is_symlink():
                    resolved = sf.resolve()
                    if not is_inside_path(resolved, src):
                        removed_files.append({"path": str(sf.relative_to(src)), "reason": "symlink_apontando_fora_de_src"})
                        continue
                copy_one_file(sf, rel_cur / fn)

    before_included_scan = scan_tree(src, only_paths=[p for _, p in base_dirs_to_walk])
    before_scan = before_included_scan if rel_roots == ["."] else scan_tree(src)

    # Remove diretórios vazios no pacote (exceto raiz) para pacote limpo
    for dirpath, dirnames, filenames in os.walk(dst, topdown=False):
        p = Path(dirpath)
        if p != dst and not any(p.iterdir()):
            p.rmdir()

    after_scan = scan_tree(dst)
    anon_ok = (
        after_scan["total_content_occurrences"] == 0
        and after_scan["total_path_occurrences"] == 0
        and after_scan["pdf_files_count"] == 0
        and not after_scan["git_dirs_found"]
    )

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(src),
        "package_dir": str(dst),
        "include_roots": rel_roots,
        "policy": {
            "default_excluded_dirs_case_insensitive": sorted(excluded_dirs_names),
            "exclude_all_pdfs_by_default": True,
            "remove_manifests_with_users_or_author": True,
            "remove_logs_with_users_or_author": True,
            "remove_non_utf8_binaries_with_identifiers": True,
            "rename_paths_with_tokens": True,
            "sanitize_text_replacements_case_insensitive": dict(TOKEN_REPLACEMENTS),
            "also_scrub": ["/Users/<usuario> -> <HOME>", "qualquer literal residual /Users/"],
            "report_outside_package_reason": "O relatório registra caminhos/strings removidos e por isso fica fora da pasta do pacote.",
        },
        "antes_varredura_na_origem_inteira": before_scan,
        "antes_varredura_escopo_incluido_antes_de_limpar": before_included_scan,
        "antes_varredura_na_origem": before_included_scan,
        "acoes_realizadas": {
            "diretorios_removidos_total": len(removed_dirs),
            "arquivos_removidos_ou_nao_copiados_total": len(removed_files),
            "arquivos_sanitizados_em_texto_total": len(sanitized_files),
            "caminhos_renomeados_total": len(renamed_paths),
            "diretorios_removidos": removed_dirs,
            "arquivos_removidos_ou_nao_copiados": removed_files,
            "arquivos_sanitizados_em_texto": sanitized_files,
            "caminhos_renomeados": renamed_paths,
        },
        "depois_varredura_no_pacote": after_scan,
        "anonimato_zero_comprovado": anon_ok,
        "publicado_online": False,
        "licenca_observacao": "Verificar LICENSE antes de publicar (o repo original não tem arquivo LICENSE na raiz). Decisão do autor.",
    }
    save_json(report_path, report)
    return report


def sanitize_rel_path(rel: Path) -> Path:
    new_parts = []
    for part in rel.parts:
        np, _ = sanitize_name(part)
        # Também remove literal "Users" de nome de pasta se aparecer combinado? Não necessário; só /Users/ de caminho.
        new_parts.append(np)
    return Path(*new_parts) if new_parts else Path(rel)


def is_inside_path(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--include", default=None, help="Lista separada por vírgula de subcaminhos relativos a src (padrão: tudo).")
    ap.add_argument("--exclude-dir", default=None, help="Nomes extras de diretórios a excluir (vírgula).")
    ap.add_argument("--report-path", type=Path, default=None, help="Padrão: <pai_de_dst>/relatorio-anonimato-<nome_dst>.json (fora do pacote).")
    args = ap.parse_args()

    inc = args.include.split(",") if args.include else None
    exc = args.exclude_dir.split(",") if args.exclude_dir else None
    rep = empacotar(args.src, args.dst, args.report_path, include=inc, extra_excluded_dirs=exc)
    after = rep["depois_varredura_no_pacote"]
    report_path = args.report_path.expanduser().resolve() if args.report_path else (args.dst.expanduser().resolve().parent / f"relatorio-anonimato-{args.dst.expanduser().resolve().name}.json")
    print(json.dumps({
        "package_dir": str(args.dst.resolve()),
        "report_path": str(report_path),
        "anonimato_zero_comprovado": rep["anonimato_zero_comprovado"],
        "before_total_occurrences": rep["antes_varredura_na_origem"]["total_content_occurrences"] + rep["antes_varredura_na_origem"]["total_path_occurrences"],
        "after_content_occurrences": after["total_content_occurrences"],
        "after_path_occurrences": after["total_path_occurrences"],
        "after_pdf_count": after["pdf_files_count"],
        "removed_dirs": rep["acoes_realizadas"]["diretorios_removidos_total"],
        "removed_files": rep["acoes_realizadas"]["arquivos_removidos_ou_nao_copiados_total"],
        "sanitized_files": rep["acoes_realizadas"]["arquivos_sanitizados_em_texto_total"],
        "renamed_paths": rep["acoes_realizadas"]["caminhos_renomeados_total"],
    }, ensure_ascii=False, indent=2))
    return 0 if rep["anonimato_zero_comprovado"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
