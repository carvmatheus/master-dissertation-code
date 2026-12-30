#!/usr/bin/env bash
# Roda no Mac só os testes que deram problema, com os 5 modelos originais do Ollama.
#
#   ./run-test-deploy.sh             faz tudo: prepara, baixa o que falta, testa e retoma de onde parou
#   ./run-test-deploy.sh --baixar    só prepara e baixa os modelos (cerca de 79 GB)
#   ./run-test-deploy.sh --checar    confere o computador e o programa, sem rodar modelo
#   ./run-test-deploy.sh --status    mostra o que já terminou e o que falta
#   ./run-test-deploy.sh --pular     deixa de lado o teste parado e continua
#   ./run-test-deploy.sh --pulados   roda só os que foram deixados de lado
#   ./run-test-deploy.sh --modelo gpt-oss:20b     só um modelo
#   ./run-test-deploy.sh --max 5     roda só os 5 próximos
#
# Se um teste der problema, o script avisa, salva e para. Rodar de novo não repete o que já deu certo.
set -euo pipefail

RAIZ="$(cd "$(dirname "$0")" && pwd)"
cd "$RAIZ"
VENV="$RAIZ/.venv-testes-mac"
PY="$VENV/bin/python"
AJUSTE="$VENV/.ajuste"
SAIDA="$RAIZ/resultados-mac"
PROGRAMA="$RAIZ/testes-mac/rodar_cenarios.py"
REQS="$RAIZ/testes-mac/requirements.txt"
# nome no Ollama e tamanho aproximado em GB
MODELOS="llama3.1:8b-instruct-q8_0=9 gpt-oss:20b=14 qwen3:30b-a3b=19 gemma4:26b-mlx=19 deepseek-r1:32b=20"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1

parar() {
  printf '\nPAROU: %s\n' "$1" >&2
  if [ "$(uname -s)" = "Darwin" ] && [ -z "${SEM_ALERTA:-}" ]; then
    osascript -e 'on run a' -e 'display notification (item 1 of a) with title "Testes MCKP pararam" sound name "Sosumi"' -e 'end run' "$1" >/dev/null 2>&1 || true
  fi
  exit 4
}

ajuda() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }

OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
ollama_no_ar() { curl -fsS -m 5 "${OLLAMA_URL%/v1}/api/version" >/dev/null 2>&1; }

ligar_ollama() {
  command -v ollama >/dev/null 2>&1 || parar "O Ollama não está instalado. Baixe em https://ollama.com/download e abra uma vez."
  ollama_no_ar && return 0
  echo "Ligando o Ollama..."
  if [ -d "/Applications/Ollama.app" ]; then
    open -a Ollama || true
  else
    mkdir -p "$SAIDA"
    nohup ollama serve >"$SAIDA/ollama.log" 2>&1 &
  fi
  i=0
  while [ "$i" -lt 30 ]; do
    ollama_no_ar && return 0
    i=$((i + 1)); sleep 2
  done
  parar "O Ollama não respondeu. Abra o aplicativo e rode de novo."
}

tem_modelo() { ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -Fxq "$1"; }

baixar_modelos() {
  faltam=""; gb=0
  for item in $MODELOS; do
    nome="${item%=*}"
    if [ -n "$SO_MODELO" ] && ! printf '%s\n' "$SO_MODELO" | grep -Fxq "$nome"; then continue; fi
    if tem_modelo "$nome"; then
      echo "Já está aqui: $nome"
    else
      faltam="$faltam $nome"; gb=$((gb + ${item##*=}))
    fi
  done
  [ -z "$faltam" ] && return 0
  pasta="${OLLAMA_MODELS:-$HOME/.ollama/models}"
  [ -d "$pasta" ] || pasta="$HOME"
  livre="$(df -Pk "$pasta" | awk 'NR==2 {print int($4/1048576)}')"
  if [ "$livre" -lt $((gb + 10)) ]; then
    parar "Faltam cerca de $gb GB de modelos e só há $livre GB livres no disco."
  fi
  for nome in $faltam; do
    echo "Baixando $nome..."
    tentativa=1
    until ollama pull "$nome"; do
      [ "$tentativa" -ge 3 ] && parar "Não consegui baixar $nome. Rode de novo: o download continua de onde parou."
      tentativa=$((tentativa + 1)); sleep 10
    done
    tem_modelo "$nome" || parar "$nome baixou, mas não aparece no Ollama."
  done
}

achar_python() {
  for p in python3.12 python3.11 python3.13 python3; do
    if command -v "$p" >/dev/null 2>&1 &&
      "$p" -c 'import sys, venv, ensurepip; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' >/dev/null 2>&1; then
      command -v "$p"; return 0
    fi
  done
  return 1
}

preparar_python() {
  marca="$VENV/.pronto"
  versao="$(cksum <"$REQS")"
  if [ -f "$marca" ] && [ "$(cat "$marca")" = "$versao" ] && [ -x "$PY" ]; then return 0; fi
  if [ ! -x "$PY" ]; then
    base="$(achar_python)" || parar "Preciso do Python 3.11, 3.12 ou 3.13. Instale com: brew install python@3.12"
    echo "Criando o ambiente Python..."
    "$base" -m venv "$VENV"
  fi
  echo "Instalando as bibliotecas (só na primeira vez)..."
  "$PY" -m pip install -q --disable-pip-version-check -r "$REQS" || parar "Não consegui instalar as bibliotecas Python."
  # O selective-context exige no papel um spaCy antigo que não instala mais; funciona com o atual.
  "$PY" -m pip install -q --disable-pip-version-check --no-deps "selective-context==0.1.4" || parar "Não consegui instalar o selective-context."
  echo "Conferindo os compressores de texto (baixa cerca de 3 GB na primeira vez)..."
  rm -f "$AJUSTE"
  codigo=0
  "$PY" "$PROGRAMA" --checar-compressores || codigo=$?
  if [ "$codigo" -ge 128 ]; then
    # No Mac, bibliotecas com cópias próprias do OpenMP podem se derrubar. Uma thread resolve, mas é mais lento.
    echo "O programa caiu. Tentando com uma thread só..."
    echo 'export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1' >"$AJUSTE"
    . "$AJUSTE"
    codigo=0
    "$PY" "$PROGRAMA" --checar-compressores || codigo=$?
  fi
  [ "$codigo" -eq 0 ] || parar "Os compressores de texto não funcionaram."
  printf '%s\n' "$versao" >"$marca"
}

conferir_mac() {
  if [ "$(uname -s)" != "Darwin" ]; then echo "AVISO: isto não é um Mac."; return 0; fi
  [ "$(uname -m)" = "arm64" ] || parar "O gemma4:26b-mlx só roda em Mac com chip Apple (M1 ou mais novo)."
  mem=$(($(sysctl -n hw.memsize) / 1073741824))
  echo "Memória: $mem GB"
  [ "$mem" -ge 32 ] || echo "AVISO: com menos de 32 GB os modelos maiores podem ficar muito lentos ou não caber."
}

testes_do_programa() {
  "$PY" -m pytest -q -p no:cacheprovider "$RAIZ/testes-mac" || parar "Os testes do próprio programa falharam."
}

soltar_modelos() {
  for item in $MODELOS; do ollama stop "${item%=*}" >/dev/null 2>&1 || true; done
}

ACAO="tudo"; SO_MODELO=""; REPASSE=()
while [ $# -gt 0 ]; do
  case "$1" in
    --baixar) ACAO="baixar" ;;
    --checar) ACAO="checar" ;;
    --status | --listar) ACAO="consulta"; REPASSE+=("$1") ;;
    --pular | --pulados) REPASSE+=("$1") ;;
    --modelo | --max | --espera)
      [ $# -ge 2 ] || parar "A opção $1 precisa de um valor."
      REPASSE+=("$1" "$2")
      if [ "$1" = "--modelo" ]; then SO_MODELO="$SO_MODELO${SO_MODELO:+
}$2"; fi
      shift ;;
    -h | --help | --ajuda) ajuda; exit 0 ;;
    *) ajuda; parar "Opção desconhecida: $1" ;;
  esac
  shift
done

if [ "$ACAO" = "consulta" ]; then
  p="$PY"; [ -x "$p" ] || p="python3"
  exec "$p" "$PROGRAMA" "${REPASSE[@]}"
fi

# Não deixa o Mac dormir enquanto isto roda. Deixe na tomada e com a tampa aberta.
if [ "$(uname -s)" = "Darwin" ]; then caffeinate -ims -w $$ & fi

conferir_mac
case "$ACAO" in
  baixar) ligar_ollama; baixar_modelos; preparar_python; echo "Tudo baixado. Para testar: ./run-test-deploy.sh"; exit 0 ;;
  checar) preparar_python; testes_do_programa; ligar_ollama; ollama --version; echo "Tudo certo."; exit 0 ;;
esac

preparar_python
if [ -f "$AJUSTE" ]; then . "$AJUSTE"; fi
ligar_ollama
baixar_modelos
mkdir -p "$SAIDA"
trap soltar_modelos EXIT
trap ':' INT # o Python salva e sai; o script espera por ele
codigo=0
"$PY" "$PROGRAMA" ${REPASSE[@]+"${REPASSE[@]}"} || codigo=$?
case "$codigo" in
  0 | 2 | 3 | 4 | 130) exit "$codigo" ;;
esac
parar "O programa caiu (código $codigo). O que terminou está salvo. Rode de novo para continuar ou use --pular."
