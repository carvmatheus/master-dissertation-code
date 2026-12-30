# Testes MCKP no Mac com `run-test-deploy.sh` (branch `mckp-icml-run-test`)

Branch baseada no `main` do GitHub (`ae5357b8`) com o código **já integrado** (seletor `greedy`, `raw_tokens`, flag `--mckp-config`, correção do estouro de 1 token com re-solve, runner com preflight/manifesto/checkpoint, estatística e verificadores). Você **não precisa** aplicar `patch` na mão nem mexer na sua cópia atual do Mac.

## 1. Puxar sem mexer na sua pasta local de trabalho (recomendado: `git worktree`)

Na sua cópia do Mac (ex.: `/Users/.../master-dissertation-code`), rode:

```bash
cd '/CAMINHO/PARA/master-dissertation-code'
git fetch origin mckp-icml-run-test
git worktree add ../mckp-icml-testes origin/mckp-icml-run-test
cd ../mckp-icml-testes
chmod +x run-test-deploy.sh pacote_mckp/runner/*.sh
```

Por que `worktree`: se a sua pasta principal tiver `mckp/config.json` editado para a grade geométrica ou arquivos locais não commitados, ela fica **intacta**. O branch usa overrides por JSON (`--mckp-config`) em memória e grava resultados fora de `tests/`.

## 2. Modelos Ollama: quais usamos e como baixar já

### Os 5 modelos que realmente rodaram nas rodadas guardadas (conferidos em `models/*.json` e `run_manifest.json`)

| Tag exata no Ollama (`ollama pull`) | Quantização registrada | Tamanho de download (API pública do Ollama, conferido hoje) | Onde apareceu |
|---|---|---:|---|
| `llama3.1:8b-instruct-q8_0` | Q8_0 | **8,54 GB** | Todas as rodadas do MCKP (v6/v7/v8/v9 e guloso), 2.048 e 8.192, e a triagem |
| `gemma4:26b-mlx` | nvfp4 (metadado Ollama) | **18,33 GB** | Triagem de 5 modelos (matriz dos compressores e matriz do artigo) |
| `qwen3:30b-a3b` | Q4_K_M | **18,56 GB** | Triagem (é o Qwen3 30B MoE, não um Qwen 7B) |
| `deepseek-r1:32b` | Q4_K_M | **19,85 GB** | Triagem (1 timeout de CPC a 8.192 -> 879 válidos de 880) |
| `gpt-oss:20b` | MXFP4 | **13,79 GB** | Triagem |

Total dos 5: **~79,1 GB** de download. Todas rodam via API HTTP do **Ollama** (`ollama/...` no código); mesmo a tag com sufixo `-mlx` é servida pelo Ollama, não por Python MLX direto.

Para baixar os 5 de uma vez (já pode adiantar agora):

```bash
for t in llama3.1:8b-instruct-q8_0 gemma4:26b-mlx qwen3:30b-a3b deepseek-r1:32b gpt-oss:20b; do
  ollama pull "$t"
done
ollama list
```

Ou pelo script: `./run-test-deploy.sh --mode pull` (adicionando `--with-g0-models` inclui as duas tags planejadas abaixo).

### Tags planejadas para a matriz nova do Gate G0 (não são os modelos históricos; existem no registro público)

- `qwen3.6:35b-mlx` (**23,11 GB**): candidata principal do eixo 35B do G0 (`ollama/qwen3.6:35b-mlx` também está em `OLLAMA_MODELS` do `run_benchmarks.py`). Reserva aprovada no G0: `qwen3:30b-a3b` (já baixada na lista acima).
- `qwen2.5:7b` (**4,68 GB**): candidata usada no pacote para a linha "Qwen 7B" do G0 — o orientador não fixou a tag exata do 7B; alternativa comum é `qwen3:8b` (5,23 GB, também verificada no registro). O preflight do script **aborta se a tag que você escolher não estiver em `ollama list`**, então nada roda no modelo errado. Ajuste com `--models` ou exportando `QWEN7B_TAG` e `QWEN35B_TAG` no modo `g0`.

## 3. O que `run-test-deploy.sh` roda em cada modo

Pré-requisitos no Mac: Ollama instalado e rodando (`Ollama.app` aberta ou `ollama serve` em outro terminal) e `python3` 3.10+. O script usa uma **venv separada `.venv-icml`** dentro do checkout do branch (não mexe na `.venv` que você já tem) e instala dependências nela automaticamente quando faltarem (use `--skip-deps` para proibir instalação).

Por segurança e precisão:
- **Preflight antes de LLM real:** checa `ollama list` e servidor HTTP, roda `scripts/preflight_mckp.py` (versões `llmlingua==0.2.2`, `transformers==4.46.3`, `selective-context==0.1.4`, compressores) e importa `sentence_transformers`/`tiktoken`. Isso evita a armadilha descoberta na integração: sem `sentence_transformers` o benchmark termina com código 0 gravando nota 0 em tudo.
- **Pós-checagem obrigatória:** depois de cada etapa real roda `verificar_resultados.py` (qualquer `error` no CSV falha a etapa) e `resumo_testes_mac.py` (médias, n válidos/erros/estouros, tokens, Wilcoxon approx/exact e IC95% bootstrap pareado com seed 42, salvos em `<output-root>/<etapa>/resumo/resumo_testes.md` e `.json`).
- **Retomada:** todas as etapas passam `--skip-completed` (não sobrescrevem runs concluídos nem a config de mesmo label; use `--output-root` novo se quiser repetir do zero).
- **`--output-root` padrão:** `$HOME/mckp-icml-testes` (fica fora de `tests/`; o script recusa caminho dentro de `tests/`).

### Modos (cada um com `--dry-run` para testar sem chamar LLM)

1. `--mode unit` (minutos, offline): pytest do solver, `greedy`/`--mckp-config`, stats, runner e anonimizador.
2. `--mode smoke` (**padrão**, teste rápido real antes das rodadas longas): unit + preflight + smoke de **10 exemplos no LongBench** com estratégias `raw_tokens,mckp,mckp_uniform_control,greedy` no modelo Llama 3.1 8B (40 execuções caso×estratégia; ~15–35 min estimados, medidos no fim). Para smoke nos outros modelos iguais aos da triagem:
   ```bash
   ./run-test-deploy.sh --mode smoke --models "llama3.1:8b-instruct-q8_0,gemma4:26b-mlx,qwen3:30b-a3b,deepseek-r1:32b,gpt-oss:20b" --pull-models
   ```
3. `--mode geometry` (**o teste que faltava da segunda grade com a margem corrigida**): repete a grade geométrica da `v9` (13 entradas em `configs/mckp-icml/geom_grid.json`) nos **mesmos 7 benchmarks × 20 casos = 140 casos (115 binding)** a 2.048 tokens com MCKP e uniforme sob `--mckp-config` (não edita `mckp/config.json`), mais um braço `raw_tokens` de referência. Critério de aceite central: **0 falhas `2049 > 2048`** (a `v9` original teve **10** falhas). Estimativa grosseira a partir da `v9` (~3,1 h para Llama com MCKP/uniforme + raw). Para teste rápido antes da rodada cheia:
   ```bash
   ./run-test-deploy.sh --mode geometry --examples 3   # só 3 por benchmark (~30 min)
   ./run-test-deploy.sh --mode geometry               # rodada cheia nos mesmos 140 casos da v9
   ```
   No fim, o resumo compara `mckp` vs `mckp_uniform_control` (e outros pares) nos binding, com falha=0 e também só nos pares válidos, e separa nota com os 115 antigos da comparação.
4. `--mode minrate` (ablação seguinte recomendada em `ANALISE_GRADE_MCKP.md` seção 3.10): grade geométrica com **`min_adaptive_rate=0.12`** (`configs/mckp-icml/geom_grid_minrate012.json`), testando se o piso adaptativo de 0.05 ainda puxa as decisões.
5. `--mode all`: `unit + smoke + geometry + minrate` em sequência (não entra no G0 longo).
6. `--mode g0` (horas/dias, opcional): baixa pool externo (`--limit 800`) fora do repo, congela os 300 casos novos com `tiktoken` real (aborta se não fechar 300, salvo `ALLOW_PARTIAL_FREEZE=1` com piso 180) e roda a matriz do Gate G0 por prioridade com retomada. Tags Qwen ajustáveis por `QWEN7B_TAG` e `QWEN35B_TAG`.

### Sequência recomendada no Mac da empresa

```bash
# 0) Baixar modelos já (pode rodar agora)
./run-test-deploy.sh --mode pull

# 1) Teste offline + dry-run dos planos sem modelo
./run-test-deploy.sh --dry-run --mode all

# 2) Smoke real no Llama 3.1 8B (prova que ambiente, compressores e greedy funcionam)
./run-test-deploy.sh --mode smoke

# 3) Repetir grade geometrica com margem corrigida (primeiro com 3 exemplos, depois cheia 20/benchmark)
./run-test-deploy.sh --mode geometry --examples 3 --output-root "$HOME/mckp-icml-geom-teste3"
./run-test-deploy.sh --mode geometry

# 4) Opcional: ablacao min_adaptive_rate=0.12
./run-test-deploy.sh --mode minrate
```

## 4. Como trazer os resultados de volta

No fim de cada etapa tudo fica em `$OUTPUT_ROOT` (padrão `~/mckp-icml-testes`) e o log completo em `~/mckp-icml-testes/logs/run-test-deploy.log`. Para mandar só o resumo e manifestos (leve) ou tudo (com CSVs e audits), comprima:

```bash
tar -czf ~/Desktop/mckp-testes-resumo.tar.gz -C "$HOME/mckp-icml-testes" logs
# Para incluir tambem os resumos de cada etapa ja executada:
tar -czf ~/Desktop/mckp-testes-resumo.tar.gz -C "$HOME/mckp-icml-testes" logs smoke/resumo geometry/resumo
```

(Anexe o `.tar.gz` aqui no canal ou mande em conversa direta; nada é publicado automaticamente.)

## 5. Cuidado com anonimato do ICML 2027

Este branch fica no repositório `carvmatheus/master-dissertation-code`, que é **público e no seu nome**. Use-o para rodar na máquina e guardar seu histórico de código, mas **não cole o link dele no artigo anônimo do ICML**. Para o pacote de código que acompanha a submissão cega, gere uma cópia anônima local (há `pacote_mckp/anon/empacotar_anonimo.py` no branch, testado com zero ocorrências) ou um repositório anônimo separado, e publique só com seu OK explícito e escolha de `LICENSE`. Lembre também que rodar o seletor guloso deste branch usa a implementação integrada (`greedy` em `--strategies` ou `selection_mode: "greedy"`); o seu Mac pessoal tinha uma implementação local chamada `mckp_greedy` cujo código não veio no zip — para reproduzir exatamente a seleção da dissertação, confira se o texto de regra gulosa bate com a do branch (`01-context-extension-comparison/mckp/`).
