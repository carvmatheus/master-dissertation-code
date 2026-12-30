# Refazer só os testes que deram problema

Roda num Mac com chip Apple, com os mesmos 5 modelos do Ollama. São 513 testes de um total de 2.930. Os outros 2.417 deram certo e ficam como estão.

## Como usar

Precisa do [Ollama](https://ollama.com/download) e do Python 3.12 (`brew install python@3.12`).

```bash
git clone -b testes-mac https://github.com/carvmatheus/master-dissertation-code.git
cd master-dissertation-code
./run-test-deploy.sh --baixar   # prepara tudo e baixa os modelos (cerca de 79 GB)
./run-test-deploy.sh            # roda os testes
```

Deixe o Mac na tomada e com a tampa aberta. `Ctrl+C` para na hora sem perder o que terminou.

## Se der problema

O script avisa com som e notificação, salva e para. Depois:

| Comando | O que faz |
|---|---|
| `./run-test-deploy.sh` | tenta de novo o teste que parou e segue |
| `./run-test-deploy.sh --pular` | deixa esse teste de lado e segue |
| `./run-test-deploy.sh --pulados` | volta só nos que foram deixados de lado |
| `./run-test-deploy.sh --status` | mostra o que terminou e o que falta |
| `./run-test-deploy.sh --modelo gpt-oss:20b` | roda só um modelo |
| `./run-test-deploy.sh --checar` | confere a instalação sem chamar modelo |

Teste que já está ok nunca roda de novo. O andamento fica em `resultados-mac/estado.jsonl`: não apague esse arquivo. No fim, o que interessa está em `resultados-mac/resultados-mac.zip`.

## O que deu problema antes

| Modelo | Resposta vazia | Resposta cortada | Outro | Total |
|---|---:|---:|---:|---:|
| `llama3.1:8b-instruct-q8_0` | 0 | 0 | 11 (passou 1 token da janela) | 11 |
| `gpt-oss:20b` | 64 | 10 | 0 | 74 |
| `qwen3:30b-a3b` | 192 | 7 | 0 | 199 |
| `gemma4:26b-mlx` | 171 | 10 | 0 | 181 |
| `deepseek-r1:32b` | 44 | 3 | 1 (tempo esgotado) | 48 |

As respostas vazias vêm dos quatro modelos que "pensam" antes de responder. Onde a contagem foi registrada, eles gastaram os 500 tokens permitidos só pensando.

## O que muda em relação à rodada original

- **Quatro modelos que pensam:** o limite de saída sobe de 500 para 4.096 tokens. A montagem do texto, a temperatura (0) e a semente (42) não mudam. Se ainda vier vazia, o script tenta uma vez com o raciocínio desligado (no `gpt-oss`, no nível mais baixo) e anota isso em `config`.
- **Llama 3.1 (MCKP, janela de 2.048):** mesma configuração. Só o código foi corrigido para o texto caber na janela.
- **Espera por resposta:** de 15 para 60 minutos.

## Limites

- Na matriz das cinco estratégias (`rodada` = `estrategias`) os tokens de saída não foram registrados. Ali só dá para reconhecer resposta vazia, não resposta cortada.
- Nessa mesma matriz, o registro antigo não guardou o texto cortado que foi enviado. Quando a contagem de tokens não bate com a antiga, o teste sai com o aviso `contexto_mudou` em `resumo.csv`.
- Testes refeitos com o raciocínio desligado são outra configuração. Relate separado dos demais.
- A versão do Ollama e a identificação de cada modelo ficam em `ambiente.json`. A rodada original usou o Ollama 0.32.3; versão diferente pode mudar um pouco as respostas.
