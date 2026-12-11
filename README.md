# CinLM

**Português** · [English](README.en.md)

**Um modelo de linguagem em português brasileiro que eu treinei do zero para ver até onde dava para chegar com uma GPU na nuvem e um notebook.**

Eu queria entender como um modelo aprende português, por que às vezes emperra numa resposta e o que muda quando mexo numa parte da arquitetura. Achei que seria mais divertido descobrir isso montando o meu próprio modelo.

Daí saiu o **CinLM-1B-A200M**, um modelo experimental com **1,01 bilhão de parâmetros**, dos quais cerca de **204 milhões são ativos por token**. Fiz o pré-treino em **2 bilhões de tokens**, em **30,6 horas numa única A100**. Depois usei o notebook para testar o chat, melhorar a velocidade e experimentar coisas como aumentar o contexto e tentar alterar o que o modelo lembra.

[Baixar os pesos no Hugging Face](https://huggingface.co/jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO) · [Ver o relatório técnico](paper/)

## Experimentar o chat

Na raiz do repositório, instale o pacote e baixe os pesos da versão de chat. O download tem cerca de **1,92 GB** em BF16.

```bash
python -m pip install -e .
python -c "from huggingface_hub import snapshot_download; snapshot_download('jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO', local_dir='artifacts/cinlm_1b_v5_act_dpo_hf')"
```

Para abrir o chat no navegador, rode o servidor e acesse [localhost:8088](http://127.0.0.1:8088). O servidor também oferece uma API compatível com o endpoint de chat da OpenAI em `/v1/chat/completions`.

```bash
python scripts/serve_chat.py --port 8088 --model cinlm-1b-v5-act-dpo-hf
```

Se preferir conversar pelo terminal, rode o script de chat diretamente.

```bash
python scripts/chat_ptbr.py --checkpoint artifacts/cinlm_1b_v5_act_dpo_hf
```

Experimente pedir uma explicação curta em português e depois mudar o assunto ou exigir um formato específico. O modelo ainda se enrola em algumas instruções, principalmente quando precisa pedir esclarecimento, corrigir a própria resposta ou seguir um formato à risca.

## O que fui testando

**Até onde dá para acelerar no notebook?** Depois de perfilar o código na RTX 5070 Ti, reduzi de **356,9 s para 55,8 s** o tempo de uma avaliação com 120 casos. Foi **6,4×** sobre a minha implementação inicial em PyTorch, na mesma avaliação. Em outro teste, a versão **SFT** gerou **29,4 tokens/s** num MacBook Neo com A18 Pro, em FP16, com pico de **3,39 GB** de memória do processo.

**O que muda quando ajusto só alguns pesos?** Com LoRA e ACT-DPO, cheguei à versão de chat publicada. A nota média por categoria passou de **15,3% para 21,2%** em 80 casos de conversa em PT-BR. A melhora apareceu nesse teste, e a nota também dá uma ideia de quanto ainda falta para o modelo conversar bem. Para explorar os casos, veja o [benchmark de conversação](benchmarks/conversation_ptbr/).

**E se eu der mais contexto?** Usei YaRN e LoRA nas cinco camadas de atenção global para passar de **2.048 para 8.192 tokens** numa variante experimental. Em um teste sintético, ela recuperou associações a até **7.168 tokens** de distância. O checkpoint de chat no Hugging Face usa **2.048 tokens**.

**Dá para mexer direto no que o modelo lembra?** Tentei transplantar representações de fatos entre modelos e escrever novas associações na memória Engram. O transplante perdeu acertos quando reformulei as perguntas, e a escrita direta também falhou. Foi um dos experimentos mais divertidos de fazer, porque deu para observar onde a ideia quebrava. Os testes estão em [`platos_key_scale.py`](scripts/platos_key_scale.py) e no [relatório técnico](paper/).

Também comparei o **CinLM-Base** com outros modelos em seis artigos da Wikipédia em português. Ele marcou **0,8380 bits por byte** (quanto menor, melhor), ante **0,8961** do Qwen3-0.6B-Base e **0,8113** do Tucano-160m. Foi um jeito de ter uma referência para a previsão de texto em português com uma amostra pequena.

## Mexer por dentro

- [`src/cinlm/`](src/cinlm/) tem o modelo. Ele intercala atenção local e global, usa a memória Engram para consultar padrões de n-gramas e seleciona dois especialistas roteados por token, além de um compartilhado.
- [`src/cinlm/interpretability.py`](src/cinlm/interpretability.py) tem ferramentas para inspecionar as contribuições dos componentes para os logits e testar o que acontece quando você desliga ou altera partes do modelo.
- [`src/cinlm/config.py`](src/cinlm/config.py) tem o preset de **260 milhões de parâmetros**, com cerca de **101 milhões ativos por token**, e versões menores para testar combinações de atenção, memória e especialistas.
- [`notebooks/`](notebooks/) tem um notebook do Colab para experimentar o treino com o preset de 260M.
- [`scripts/`](scripts/) tem os pontos de partida para treino, chat, avaliação e perfilamento.
- [`paper/`](paper/) tem as figuras, os detalhes dos testes e a descrição da arquitetura.

<details>
<summary>Comandos para explorar os experimentos</summary>

Os scripts abaixo de avaliação, extensão de contexto e memória usam um checkpoint local `.pt` e o tokenizador nos caminhos indicados. O download do chat acima entrega a versão em `safetensors`.

```bash
# Avaliação nas 120 conversas do conjunto de desenvolvimento
python scripts/eval_conversation.py --bench benchmarks/conversation_ptbr/dev.jsonl --checkpoints V5DPO=checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json

# Extensão de contexto de 2K para 8K
python scripts/extend_context_8k.py --init-from checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json --out-ckpt checkpoints/v5_act_dpo_8k.pt

# Experimento de transplante de fatos e escrita na memória Engram
python scripts/platos_key_scale.py --checkpoint checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json

# Gerar as figuras do relatório
python paper/generate_figures.py
```

Para rodar a suíte de testes, instale as dependências de desenvolvimento e execute o pytest.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

</details>

## Licença

[Apache 2.0](LICENSE).
