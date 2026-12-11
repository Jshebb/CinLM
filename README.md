# CinLM — Plataforma Aberta de Pesquisa em Modelos Esparsos de 1B para PT-BR (Interpretável por Construção)

**CinLM** é uma **plataforma aberta de pesquisa** (código Apache 2.0) e família de *Small Language Models* em **Português do Brasil (PT-BR)** treinada do zero com orçamento de GPU única — projetada para estudar **arquiteturas esparsas**, **interpretabilidade mecanística nativa** e **pós-treino/extensão de contexto em hardware doméstico** ($\approx 1{,}91\text{–}2{,}02\text{ GB}$ em BF16).

> **Posicionamento honesto:** o CinLM é uma **plataforma experimental de pesquisa e interpretabilidade**, não um *chatbot* de produção (com 204M de parâmetros ativos e 2,0B tokens de pré-treino, a nota absoluta em conversa aberta selada ainda é modesta: `21,2%`).

O modelo principal, **`CinLM-1B-A200M`** (**1,01B** parâmetros totais / **204M** ativos por token), foi:
1. **Pré-treinado do zero** em **2,0B de tokens** (PT-BR + educacional) + SFT híbrido (`Modo: direto.` / `Modo: pensar.`) + RSI verificável em **1× NVIDIA A100 (Google Colab)**;
2. **Acelerado (`6,4×` sobre nossa própria implementação de referência em PyTorch), ajustado para conversação sem esquecimento mensurável de BPB (`V5_ACT_DPO`), estendido $4\times$ em contexto (`2.048 → 8.192` via YaRN) e auditado em escala ($N=200$)** inteiramente em **1× GPU doméstica de notebook de 12 GB (NVIDIA RTX 5070 Ti, Blackwell `sm_120`, BF16)**;
3. **Validado em inferência local** na RTX 5070 Ti (`1,91 GB` VRAM, Web UI + API OpenAI) e em **Apple A18 Pro (8 GB unificados, MPS FP16, `29,4 tok/s`, `3,39 GB` RSS)**.

> **Pesos & Relatório Técnico:**
> - **Pesos públicos (Hugging Face, BF16 `safetensors`, 1,92 GB, Apache 2.0):** [`jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO`](https://huggingface.co/jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO)
> - **Relatório Técnico (IEEE, PT-BR + Abstract EN):** código-fonte completo em [`paper/cinlm_ieee_preliminary.tex`](paper/cinlm_ieee_preliminary.tex) (compila direto no Overleaf; PDF compilado será adicionado em `paper/`). Todas as 11 figuras vetoriais estão em [`paper/figs/`](paper/figs/) e [`paper/generate_figures.py`](paper/generate_figures.py).

---

## Arquitetura

Cada bloco $\ell \in \{0, \dots, L-1\}$ opera sobre um **fluxo residual único e aditivo** (`emb + engram + attn + moe`), permitindo *Direct Logit Attribution* (DLA) exata, ablações cirúrgicas e intervenções declarativas (`InterventionSpec`):

- **Atenção Causal Híbrida 3:1:** 15 camadas de *Sliding Window Attention* (janela $w=256$) intercaladas com 5 camadas de *Atenção Causal Global* (GQA 6:1, RoPE $\theta=100\text{k}$ / YaRN $\theta=500\text{k}$ até `8.192` tokens, QK-RMSNorm).
- **Memória Condicional Engram (camadas 1 e 7):** lookup $O(1)$ de bigramas/trigramas via *multi-head hashing* causal (8 tabelas, $33{,}58\text{M}$ params) com porta escalar contextual $\alpha_t \in (0, 1)$ e convolução causal *depthwise*.
- **Sparse `ReLU²` MoE:** 1 especialista compartilhado fixo + 16 especialistas roteados (*top-2*), balanceamento sem perda auxiliar (viés dinâmico) e execução fundida via `torch._grouped_mm` em CUDA/Blackwell.

| Modelo / Preset | Camadas (SWA / Global) | Engram | FFN / MoE | Params Totais | Ativos / Token | Contexto |
|---|---:|---|---|---:|---:|---:|
| `full_260m_a100m` | 16 (12 / 4) | L1, L5 | 1 fixo + 8 roteados (top-2) | 260,45M | 101,04M (38,8%) | 2.048 |
| **`CinLM-1B-A200M`** | **20 (15 / 5)** | **L1, L7** | **1 fixo + 16 roteados (top-2)** | **1.008,26M** | **203,98M (20,2%)** | **2.048 → 8.192 (YaRN)** |

*(Os presets iso-ativos de ablação `dense_global_100m`, `dense_hybrid_100m` e `hybrid_engram_100m` também seguem disponíveis em [`src/cinlm/config.py`](src/cinlm/config.py).)*

---

## Principais Resultados Objetivos (Rastreáveis ao Artigo)

### 1. Pré-treino e BPB sem truncamento (teste pequeno na Wikipédia PT-BR: 6 artigos, 204 KB)
Num teste pequeno sem truncamento ($W=2.048$, passo $1.024$, 6 artigos da Wikipédia PT-BR de 2023, sujeito a possível risco de contaminação), o `CinLM-1B-Base` (treinado em **2,0B de tokens**) atingiu **`0,8380` BPB** — abaixo dos multilíngues `Qwen3-0.6B-Base` (`0,8961`, 36T), `Qwen2.5-0.5B` (`0,9258`, 18T) e `SmolLM2-360M` (`1,2116`, 4T), mas **atrás** dos modelos especializados em português **`Tucano-160m` (`0,8113`, 169B)** e **`Tucano-1b1` (`0,6722`, 250B)**.

### 2. Aceleração `6,4×` sobre nossa referência PyTorch & Sonda A/B/C/D (RTX 5070 Ti)
- **Otimização (`torch._grouped_mm` + SWA $T=1$ sem máscara + `repetition_penalty` vetorizado na GPU):** na avaliação ponta a ponta de 120 casos ($B=32$), o tempo caiu de **`356,9 s` (`31,5 tok/s`) para `55,8 s` (`203,7 tok/s`) — `6,4×` mais rápido em relação à nossa própria implementação de referência em PyTorch** (não comparado a motores dedicados como vLLM/TensorRT-LLM) — mantendo paridade exata de BPB (`0,8790 == 0,8790`).
- **Sonda diagnóstica sem alterar pesos (99 falhas do `V0`):** crítica verbal sem solução (`C`) agregou apenas `+2,0 pp` sobre autorreflexão (`B`, `0/40` subjetivas), contra `+19,2 pp` com solução demonstrada (`D`) — justificando descartar SDPO e focar em LoRA + ACT-DPO.

![Aceleração Blackwell e Sonda A/B/C/D](paper/figs/probe_speed.png)

### 3. Pós-treino Conversacional Controlado (`V2`–`V6`) e Avaliação Única no Teste Selado
Benchmark versionado de **200 casos PT-BR** em 8 categorias ([`benchmarks/conversation_ptbr/`](benchmarks/conversation_ptbr/)): **120 `dev.jsonl`** + **80 `test.jsonl` selados** (`SHA-256 = 15e1a8fc...`, executados em rodada única).

| Variante | Params Treinados | Macro (Selado) | Det / Juiz | Loops | Prefixo `"Para "` | BPB (7 art. PT-BR) | Pareto $J$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V0_SFT_Base` | 0,00% | 15,3% | 15,4 / 16,7 | 10 | 14 | 0,8790 | 0,1528 |
| `V6_Router_Only` | 0,02% (245K) | 17,0% | 19,2 / 15,5 | 5 | 11 | 0,8792 | 0,1700 |
| `V5_Expert_LoRA` | 0,65% (4/16 exp.) | 18,1% | 19,2 / 19,1 | 2 | 7 | 0,8788 | 0,1805 |
| `V3_ACT_DPO` | 0,29% | 18,2% | 17,3 / 21,4 | 6 | **2** | 0,8832 | 0,1781 |
| `V2_Broad_LoRA_SFT` | 0,29% | 20,0% | 19,2 / 22,6 | **1** | 6 | 0,8841 | 0,1945 |
| `V4_ACT_SimPO` | 0,29% | 20,7% | 21,2 / 20,2 | 4 | **2** | 0,8837 | 0,2019 |
| **`V5_ACT_DPO`** | **0,94% (união)** | **21,2%** | **21,2 / 22,6** | 5 | 4 | **0,8782** ($\Delta=-0{,}0008$) | **0,2118** |

- **Rigores estatísticos (`V5_ACT_DPO` vs `V0` no selado):** Macro `+5,90 pp` (`+38,6%` rel., IC 95% *bootstrap* estratificado `[+0,35; +12,50]` pp), **sem esquecimento mensurável de BPB** ($\Delta\text{BPB}=-0{,}0008$, dentro do ruído esperado em 313 KB); redução de `"Para "` (`14 → 4`, McNemar exato `p = 0,0129`); aprovação binária estrita `10/80 → 15/80` (`p = 0,1250`). Em termos absolutos, `21,2%` segue sendo um patamar de pesquisa (não um assistente pronto para produção).
- **Resultado negativo documentado (`V7` *steering* residual sem treino):** degradou `dev.jsonl` de `16,6%` para `12,2%` ($J = 0,1171$) e foi descartado antes do teste selado.

![Fronteira de Pareto e Higiene no Teste Selado](paper/figs/pareto_sealed.png)

### 4. Extensão de Contexto `2.048 → 8.192` via YaRN + LoRA Global (`0,071%` dos pesos)
Como 15/20 camadas são SWA locais, aplicamos YaRN ($\theta=500\text{k}$, fator `4,0`) + LoRA $r=16$ **apenas nas 5 camadas globais** (`716.800` parâmetros = `0,071%`, pico de **`3,75 GB` VRAM**, 80 passos):
- **BPB em `W=8.192`:** **`0,8771`** (melhor BPB pós-treinado no corpus local de 7 artigos, superando `0,8782` em 2K).
- **Recordação associativa contrafactual (`n=6` pares/distância):** **`100,0%`** bilateral em todas as 7 distâncias até **`7.168` tokens** ($28\times$ a janela SWA), elevando a margem média de logit para **`+9,02..+9,60`**.

![Extensão 8K YaRN e LoRA Global](paper/figs/ctx8k.png)

### 5. Falseamento em Escala ($N=200$) do Plato's Key e da Escrita Fechada na Engram
Escalando de $n=30$ para **$N=200$ fatos** (140 calibração / 60 teste + **60 paráfrases inéditas**, receptor `V5_ACT_DPO`):
- **Transplante PCA-Procrustes ($k=64$):** não superou o baseline em prompts canônicos (`24/60 → 21/60`, $p=0{,}4531$) e **colapsou em paráfrases inéditas** (`27/60 → 13/60`, McNemar exato **`p = 0,00012`**).
- **Escrita fechada na Engram L7 ($\mathbf{W}_v^+$):** **`0/5`, `0/10` e `0/13` acertos diretos**, com queda de retenção nos fatos não-editados (`24/24 → 17/24`) e deriva monotônica de BPB (`ΔBPB = +0,00114 → +0,00234`).

![Plato's Key e Escrita na Engram em Escala N=200](paper/figs/plato_scale.png)

---

## Estrutura do Repositório

```text
CinLM/
├── src/cinlm/                     # Arquitetura (model, attention+YaRN, moe+_grouped_mm, engram, lora, muon, interpretability)
├── benchmarks/conversation_ptbr/  # Benchmark fixo PT-BR (120 dev, 80 test selado + SHA-256, rubric, judge_prompt)
├── paper/
│   ├── cinlm_ieee_preliminary.tex # Artigo IEEE completo (compila direto no Overleaf com TikZ/pgfplots)
│   ├── generate_figures.py        # Gera as 11 figuras em PDF e as prévias das figuras 8–11 em PNG
│   ├── generate_figures_svg.py    # Gera as figuras 8–11 em SVG sem dependências
│   └── figs/                      # Figuras em PDF e prévias em PNG
├── scripts/
│   ├── serve_chat.py              # Chat Web UI local + API OpenAI (/v1/chat/completions) com Min-P e SSE
│   ├── chat_ptbr.py               # Chat interativo no terminal (CUDA / MPS / CPU)
│   ├── profile_cinlm.py           # Perfilamento por componente (prefill, decode, MoE, SWA)
│   ├── eval_conversation.py       # Avaliador do benchmark conversacional PT-BR + BPB + Pareto J
│   ├── probe_feedback.py          # Sonda diagnóstica A/B/C/D sem atualizar pesos
│   ├── eval_v7_steering.py        # Abliteration rank-1 + steering residual sem treino (V7)
│   ├── build_conv_dataset.py      # Síntese/filtragem de diálogos PT-BR Apache-2.0
│   ├── train_lora.py              # Treino BF16 LoRA (V2 broad, V5 expert_selective, V6 router_only)
│   ├── train_act.py               # Coleta on-policy + ACT-DPO (V3/V5_ACT_DPO) e ACT-SimPO (V4)
│   ├── extend_context_8k.py       # Extensão 2K -> 8K com YaRN + LoRA apenas nas 5 camadas globais
│   ├── platos_key_scale.py        # Teste em escala N=200 + paráfrases + escrita Engram L7 + ΔBPB
│   ├── export_hf.py               # Exportação BF16 safetensors (Hugging Face)
│   └── benchmark_bpb.py           # Avaliação BPB sem truncamento por janela deslizante
└── tests/                         # 20 testes unitários (arquitetura, CUDA _grouped_mm, LoRA, YaRN, benchmark)
```

---

## Como Rodar

### 1. Instalar e validar integridade (20 testes)
```bash
pip install -e ".[dev]"
python -m pytest -q
```

### 2. Baixar os pesos do Hugging Face e rodar o Chat Local (CUDA / MPS / CPU)
```bash
# Baixar os pesos BF16 safetensors (~1,92 GB)
python -c "from huggingface_hub import snapshot_download; snapshot_download('jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO', local_dir='artifacts/cinlm_1b_v5_act_dpo_hf')"

# Subir Interface Web (http://127.0.0.1:8088) + API OpenAI (/v1/chat/completions)
python scripts/serve_chat.py --port 8088 --model cinlm-1b-v5-act-dpo-hf
```

Ou no terminal:
```bash
python scripts/chat_ptbr.py --checkpoint artifacts/cinlm_1b_v5_act_dpo_hf
```

### 3. Reproduzir avaliações, treino e figuras do artigo
```bash
# Gerar as figuras do artigo (PDF/PNG com matplotlib, SVG para as figuras 8–11 sem matplotlib)
python paper/generate_figures.py

# Avaliar no benchmark conversacional dev (120 casos) + BPB
python scripts/eval_conversation.py --bench benchmarks/conversation_ptbr/dev.jsonl --checkpoints V5DPO=checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json

# Estender contexto 2K -> 8K (YaRN + LoRA Global, ~3,75 GB VRAM)
python scripts/extend_context_8k.py --init-from checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json --out-ckpt checkpoints/v5_act_dpo_8k.pt

# Rodar Plato's Key + Engram L7 em escala N=200
python scripts/platos_key_scale.py --checkpoint checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json
```

---

## Limitações Declaradas

- **Teto de capacidade (204M ativos / 2,0B tokens de pré-treino):** o modelo atinge 21,2% macro no teste selado conversacional, ainda com gargalos em pedido de esclarecimento (8,3%), autocorreção (12,5%) e seguimento estrito de formato (16,7%).
- **Corpora de BPB compactos:** a Tabela 3 do artigo usa 6 artigos da Wikipédia PT-BR (204 KB) e a extensão local usa 7 artigos locais (312,8 KB); valores entre os dois subconjuntos não são diretamente comparáveis entre si.
- **Juiz único e sementes:** as 3 categorias subjetivas do benchmark conversacional usam um único juiz local 4-bit (`qwen/qwen3.5-9b`, Apache 2.0); a estabilidade multi-semente foi verificada em `V3` (3 sementes), enquanto as demais variantes LoRA usaram semente única (42).
- **Portabilidade do speedup:** a aceleração `6,4×` usa `torch._grouped_mm` em CUDA/Blackwell e ainda não foi portada para MPS/CPU.

## Licença
Código e artefatos sob licença [Apache 2.0](LICENSE).
