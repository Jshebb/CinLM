# CinLM — Handoff Técnico para Laboratório Local (RTX 5070 Ti — 12 GB VRAM / 32 GB RAM)

> **Propósito deste documento:** transferir o estado exato, verificado e completo do projeto **CinLM** para continuação imediata na máquina local com **NVIDIA RTX 5070 Ti (12 GB VRAM, Blackwell, BF16 nativo) + 32 GB RAM**.  
> **Repositório:** `https://github.com/Jshebb/CinLM` (`main`, revisões de referência `56feabf`–`5a5216b`)  
> **Autor:** João Ebbers (`joaohsebbers@gmail.com`) • **Licença alvo:** 100% Apache 2.0

---

## 1. Estado Atual do Projeto (O Que Já Foi Feito e Verificado)

### 1.1 Arquitetura & Código (`14/14` testes unitários passando em `pytest`)
- **Família CinLM:** Transformer *decoder-only* PT-BR com tokenizador BPE próprio (`32.768` tokens, `4,71` bytes/tok na Wikipedia PT-BR), embeddings compartilhados (`W_lm = W_emb`), RMSNorm, RoPE (`theta = 100.000`), QK-RMSNorm e fluxo residual aditivo único.
- **`CinLM-1B-A200M` (modelo principal):**
  - `1.008.261.120` parâmetros base (`1.009.443.072` no pré-treino com 1 cabeça MTP descartável na inferência).
  - `203.976.448` parâmetros ativos por token (`20,2%`).
  - `d_model = 768`, `n_layers = 20`, `12` cabeças Q / `2` cabeças KV (GQA).
  - **Atenção híbrida 3:1:** `15` camadas SWA (`window = 256`) + `5` camadas Globais (`L3, L7, L11, L15, L19`), contexto `2.048`.
  - **Engram Conditional Memory:** camadas `L1` e `L7`, `8` tabelas de hash por camada (`bigramas + trigramas`, `4` cabeças/ordem, `head_dim = 64`, `33.581.312` params totais), porta contextual escalar $\alpha_t \in (0, 1)$ + conv causal `kernel = 4`.
  - **Sparse `ReLU²` MoE:** `1` especialista compartilhado (`1.280`) + `16` roteados (`1.792`, `top-2`), balanceamento *auxiliary-loss-free* (`expert_bias` sem gradiente).
  - **Pegada de memória em inferência:** `~2,02 GB` em BF16/FP16 (`~4,03 GB` em FP32).
- **`CinLM-260M-A100M` (baseline arquitetural v1):** `260,45M` totais / `101,04M` ativos, `d = 640`, `L = 16`, `1 + 8` experts (`top-2`), Engram `L1, L5` (`33,58M` params).

### 1.2 Scripts já existentes no repositório
| Script | Função |
|---|---|
| `scripts/train.py` | Pré-treino e ramificação (`--init-from`, Muon+AdamW, WSD, MTP, `--engram-lr-mult`, `--loop-core-steps`) |
| `scripts/sft_ptbr.py` | SFT PT-BR *Hybrid Thinking* (`Modo: direto.` vs `Modo: pensar.`, 8 splits Apache 2.0 `gigaverbo-v2-sft`, masking `-100`) |
| `scripts/simpo_ptbr.py` | Alinhamento de preferências SimPO *reference-free* |
| `scripts/rsi_agent_loop.py` | Pós-treino verificável *on-policy* (4 famílias: `grounded_json`, `calc_agent` com `<calc>` AST REPL, `logic_think`, `ifeval_ptbr`; batched left-padded `generate()`, `--replay-anchors`) |
| `scripts/benchmark_bpb.py` | **BPB rigoroso sem truncamento** (`56feabf`, janelas deslizantes `W=2048, stride=1024`, `add_special_tokens=False`, bytes previstos exatos) |
| `scripts/bench_chat_ptbr.py` | Bateria fixa de 12 prompts abertos PT-BR + medição de `tok/s`, `ms/tok` e pico RSS |
| `scripts/chat_ptbr.py` | CLI de chat interativo (`CUDA`, Apple `MPS`, `CPU`, BF16/FP16, `.pt` ou `safetensors`, `/think`, `/direct`, `--calc-tool`) |
| `scripts/eval_cinlm.py` | Auditoria mecanística (associative recall `128..1280`, ablações causais Engram/Global Attn, esparsidade `ReLU²`, DLA) |
| `scripts/probe_experts_by_mode.py` | Mapeia especialização de experts MoE (`direct` vs `<think>`) e exporta `think_skill_patch.json` |
| `scripts/platos_key_transplant.py` | Transplante latente PCA-Procrustes (`Donor → CinLM`) com controles aleatórios + escrita closed-form `--write-engram` (`pinv(W_v)`) |
| `scripts/export_hf.py` | Exporta checkpoint `.pt` para pasta Hugging Face (`model.safetensors` BF16 `~2,0 GB`, remove `mtp_*`) |
| `paper/cinlm_ieee_preliminary.tex` | Relatório Técnico Preliminar em padrão IEEE 2 colunas (PT-BR + Abstract EN, 7 figuras nativas em TikZ/pgfplots, 100% autocontido para Overleaf) |

---

## 2. Inventário de Checkpoints & Dados no Google Drive (`Meu Drive/CinLM/`)

| Caminho no Drive | Conteúdo | Status / Notas |
|---|---|---|
| `cinlm_bpe_32k.json` | Tokenizador BPE 32k PT-BR (`~2,3 MB`) | **Obrigatório baixar** |
| `val_wiki_ptbr_200kb.jsonl` | 6 artigos Wikipedia PT-BR (`203.950` bytes) | Corpus BPB principal |
| `val_ptbr_200kb.jsonl` | 71 docs `gigaverbo-v2 edu_high` (`200.159` bytes) | Corpus BPB *in-domain* |
| `runs/cinlm_1b_a200m/ckpt_step_15260.pt` | **`CinLM-1B-Base`** (`2,000B` tokens, Muon+MTP, `0,8380` BPB) | Contém otimizador (~8 GB) → reduzir em FP16/BF16 antes ou via `export_hf.py` |
| `runs/cinlm_1b_sft_ptbr/sft_step_2000.pt` | **`CinLM-1B-SFT` (V0)** (`131,1M` tokens, 2.000 steps) | ~11 GB (com AdamW) — versão leve já gerada: **`sft_step_2000_fp16.pt` (`1,9 GB`)** |
| `runs/cinlm_1b_chat_final/rsi_round_2.pt` | **`CinLM-1B-RSI` Run B (V1)** (`SimPO + replay`, `65%` nas 4 famílias, `0,9029` BPB) | *Weights-only* (`~3,8 GB`) |
| `runs/cinlm_1b_rsi/rsi_round_1.pt` | `CinLM-1B-RSI` Run A R1 (`72,5%` c/ `<calc>` REPL, `s2099`) | *Weights-only* (`~3,8 GB`) |
| `runs/cinlm_1b_looped_r2/ckpt_step_400.pt` | **`CinLM-1B-Looped-R2`** (`+52,4M` tokens recursivos, `step 310 loss=2,494`) | **Ainda NÃO avaliado em `R=1` vs `R=2`!** (avaliar na 5070 Ti!) |
| `runs/cinlm_full_ptbr/ckpt_step_10000.pt` | `CinLM-260M-Base` (`1,229B` tokens, `0,9650` BPB) | Baseline v1 |
| `runs/cinlm_sft_ptbr/sft_step_2000.pt` | `CinLM-260M-SFT` (`~2,9 GB`) | SFT v1 antigo (sem Hybrid Thinking) |

> **Dica rápida para baixar só `1,9 GB` (BF16/FP16) de qualquer `.pt` pesado do Drive via Colab CPU gratuito:**
> ```python
> import torch
> ckpt = torch.load(SRC, map_location="cpu", weights_only=False, mmap=True)
> slim = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
>         for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
> torch.save({"config": ckpt["config"], "model": slim,
>             "step": ckpt.get("step", 0), "tokens_seen": ckpt.get("tokens_seen", 0)}, DST)
> ```

---

## 3. Baselines Medidos (Números de Referência Fixos)

### 3.1 BPB Rigoroso sem Truncamento — Wikipedia PT-BR (`203.950` bytes, `W=2048, stride=1024`, commit `56feabf`)
| Modelo | Ativos (M) | Tokens Pré-treino | B/Tok | PPL | **BPB (↓)** | Eval A100 (s) |
|---|---:|---:|---:|---:|---:|---:|
| `Tucano-1b1` | 1.100,0 | 250B | 5,01 | 10,31 | **0,6722** | 1,5 |
| `Tucano-160m` | 162,4 | 169B | 5,01 | 16,71 | **0,8113** | 0,7 |
| **`CinLM-1B-Base`** | **204,0** | **2B** | **4,71** | **15,44** | **0,8380** | **7,0** |
| **`CinLM-1B-SFT` (V0)** | **204,0** | **2B + 131M** | **4,71** | **17,82** | **0,8819** | **6,4** |
| `Qwen3-0.6B-Base` | 596,0 | 36T | 3,55 | 9,05 | **0,8961** | 2,9 |
| **`CinLM-1B-RSI` (Run B R2)** | **204,0** | **2B + SFT + RSI** | **4,71** | **19,08** | **0,9029** | **6,4** |
| `Qwen2.5-0.5B` | 494,0 | 18T | 3,55 | 9,73 | **0,9258** | 2,1 |
| `CinLM-260M-Base` | 101,0 | 1,23B | 4,71 | 23,37 | **0,9650** | 13,4 |
| `SmolLM2-360M` | 361,8 | 4T | 2,79 | 10,41 | **1,2116** | 2,9 |

### 3.2 Conversação Aberta (12 prompts, `bench_chat_ptbr.py`) & Latência Consumer (`Apple A18 Pro 8 GB, MPS FP16`)
- **`CinLM-1B-SFT` (V0):** `5/12` plenos + `3/12` parciais, `0` loops, `1/12` recusa `"Como uma IA..."`, `1/10` início `"Para "`, **`29,4 tok/s` (`34,1 ms/tok`), pico RSS `3,39 GB`**.
  - Falhas reais observadas: viés de recusa RAG (`23%` do SFT), `<think>` verboso que estoura `128` tokens, aritmética `7+5` alucinada, renomeação de função Python (`dobro` → `multiply_and_two`).
- **`CinLM-1B-RSI` (`rsi_latest.pt` R2):** **`1/12` pleno**, **`6/10` respostas diretas colapsadas no prefixo `"Para "`**, `29,0 tok/s`, `3,90 GB` RSS — **evidência direta de *template overfitting* quando o SimPO não ancora em conversas abertas**.

### 3.3 Outros Achados Já Medidos
- **40 tarefas verificáveis PT-BR (`rsi_agent_loop.py`):** `Qwen2.5-0.5B-Instruct` = `47,5%` (sem REPL); `CinLM-1B-SFT` = `7,5%` (`25%` rep); `CinLM-1B-RSI` Run B R2 (+Replay +REPL) = `65,0%` (`0%` rep, `self_discovered: 4 → 39`); Run A R1 (+REPL, seed 2099) = `72,5%` (`0%` rep).
- **Auditorias mecanísticas (`CinLM-1B-Base`):** Associative recall (`n=4`/distância) = `75%` (`128`), `100%` (`384`), `75%` (`768`), `100%` (`1.280`); ablação em `"A capital do Brasil é"` → `-25,8%` (`engram_zeroed`) e `-31,4%` (`global_attn_zeroed`); esparsidade natural `ReLU²` = `73,6%`; `20/20` camadas MoE com especialização descritiva (`direct` vs `<think>`).
- **Plato's Key (`Qwen2.5-1.5B L12 → CinLM-1B L5`, 90 cal / 30 test):** `33,3% → 43,3%` (`10/30 → 13/30`, McNemar $p=0,25$) vs. controles `3,3%` (Haar random) e `10,0%` (shuffled); `0/4` dark memory estrito (os 3 ganhos foram compressão de prefixo prolixo); escrita closed-form Layer 7 Engram (`pinv(W_v)`, sem doador) = `10/30 → 11/30` (`36,7%`).

---

## 4. Setup Rápido no PC com RTX 5070 Ti (12 GB VRAM / 32 GB RAM)

```bash
git clone https://github.com/Jshebb/CinLM.git
cd CinLM
python -m venv .venv
# Linux: source .venv/bin/activate | Windows PowerShell: .venv\Scripts\Activate.ps1
# Instalar PyTorch CUDA 12.8+ (suporte nativo Blackwell sm_120 / RTX 5070 Ti):
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]" tokenizers safetensors datasets transformers accelerate bitsandbytes peft
pytest -q   # deve passar 14/14
```

### Primeiro check imediato na 5070 Ti (~2 min):
1. **Avaliar o checkpoint inédito `CinLM-1B-Looped-R2` (`ckpt_step_400.pt`)** em `R=1` vs `R=2`:
   ```bash
   PYTHONPATH=src python scripts/benchmark_bpb.py \
     --val-file data/val_wiki_ptbr_200kb.jsonl --max-len 2048 --stride 1024 \
     --cinlm-tokenizer data/cinlm_bpe_32k.json \
     --cinlm Base=checkpoints/ckpt_step_15260_bf16.pt \
     --cinlm Looped=checkpoints/looped_step_400_bf16.pt \
     --cinlm-loops 1,2
   ```
2. **Medir velocidade real da 5070 Ti** na bateria aberta (`scripts/bench_chat_ptbr.py --dtype bf16`).

---

## 5. Plano Prioritário para o Agente na RTX 5070 Ti (Laboratório Conversacional + Mecanístico)

> **Princípio científico:** medir antes de treinar; toda intervenção deve obedecer restrição de Pareto
> $$J = \text{Score}_{\text{conv}} - \lambda\,\Delta\text{BPB} - \beta\,\|\Delta W\|_F$$
> mantendo o conjunto `test.jsonl` **100% lacrado** até congelar as variantes finais.

### Fase 1 — Benchmark Conversacional Fixo & Teste Diagnóstico (ZERO treino!)
Criar a estrutura:
```text
benchmarks/conversation_ptbr/
  ├── dev.jsonl          # 120 casos naturais PT-BR (8 categorias, com typos/multi-turn/mudança de assunto)
  ├── test.jsonl         # 80 casos LACRADOS (abrir só na avaliação final!)
  ├── rubric.json        # critérios determinísticos (5 categorias) + rubrica do juiz (3 subjetivas)
  └── judge_prompt.txt   # prompt padronizado para juiz local (ex.: Gemma / Qwen3-8B Q4)
scripts/
  ├── eval_conversation.py   # avalia V0..V8 no dev.jsonl (e depois test.jsonl) + BPB + latência
  └── probe_feedback.py      # experimento diagnóstico A / B / C / D em 100 falhas do V0 (sem atualizar pesos!)
```
- **Categorias (`120 dev` / `80 test` = `200` total):**
  1. Retenção de contexto (`18/12`, determinístico)
  2. Clarificação necessária (`12/8`, juiz)
  3. Clarificação desnecessária (`12/8`, juiz)
  4. Conhecimento e abstenção (`18/12`, determinístico)
  5. Autocorreção (`12/8`, determinístico)
  6. Naturalidade (`18/12`, juiz)
  7. Seguimento de instruções (`18/12`, determinístico)
  8. Consistência multi-turn (`12/8`, determinístico)
- **Gate Diagnóstico `probe_feedback.py` (100 falhas do `V0`, 4 condições idênticas):**
  - **A (Baseline):** resposta original do `CinLM-1B-SFT`
  - **B (Reflexão):** *"Revise sua resposta e corrija possíveis erros."*
  - **C (Feedback sem solução):** professor (`Gemma-3-4B` / `Qwen3-8B Q4`) aponta o erro sem dar a resposta
  - **D (Solução demonstrada):** professor fornece a correção explícita
  - **Regra de decisão:** se **B** melhora → explorar reflexão/steering; se **C** melhora → investigar SDPO (`V8`); se **só D** melhora → priorizar SFT cirúrgico LoRA (`V2`) e ACT-DPO (`V3`)!

### Fase 2 — Intervenções Zero-Treino & Otimização de Runtime
1. **`scripts/profile_cinlm.py` + otimização do MoE (`src/cinlm/moe.py`):** perfilar `Engram` vs `Attn` vs `MoE` e eliminar o gargalo de `4,7×` no loop sequencial de experts (agrupamento / `torch.compile`).
2. **Variante `V7` (Activation Steering & Refusal Abliteration):** testar remoção Rank-1 da direção de recusa (*"Como uma IA..."*) e *steering* de naturalidade/concisão + Task Arithmetic $W_{\text{SFT}} + \lambda(W_{\text{RSI}} - W_{\text{SFT}})$ sem atualizar gradientes.

### Fase 3 — Comparação Controlada de Variantes na RTX 5070 Ti (`< 9 GB` VRAM, BF16 + LoRA)
Configuração inicial segura para 12 GB VRAM: `CinLM` em BF16 (`2,02 GB`), professor (`Qwen3-8B Q4` Apache 2.0 ou `Gemma-3-4B Q4`) **descarregado da VRAM durante o treino**, `LoRA r=8..16`, `seq_len=1024` (eval até `2048`), `microbatch=1`, `grad_accum=16`, `AdamW lr=5e-5..1e-4`, `~2.000` conversas iniciais, 3 seeds na validação final:
- `V0`: `CinLM-1B-SFT` atual
- `V1`: `CinLM-1B-RSI` atual
- `V2`: SFT conversacional limpo com LoRA amplo (`scripts/train_lora.py`)
- `V3`: `ACT-DPO` (`scripts/train_act.py`, fiel ao algoritmo original baseado em DPO)
- `V4`: `ACT-SimPO` (adaptação experimental, com **âncoras de conversa aberta** para evitar colapso `"Para "`)
- `V5`: `Expert-selective LoRA` (LoRA só em especialistas selecionados)
- `V6`: `Router-only tuning` (treinar apenas os roteadores MoE)
- `V7`: `Activation steering` (zero-treino)
- `V8`: `SDPO` (`scripts/train_sdpo.py` — **condicionado a C melhorar no `probe_feedback.py`**; note que arXiv:2601.20802 mostrou SDPO < GRPO em 1.5B!)

### Fase 4 — Extensão de Contexto & Escala do Plato's Key (Quick Wins Extras)
- **Contexto `2.048 → 8.192`:** RoPE $\theta = 500.000$ (YaRN) + LoRA `r=16` **apenas nas 5 camadas globais (`L3,7,11,15,19`)** (`~0,9M` params, `~6–8 GB` VRAM, ~25 min na 5070 Ti).
- **Plato's Key + Engram em escala:** testar $N \ge 200$ fatos + **paráfrases inéditas** + $\Delta\text{BPB}$ colateral.

---

## 6. Armadilhas Já Resolvidas (NÃO Repetir na Nova Máquina)
1. **VRAM de 12 GB:** SEMPRE carregar checkpoints com `torch.load(..., map_location="cpu", weights_only=False, mmap=True)`, converter para BF16/FP16 e dar `del ckpt; gc.collect(); torch.cuda.empty_cache()` antes de mover à GPU.
2. **Cabeças MTP:** `CinLM-1B-Base` tem chaves `mtp_*` de treino; remover sempre na inferência/export (`not k.startswith("mtp_")`, `mtp_num_heads=0`).
3. **Streaming SFT do HF:** usar `num_workers=1` no `DataLoader` (6 de 8 splits do `gigaverbo-v2-sft` têm 1 shard; `num_workers > 1` causa loop de reabertura).
4. **BPB justo:** usar sempre `scripts/benchmark_bpb.py` (janelas deslizantes `W=2048, stride=1024`, `add_special_tokens=False`, bytes previstos exatos) e reportar `Eval Bytes (Pred/Raw)` + IC bootstrap quando expandir o corpus.
5. **SimPO / RSI:** NUNCA rodar SimPO apenas em templates fechados sem âncora NLL de conversas abertas — causa colapso de prefixo (`6/10` respostas começando com `"Para "`).
6. **Licenciamento:** manter trilha oficial **100% Apache 2.0** (se usar `Qwen3-8B` Apache 2.0 vs `Gemma` termos Google, documentar explicitamente no Model Card).
