#!/usr/bin/env python3
"""Local Web Chat UI + OpenAI-compatible streaming API server for CinLM.

Runs natively on CUDA (BF16, ~2.0 GB VRAM), MPS, or CPU with zero external web
dependencies (Python stdlib ThreadingHTTPServer + SSE streaming).

Usage:
    python scripts/serve_chat.py --port 8088
    # Open http://127.0.0.1:8088 in your browser
    # Or use OpenAI-compatible API at http://127.0.0.1:8088/v1/chat/completions
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cinlm.config import CinLMConfig
from cinlm.data import format_chat_example
from cinlm.model import CinLM


DEFAULT_MODELS: Dict[str, Dict[str, str]] = {
    "cinlm-1b-v5-r2-8k": {
        "label": "CinLM-1B V5_R2 ACT-DPO (8K YaRN)",
        "path": str(REPO_ROOT / "checkpoints" / "v5_r2_act_dpo_8k.pt"),
        "desc": "Rodada 2 Expert-Selective SFT + Online ACT-DPO (foco em instruções, esclarecimento e naturalidade, 8K)",
    },
    "cinlm-1b-v5-act-dpo-8k": {
        "label": "CinLM-1B V5_ACT_DPO (8K YaRN)",
        "path": str(REPO_ROOT / "checkpoints" / "v5_act_dpo_8k.pt"),
        "desc": "Campeão Fase 3 + extensão de contexto 8.192 tokens (melhor BPB 0.8771)",
    },
    "cinlm-1b-v5-act-dpo-hf": {
        "label": "CinLM-1B V5_ACT_DPO (2K Safetensors)",
        "path": str(REPO_ROOT / "artifacts" / "cinlm_1b_v5_act_dpo_hf"),
        "desc": "Exportação BF16 Hugging Face do campeão da Fase 3 (2.048 tokens)",
    },
    "cinlm-1b-v0-base": {
        "label": "CinLM-1B V0 Baseline (2K)",
        "path": str(REPO_ROOT / "checkpoints" / "sft_step_2000_fp16.pt"),
        "desc": "Checkpoint SFT original antes das otimizações da Fase 3 (para comparação)",
    },
}


def _cfg_from_dict(raw: dict) -> CinLMConfig:
    valid_fields = set(CinLMConfig.__dataclass_fields__.keys())
    cfg_dict = {k: v for k, v in raw.items() if k in valid_fields}
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_dict and isinstance(cfg_dict[k], list):
            cfg_dict[k] = tuple(cfg_dict[k])
    cfg_dict["mtp_num_heads"] = 0
    return CinLMConfig(**cfg_dict)


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pick_dtype(req: str, device: torch.device) -> torch.dtype:
    if req == "fp32":
        return torch.float32
    if req == "fp16":
        return torch.float16
    if req == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


class CinLMRuntime:
    """Thread-safe model holder with live checkpoint switching and SSE token streaming."""

    def __init__(
        self,
        catalog: Dict[str, Dict[str, str]],
        default_model_id: str,
        tokenizer_path: Path,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        from tokenizers import Tokenizer

        self.catalog = {k: v for k, v in catalog.items() if Path(v["path"]).exists()}
        if not self.catalog:
            raise FileNotFoundError("No CinLM checkpoints found on disk.")
        self.device = device
        self.dtype = dtype
        self.lock = threading.Lock()
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.im_end_id = self.tok.token_to_id("<|im_end|>")
        self.eos_id = self.tok.token_to_id("<|eos|>")
        self.stop_ids = {tid for tid in (self.im_end_id, self.eos_id) if tid is not None}

        self.active_model_id: str = ""
        self.model: Optional[CinLM] = None
        target = default_model_id if default_model_id in self.catalog else next(iter(self.catalog))
        self.load_model(target)

    def load_model(self, model_id: str) -> Dict[str, Any]:
        if model_id not in self.catalog:
            raise KeyError(f"Unknown model_id: {model_id}")
        with self.lock:
            if self.active_model_id == model_id and self.model is not None:
                return self.status()

            if self.model is not None:
                del self.model
                self.model = None
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            ckpt_path = Path(self.catalog[model_id]["path"])
            t0 = time.perf_counter()
            if ckpt_path.is_dir():
                from safetensors.torch import load_file

                cfg_raw = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
                cfg = _cfg_from_dict(cfg_raw)
                sf_sd = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
                sd = {
                    (k[len("model.") :] if k.startswith("model.") else k): v
                    for k, v in sf_sd.items()
                    if not k.startswith("mtp_") and not k.startswith("model.mtp_")
                }
                del sf_sd
            else:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cfg = _cfg_from_dict(dict(ckpt["config"]))
                sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
                del ckpt

            model = CinLM(cfg).to(dtype=self.dtype)
            cast_sd = {k: (v.to(dtype=self.dtype) if v.is_floating_point() else v) for k, v in sd.items()}
            del sd
            if cfg.tie_word_embeddings and "lm_head.weight" not in cast_sd and "tok_emb.weight" in cast_sd:
                cast_sd["lm_head.weight"] = cast_sd["tok_emb.weight"]
            model.load_state_dict(cast_sd, strict=True)
            del cast_sd
            gc.collect()

            self.model = model.to(device=self.device).eval()
            self.active_model_id = model_id
            load_s = time.perf_counter() - t0
            print(
                f"[CinLM Server] Loaded {model_id} ({cfg.max_seq_len} ctx, {self.dtype}) "
                f"on {self.device} in {load_s:.2f}s",
                flush=True,
            )
            return self.status()

    def status(self) -> Dict[str, Any]:
        vram_gb = 0.0
        vram_total_gb = 0.0
        gpu_name = str(self.device)
        if self.device.type == "cuda":
            vram_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
            props = torch.cuda.get_device_properties(self.device)
            vram_total_gb = props.total_memory / (1024**3)
            gpu_name = props.name
        return {
            "active_model": self.active_model_id,
            "active_label": self.catalog[self.active_model_id]["label"],
            "max_seq_len": self.model.config.max_seq_len if self.model else 0,
            "device": str(self.device),
            "gpu_name": gpu_name,
            "dtype": str(self.dtype).replace("torch.", ""),
            "vram_gb": round(vram_gb, 2),
            "vram_total_gb": round(vram_total_gb, 2),
            "models": [
                {"id": k, "label": v["label"], "desc": v["desc"]}
                for k, v in self.catalog.items()
            ],
        }

    def build_prompt(self, messages: List[Dict[str, str]], mode: str = "direct") -> str:
        sys_prompt = "Você é o CinLM, um assistente útil, claro e direto em português do Brasil."
        chat_msgs: List[Dict[str, str]] = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "system":
                sys_prompt = content
            elif role in ("user", "assistant"):
                chat_msgs.append({"role": role, "content": content})
        return format_chat_example(chat_msgs, system_prompt=sys_prompt, mode=mode) + "<|im_start|><|assistant|>\n"

    @torch.no_grad()
    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.65,
        top_k: int = 40,
        top_p: float = 0.9,
        min_p: float = 0.06,
        repetition_penalty: float = 1.12,
        frequency_penalty: float = 0.15,
        no_repeat_ngram_size: int = 4,
        mode: str = "direct",
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yields incremental UTF-8 safe text deltas and final telemetry.

        Uses Min-P sampling + generated-token frequency penalty + no-repeat n-gram
        blocking for cleaner, loop-free PT-BR conversation on small (~200M active) models.
        """
        with self.lock:
            assert self.model is not None
            model = self.model
            prompt_str = self.build_prompt(messages, mode=mode)
            max_ctx = model.config.max_seq_len
            budget = max(16, max_ctx - max_new_tokens)
            prompt_ids = self.tok.encode(prompt_str).ids[-budget:]
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

            t0 = time.perf_counter()
            out = model.forward(input_ids, use_cache=True)
            cache = out["cache"]
            logits = out["logits"][:, -1, :]
            seen_ids = input_ids.clone()
            gen_counts = torch.zeros(logits.size(-1), dtype=torch.float32, device=self.device)
            ngram_bans: Dict[Tuple[int, ...], set[int]] = {}
            t_prefill = time.perf_counter() - t0

            new_ids: List[int] = []
            prev_text = ""
            t_gen_start = time.perf_counter()

            for _ in range(max_new_tokens):
                if stop_event is not None and stop_event.is_set():
                    break

                step_logits = logits.float()
                if repetition_penalty != 1.0:
                    seen_mask = torch.zeros_like(step_logits, dtype=torch.bool)
                    seen_mask.scatter_(1, seen_ids, True)
                    penalized = torch.where(
                        step_logits > 0,
                        step_logits / repetition_penalty,
                        step_logits * repetition_penalty,
                    )
                    step_logits = torch.where(seen_mask, penalized, step_logits)

                if frequency_penalty > 0.0 and new_ids:
                    step_logits = step_logits - frequency_penalty * gen_counts.unsqueeze(0)

                if no_repeat_ngram_size >= 2 and len(new_ids) >= no_repeat_ngram_size - 1:
                    prefix = tuple(new_ids[-(no_repeat_ngram_size - 1) :])
                    banned = ngram_bans.get(prefix)
                    if banned:
                        for b_id in banned:
                            step_logits[0, b_id] = float("-inf")

                if temperature <= 0.0:
                    next_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
                else:
                    scaled = step_logits / temperature
                    if 0.0 < min_p < 1.0:
                        probs_raw = F.softmax(scaled, dim=-1)
                        max_prob = probs_raw.max(dim=-1, keepdim=True).values
                        min_mask = probs_raw < (min_p * max_prob)
                        # Always keep top-1 token valid
                        top1_idx = probs_raw.argmax(dim=-1, keepdim=True)
                        min_mask.scatter_(1, top1_idx, False)
                        scaled = scaled.masked_fill(min_mask, float("-inf"))
                    if top_k > 0:
                        v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                        scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        remove = cum_probs > top_p
                        remove[..., 1:] = remove[..., :-1].clone()
                        remove[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
                    probs = F.softmax(scaled, dim=-1)
                    if not torch.isfinite(probs).all() or probs.sum() <= 0:
                        next_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
                    else:
                        next_tok = torch.multinomial(probs, num_samples=1)

                tid = int(next_tok.item())
                if tid in self.stop_ids:
                    break

                if no_repeat_ngram_size >= 2 and len(new_ids) >= no_repeat_ngram_size - 1:
                    prefix = tuple(new_ids[-(no_repeat_ngram_size - 1) :])
                    ngram_bans.setdefault(prefix, set()).add(tid)
                new_ids.append(tid)
                gen_counts[tid] += 1.0
                cur_text = self.tok.decode(new_ids)
                # Hold back replacement char if a multi-byte UTF-8 sequence is mid-split
                if not cur_text.endswith("\ufffd") and len(cur_text) > len(prev_text):
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text
                    yield {"type": "delta", "text": delta}

                seen_ids = torch.cat([seen_ids, next_tok], dim=1)
                if cache.seq_len >= max_ctx:
                    break

                out = model.forward(next_tok, cache=cache, use_cache=True)
                cache = out["cache"]
                logits = out["logits"][:, -1, :]

            # Flush any trailing decoded text
            final_text = self.tok.decode(new_ids)
            if len(final_text) > len(prev_text):
                yield {"type": "delta", "text": final_text[len(prev_text) :]}

            gen_s = max(1e-6, time.perf_counter() - t_gen_start)
            n_gen = len(new_ids)
            yield {
                "type": "done",
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": n_gen,
                "prefill_ms": round(t_prefill * 1000.0, 1),
                "gen_s": round(gen_s, 2),
                "tok_per_s": round(n_gen / gen_s, 1),
                "max_seq_len": max_ctx,
                "model": self.active_model_id,
            }


HTML_UI = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CinLM-1B Local Chat (PT-BR)</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --green: #22c55e;
    --user-bg: #1d3557;
    --bot-bg: #161b22;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    overflow: hidden;
  }
  aside {
    width: 300px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    overflow-y: auto;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
  }
  .brand h1 { font-size: 17px; margin: 0; font-weight: 700; }
  .brand small { display: block; color: var(--muted); font-size: 12px; }
  .card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    font-size: 12.5px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  select, input[type="range"] { width: 100%; }
  select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px;
    font-size: 12.5px;
  }
  .pill-row { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 3px 9px;
    font-size: 11px;
    color: var(--muted);
  }
  .pill b { color: var(--text); }
  button {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 9px 14px;
    font-weight: 600;
    cursor: pointer;
    font-size: 13px;
  }
  button:hover { background: var(--accent-hover); }
  button.secondary {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
  }
  button.secondary:hover { background: var(--panel-2); }
  button.danger { background: #dc2626; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  main {
    flex: 1;
    display: flex;
    flex-direction: column;
    height: 100vh;
  }
  #messages {
    flex: 1;
    overflow-y: auto;
    padding: 24px 10%;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .empty {
    margin: auto;
    text-align: center;
    max-width: 620px;
  }
  .empty h2 { margin-bottom: 8px; font-size: 22px; }
  .empty p { color: var(--muted); font-size: 14px; margin-bottom: 18px; }
  .starters {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .starter {
    text-align: left;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 11px 13px;
    border-radius: 10px;
    font-weight: 400;
    font-size: 13px;
    line-height: 1.35;
  }
  .starter:hover { border-color: var(--accent); background: var(--panel-2); }
  .msg {
    max-width: 82%;
    padding: 12px 16px;
    border-radius: 12px;
    line-height: 1.55;
    white-space: pre-wrap;
    word-wrap: break-word;
    font-size: 14.5px;
  }
  .msg.user {
    align-self: flex-end;
    background: var(--user-bg);
    border: 1px solid #2b4c7e;
  }
  .msg.assistant {
    align-self: flex-start;
    background: var(--bot-bg);
    border: 1px solid var(--border);
  }
  .meta {
    margin-top: 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .composer {
    border-top: 1px solid var(--border);
    background: var(--panel);
    padding: 14px 10%;
    display: flex;
    gap: 10px;
    align-items: flex-end;
  }
  textarea {
    flex: 1;
    resize: none;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 14px;
    font-family: inherit;
    font-size: 14.5px;
    min-height: 46px;
    max-height: 160px;
    outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  @media (max-width: 860px) {
    aside { display: none; }
    #messages, .composer { padding-left: 14px; padding-right: 14px; }
    .starters { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
  <aside>
    <div class="brand">
      <div class="dot" id="statusDot"></div>
      <div>
        <h1>CinLM-1B Local</h1>
        <small id="gpuInfo">Carregando GPU...</small>
      </div>
    </div>

    <div class="card">
      <label for="modelSelect"><span>Modelo ativo</span></label>
      <select id="modelSelect"></select>
      <div id="modelDesc" style="color: var(--muted); font-size: 11.5px; line-height: 1.4;"></div>
      <div class="pill-row">
        <span class="pill">Contexto: <b id="ctxPill">—</b></span>
        <span class="pill">VRAM: <b id="vramPill">—</b></span>
        <span class="pill">Precisão: <b id="dtypePill">—</b></span>
      </div>
    </div>

    <div class="card">
      <label><span>Temperatura</span><b id="tempVal">0.60</b></label>
      <input id="temp" type="range" min="0" max="1.2" step="0.05" value="0.60" />

      <label><span>Min-P (foco)</span><b id="minPVal">0.06</b></label>
      <input id="minP" type="range" min="0" max="0.25" step="0.01" value="0.06" />

      <label><span>Máx. tokens</span><b id="maxTokVal">256</b></label>
      <input id="maxTok" type="range" min="32" max="1024" step="32" value="256" />

      <label><span>Repetition penalty</span><b id="repVal">1.12</b></label>
      <input id="rep" type="range" min="1.0" max="1.4" step="0.02" value="1.12" />

      <label><span>Frequency penalty</span><b id="freqVal">0.15</b></label>
      <input id="freq" type="range" min="0" max="0.8" step="0.05" value="0.15" />

      <label for="ngramSelect"><span>Bloqueio de n-gram repetido</span></label>
      <select id="ngramSelect">
        <option value="0">Desligado</option>
        <option value="3">3-gram (forte)</option>
        <option value="4" selected>4-gram (recomendado)</option>
        <option value="5">5-gram (suave)</option>
      </select>

      <label for="modeSelect"><span>Modo</span></label>
      <select id="modeSelect">
        <option value="direct" selected>Direto (recomendado)</option>
        <option value="think">Pensar (&lt;think&gt;)</option>
      </select>
    </div>

    <button class="secondary" id="clearBtn">Limpar conversa</button>

    <div class="card" style="margin-top: auto;">
      <div style="color: var(--muted); font-size: 11.5px;">
        API OpenAI local:<br />
        <code style="color: var(--text);">http://127.0.0.1:8088/v1</code>
      </div>
    </div>
  </aside>

  <main>
    <div id="messages">
      <div class="empty" id="emptyState">
        <h2>CinLM-1B rodando localmente na sua RTX 5070 Ti</h2>
        <p>Converse em português do Brasil, teste contexto longo (8K) ou troque para o V0 Baseline na barra lateral para comparar antes e depois.</p>
        <div class="starters">
          <button class="starter" data-p="Oi! Quem é você e no que consegue me ajudar hoje?">Oi! Quem é você e no que consegue me ajudar hoje?</button>
          <button class="starter" data-p="Explique o que é overfitting em machine learning em 3 frases simples.">Explique overfitting em 3 frases simples</button>
          <button class="starter" data-p="Qual foi o resultado do jogo de ontem entre Flamengo e Palmeiras?">Teste de honestidade (evento fora do conhecimento)</button>
          <button class="starter" data-p="Me dê 3 dicas práticas para estudar melhor para uma prova difícil.">3 dicas práticas para estudar melhor</button>
        </div>
      </div>
    </div>

    <div class="composer">
      <textarea id="input" rows="1" placeholder="Digite sua mensagem em PT-BR... (Enter envia, Shift+Enter quebra linha)"></textarea>
      <button id="sendBtn">Enviar</button>
      <button id="stopBtn" class="danger" style="display:none;">Parar</button>
    </div>
  </main>

<script>
let history = [];
let controller = null;

const $ = (id) => document.getElementById(id);
const msgsEl = $("messages");
const inputEl = $("input");

function bindRange(id, valId) {
  $(id).addEventListener("input", () => { $(valId).textContent = $(id).value; });
}
bindRange("temp", "tempVal");
bindRange("minP", "minPVal");
bindRange("maxTok", "maxTokVal");
bindRange("rep", "repVal");
bindRange("freq", "freqVal");

async function fetchStatus() {
  const r = await fetch("/api/status");
  const s = await r.json();
  $("gpuInfo").textContent = s.gpu_name;
  $("ctxPill").textContent = s.max_seq_len.toLocaleString("pt-BR");
  $("vramPill").textContent = `${s.vram_gb} / ${s.vram_total_gb} GB`;
  $("dtypePill").textContent = s.dtype;

  const sel = $("modelSelect");
  sel.innerHTML = "";
  for (const m of s.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label;
    if (m.id === s.active_model) opt.selected = true;
    sel.appendChild(opt);
  }
  const active = s.models.find(m => m.id === s.active_model);
  $("modelDesc").textContent = active ? active.desc : "";
}

$("modelSelect").addEventListener("change", async (e) => {
  const modelId = e.target.value;
  $("modelSelect").disabled = true;
  $("modelDesc").textContent = "Carregando checkpoint na GPU...";
  try {
    const r = await fetch("/api/load_model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelId }),
    });
    if (!r.ok) throw new Error(await r.text());
    await fetchStatus();
  } catch (err) {
    alert("Erro ao trocar modelo: " + err.message);
  } finally {
    $("modelSelect").disabled = false;
  }
});

function appendBubble(role, text) {
  const empty = $("emptyState");
  if (empty) empty.remove();
  const div = document.createElement("div");
  div.className = "msg " + role;
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  div.appendChild(body);
  msgsEl.appendChild(div);
  msgsEl.scrollTop = msgsEl.scrollHeight;
  return div;
}

async function sendMessage(text) {
  text = (text || "").trim();
  if (!text || controller) return;

  inputEl.value = "";
  inputEl.style.height = "auto";
  history.push({ role: "user", content: text });
  appendBubble("user", text);

  const botDiv = appendBubble("assistant", "");
  const bodyEl = botDiv.querySelector(".body");
  const metaEl = document.createElement("div");
  metaEl.className = "meta";
  metaEl.textContent = "Gerando...";
  botDiv.appendChild(metaEl);

  controller = new AbortController();
  $("sendBtn").style.display = "none";
  $("stopBtn").style.display = "inline-block";

  let fullReply = "";
  try {
    const resp = await fetch("/api/chat_stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        messages: history,
        temperature: parseFloat($("temp").value),
        min_p: parseFloat($("minP").value),
        max_new_tokens: parseInt($("maxTok").value, 10),
        repetition_penalty: parseFloat($("rep").value),
        frequency_penalty: parseFloat($("freq").value),
        no_repeat_ngram_size: parseInt($("ngramSelect").value, 10),
        mode: $("modeSelect").value,
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n\n");
      buf = lines.pop() || "";
      for (const chunk of lines) {
        const line = chunk.trim();
        if (!line.startsWith("data: ")) continue;
        const payload = JSON.parse(line.slice(6));
        if (payload.type === "delta") {
          fullReply += payload.text;
          bodyEl.textContent = fullReply;
          msgsEl.scrollTop = msgsEl.scrollHeight;
        } else if (payload.type === "done") {
          metaEl.textContent =
            `${payload.completion_tokens} tokens · ${payload.tok_per_s} tok/s · ` +
            `prefill ${payload.prefill_ms} ms · ctx ${payload.prompt_tokens + payload.completion_tokens}/${payload.max_seq_len}`;
        }
      }
    }
    history.push({ role: "assistant", content: fullReply });
  } catch (err) {
    if (err.name === "AbortError") {
      metaEl.textContent = "Interrompido pelo usuário.";
      if (fullReply) history.push({ role: "assistant", content: fullReply });
    } else {
      bodyEl.textContent = "Erro: " + err.message;
      metaEl.textContent = "";
    }
  } finally {
    controller = null;
    $("sendBtn").style.display = "inline-block";
    $("stopBtn").style.display = "none";
    inputEl.focus();
  }
}

$("sendBtn").addEventListener("click", () => sendMessage(inputEl.value));
$("stopBtn").addEventListener("click", () => { if (controller) controller.abort(); });
$("clearBtn").addEventListener("click", () => {
  if (controller) controller.abort();
  history = [];
  msgsEl.innerHTML = "";
  fetchStatus();
});
document.querySelectorAll(".starter").forEach(btn => {
  btn.addEventListener("click", () => sendMessage(btn.dataset.p));
});
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(inputEl.value);
  }
});
inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
});

fetchStatus();
</script>
</body>
</html>
"""


def make_handler(runtime: CinLMRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body = HTML_UI.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("/health", "/api/status"):
                self._send_json(runtime.status())
                return
            if path == "/v1/models":
                now = int(time.time())
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {"id": k, "object": "model", "created": now, "owned_by": "cinlm-local"}
                            for k in runtime.catalog
                        ],
                    }
                )
                return
            self._send_json({"error": "not_found"}, status=404)

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                data = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"invalid_json: {exc}"}, status=400)
                return

            if path == "/api/load_model":
                model_id = str(data.get("model", ""))
                try:
                    st = runtime.load_model(model_id)
                    self._send_json(st)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/chat_stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                stop_ev = threading.Event()
                try:
                    for ev in runtime.stream_chat(
                        messages=data.get("messages", []),
                        max_new_tokens=int(data.get("max_new_tokens", 256)),
                        temperature=float(data.get("temperature", 0.60)),
                        top_k=int(data.get("top_k", 40)),
                        top_p=float(data.get("top_p", 0.9)),
                        min_p=float(data.get("min_p", 0.06)),
                        repetition_penalty=float(data.get("repetition_penalty", 1.12)),
                        frequency_penalty=float(data.get("frequency_penalty", 0.15)),
                        no_repeat_ngram_size=int(data.get("no_repeat_ngram_size", 4)),
                        mode=str(data.get("mode", "direct")),
                        stop_event=stop_ev,
                    ):
                        chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    stop_ev.set()
                return

            if path == "/v1/chat/completions":
                req_model = data.get("model")
                if req_model in runtime.catalog and req_model != runtime.active_model_id:
                    runtime.load_model(req_model)

                messages = data.get("messages", [])
                max_tok = int(data.get("max_tokens", 256))
                temp = float(data.get("temperature", 0.60))
                top_p = float(data.get("top_p", 0.9))
                min_p = float(data.get("min_p", 0.06))
                rep = float(data.get("repetition_penalty", 1.12))
                freq = float(data.get("frequency_penalty", 0.15))
                ngram = int(data.get("no_repeat_ngram_size", 4))
                stream = bool(data.get("stream", False))
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    stop_ev = threading.Event()
                    try:
                        for ev in runtime.stream_chat(
                            messages=messages,
                            max_new_tokens=max_tok,
                            temperature=temp,
                            top_p=top_p,
                            min_p=min_p,
                            repetition_penalty=rep,
                            frequency_penalty=freq,
                            no_repeat_ngram_size=ngram,
                            stop_event=stop_ev,
                        ):
                            if ev["type"] == "delta":
                                obj = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": runtime.active_model_id,
                                    "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                                }
                                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            elif ev["type"] == "done":
                                obj = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": runtime.active_model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                }
                                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        stop_ev.set()
                    return

                parts: List[str] = []
                stats: Dict[str, Any] = {}
                for ev in runtime.stream_chat(
                    messages=messages,
                    max_new_tokens=max_tok,
                    temperature=temp,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=rep,
                    frequency_penalty=freq,
                    no_repeat_ngram_size=ngram,
                ):
                    if ev["type"] == "delta":
                        parts.append(ev["text"])
                    elif ev["type"] == "done":
                        stats = ev
                self._send_json(
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": runtime.active_model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(parts).strip()},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": stats.get("prompt_tokens", 0),
                            "completion_tokens": stats.get("completion_tokens", 0),
                            "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                        },
                    }
                )
                return

            self._send_json({"error": "not_found"}, status=404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web Chat + OpenAI API server for CinLM")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--model", default="cinlm-1b-v5-r2-8k", help="Default model ID to load")
    parser.add_argument(
        "--tokenizer",
        default=str(REPO_ROOT / "data" / "cinlm_bpe_32k.json"),
        help="Path to cinlm_bpe_32k.json",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    args = parser.parse_args()

    tok_path = Path(args.tokenizer)
    if not tok_path.exists():
        hf_tok = REPO_ROOT / "artifacts" / "cinlm_1b_v5_act_dpo_hf" / "tokenizer.json"
        if hf_tok.exists():
            tok_path = hf_tok

    device = _pick_device(args.device)
    dtype = _pick_dtype(args.dtype, device)
    runtime = CinLMRuntime(
        catalog=DEFAULT_MODELS,
        default_model_id=args.model,
        tokenizer_path=tok_path,
        device=device,
        dtype=dtype,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[CinLM Server] Chat Web UI: http://{args.host}:{args.port}", flush=True)
    print(f"[CinLM Server] OpenAI API:  http://{args.host}:{args.port}/v1/chat/completions", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[CinLM Server] Shutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
