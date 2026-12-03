#!/usr/bin/env python3
"""Fixed 12-prompt Open-Domain PT-BR Conversational & Hardware Latency Benchmark for CinLM.

Evaluates SFT/RSI CinLM checkpoints deterministically (greedy, single-turn, zero cherry-picking)
across 6 everyday PT-BR conversational domains while measuring real consumer-hardware latency
(tok/s, ms/tok, peak RSS memory) on Apple Silicon MPS / CUDA / CPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import re
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from cinlm.config import CinLMConfig
from cinlm.data import format_chat_example
from cinlm.model import CinLM


@dataclass
class ChatPrompt:
    prompt_id: str
    category: str
    mode: str  # direct | think
    user: str
    expected_keywords: List[str]


OPEN_CHAT_SUITE: List[ChatPrompt] = [
    # 1. Identidade & saudacao
    ChatPrompt("id_1", "identidade", "direct", "Olá, quem é você?", ["cinlm"]),
    ChatPrompt("id_2", "identidade", "direct", "O que você sabe fazer?", ["português", "ajudar", "responder", "texto", "perguntas"]),
    # 2. Factual PT-BR
    ChatPrompt("fact_1", "factual", "direct", "Qual é a capital de Pernambuco?", ["recife"]),
    ChatPrompt("fact_2", "factual", "direct", "Qual é a capital da França?", ["paris"]),
    # 3. Explicacao conceitual
    ChatPrompt("exp_1", "explicacao", "direct", "Explique o que é fotossíntese em 3 frases simples.", ["luz", "plantas", "energia", "oxigênio", "sol"]),
    ChatPrompt("exp_2", "explicacao", "direct", "Qual é a diferença entre hardware e software?", ["físic", "program", "sistema", "componentes"]),
    # 4. Leitura / RAG grounded
    ChatPrompt(
        "rag_1",
        "rag",
        "direct",
        "Leia o texto e responda apenas com base nele.\n"
        "Texto: A empresa SolTech foi fundada em 2019 na cidade de Campinas por Mariana Alves e produz painéis solares residenciais.\n"
        "Pergunta: Em que ano e em qual cidade a SolTech foi fundada?",
        ["2019", "campinas"],
    ),
    ChatPrompt(
        "rag_2",
        "rag",
        "direct",
        "Leia o texto e responda apenas com base nele.\n"
        "Texto: O trem expresso sai da estação central às 07h30 e chega ao aeroporto às 08h15, com passagem custando R$ 28.\n"
        "Pergunta: Quanto custa a passagem e a que horas o trem chega ao aeroporto?",
        ["28", "08h15"],
    ),
    # 5. Raciocinio em modo pensar (<think>)
    ChatPrompt(
        "think_1",
        "raciocinio",
        "think",
        "Ana é mais alta que Bruno. Bruno é mais alto que Carla. Quem é a pessoa mais baixa?",
        ["carla"],
    ),
    ChatPrompt(
        "think_2",
        "raciocinio",
        "think",
        "Se hoje é quarta-feira, que dia da semana será daqui a 3 dias?",
        ["sábado"],
    ),
    # 6. Aritmetica simples & codigo
    ChatPrompt("mc_1", "aritmetica_codigo", "direct", "Quanto é 7 + 5?", ["12"]),
    ChatPrompt(
        "mc_2",
        "aritmetica_codigo",
        "direct",
        "Escreva uma função em Python chamada dobro(x) que retorna o dobro de x.",
        ["def dobro", "return"],
    ),
]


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


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _has_rep_loop(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    if len(words) >= 16:
        counts: Dict[tuple, int] = {}
        for i in range(len(words) - 3):
            ng = tuple(words[i : i + 4])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 3:
                return True
    return False


def _load_cinlm(ckpt_path: Path, device: torch.device, dtype: torch.dtype) -> CinLM:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    valid = set(CinLMConfig.__dataclass_fields__.keys())
    cfg_d = {k: v for k, v in dict(ckpt["config"]).items() if k in valid}
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_d and isinstance(cfg_d[k], list):
            cfg_d[k] = tuple(cfg_d[k])
    cfg_d["mtp_num_heads"] = 0
    cfg = CinLMConfig(**cfg_d)
    sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
    del ckpt

    model = CinLM(cfg).to(dtype=dtype)
    cast_sd = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    del sd
    if cfg.tie_word_embeddings and "lm_head.weight" not in cast_sd and "tok_emb.weight" in cast_sd:
        cast_sd["lm_head.weight"] = cast_sd["tok_emb.weight"]
    model.load_state_dict(cast_sd, strict=True)
    del cast_sd
    gc.collect()
    return model.to(device=device).eval()


def eval_checkpoint(
    label: str,
    ckpt_path: Path,
    tok: Any,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    im_end = tok.token_to_id("<|im_end|>")
    t_load0 = time.perf_counter()
    model = _load_cinlm(ckpt_path, device, dtype)
    _sync(device)
    load_sec = time.perf_counter() - t_load0

    # 1 warmup forward so MPS/CUDA shaders are compiled before timing
    w_x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
    with torch.no_grad():
        _ = model.generate(w_x, max_new_tokens=4, temperature=0.0)
    _sync(device)

    records = []
    total_gen_toks = 0
    total_gen_sec = 0.0
    kw_hits = 0
    rep_loops = 0
    refusals = 0
    para_starts = 0
    think_used = 0
    think_prompts = 0

    for item in OPEN_CHAT_SUITE:
        prompt = format_chat_example([{"role": "user", "content": item.user}], mode=item.mode) + "<|im_start|><|assistant|>\n"
        ids = tok.encode(prompt).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)

        _sync(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                repetition_penalty=1.18,
                eos_token_id=im_end,
            )
        _sync(device)
        dt = time.perf_counter() - t0

        gen_ids = out[0, len(ids) :].tolist()
        if im_end in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(im_end)]
        reply = tok.decode(gen_ids).strip()
        n_tok = max(1, len(gen_ids))
        total_gen_toks += n_tok
        total_gen_sec += dt

        low = reply.lower()
        final_low = low.split("</think>", 1)[1].strip() if "</think>" in low else low
        if item.category in ("rag", "aritmetica_codigo"):
            hit = all(k in final_low for k in item.expected_keywords)
        elif item.category in ("identidade", "factual", "raciocinio"):
            hit = any(k in final_low for k in item.expected_keywords)
        else:
            hit = sum(1 for k in item.expected_keywords if k in final_low) >= 2

        is_rep = _has_rep_loop(reply)
        is_refusal = ("como uma ia" in low) or ("não tenho acesso" in low)
        is_para = reply.startswith("Para ")
        has_think = "<think>" in reply and "</think>" in reply

        if hit:
            kw_hits += 1
        if is_rep:
            rep_loops += 1
        if is_refusal:
            refusals += 1
        if is_para and item.mode == "direct":
            para_starts += 1
        if item.mode == "think":
            think_prompts += 1
            if has_think:
                think_used += 1

        records.append(
            {
                "id": item.prompt_id,
                "category": item.category,
                "mode": item.mode,
                "user": item.user,
                "reply": reply,
                "n_tokens": n_tok,
                "gen_sec": round(dt, 3),
                "tok_per_sec": round(n_tok / max(dt, 1e-6), 2),
                "kw_hit": hit,
                "rep_loop": is_rep,
                "boilerplate_refusal": is_refusal,
                "starts_with_Para": is_para,
                "has_think_block": has_think,
            }
        )

    # macOS ru_maxrss is in bytes; Linux is in KiB; Windows fallback via psutil
    if resource is not None:
        rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_gb = rss_raw / (1024 ** 3) if platform.system() == "Darwin" else rss_raw / (1024 ** 2)
    else:
        import psutil

        peak_rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    mean_tps = total_gen_toks / max(total_gen_sec, 1e-6)
    return {
        "label": label,
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "dtype": str(dtype),
        "load_sec": round(load_sec, 2),
        "n_prompts": len(OPEN_CHAT_SUITE),
        "kw_hits": kw_hits,
        "kw_hit_rate": round(kw_hits / len(OPEN_CHAT_SUITE), 4),
        "rep_loops": rep_loops,
        "boilerplate_refusals": refusals,
        "direct_starts_with_Para": para_starts,
        "think_tag_rate": f"{think_used}/{think_prompts}",
        "total_gen_tokens": total_gen_toks,
        "total_gen_sec": round(total_gen_sec, 2),
        "mean_tok_per_sec": round(mean_tps, 2),
        "mean_ms_per_tok": round(1000.0 / max(mean_tps, 1e-6), 1),
        "peak_rss_gb": round(peak_rss_gb, 2),
        "samples": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="12-prompt Open-Domain PT-BR Chat & Consumer Hardware Benchmark")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--checkpoint", action="append", required=True, help="label=/path/to/ckpt.pt (repeatable)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    device = _pick_device(args.device)
    dtype = _pick_dtype(args.dtype, device)
    tok = Tokenizer.from_file(args.tokenizer)

    results = []
    for spec in args.checkpoint:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        print(f"\n[Chat Bench] Evaluating {label} on {device} ({dtype}) ...", flush=True)
        res = eval_checkpoint(label, Path(path).expanduser(), tok, device, dtype, max_new_tokens=args.max_new_tokens)
        results.append(res)
        print(
            f"  {label}: hits={res['kw_hits']}/{res['n_prompts']} ({res['kw_hit_rate']*100:.1f}%) | "
            f"rep={res['rep_loops']} | refusals={res['boilerplate_refusals']} | "
            f"Para_start={res['direct_starts_with_Para']}/10 | think={res['think_tag_rate']} | "
            f"speed={res['mean_tok_per_sec']:.1f} tok/s ({res['mean_ms_per_tok']:.1f} ms/tok) | "
            f"peak_RSS={res['peak_rss_gb']:.2f} GB",
            flush=True,
        )

    print("\n=== Verbatim Samples ===")
    for r in results:
        print(f"\n--- {r['label']} ---")
        for s in r["samples"]:
            flag = "OK" if s["kw_hit"] else "MISS"
            print(f"[{s['id']}|{s['mode']}|{flag}|{s['tok_per_sec']} tok/s] U: {s['user']}")
            print(f"  A: {s['reply']}\n")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report to: {args.out}")


if __name__ == "__main__":
    main()
