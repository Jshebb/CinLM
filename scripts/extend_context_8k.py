#!/usr/bin/env python3
"""Phase 4a — Context Extension 2,048 -> 8,192 via YaRN (theta=500,000) + Global-Layer LoRA.

Upgrades a 2K CinLM-1B checkpoint (e.g., V5_ACT_DPO) to 8,192 context length by:
  1. Enabling YaRN NTK-by-parts RoPE (`rope_theta=500000`, `rope_scaling_factor=4.0`, `orig=2048`).
  2. Freezing all 15 SWA layers, Engram tables, and all 16 routed experts — training LoRA `r=16`
     ONLY on the 5 Global Attention layers (`L3, L7, L11, L15, L19`, ~716K params = 0.071% of 1B).
  3. Measuring BEFORE vs AFTER across:
     - Counterfactual long-context associative recall at distances [512, 1280, 2048, 3072, 4096, 6144, 7168]
       (up to 28x the 256-token SWA window and 3.5x the original 2,048 context limit!)
     - Zero-truncation Wikipedia PT-BR BPB at W=2048 (forgetting check) and W=8192 (long-context gain).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import (  # noqa: E402
    compute_bpb_on_loaded_model,
    free_gpu_memory,
    get_git_commit,
    maybe_unload_lmstudio,
    pick_device,
    pick_dtype,
    sync_device,
)
from train_lora import cosine_lr, save_slim_bf16_checkpoint  # noqa: E402
from cinlm.config import CinLMConfig  # noqa: E402
from cinlm.lora import apply_cinlm_tuning_mode, merge_lora_inplace  # noqa: E402
from cinlm.model import CinLM  # noqa: E402

DISTRACTOR_SENTENCES: List[str] = [
    "Durante o século passado, diversas transformações econômicas moldaram o desenvolvimento urbano nas regiões brasileiras.",
    "Os estudos sobre biodiversidade mostram que florestas tropicais abrigam milhares de espécies vegetais ainda pouco catalogadas.",
    "Na física clássica, o movimento dos corpos pode ser descrito com precisão por equações diferenciais bem estabelecidas.",
    "A culinária regional brasileira combina ingredientes indígenas, africanos e europeus em preparos muito variados.",
    "Pesquisadores de astronomia utilizam telescópios espaciais modernos para observar galáxias distantes no universo.",
    "A música popular evoluiu ao longo das décadas incorporando novos ritmos, instrumentos acústicos e harmonias complexas.",
    "Projetos de mobilidade sustentável priorizam corredores de transporte coletivo, ciclovias integradas e calçadas acessíveis.",
    "Na agricultura de precisão, sensores climáticos e imagens de satélite auxiliam no uso racional de recursos hídricos.",
]

# Held-out evaluation key/value/counterfactual triples (strictly disjoint from training triples!)
EVAL_RECALL_PAIRS: List[Tuple[str, str, str]] = [
    ("Alfa", "azul", "verde"),
    ("Beta", "ouro", "prata"),
    ("Gama", "norte", "sul"),
    ("Delta", "fogo", "gelo"),
    ("Épsilon", "vento", "pedra"),
    ("Zeta", "lua", "sol"),
]

# Training key/value pool (100% disjoint from EVAL_RECALL_PAIRS)
TRAIN_KEYS: List[str] = [
    "Torre", "Porto", "Campo", "Serra", "Lagoa", "Ponte", "Bosque", "Vale",
    "Farol", "Ilha", "Praça", "Forte", "Atlas", "Vértice", "Prisma", "Núcleo",
]
TRAIN_VALS: List[str] = [
    "cobre", "ferro", "vidro", "barro", "madeira", "papel", "seda", "linho",
    "branco", "preto", "roxo", "cinza", "leste", "oeste", "chuva", "neve",
]


def load_cinlm_as_8k(
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    *,
    target_max_len: int = 8192,
    rope_theta: float = 500000.0,
) -> Tuple[CinLM, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    valid = set(CinLMConfig.__dataclass_fields__.keys())
    cfg_d = {k: v for k, v in dict(ckpt["config"]).items() if k in valid}
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_d and isinstance(cfg_d[k], list):
            cfg_d[k] = tuple(cfg_d[k])
    orig_len = int(cfg_d.get("max_seq_len", 2048))
    cfg_d["mtp_num_heads"] = 0
    cfg_d["max_seq_len"] = target_max_len
    cfg_d["rope_theta"] = rope_theta
    cfg_d["rope_orig_max_seq_len"] = orig_len
    cfg_d["rope_scaling_factor"] = float(target_max_len) / float(orig_len)
    cfg = CinLMConfig(**cfg_d)

    sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
    meta = {"step": int(ckpt.get("step", 0)), "tokens_seen": int(ckpt.get("tokens_seen", 0))}
    del ckpt

    model = CinLM(cfg).to(dtype=dtype)
    cast_sd = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    del sd
    if cfg.tie_word_embeddings and "lm_head.weight" not in cast_sd and "tok_emb.weight" in cast_sd:
        cast_sd["lm_head.weight"] = cast_sd["tok_emb.weight"]
    model.load_state_dict(cast_sd, strict=True)
    del cast_sd
    free_gpu_memory(device)
    return model.to(device=device).eval(), meta


@torch.no_grad()
def eval_long_associative_recall(
    model: CinLM,
    tok: Any,
    device: torch.device,
    distances: Sequence[int] = (512, 1280, 2048, 3072, 4096, 6144, 7168),
) -> List[Dict[str, Any]]:
    """Counterfactual key-value recall benchmark spanning 512..7,168 tokens."""
    model.eval()
    max_len = model.config.max_seq_len
    summary: List[Dict[str, Any]] = []

    for dist in distances:
        if dist + 128 >= max_len:
            continue
        hits = 0
        swap_flips = 0
        margins: List[float] = []
        total = 0

        for idx, (key, val_a, val_b) in enumerate(EVAL_RECALL_PAIRS):
            tid_a = tok.encode(f" {val_a}").ids[0]
            tid_b = tok.encode(f" {val_b}").ids[0]
            if tid_a == tid_b:
                continue

            fact_a = f"Registro secreto: o código do projeto {key} é {val_a}.\n"
            fact_b = f"Registro secreto: o código do projeto {key} é {val_b}.\n"
            query = f"\nPortanto, o código do projeto {key} é"

            # Build exact distractor filler of ~`dist` tokens
            filler_ids: List[int] = []
            s_i = idx
            while len(filler_ids) < dist:
                sent = DISTRACTOR_SENTENCES[s_i % len(DISTRACTOR_SENTENCES)] + " "
                filler_ids.extend(tok.encode(sent).ids)
                s_i += 1
            filler_ids = filler_ids[:dist]

            ids_a = tok.encode(fact_a).ids + filler_ids + tok.encode(query).ids
            ids_b = tok.encode(fact_b).ids + filler_ids + tok.encode(query).ids
            if len(ids_a) >= max_len or len(ids_b) >= max_len:
                continue

            la = model(torch.tensor([ids_a], dtype=torch.long, device=device))["logits"][0, -1].float()
            lb = model(torch.tensor([ids_b], dtype=torch.long, device=device))["logits"][0, -1].float()

            margin_a = float((la[tid_a] - la[tid_b]).item())
            margin_b = float((lb[tid_b] - lb[tid_a]).item())
            total += 1
            margins.append(0.5 * (margin_a + margin_b))
            if margin_a > 0.0:
                hits += 1
            if margin_a > 0.0 and margin_b > 0.0:
                swap_flips += 1

        summary.append(
            {
                "distance_tokens": dist,
                "n_pairs": total,
                "acc": round(hits / max(1, total), 4),
                "counterfactual_both_acc": round(swap_flips / max(1, total), 4),
                "mean_logit_margin": round(sum(margins) / max(1, len(margins)), 3),
            }
        )
    return summary


def build_long_training_pool(
    tok: Any,
    *,
    n_doc_chunks: int = 240,
    n_needle_seqs: int = 120,
    chunk_lens: Tuple[int, ...] = (4096, 5120),
    seed: int = 2026,
) -> List[Tuple[List[int], List[int]]]:
    """Build mixed long-context training sequences: 67% long PT-BR text + 33% long-range needle retrieval."""
    from datasets import load_dataset

    rng = random.Random(seed)
    eos_id = tok.token_to_id("<|eos|>") or 2
    pool: List[Tuple[List[int], List[int]]] = []

    print(f"[8K Data] Streaming {n_doc_chunks} long PT-BR Wikipedia/GigaVerbo chunks ({chunk_lens} tok) ...", flush=True)
    # Skip first 500 articles so 0% overlap with val_wiki_ptbr_local.jsonl (articles 0..6)
    ds = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)
    buf: List[int] = []
    seen = 0
    for row in ds:
        seen += 1
        if seen <= 500:
            continue
        txt = str(row.get("text") or "").strip()
        if len(txt) < 1200:
            continue
        ids = tok.encode(txt).ids
        ids.append(eos_id)
        buf.extend(ids)
        target_len = chunk_lens[len(pool) % len(chunk_lens)]
        while len(buf) >= target_len and len(pool) < n_doc_chunks:
            chunk = buf[:target_len]
            buf = buf[target_len:]
            pool.append((chunk, list(chunk)))
            target_len = chunk_lens[len(pool) % len(chunk_lens)]
        if len(pool) >= n_doc_chunks:
            break

    print(f"[8K Data] Built {len(pool)} long PT-BR doc chunks; synthesizing {n_needle_seqs} long-range needle seqs ...", flush=True)
    for i in range(n_needle_seqs):
        # Pack 3 disjoint key-value facts early in the sequence, fill 2200..4600 tokens, query all 3 at the end
        k_sample = rng.sample(TRAIN_KEYS, 3)
        v_sample = rng.sample(TRAIN_VALS, 3)
        dist = rng.randint(2200, 4600)

        header = "".join(f"Nota interna: o código do setor {k} é {v}.\n" for k, v in zip(k_sample, v_sample))
        filler: List[int] = []
        s_i = i * 3
        while len(filler) < dist:
            filler.extend(tok.encode(DISTRACTOR_SENTENCES[s_i % len(DISTRACTOR_SENTENCES)] + " ").ids)
            s_i += 1
        filler = filler[:dist]

        # Supervise ONLY the retrieved value tokens + short concluding text (avoid memorizing distractors!)
        ids = tok.encode(header).ids + filler
        lbls = [-100] * len(ids)
        rng.shuffle(k_sample)
        kv = dict(zip(k_sample, v_sample))
        for k, v in kv.items():
            q_ids = tok.encode(f"\nLogo, o código do setor {k} é").ids
            a_ids = tok.encode(f" {v}.").ids
            ids.extend(q_ids)
            lbls.extend([-100] * len(q_ids))
            ids.extend(a_ids)
            lbls.extend(a_ids)
        pool.append((ids[:5120], lbls[:5120]))

    rng.shuffle(pool)
    print(f"[8K Data] Total long-context training sequences ready: {len(pool)}", flush=True)
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4a: Extend CinLM 2048 -> 8192 via YaRN + Global-Layer LoRA")
    parser.add_argument("--init-from", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--val-bpb-file", default="data/val_wiki_ptbr_local.jsonl")
    parser.add_argument("--out-ckpt", default="checkpoints/v5_act_dpo_8k.pt")
    parser.add_argument("--out-report", default="eval_outputs/phase4_context_8k_report.json")
    parser.add_argument("--target-len", type=int, default=8192)
    parser.add_argument("--rope-theta", type=float, default=500000.0)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--n-doc-chunks", type=int, default=200)
    parser.add_argument("--n-needle-seqs", type=int, default=120)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = pick_device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype("bf16" if device.type == "cuda" else "auto", device)
    if device.type == "cuda":
        maybe_unload_lmstudio()

    tok = Tokenizer.from_file(args.tokenizer)
    val_bpb_path = Path(args.val_bpb_file)

    print(f"[8K Ext] Loading {args.init_from} with YaRN (max_len={args.target_len}, theta={args.rope_theta}) ...", flush=True)
    model, base_meta = load_cinlm_as_8k(
        Path(args.init_from), device, dtype, target_max_len=args.target_len, rope_theta=args.rope_theta
    )

    # 1. BEFORE training (Zero-Shot YaRN baseline)
    print("\n[8K Ext] Evaluating ZERO-SHOT YaRN (BEFORE global-layer LoRA) ...", flush=True)
    recall_before = eval_long_associative_recall(model, tok, device)
    bpb_2k_before = compute_bpb_on_loaded_model(model, tok, val_bpb_path, device, max_len=2048, stride=1024)
    bpb_8k_before = compute_bpb_on_loaded_model(model, tok, val_bpb_path, device, max_len=8192, stride=4096)
    print(f"  BEFORE BPB: W=2048 -> {bpb_2k_before['bits_per_byte']:.4f} | W=8192 -> {bpb_8k_before['bits_per_byte']:.4f}", flush=True)
    for r in recall_before:
        print(
            f"  BEFORE Recall @{r['distance_tokens']:4d}: acc={r['acc']*100:5.1f}% | "
            f"cf_both={r['counterfactual_both_acc']*100:5.1f}% | margin={r['mean_logit_margin']:+.2f}",
            flush=True,
        )

    # 2. Build long-context training pool (4K-5K PT-BR docs + long-range needles)
    pool = build_long_training_pool(
        tok, n_doc_chunks=args.n_doc_chunks, n_needle_seqs=args.n_needle_seqs, seed=args.seed
    )

    # 3. Attach LoRA ONLY to the 5 Global Layers (L3, 7, 11, 15, 19) + enable gradient checkpointing
    tune_stats = apply_cinlm_tuning_mode(model, "global_attn_only", rank=args.rank, alpha=args.alpha, dropout=0.05)
    model.gradient_checkpointing = True
    print(
        f"\n[8K Ext] Training global_attn_only LoRA r={args.rank} | modules={tune_stats['n_adapted_modules']} | "
        f"trainable={tune_stats['trainable_params']:,} ({100.0*tune_stats['trainable_params']/tune_stats['total_params']:.3f}%)",
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_opt_steps = max(1, math.ceil(len(pool) / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.1))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_cnt = 0
    accum_loss = 0.0
    tokens_seen = 0
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, (ids, lbls) in enumerate(pool):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor([lbls], dtype=torch.long, device=device)
        tokens_seen += len(ids)
        loss = model(x, labels=y)["loss"]
        if loss is None or not torch.isfinite(loss):
            continue
        (loss / args.grad_accum).backward()
        accum_loss += float(loss.item())
        accum_cnt += 1

        if accum_cnt == args.grad_accum or idx == len(pool) - 1:
            cur_lr = cosine_lr(opt_step, total_opt_steps, args.lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            mean_loss = accum_loss / max(1, accum_cnt)
            accum_loss = 0.0
            accum_cnt = 0
            if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
                elapsed = round(time.perf_counter() - t0, 1)
                rec = {
                    "step": opt_step,
                    "loss": round(mean_loss, 4),
                    "lr": round(cur_lr, 7),
                    "gnorm": round(gnorm, 3),
                    "tokens_seen": tokens_seen,
                    "peak_vram_gb": vram,
                    "elapsed_sec": elapsed,
                }
                history.append(rec)
                print(
                    f"  step {opt_step:3d}/{total_opt_steps} | loss={rec['loss']:.4f} | "
                    f"gnorm={rec['gnorm']:.2f} | toks={tokens_seen:,} | vram={vram:.2f}GB | {elapsed:.1f}s",
                    flush=True,
                )

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    # 4. Merge LoRA cleanly & save 8K checkpoint
    model.gradient_checkpointing = False
    model.eval()
    delta_fro = merge_lora_inplace(model)
    free_gpu_memory(device)

    # 5. AFTER training evaluation
    print("\n[8K Ext] Evaluating AFTER Global-Layer LoRA 8K Extension ...", flush=True)
    recall_after = eval_long_associative_recall(model, tok, device)
    bpb_2k_after = compute_bpb_on_loaded_model(model, tok, val_bpb_path, device, max_len=2048, stride=1024)
    bpb_8k_after = compute_bpb_on_loaded_model(model, tok, val_bpb_path, device, max_len=8192, stride=4096)
    print(f"  AFTER  BPB: W=2048 -> {bpb_2k_after['bits_per_byte']:.4f} | W=8192 -> {bpb_8k_after['bits_per_byte']:.4f}", flush=True)
    for r in recall_after:
        print(
            f"  AFTER  Recall @{r['distance_tokens']:4d}: acc={r['acc']*100:5.1f}% | "
            f"cf_both={r['counterfactual_both_acc']*100:5.1f}% | margin={r['mean_logit_margin']:+.2f}",
            flush=True,
        )

    extra_meta = {
        "stage": "context_extension_8k_yarn_global_lora",
        "init_from": args.init_from,
        "target_max_len": args.target_len,
        "rope_theta": args.rope_theta,
        "rope_scaling_factor": model.config.rope_scaling_factor,
        "trainable_params": tune_stats["trainable_params"],
        "delta_W_frobenius": round(delta_fro, 5),
        "tokens_seen": tokens_seen,
        "train_sec": train_sec,
        "peak_vram_gb": peak_vram,
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_slim_bf16_checkpoint(
        model,
        Path(args.out_ckpt),
        step=base_meta["step"] + opt_step,
        tokens_seen=base_meta["tokens_seen"] + tokens_seen,
        extra_meta=extra_meta,
    )

    report = {
        "meta": extra_meta,
        "before": {
            "bpb_2k": bpb_2k_before,
            "bpb_8k": bpb_8k_before,
            "associative_recall": recall_before,
        },
        "after": {
            "bpb_2k": bpb_2k_after,
            "bpb_8k": bpb_8k_after,
            "associative_recall": recall_after,
        },
        "history": history,
    }
    out_rep = Path(args.out_report)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[8K Ext Done] Saved {args.out_ckpt} & {out_rep} | ||delta_W||_F={delta_fro:.4f} | peak_vram={peak_vram:.2f}GB", flush=True)

    del model, optimizer
    gc.collect()
    free_gpu_memory(device)


if __name__ == "__main__":
    main()
