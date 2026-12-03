#!/usr/bin/env python3
"""Memory-safe BF16 LoRA / Selective-Expert / Router-Only Trainer for CinLM (V2, V5, V6).

Designed for 12 GB VRAM consumer GPUs (RTX 5070 Ti, < 6 GB peak VRAM):
  - `V2` (`--mode broad`): LoRA r=16 on Attention (q/k/v/o) + Shared Expert + Engram (w_k/w_v).
    Keeps routed experts plain nn.Linear so Blackwell `torch._grouped_mm` stays active!
  - `V5` (`--mode expert_selective`): Probes routing frequencies on conversational PT-BR data,
    selects top-K most active routed experts per layer, and applies LoRA ONLY to those experts.
  - `V6` (`--mode router_only`): Unfreezes ONLY the 20 MoE routers (245K params = 0.024% of 1B).

Merges LoRA cleanly into a standard slim BF16 CinLM checkpoint, records exact ||delta_W||_F
relative to the base checkpoint, and saves reproducible training telemetry.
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
from typing import Any, Dict, List, Optional, Tuple

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import (  # noqa: E402
    free_gpu_memory,
    get_git_commit,
    load_cinlm_checkpoint,
    maybe_unload_lmstudio,
    pick_device,
    pick_dtype,
    sync_device,
)
from cinlm.data import encode_sft_conversation  # noqa: E402
from cinlm.lora import (  # noqa: E402
    apply_cinlm_tuning_mode,
    compute_checkpoint_frobenius_diff,
    merge_lora_inplace,
)
from cinlm.model import CinLM  # noqa: E402
from cinlm.moe import SparseReLU2MoE  # noqa: E402

DEFAULT_SYSTEM = "Você é o CinLM, um assistente útil, claro e direto em português do Brasil."


def prepare_encoded_examples(
    dataset_path: Path,
    tok: Any,
    max_seq_len: int,
) -> List[Tuple[List[int], List[int]]]:
    encode_fn = lambda s: tok.encode(s).ids
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    encoded: List[Tuple[List[int], List[int]]] = []
    for r in rows:
        mode = r.get("mode", "direct")
        directive = "Modo: pensar." if mode == "think" else "Modo: direto."
        base_sys = (r.get("system_prompt") or DEFAULT_SYSTEM).strip()
        sys_prompt = base_sys if "Modo:" in base_sys else f"{base_sys} {directive}"
        ids, labels = encode_sft_conversation(
            r["messages"],
            encode_fn=encode_fn,
            max_seq_len=max_seq_len,
            system_prompt=sys_prompt,
        )
        # Require at least 4 supervised assistant tokens
        if len(ids) >= 8 and sum(1 for y in labels[1:] if y != -100) >= 4:
            encoded.append((ids, labels))
    return encoded


@torch.no_grad()
def probe_top_conversational_experts(
    model: CinLM,
    encoded_examples: List[Tuple[List[int], List[int]]],
    device: torch.device,
    *,
    top_k_experts: int = 4,
    n_probe: int = 64,
) -> Dict[int, List[int]]:
    """Measure per-layer routed expert activation frequency on assistant tokens and pick top-K."""
    model.eval()
    n_layers = model.config.n_layers
    n_exp = model.config.n_routed_experts
    counts_by_layer = [torch.zeros(n_exp, dtype=torch.float64) for _ in range(n_layers)]

    for ids, labels in encoded_examples[:n_probe]:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(x, capture_telemetry=True)
        asst_mask = torch.tensor([y != -100 for y in labels], dtype=torch.bool, device=device)
        for l_idx, l_tel in enumerate(out["telemetry"]["layers"]):
            moe_tel = l_tel.get("moe_telemetry")
            if moe_tel is None:
                continue
            topk = moe_tel["topk_experts"][0]  # (T, K)
            sel = topk[asst_mask].reshape(-1)
            if sel.numel() > 0:
                c = torch.bincount(sel, minlength=n_exp).double().cpu()
                counts_by_layer[l_idx] += c

    selected: Dict[int, List[int]] = {}
    for l_idx in range(n_layers):
        vals, idx = torch.topk(counts_by_layer[l_idx], k=min(top_k_experts, n_exp))
        selected[l_idx] = [int(i) for i in idx.tolist()]
    return selected


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


def save_slim_bf16_checkpoint(
    model: CinLM,
    out_path: Path,
    *,
    step: int,
    tokens_seen: int,
    extra_meta: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slim_sd = {
        k: (v.detach().to(device="cpu", dtype=torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
        if not k.startswith("mtp_")
    }
    cfg_dict = asdict(model.config)
    cfg_dict["mtp_num_heads"] = 0
    payload = {
        "config": cfg_dict,
        "model": slim_sd,
        "step": step,
        "tokens_seen": tokens_seen,
        "training_meta": extra_meta,
    }
    torch.save(payload, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CinLM V2 (Broad LoRA), V5 (Expert LoRA), or V6 (Router-only)")
    parser.add_argument("--init-from", required=True, help="Base V0 checkpoint (CinLM-1B-SFT)")
    parser.add_argument("--tokenizer", required=True, help="Path to cinlm_bpe_32k.json")
    parser.add_argument("--train-file", required=True, help="Path to data/conv_ptbr_train.jsonl")
    parser.add_argument("--out-ckpt", required=True, help="Output path for merged slim BF16 checkpoint (.pt)")
    parser.add_argument("--mode", default="broad", choices=["broad", "expert_selective", "router_only"])
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--top-experts", type=int, default=4, help="For mode=expert_selective: top-K experts/layer")

    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = pick_device(args.device)
    dtype = pick_dtype("bf16" if device.type == "cuda" else "auto", device)
    if device.type == "cuda":
        maybe_unload_lmstudio()

    tok = Tokenizer.from_file(args.tokenizer)
    print(f"[TrainLoRA] Encoding dataset {args.train_file} (seq_len={args.seq_len}) ...", flush=True)
    examples = prepare_encoded_examples(Path(args.train_file), tok, max_seq_len=args.seq_len)
    print(f"[TrainLoRA] Loaded {len(examples)} valid conversational examples.", flush=True)
    if not examples:
        raise SystemExit("No valid training examples found!")

    print(f"[TrainLoRA] Loading base checkpoint {args.init_from} on {device} ({dtype}) ...", flush=True)
    model, base_meta = load_cinlm_checkpoint(Path(args.init_from), device, dtype)

    selected_experts: Optional[Dict[int, List[int]]] = None
    if args.mode == "expert_selective":
        print(f"[TrainLoRA] Probing top-{args.top_experts} conversational experts per layer ...", flush=True)
        selected_experts = probe_top_conversational_experts(
            model, examples, device, top_k_experts=args.top_experts, n_probe=min(64, len(examples))
        )
        print(f"  Layer 0 top experts: {selected_experts[0]} | Layer 10: {selected_experts[min(10, len(selected_experts)-1)]}", flush=True)

    tune_stats = apply_cinlm_tuning_mode(
        model,
        args.mode,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.lora_dropout,
        selected_experts_by_layer=selected_experts,
    )
    print(
        f"[TrainLoRA] Mode={args.mode} | adapted_modules={tune_stats['n_adapted_modules']} | "
        f"trainable={tune_stats['trainable_params']:,} / {tune_stats['total_params']:,} "
        f"({100.0 * tune_stats['trainable_params'] / max(1, tune_stats['total_params']):.3f}%)",
        flush=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    total_micro = len(examples) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    rng = random.Random(args.seed)
    opt_step = 0
    tokens_seen = 0
    supervised_tokens_seen = 0
    loss_history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0
    accum_count = 0

    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for micro_i, idx in enumerate(order):
            ids, lbls = examples[idx]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([lbls], dtype=torch.long, device=device)
            tokens_seen += len(ids)
            supervised_tokens_seen += sum(1 for v in lbls[1:] if v != -100)

            out = model(x, labels=y)
            loss = out["loss"]
            if loss is None or not torch.isfinite(loss):
                continue

            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item())
            accum_count += 1

            is_last_micro = (epoch == args.epochs - 1) and (micro_i == len(order) - 1)
            if accum_count == args.grad_accum or is_last_micro:
                cur_lr = cosine_lr(opt_step, total_opt_steps, args.lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                mean_loss = accum_loss / max(1, accum_count)
                accum_loss = 0.0
                accum_count = 0

                if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
                    elapsed = time.perf_counter() - t0
                    vram_gb = (
                        round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                        if device.type == "cuda"
                        else 0.0
                    )
                    rec = {
                        "step": opt_step,
                        "epoch": round(epoch + (micro_i + 1) / len(order), 2),
                        "loss": round(mean_loss, 4),
                        "lr": round(cur_lr, 7),
                        "grad_norm": round(grad_norm, 3),
                        "tokens_seen": tokens_seen,
                        "elapsed_sec": round(elapsed, 1),
                        "peak_vram_gb": vram_gb,
                    }
                    loss_history.append(rec)
                    print(
                        f"  step {opt_step:4d}/{total_opt_steps} | ep={rec['epoch']:.2f} | "
                        f"loss={rec['loss']:.4f} | lr={cur_lr:.2e} | gnorm={rec['grad_norm']:.2f} | "
                        f"vram={vram_gb:.2f}GB | {elapsed:.1f}s",
                        flush=True,
                    )

    sync_device(device)
    total_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    # Merge LoRA adapters cleanly back into plain nn.Linear modules
    model.eval()
    if args.mode in ("broad", "expert_selective"):
        delta_w_fro = merge_lora_inplace(model)
    else:
        delta_w_fro = compute_checkpoint_frobenius_diff(model, args.init_from)

    train_meta = {
        "mode": args.mode,
        "init_from": args.init_from,
        "train_file": args.train_file,
        "n_examples": len(examples),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "rank": args.rank if args.mode != "router_only" else 0,
        "alpha": args.alpha if args.mode != "router_only" else 0.0,
        "seed": args.seed,
        "trainable_params": tune_stats["trainable_params"],
        "tokens_seen": tokens_seen,
        "supervised_tokens": supervised_tokens_seen,
        "delta_W_frobenius": round(delta_w_fro, 5),
        "train_sec": total_sec,
        "peak_vram_gb": peak_vram_gb,
        "selected_experts_by_layer": selected_experts,
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    out_ckpt = Path(args.out_ckpt)
    save_slim_bf16_checkpoint(
        model,
        out_ckpt,
        step=base_meta.get("step", 0) + opt_step,
        tokens_seen=base_meta.get("tokens_seen", 0) + tokens_seen,
        extra_meta=train_meta,
    )

    log_path = out_ckpt.with_suffix(".train_log.json")
    log_path.write_text(
        json.dumps({"meta": train_meta, "history": loss_history}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\n[TrainLoRA Done] Saved {out_ckpt} | ||delta_W||_F={delta_w_fro:.4f} | "
        f"peak_vram={peak_vram_gb:.2f} GB | time={total_sec:.1f}s",
        flush=True,
    )

    del model, optimizer
    gc.collect()
    free_gpu_memory(device)


if __name__ == "__main__":
    main()
