#!/usr/bin/env python3
"""Fixed held-out PT-BR validation builder and tokenizer-independent BPB benchmark.

Two modes:
1. Build a fixed, reproducible held-out PT-BR validation file (~200 KB UTF-8 JSONL) from
   Polygl0t/gigaverbo-v2 (edu_high) using a disjoint seed far from training:
     python scripts/benchmark_bpb.py --build-val val_ptbr_200kb.jsonl --target-bytes 200000

2. Benchmark CinLM checkpoints (including Looped Core at R=1,2,...) and optional Hugging Face
   baselines (e.g. HuggingFaceTB/SmolLM2-135M, google/gemma-3-270m) on the EXACT SAME UTF-8
   validation bytes using tokenizer-independent Bits-Per-Byte (BPB):
     python scripts/benchmark_bpb.py \
       --val-file val_ptbr_200kb.jsonl \
       --cinlm-tokenizer cinlm_bpe_32k.json \
       --cinlm CinLM-v1-Base=/path/to/ckpt_step_10000.pt \
       --hf-model HuggingFaceTB/SmolLM2-135M \
       --out bpb_leaderboard.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from cinlm.config import CinLMConfig
from cinlm.model import CinLM


def build_heldout_ptbr_val(
    out_path: str | Path,
    target_bytes: int = 200_000,
    seed: int = 99_999,
    skip_docs: int = 25_000,
    min_chars: int = 300,
    max_chars: int = 4000,
) -> Dict[str, Any]:
    """Stream disjoint PT-BR documents from Polygl0t/gigaverbo-v2 into a fixed UTF-8 JSONL."""
    from datasets import load_dataset

    ds = load_dataset("Polygl0t/gigaverbo-v2", "edu_high", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)

    docs: List[str] = []
    total_bytes = 0
    seen = 0

    for row in ds:
        seen += 1
        if seen <= skip_docs:
            continue
        text = str(row.get("text") or "").strip()
        if not (min_chars <= len(text) <= max_chars):
            continue
        b = len(text.encode("utf-8"))
        docs.append(text)
        total_bytes += b
        if total_bytes >= target_bytes:
            break

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for idx, text in enumerate(docs):
            f.write(json.dumps({"id": idx, "text": text}, ensure_ascii=False) + "\n")

    info = {
        "out_path": str(out),
        "n_docs": len(docs),
        "total_utf8_bytes": total_bytes,
        "seed": seed,
        "skip_docs": skip_docs,
    }
    print(f"[BPB Val] Built fixed held-out PT-BR val set: {json.dumps(info, ensure_ascii=False)}")
    return info


def load_val_texts(val_path: str | Path) -> List[str]:
    lines = Path(val_path).read_text(encoding="utf-8").splitlines()
    texts: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                t = str(json.loads(s).get("text", "")).strip()
                if t:
                    texts.append(t)
                continue
            except Exception:
                pass
        texts.append(s)
    return texts


def _load_cinlm(ckpt_path: str, device: torch.device) -> Tuple[CinLM, Dict[str, Any]]:
    import gc

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    valid_fields = set(CinLMConfig.__dataclass_fields__.keys())
    cfg_dict = {k: v for k, v in dict(ckpt["config"]).items() if k in valid_fields}
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_dict and isinstance(cfg_dict[k], list):
            cfg_dict[k] = tuple(cfg_dict[k])
    cfg_dict["mtp_num_heads"] = 0
    cfg = CinLMConfig(**cfg_dict)

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
    step = int(ckpt.get("step", 0)) + 1
    tokens_seen = int(ckpt.get("tokens_seen", 0))
    del ckpt

    model = CinLM(cfg).to(dtype=dtype)
    cast_sd = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    del sd
    if cfg.tie_word_embeddings and "lm_head.weight" not in cast_sd and "tok_emb.weight" in cast_sd:
        cast_sd["lm_head.weight"] = cast_sd["tok_emb.weight"]
    model.load_state_dict(cast_sd, strict=True)
    del cast_sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = model.to(device).eval()
    meta = {
        "step": step,
        "tokens_seen": tokens_seen,
        "total_params": model.count_parameters()["exact_total"],
        "active_params": cfg.estimate_parameters()["active_per_token"],
        "loop_core_steps": cfg.loop_core_steps,
    }
    return model, meta


@torch.no_grad()
def score_token_ids_sliding_window(
    ids: List[int],
    logits_fn,
    device: torch.device,
    *,
    max_len: int = 2048,
    stride: int = 1024,
) -> Tuple[float, int]:
    """Score ALL tokens `ids[1:]` of an arbitrarily long document with zero truncation.

    Uses overlapping sliding windows of width `max_len` advancing by `stride`, scoring each
    target token `ids[t]` (`1 <= t < len(ids)`) EXACTLY ONCE with at least `max_len - stride`
    tokens of preceding context (for all `t >= max_len`).
    """
    n = len(ids)
    if n < 2:
        return 0.0, 0
    assert 1 <= stride <= max_len - 1, f"stride ({stride}) must be in [1, max_len - 1]"

    total_nll = 0.0
    total_tokens = 0
    start = 0
    prev_end = 1  # Next target index to score (index 0 is conditioning prefix)

    while prev_end < n:
        end = min(start + max_len, n)
        win = torch.tensor([ids[start:end]], dtype=torch.long, device=device)
        logits = logits_fn(win)  # (1, W, V)
        shift_logits = logits[:, :-1, :].float()
        shift_targets = win[:, 1:]

        # Local offset corresponding to target index `prev_end`
        k_start = prev_end - (start + 1)
        sel_logits = shift_logits[:, k_start:, :]
        sel_targets = shift_targets[:, k_start:]

        nll = F.cross_entropy(
            sel_logits.reshape(-1, sel_logits.size(-1)),
            sel_targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_tokens += int(sel_targets.numel())

        prev_end = end
        if end == n:
            break
        start = end - (max_len - stride)

    return total_nll, total_tokens


@torch.no_grad()
def eval_cinlm_bpb(
    model: CinLM,
    tok: Any,
    texts: List[str],
    device: torch.device,
    num_loops: int | None = None,
    max_len: int = 2048,
    stride: int = 1024,
) -> Dict[str, Any]:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eff_max_len = min(max_len, model.config.max_seq_len)
    eff_stride = min(stride, max(1, eff_max_len // 2))
    total_nll = 0.0
    total_tokens = 0
    total_raw_bytes = 0
    total_pred_bytes = 0

    def _logits_fn(x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return model(x, num_loops=num_loops)["logits"]

    t0 = time.perf_counter()
    for text in texts:
        ids = tok.encode(text).ids
        if len(ids) < 2:
            continue
        raw_b = len(text.encode("utf-8"))
        first_tok_b = min(raw_b - 1, len(tok.decode([ids[0]]).encode("utf-8")))
        pred_b = max(1, raw_b - first_tok_b)

        nll, n_toks = score_token_ids_sliding_window(
            ids, _logits_fn, device, max_len=eff_max_len, stride=eff_stride
        )
        total_nll += nll
        total_tokens += n_toks
        total_raw_bytes += raw_b
        total_pred_bytes += pred_b

    dt = time.perf_counter() - t0
    bpb = total_nll / (max(1, total_pred_bytes) * math.log(2.0))
    mean_ce = total_nll / max(1, total_tokens)
    return {
        "n_docs": len(texts),
        "eval_max_len": eff_max_len,
        "eval_stride": eff_stride,
        "total_tokens": total_tokens,
        "raw_utf8_bytes": total_raw_bytes,
        "total_utf8_bytes": total_pred_bytes,
        "bytes_per_token": round(total_pred_bytes / max(1, total_tokens), 4),
        "mean_ce_nats": round(mean_ce, 5),
        "token_perplexity": round(math.exp(min(mean_ce, 20.0)), 4),
        "bits_per_byte": round(bpb, 5),
        "eval_sec": round(dt, 2),
    }


@torch.no_grad()
def eval_hf_model_bpb(
    model_id: str,
    texts: List[str],
    device: torch.device,
    max_len: int = 2048,
    stride: int = 1024,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    model_limit = getattr(model.config, "max_position_embeddings", max_len) or max_len
    eff_max_len = min(max_len, int(model_limit))
    eff_stride = min(stride, max(1, eff_max_len // 2))

    total_params = sum(p.numel() for p in model.parameters())
    total_nll = 0.0
    total_tokens = 0
    total_raw_bytes = 0
    total_pred_bytes = 0

    def _logits_fn(x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return model(input_ids=x).logits

    t0 = time.perf_counter()
    for text in texts:
        # Strict tokenizer parity: no extra BOS/EOS injection; predict ids[1:] over 100% of the doc
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        raw_b = len(text.encode("utf-8"))
        first_tok_b = min(raw_b - 1, len(tok.decode([ids[0]], skip_special_tokens=True).encode("utf-8")))
        pred_b = max(1, raw_b - first_tok_b)

        nll, n_toks = score_token_ids_sliding_window(
            ids, _logits_fn, device, max_len=eff_max_len, stride=eff_stride
        )
        total_nll += nll
        total_tokens += n_toks
        total_raw_bytes += raw_b
        total_pred_bytes += pred_b

    dt = time.perf_counter() - t0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bpb = total_nll / (max(1, total_pred_bytes) * math.log(2.0))
    mean_ce = total_nll / max(1, total_tokens)
    return {
        "model": model_id,
        "kind": "hf",
        "total_params": total_params,
        "active_params": total_params,
        "n_docs": len(texts),
        "eval_max_len": eff_max_len,
        "eval_stride": eff_stride,
        "total_tokens": total_tokens,
        "raw_utf8_bytes": total_raw_bytes,
        "total_utf8_bytes": total_pred_bytes,
        "bytes_per_token": round(total_pred_bytes / max(1, total_tokens), 4),
        "mean_ce_nats": round(mean_ce, 5),
        "token_perplexity": round(math.exp(min(mean_ce, 20.0)), 4),
        "bits_per_byte": round(bpb, 5),
        "eval_sec": round(dt, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed PT-BR Held-Out BPB Benchmark")
    parser.add_argument("--build-val", default=None, help="Build fixed held-out PT-BR JSONL at this path")
    parser.add_argument("--target-bytes", type=int, default=200_000)
    parser.add_argument("--val-seed", type=int, default=99_999)
    parser.add_argument("--skip-docs", type=int, default=25_000)

    parser.add_argument("--val-file", default=None, help="Path to fixed UTF-8 validation file")
    parser.add_argument("--cinlm-tokenizer", default=None, help="Path to CinLM tokenizer.json")
    parser.add_argument(
        "--cinlm",
        action="append",
        default=[],
        help="CinLM checkpoint as label=/path/to/ckpt.pt (repeatable)",
    )
    parser.add_argument(
        "--cinlm-loops",
        default="",
        help="Optional comma-separated loop depths to test for Looped CinLM checkpoints, e.g. '1,2,4'",
    )
    parser.add_argument(
        "--hf-model",
        action="append",
        default=[],
        help="Hugging Face CausalLM model id to compare on identical bytes (repeatable)",
    )
    parser.add_argument("--max-len", type=int, default=2048, help="Sliding-window context length for ALL models")
    parser.add_argument("--stride", type=int, default=1024, help="Sliding-window stride (overlap = max_len - stride)")
    parser.add_argument("--out", default=None, help="Optional JSON output path for leaderboard")
    args = parser.parse_args()

    if args.build_val:
        build_heldout_ptbr_val(
            args.build_val,
            target_bytes=args.target_bytes,
            seed=args.val_seed,
            skip_docs=args.skip_docs,
        )
        if not args.val_file and not args.cinlm and not args.hf_model:
            return
        if not args.val_file:
            args.val_file = args.build_val

    if not args.val_file:
        raise SystemExit("Provide --build-val and/or --val-file.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = load_val_texts(args.val_file)
    total_bytes_raw = sum(len(t.encode("utf-8")) for t in texts)
    print(f"[BPB Bench] Loaded {len(texts)} docs ({total_bytes_raw:,} UTF-8 bytes) from {args.val_file}")

    rows: List[Dict[str, Any]] = []
    loop_list = [int(x) for x in args.cinlm_loops.split(",") if x.strip()] if args.cinlm_loops else []

    if args.cinlm:
        from tokenizers import Tokenizer

        assert args.cinlm_tokenizer, "Provide --cinlm-tokenizer when benchmarking --cinlm checkpoints"
        tok = Tokenizer.from_file(args.cinlm_tokenizer)
        for spec in args.cinlm:
            if "=" in spec:
                label, ckpt_path = spec.split("=", 1)
            else:
                label, ckpt_path = Path(spec).stem, spec
            model, meta = _load_cinlm(ckpt_path, device)
            depths = loop_list if (loop_list and model.config.loop_core_steps > 1) else [model.config.loop_core_steps]
            for d in depths:
                if d > model.config.loop_max_steps:
                    continue
                res = eval_cinlm_bpb(
                    model, tok, texts, device, num_loops=d, max_len=args.max_len, stride=args.stride
                )
                entry = {
                    "model": f"{label} (R={d})" if len(depths) > 1 or d > 1 else label,
                    "kind": "cinlm",
                    "num_loops": d,
                    **meta,
                    **res,
                }
                rows.append(entry)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for hf_id in args.hf_model:
        print(f"[BPB Bench] Evaluating HF baseline: {hf_id} ...", flush=True)
        rows.append(eval_hf_model_bpb(hf_id, texts, device, max_len=args.max_len, stride=args.stride))

    rows.sort(key=lambda r: r["bits_per_byte"])
    print(f"\n[BPB Bench] Window={args.max_len}, Stride={args.stride}, Corpus Raw Bytes={total_bytes_raw:,}")
    print("\n| Model | Active Params | Eval Bytes (Pred/Raw) | Bytes/Tok | Token PPL | **BPB (↓)** | Eval (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        act_m = r["active_params"] / 1e6
        pred_b = r["total_utf8_bytes"]
        raw_b = r.get("raw_utf8_bytes", pred_b)
        print(
            f"| {r['model']} | {act_m:.1f}M | {pred_b:,} / {raw_b:,} | {r['bytes_per_token']:.2f} | "
            f"{r['token_perplexity']:.2f} | **{r['bits_per_byte']:.4f}** | {r['eval_sec']:.1f} |"
        )
        if raw_b != total_bytes_raw:
            print(f"  [WARNING] {r['model']} raw_utf8_bytes ({raw_b:,}) != corpus ({total_bytes_raw:,})!")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved BPB leaderboard to: {args.out}")


if __name__ == "__main__":
    main()
