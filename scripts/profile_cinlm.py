#!/usr/bin/env python3
"""Component-level GPU Profiler for CinLM (Engram vs Attn SWA/Global vs MoE vs Generate).

Measures exact CUDA event timings on RTX 5070 Ti (or CPU fallback) across three workloads:
  1. Prefill / BPB forward pass (B=1, T=2048) — isolates the 4.7x corpus-scoring bottleneck.
  2. Interactive decode (B=1, 64 tokens, KV+Engram cache) — measures real tok/s & ms/tok.
  3. Batched eval decode (B=32, 64 tokens, with/without repetition_penalty) — eval throughput.

Saves reproducible JSON telemetry for strict before/after MoE optimization comparisons.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import (  # noqa: E402
    free_gpu_memory,
    load_cinlm_checkpoint,
    maybe_unload_lmstudio,
    pick_device,
    pick_dtype,
    sync_device,
)


def _profile_component_breakdown(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    warmup: int = 2,
    iters: int = 8,
    use_cache: bool = False,
    cache: Any = None,
) -> Dict[str, Any]:
    """Attach lightweight CUDA-event hooks to Engram, SWA Attn, Global Attn, and MoE."""
    timings_ms: Dict[str, List[float]] = defaultdict(list)
    active_events: Dict[int, Tuple[str, Any]] = {}
    hooks = []

    def _pre(bucket: str):
        def fn(mod, _inp):
            if device.type == "cuda":
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                active_events[id(mod)] = (bucket, ev)
            else:
                active_events[id(mod)] = (bucket, time.perf_counter())

        return fn

    def _post(mod, _inp, _out):
        item = active_events.pop(id(mod), None)
        if item is None:
            return
        bucket, start = item
        if device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            timings_ms[bucket].append((start, end))  # type: ignore[arg-type]
        else:
            timings_ms[bucket].append((time.perf_counter() - start) * 1000.0)

    for layer in model.layers:  # type: ignore[attr-defined]
        if layer.engram is not None:
            hooks.append(layer.engram.register_forward_pre_hook(_pre("engram")))
            hooks.append(layer.engram.register_forward_hook(_post))
        attn_bucket = "attn_global" if layer.attn.is_global else "attn_swa"
        hooks.append(layer.attn.register_forward_pre_hook(_pre(attn_bucket)))
        hooks.append(layer.attn.register_forward_hook(_post))
        hooks.append(layer.ffn.register_forward_pre_hook(_pre("moe")))
        hooks.append(layer.ffn.register_forward_hook(_post))
        if hasattr(layer.ffn, "shared_expert"):
            hooks.append(layer.ffn.shared_expert.register_forward_pre_hook(_pre("moe_shared_sub")))
            hooks.append(layer.ffn.shared_expert.register_forward_hook(_post))

    # Warmup without recording
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_ids, cache=cache, use_cache=use_cache)
    sync_device(device)
    timings_ms.clear()

    total_ms_list: List[float] = []
    with torch.no_grad():
        for _ in range(iters):
            if device.type == "cuda":
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                _ = model(input_ids, cache=cache, use_cache=use_cache)
                t1.record()
                torch.cuda.synchronize()
                total_ms_list.append(t0.elapsed_time(t1))
            else:
                ts = time.perf_counter()
                _ = model(input_ids, cache=cache, use_cache=use_cache)
                total_ms_list.append((time.perf_counter() - ts) * 1000.0)

    for h in hooks:
        h.remove()

    per_iter_ms: Dict[str, float] = {}
    for bucket, vals in timings_ms.items():
        if device.type == "cuda":
            ms_sum = sum(s.elapsed_time(e) for s, e in vals)  # type: ignore[misc]
        else:
            ms_sum = sum(vals)
        per_iter_ms[bucket] = round(ms_sum / max(1, iters), 3)

    total_mean = round(sum(total_ms_list) / max(1, len(total_ms_list)), 3)
    moe_total = per_iter_ms.get("moe", 0.0)
    moe_shared = per_iter_ms.get("moe_shared_sub", 0.0)
    per_iter_ms["moe_routed_plus_router"] = round(max(0.0, moe_total - moe_shared), 3)
    accounted = (
        per_iter_ms.get("engram", 0.0)
        + per_iter_ms.get("attn_swa", 0.0)
        + per_iter_ms.get("attn_global", 0.0)
        + moe_total
    )
    per_iter_ms["other_emb_norms_lmhead"] = round(max(0.0, total_mean - accounted), 3)

    pct = {
        k: round(100.0 * v / max(total_mean, 1e-6), 1)
        for k, v in per_iter_ms.items()
        if k != "moe_shared_sub"
    }
    return {
        "total_ms": total_mean,
        "components_ms": per_iter_ms,
        "components_pct": pct,
    }


@torch.no_grad()
def _bench_generate(
    model: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int,
    prompt_len: int,
    max_new_tokens: int,
    repetition_penalty: float,
) -> Dict[str, Any]:
    inp = torch.randint(10, 1000, (batch_size, prompt_len), dtype=torch.long, device=device)
    # Warmup
    _ = model.generate(inp[:, :16], max_new_tokens=4, temperature=0.0, repetition_penalty=repetition_penalty)
    sync_device(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    _ = model.generate(
        inp,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        repetition_penalty=repetition_penalty,
    )
    sync_device(device)
    dt = time.perf_counter() - t0
    tot_toks = batch_size * max_new_tokens
    vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "elapsed_sec": round(dt, 3),
        "total_tokens": tot_toks,
        "agg_tok_per_sec": round(tot_toks / max(dt, 1e-6), 2),
        "per_seq_tok_per_sec": round(max_new_tokens / max(dt, 1e-6), 2),
        "ms_per_step": round(1000.0 * dt / max(max_new_tokens, 1), 2),
        "peak_vram_gb": vram_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile CinLM components (Engram vs Attn vs MoE) on GPU")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    if device.type == "cuda":
        maybe_unload_lmstudio()

    print(f"[Profile] Loading {args.checkpoint} on {device} ({dtype}) ...", flush=True)
    model, meta = load_cinlm_checkpoint(Path(args.checkpoint), device, dtype)

    # 1. Prefill / BPB workload (B=1, T=2048)
    print("[Profile] 1/4 Prefill / BPB forward (B=1, T=2048) ...", flush=True)
    x_prefill = torch.randint(10, 1000, (1, 2048), dtype=torch.long, device=device)
    prefill_2048 = _profile_component_breakdown(model, x_prefill, device, warmup=2, iters=6)

    # 2. Decode single-step component breakdown (B=1, T=1 with 128-tok KV cache)
    print("[Profile] 2/4 Decode single-step breakdown (B=1 & B=32, prefix=128) ...", flush=True)
    with torch.no_grad():
        c1 = model(torch.randint(10, 1000, (1, 128), device=device), use_cache=True)["cache"]
        c32 = model(torch.randint(10, 1000, (32, 128), device=device), use_cache=True)["cache"]
    decode_b1_step = _profile_component_breakdown(
        model, torch.randint(10, 1000, (1, 1), device=device), device, warmup=4, iters=20, use_cache=True, cache=c1
    )
    decode_b32_step = _profile_component_breakdown(
        model, torch.randint(10, 1000, (32, 1), device=device), device, warmup=4, iters=20, use_cache=True, cache=c32
    )
    del c1, c32
    free_gpu_memory(device)

    # 3. End-to-end generate (B=1 interactive, 64 tok)
    print("[Profile] 3/4 End-to-end generate B=1 (64 tokens) ...", flush=True)
    gen_b1 = _bench_generate(model, device, batch_size=1, prompt_len=128, max_new_tokens=64, repetition_penalty=1.18)

    # 4. End-to-end generate (B=32 batched eval, 64 tok, rep=1.0 vs rep=1.18)
    print("[Profile] 4/4 End-to-end generate B=32 (64 tokens, rep=1.0 vs 1.18) ...", flush=True)
    gen_b32_norep = _bench_generate(
        model, device, batch_size=32, prompt_len=128, max_new_tokens=64, repetition_penalty=1.0
    )
    gen_b32_rep = _bench_generate(
        model, device, batch_size=32, prompt_len=128, max_new_tokens=64, repetition_penalty=1.18
    )

    report = {
        "checkpoint": args.checkpoint,
        "meta": meta,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "dtype": str(dtype),
        "prefill_b1_t2048": prefill_2048,
        "decode_step_b1": decode_b1_step,
        "decode_step_b32": decode_b32_step,
        "generate_b1_64tok": gen_b1,
        "generate_b32_64tok_norep": gen_b32_norep,
        "generate_b32_64tok_rep118": gen_b32_rep,
    }

    print("\n=== CinLM Component Profile Summary ===")
    for name, block in [
        ("Prefill (B=1, T=2048)", prefill_2048),
        ("Decode step (B=1, T=1)", decode_b1_step),
        ("Decode step (B=32, T=1)", decode_b32_step),
    ]:
        cm = block["components_ms"]
        cp = block["components_pct"]
        print(
            f"  {name:24s} | total={block['total_ms']:7.2f} ms | "
            f"MoE={cm.get('moe',0):.2f}ms ({cp.get('moe',0):.1f}%) "
            f"[shared={cm.get('moe_shared_sub',0):.2f}, routed={cm.get('moe_routed_plus_router',0):.2f}] | "
            f"AttnSWA={cm.get('attn_swa',0):.2f}ms ({cp.get('attn_swa',0):.1f}%) | "
            f"AttnGlob={cm.get('attn_global',0):.2f}ms ({cp.get('attn_global',0):.1f}%) | "
            f"Engram={cm.get('engram',0):.2f}ms ({cp.get('engram',0):.1f}%)"
        )
    print(
        f"\n  Generate B=1  (rep=1.18): {gen_b1['agg_tok_per_sec']:.1f} tok/s ({gen_b1['ms_per_step']:.1f} ms/tok) | VRAM={gen_b1['peak_vram_gb']:.2f} GB"
    )
    print(
        f"  Generate B=32 (rep=1.00): {gen_b32_norep['agg_tok_per_sec']:.1f} tok/s ({gen_b32_norep['ms_per_step']:.1f} ms/step) | VRAM={gen_b32_norep['peak_vram_gb']:.2f} GB"
    )
    print(
        f"  Generate B=32 (rep=1.18): {gen_b32_rep['agg_tok_per_sec']:.1f} tok/s ({gen_b32_rep['ms_per_step']:.1f} ms/step) | VRAM={gen_b32_rep['peak_vram_gb']:.2f} GB"
    )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved profile report to: {out_p}")

    del model
    gc.collect()
    free_gpu_memory(device)


if __name__ == "__main__":
    main()
