#!/usr/bin/env python3
"""ACT-DPO (V3) & ACT-SimPO + Open-Chat Anchors (V4) Trainer for CinLM (12 GB VRAM BF16 + LoRA).

Two-phase controlled pipeline:
  Phase 1 (Harvest on-policy pairs):
    Generates on-policy completions from `init-from` (e.g. V2) on disjoint `data/act_prompts.jsonl`,
    uses Qwen 3.5 9B (or hygiene filters) to verify strict preference pairs `(chosen, rejected)`
    where `rejected` is a real on-policy mistake/weakness of V2 and `chosen` is the clean target,
    saving them to `--pairs-file` so V3 and V4 train on IDENTICAL preference pairs.

  Phase 2 (Preference Optimization with LoRA r=16 in BF16):
    - `--algo dpo` (V3, ACT-DPO): precomputes frozen reference log-probabilities BEFORE attaching LoRA
      (so only 1 model is ever in VRAM -> < 5 GB peak!), then optimizes standard DPO loss
      with optional gentle NLL anchor on open-chat dialogues.
    - `--algo simpo` (V4, ACT-SimPO): reference-free length-normalized SimPO loss paired with
      explicit open-chat SFT NLL anchors (`--anchor-file`) to prevent "Para " prefix collapse & BPB drift.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_conv_dataset_r2 import verify_instruction_checks  # noqa: E402
from eval_conversation import (  # noqa: E402
    LocalJudgeClient,
    free_gpu_memory,
    generate_replies_for_cases,
    get_git_commit,
    has_repetition_loop,
    load_cinlm_checkpoint,
    maybe_unload_lmstudio,
    norm_text,
    pick_device,
    pick_dtype,
    sync_device,
)
from train_lora import (  # noqa: E402
    DEFAULT_SYSTEM,
    cosine_lr,
    prepare_encoded_examples,
    probe_top_conversational_experts,
    save_slim_bf16_checkpoint,
)
from cinlm.data import encode_sft_conversation  # noqa: E402
from cinlm.lora import (  # noqa: E402
    apply_cinlm_tuning_mode,
    compute_checkpoint_frobenius_diff,
    merge_lora_inplace,
)
from cinlm.model import CinLM  # noqa: E402


def sequence_logp_and_nll(
    model: CinLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compute `(sum_logp, mean_logp, n_supervised_tokens)` over assistant-only tokens (`labels != -100`)."""
    logits = model(input_ids)["logits"]
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    n_tok = int(valid.sum().item())
    if n_tok == 0:
        z = shift_logits.sum() * 0.0
        return z, z, 0
    safe_targets = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_logp = torch.gather(log_probs, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    sum_logp = (tok_logp * valid.float()).sum()
    mean_logp = sum_logp / float(n_tok)
    return sum_logp, mean_logp, n_tok


def encode_pair_side(
    messages: List[Dict[str, str]],
    reply: str,
    mode: str,
    system_prompt: Optional[str],
    tok: Any,
    max_seq_len: int,
) -> Tuple[List[int], List[int]]:
    encode_fn = lambda s: tok.encode(s).ids
    directive = "Modo: pensar." if mode == "think" else "Modo: direto."
    base_sys = (system_prompt or DEFAULT_SYSTEM).strip()
    sys_txt = base_sys if "Modo:" in base_sys else f"{base_sys} {directive}"
    full_msgs = list(messages) + [{"role": "assistant", "content": reply.strip()}]
    ids, lbls = encode_sft_conversation(full_msgs, encode_fn=encode_fn, max_seq_len=max_seq_len, system_prompt=sys_txt)
    # Mask ONLY the final assistant turn as supervised (not earlier history assistant turns)
    # Find last <|im_start|><|assistant|>\n boundary by scanning backwards over non--100 spans
    n = len(lbls)
    idx = n - 1
    while idx >= 0 and lbls[idx] == -100:
        idx -= 1
    while idx >= 0 and lbls[idx] != -100:
        idx -= 1
    if idx >= 0:
        for k in range(idx + 1):
            lbls[k] = -100
    return ids, lbls


def harvest_on_policy_pairs(
    init_ckpt: Path,
    tok: Any,
    prompts_file: Path,
    out_pairs_file: Path,
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 32,
    max_new_tokens: int = 160,
    judge_backend: str = "openai",
    judge_model: str = "qwen/qwen3.5-9b",
    judge_base_url: str = "http://127.0.0.1:1234/v1",
) -> List[Dict[str, Any]]:
    prompts = [json.loads(l) for l in prompts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[ACT Harvest] Generating on-policy replies from {init_ckpt.name} on {len(prompts)} disjoint prompts ...", flush=True)
    if device.type == "cuda":
        maybe_unload_lmstudio()

    model, _ = load_cinlm_checkpoint(init_ckpt, device, dtype)
    # Use slight sampling temperature=0.4 to expose diverse on-policy failure modes cleanly
    gen_rows, perf = generate_replies_for_cases(
        model,
        tok,
        prompts,
        device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=0.4,
        top_p=0.9,
        repetition_penalty=1.18,
    )
    del model
    free_gpu_memory(device)
    print(f"[ACT Harvest] Generated {len(gen_rows)} replies ({perf['mean_tok_per_sec']:.1f} tok/s).", flush=True)

    # Filter & optionally judge with Qwen 3.5 9B so we keep genuine preference contrasts
    pairs: List[Dict[str, Any]] = []
    need_judge_idx: List[int] = []

    for i, (p, g) in enumerate(zip(prompts, gen_rows)):
        on_pol = g["reply"].strip()
        chosen = (p.get("teacher_chosen") or p.get("reference_reply") or "").strip()
        skill = p.get("skill") or p.get("category") or "unknown"
        if not chosen or norm_text(on_pol) == norm_text(chosen):
            continue
        # Automatic hygiene & deterministic constraint rejections (100% exact when checks exist)
        low = norm_text(on_pol)
        det_failed = False
        det_reason = "auto_hygiene_reject"
        checks = p.get("checks") or {}
        if checks:
            passed_det, fails = verify_instruction_checks(on_pol, checks)
            if not passed_det:
                det_failed = True
                det_reason = f"det_check_fail:{','.join(fails[:2])}"
            elif skill == "instruction_following":
                # On-policy reply ALREADY satisfied all exact instruction checks — no need to penalize it!
                continue
        auto_reject = (
            det_failed
            or len(on_pol) < 2
            or has_repetition_loop(on_pol)
            or ("como uma ia" in low)
            or ("como um modelo de linguagem" in low)
            or (p.get("mode", "direct") == "direct" and on_pol.startswith("Para "))
            or (p.get("mode") == "think" and ("<think>" not in on_pol or "</think>" not in on_pol))
            or (skill == "clarification_needed" and "?" not in on_pol)
        )
        if auto_reject or judge_backend == "none":
            pairs.append(
                {
                    "id": p["id"],
                    "skill": skill,
                    "mode": p.get("mode", "direct"),
                    "system_prompt": p.get("system_prompt"),
                    "messages": p["messages"],
                    "chosen": chosen,
                    "rejected": on_pol if on_pol else "Desculpe, não entendi.",
                    "reason": det_reason if auto_reject else "teacher_vs_onpolicy",
                }
            )
        else:
            need_judge_idx.append(i)

    if need_judge_idx and judge_backend != "none":
        print(f"[ACT Harvest] Pairwise verifying {len(need_judge_idx)} borderline replies via {judge_model} ...", flush=True)
        if judge_backend == "openai":
            lms_exe = Path.home() / ".lmstudio" / "bin" / "lms.exe"
            if lms_exe.exists():
                subprocess.run([str(lms_exe), "unload", "--all"], check=False, capture_output=True)
                subprocess.run(
                    [str(lms_exe), "load", judge_model, "--gpu", "max", "-c", "4096", "--parallel", "4", "-y"],
                    check=False,
                    capture_output=True,
                )

            def _judge_one(idx: int) -> Optional[Dict[str, Any]]:
                p = prompts[idx]
                on_pol = gen_rows[idx]["reply"].strip()
                chosen = (p.get("teacher_chosen") or p.get("reference_reply") or "").strip()
                skill = p.get("skill") or p.get("category") or "unknown"
                hist = "\n".join(
                    f"{'Usuário' if m['role']=='user' else 'Assistente'}: {m['content']}" for m in p["messages"]
                )
                jp = (
                    "Compare duas respostas em PT-BR para a conversa abaixo.\n"
                    f"CONVERSA:\n{hist}\n\n"
                    f"RESPOSTA A (candidata):\n{on_pol}\n\n"
                    f"RESPOSTA B (referência):\n{chosen}\n\n"
                    'Responda SOMENTE JSON: {"b_clearly_better": true/false} '
                    "(true se B for claramente melhor em correção, clareza, instrução ou naturalidade)."
                )
                payload = {
                    "model": judge_model,
                    "messages": [{"role": "user", "content": jp}],
                    "temperature": 0.0,
                    "max_tokens": 40,
                    "reasoning_effort": "none",
                }
                req = urllib.request.Request(
                    f"{judge_base_url.rstrip('/')}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    raw = (data["choices"][0]["message"].get("content") or "").strip()
                    if "true" in raw.lower():
                        return {
                            "id": p["id"],
                            "skill": skill,
                            "mode": p.get("mode", "direct"),
                            "system_prompt": p.get("system_prompt"),
                            "messages": p["messages"],
                            "chosen": chosen,
                            "rejected": on_pol,
                            "reason": "judge_b_clearly_better",
                        }
                except Exception:
                    return None
                return None

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_judge_one, idx) for idx in need_judge_idx]
                for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = fut.result()
                    if res is not None:
                        pairs.append(res)
                    if k % 30 == 0 or k == len(need_judge_idx):
                        print(f"  verified {k}/{len(need_judge_idx)} | total pairs={len(pairs)}", flush=True)
            if lms_exe.exists():
                subprocess.run([str(lms_exe), "unload", "--all"], check=False, capture_output=True)
        else:
            judge = LocalJudgeClient(
                backend=judge_backend,
                model_id=judge_model,
                base_url=judge_base_url,
                device=device,
                max_new_tokens=60,
            )
            try:
                for k, i in enumerate(need_judge_idx, 1):
                    p = prompts[i]
                    on_pol = gen_rows[i]["reply"].strip()
                    chosen = (p.get("teacher_chosen") or p.get("reference_reply") or "").strip()
                    skill = p.get("skill") or p.get("category") or "unknown"
                    hist = "\n".join(
                        f"{'Usuário' if m['role']=='user' else 'Assistente'}: {m['content']}" for m in p["messages"]
                    )
                    jp = (
                        "Compare duas respostas em PT-BR para a conversa abaixo.\n"
                        f"CONVERSA:\n{hist}\n\n"
                        f"RESPOSTA A (candidata):\n{on_pol}\n\n"
                        f"RESPOSTA B (referência):\n{chosen}\n\n"
                        'Responda SOMENTE JSON: {"b_clearly_better": true/false} '
                        "(true se B for claramente melhor em correção, clareza, instrução ou naturalidade)."
                    )
                    raw = judge.complete(jp, max_new_tokens=40)
                    if "true" in raw.lower():
                        pairs.append(
                            {
                                "id": p["id"],
                                "skill": skill,
                                "mode": p.get("mode", "direct"),
                                "system_prompt": p.get("system_prompt"),
                                "messages": p["messages"],
                                "chosen": chosen,
                                "rejected": on_pol,
                                "reason": "judge_b_clearly_better",
                            }
                        )
                    if k % 25 == 0 or k == len(need_judge_idx):
                        print(f"  verified {k}/{len(need_judge_idx)} | total pairs={len(pairs)}", flush=True)
            finally:
                judge.unload()

    out_pairs_file.parent.mkdir(parents=True, exist_ok=True)
    out_pairs_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pairs) + "\n", encoding="utf-8")
    print(f"[ACT Harvest] Saved {len(pairs)} verified on-policy preference pairs -> {out_pairs_file}", flush=True)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CinLM V3 (ACT-DPO) or V4 (ACT-SimPO + open-chat anchors)")
    parser.add_argument("--init-from", required=True, help="Starting checkpoint (typically V2 merged LoRA SFT)")
    parser.add_argument("--v0-ref-ckpt", default=None, help="V0 checkpoint for exact ||delta_W||_F vs V0")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--algo", required=True, choices=["dpo", "simpo"])
    parser.add_argument("--prompts-file", default="data/act_prompts.jsonl", help="Disjoint prompts for on-policy harvest")
    parser.add_argument("--pairs-file", required=True, help="Path to load or save harvested (chosen, rejected) pairs")
    parser.add_argument("--force-harvest", action="store_true", help="Re-harvest pairs even if --pairs-file exists")
    parser.add_argument("--anchor-file", default="data/conv_ptbr_train.jsonl", help="Open-chat SFT anchors (anti-collapse)")
    parser.add_argument("--out-ckpt", required=True)

    parser.add_argument("--lora-mode", default="broad", choices=["broad", "expert_selective"], help="LoRA attachment scope")
    parser.add_argument("--top-k-experts", type=int, default=4, help="Top-K routed experts per layer when --lora-mode expert_selective")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=None, help="DPO beta (default 0.1) or SimPO beta (default 2.0)")
    parser.add_argument("--simpo-gamma", type=float, default=0.5, help="SimPO target reward margin gamma")
    parser.add_argument("--nll-weight", type=float, default=None, help="Open-chat NLL anchor weight (dpo: 0.15, simpo: 0.35)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--judge-backend", default="openai", choices=["none", "hf", "openai"])
    parser.add_argument("--judge-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--judge-base-url", default="http://127.0.0.1:1234/v1")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = pick_device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype("bf16" if device.type == "cuda" else "auto", device)
    tok = Tokenizer.from_file(args.tokenizer)
    init_path = Path(args.init_from)
    pairs_path = Path(args.pairs_file)

    if args.force_harvest or not pairs_path.exists():
        pairs = harvest_on_policy_pairs(
            init_path,
            tok,
            Path(args.prompts_file),
            pairs_path,
            device,
            dtype,
            judge_backend=args.judge_backend,
            judge_model=args.judge_model,
            judge_base_url=args.judge_base_url,
        )
    else:
        pairs = [json.loads(l) for l in pairs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[ACT] Loaded {len(pairs)} cached on-policy preference pairs from {pairs_path}", flush=True)

    if not pairs:
        raise SystemExit("No preference pairs available for ACT training!")

    # Encode all preference pairs
    encoded_pairs: List[Tuple[List[int], List[int], List[int], List[int]]] = []
    for p in pairs:
        c_ids, c_lbl = encode_pair_side(
            p["messages"], p["chosen"], p.get("mode", "direct"), p.get("system_prompt"), tok, args.seq_len
        )
        r_ids, r_lbl = encode_pair_side(
            p["messages"], p["rejected"], p.get("mode", "direct"), p.get("system_prompt"), tok, args.seq_len
        )
        if sum(1 for y in c_lbl[1:] if y != -100) >= 2 and sum(1 for y in r_lbl[1:] if y != -100) >= 2:
            encoded_pairs.append((c_ids, c_lbl, r_ids, r_lbl))

    anchor_examples = prepare_encoded_examples(Path(args.anchor_file), tok, max_seq_len=args.seq_len) if args.anchor_file and Path(args.anchor_file).exists() else []
    print(f"[ACT] Encoded {len(encoded_pairs)} valid pairs + {len(anchor_examples)} open-chat anchor dialogues.", flush=True)

    if device.type == "cuda":
        maybe_unload_lmstudio()

    model, base_meta = load_cinlm_checkpoint(init_path, device, dtype)

    # For true ACT-DPO: precompute frozen reference logprobs ONCE before attaching LoRA (zero extra VRAM!)
    ref_logps: List[Tuple[float, float]] = []
    if args.algo == "dpo":
        print(f"[ACT-DPO] Precomputing frozen reference logprobs for {len(encoded_pairs)} pairs ...", flush=True)
        model.eval()
        with torch.no_grad():
            for c_ids, c_lbl, r_ids, r_lbl in encoded_pairs:
                c_sum, _, _ = sequence_logp_and_nll(
                    model,
                    torch.tensor([c_ids], dtype=torch.long, device=device),
                    torch.tensor([c_lbl], dtype=torch.long, device=device),
                )
                r_sum, _, _ = sequence_logp_and_nll(
                    model,
                    torch.tensor([r_ids], dtype=torch.long, device=device),
                    torch.tensor([r_lbl], dtype=torch.long, device=device),
                )
                ref_logps.append((float(c_sum.item()), float(r_sum.item())))

    beta = args.beta if args.beta is not None else (0.1 if args.algo == "dpo" else 2.0)
    nll_w = args.nll_weight if args.nll_weight is not None else (0.15 if args.algo == "dpo" else 0.35)

    selected_experts = None
    if args.lora_mode == "expert_selective":
        probe_set = anchor_examples if anchor_examples else [(c_ids, c_lbl) for c_ids, c_lbl, _, _ in encoded_pairs]
        selected_experts = probe_top_conversational_experts(
            model, probe_set, device, top_k_experts=args.top_k_experts, n_probe=64
        )
        print(f"[ACT] Expert-selective top-{args.top_k_experts} experts probed across {len(selected_experts)} layers.", flush=True)

    tune_stats = apply_cinlm_tuning_mode(
        model,
        args.lora_mode,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.lora_dropout,
        selected_experts=selected_experts,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    total_micro = len(encoded_pairs) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.1))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[ACT-{args.algo.upper()}] Training LoRA r={args.rank} | pairs={len(encoded_pairs)} | "
        f"epochs={args.epochs} | steps={total_opt_steps} | beta={beta} | nll_anchor={nll_w} | lr={args.lr}",
        flush=True,
    )

    model.train()
    rng = random.Random(args.seed)
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_cnt = 0
    accum_loss = 0.0
    accum_margin = 0.0
    accum_acc = 0.0
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(args.epochs):
        order = list(range(len(encoded_pairs)))
        rng.shuffle(order)
        for micro_i, idx in enumerate(order):
            c_ids, c_lbl, r_ids, r_lbl = encoded_pairs[idx]
            c_sum, c_mean, _ = sequence_logp_and_nll(
                model,
                torch.tensor([c_ids], dtype=torch.long, device=device),
                torch.tensor([c_lbl], dtype=torch.long, device=device),
            )
            r_sum, r_mean, _ = sequence_logp_and_nll(
                model,
                torch.tensor([r_ids], dtype=torch.long, device=device),
                torch.tensor([r_lbl], dtype=torch.long, device=device),
            )

            if args.algo == "dpo":
                ref_c, ref_r = ref_logps[idx]
                margin = beta * ((c_sum - ref_c) - (r_sum - ref_r))
                pref_loss = -F.logsigmoid(margin)
            else:
                # SimPO: length-normalized reward with margin gamma
                margin = beta * (c_mean - r_mean) - args.simpo_gamma
                pref_loss = -F.logsigmoid(margin)

            # Open-chat NLL anchor (mixes chosen NLL + fresh open-chat anchor dialogue to prevent collapse!)
            nll_anchor = -c_mean
            if anchor_examples and nll_w > 0.0:
                a_ids, a_lbl = rng.choice(anchor_examples)
                _, a_mean, _ = sequence_logp_and_nll(
                    model,
                    torch.tensor([a_ids], dtype=torch.long, device=device),
                    torch.tensor([a_lbl], dtype=torch.long, device=device),
                )
                nll_anchor = 0.5 * (-c_mean) + 0.5 * (-a_mean)

            loss = pref_loss + nll_w * nll_anchor
            if not torch.isfinite(loss):
                continue

            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item())
            accum_margin += float(margin.item())
            accum_acc += float((margin.item() > 0.0))
            accum_cnt += 1

            is_last = (epoch == args.epochs - 1) and (micro_i == len(order) - 1)
            if accum_cnt == args.grad_accum or is_last:
                cur_lr = cosine_lr(opt_step, total_opt_steps, args.lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                rec = {
                    "step": opt_step,
                    "loss": round(accum_loss / max(1, accum_cnt), 4),
                    "margin": round(accum_margin / max(1, accum_cnt), 4),
                    "pref_acc": round(accum_acc / max(1, accum_cnt), 4),
                    "lr": round(cur_lr, 7),
                    "grad_norm": round(gnorm, 3),
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                }
                history.append(rec)
                if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  step {opt_step:3d}/{total_opt_steps} | loss={rec['loss']:.4f} | "
                        f"margin={rec['margin']:+.3f} | pref_acc={rec['pref_acc']*100:.1f}% | "
                        f"gnorm={rec['grad_norm']:.2f} | {rec['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                accum_cnt = 0
                accum_loss = 0.0
                accum_margin = 0.0
                accum_acc = 0.0

    sync_device(device)
    total_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    model.eval()
    delta_from_init = merge_lora_inplace(model)
    delta_from_v0 = (
        compute_checkpoint_frobenius_diff(model, args.v0_ref_ckpt) if args.v0_ref_ckpt else delta_from_init
    )

    meta = {
        "algo": f"act_{args.algo}",
        "init_from": args.init_from,
        "pairs_file": args.pairs_file,
        "n_pairs": len(encoded_pairs),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "beta": beta,
        "simpo_gamma": args.simpo_gamma if args.algo == "simpo" else None,
        "nll_weight": nll_w,
        "lr": args.lr,
        "rank": args.rank,
        "seed": args.seed,
        "trainable_params": tune_stats["trainable_params"],
        "delta_W_from_init_frobenius": round(delta_from_init, 5),
        "delta_W_from_v0_frobenius": round(delta_from_v0, 5),
        "train_sec": total_sec,
        "peak_vram_gb": peak_vram_gb,
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    out_ckpt = Path(args.out_ckpt)
    save_slim_bf16_checkpoint(
        model,
        out_ckpt,
        step=base_meta.get("step", 0) + opt_step,
        tokens_seen=base_meta.get("tokens_seen", 0),
        extra_meta=meta,
    )
    out_ckpt.with_suffix(".train_log.json").write_text(
        json.dumps({"meta": meta, "history": history}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\n[ACT-{args.algo.upper()} Done] Saved {out_ckpt} | ||delta_W||_F(vs V0)={delta_from_v0:.4f} | "
        f"peak_vram={peak_vram_gb:.2f} GB | time={total_sec:.1f}s",
        flush=True,
    )

    del model, optimizer
    gc.collect()
    free_gpu_memory(device)


if __name__ == "__main__":
    main()
