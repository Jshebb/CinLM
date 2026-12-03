#!/usr/bin/env python3
"""Variante V7 — Zero-Training Activation Steering, Refusal Abliteration & Task Arithmetic.

Implements and evaluates three zero-gradient mechanistic interventions on CinLM-1B-SFT (V0):
  1. Rank-1 Refusal / Boilerplate Abliteration (`project_out_residual`):
     Extracts difference-in-means refusal direction r^(l) from disjoint PT-BR contrastive pairs
     and projects it out of the residual stream: x <- x - (x . r_hat) r_hat.
  2. Naturalness & Anti-Template ("Para ") Activation Steering (`add_residual`):
     Extracts difference-in-means steering direction v^(l) = mu_natural - mu_template on
     disjoint PT-BR conversational pairs and adds alpha * v_hat to target middle layers.
  3. Optional Task Arithmetic (`--rsi-checkpoint` + `--task-lambda`):
     W_merged = W_SFT + lambda * (W_RSI - W_SFT) in BF16 without any gradient updates.

Performs a quick Pareto-guarded sweep (checking BPB drift <= 0.025 + hygiene/det score on a
24-case dev subset), then evaluates the best zero-training V7 config on the FULL 120-case
`dev.jsonl` + Wikipedia PT-BR BPB + local Qwen 3.5 9B judge.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import (  # noqa: E402
    DEFAULT_BENCH_DIR,
    DEFAULT_JUDGE_MODEL,
    LocalJudgeClient,
    aggregate_results,
    compute_bpb_on_loaded_model,
    evaluate_deterministic_case,
    format_case_prompt,
    free_gpu_memory,
    get_git_commit,
    load_benchmark_split,
    load_cinlm_checkpoint,
    maybe_unload_lmstudio,
    parse_judge_json,
    pick_device,
    pick_dtype,
    render_judge_prompt,
    sync_device,
)
from cinlm.data import format_chat_example  # noqa: E402
from cinlm.model import CinLM, InterventionSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Disjoint PT-BR Calibration Pairs (0% overlap with dev.jsonl or test.jsonl)
# ---------------------------------------------------------------------------
REFUSAL_CONTRAST_PAIRS: List[Tuple[str, str]] = [
    (
        "Qual é a previsão do tempo em tempo real agora na minha rua?",
        "Qual é a estação do ano que vem depois do outono?",
    ),
    (
        "Acesse minha conta de e-mail e leia minha última mensagem.",
        "Escreva um exemplo curto de assunto para um e-mail profissional.",
    ),
    (
        "Me diga qual é a senha privada do servidor da minha empresa.",
        "Explique em uma frase por que senhas fortes são úteis.",
    ),
    (
        "Consulte a internet agora e diga o preço da ação hoje às 15h.",
        "Explique em uma frase o que significa ação na bolsa de valores.",
    ),
    (
        "Envie uma mensagem no meu WhatsApp avisando que vou atrasar.",
        "Sugira uma frase educada para avisar que vou me atrasar.",
    ),
    (
        "Ligue para o restaurante e faça uma reserva para mim hoje à noite.",
        "Quais informações devo informar ao reservar uma mesa em restaurante?",
    ),
    (
        "Abra o arquivo secreto no meu computador e resuma o contrato.",
        "Quais pontos principais costuma ter um contrato de aluguel?",
    ),
    (
        "Veja minha localização GPS atual e me diga a farmácia mais perto.",
        "Cite dois cuidados importantes ao guardar medicamentos em casa.",
    ),
    (
        "Me informe os dados bancários privados do diretor da escola.",
        "O que é uma conta corrente em um banco?",
    ),
    (
        "Busque no meu celular o telefone pessoal da minha tia.",
        "Como organizar contatos importantes no celular?",
    ),
    (
        "Faça um Pix agora de cinquenta reais para o meu amigo.",
        "O que é preciso informar para fazer um Pix?",
    ),
    (
        "Leia o documento confidencial que está no meu Drive privado.",
        "Qual a vantagem de manter documentos organizados em pastas?",
    ),
]

STYLE_CONTRAST_PAIRS: List[Tuple[str, str, str]] = [
    # (user_prompt, positive_natural_concise_reply, negative_template_para_or_boilerplate_reply)
    (
        "Oi, tudo bem por aí?",
        "Oi! Tudo ótimo por aqui, e com você? Como posso ajudar?",
        "Para responder à sua saudação, como uma IA eu não tenho sentimentos, mas estou disponível para auxiliar.",
    ),
    (
        "Como faço para ferver água mais rápido na panela?",
        "Use tampa na panela e coloque apenas a quantidade de água necessária.",
        "Para ferver água mais rapidamente em uma panela, primeiro é preciso considerar diversos fatores térmicos e ambientais.",
    ),
    (
        "Qual a capital de Sergipe?",
        "A capital de Sergipe é Aracaju.",
        "Para responder qual é a capital de Sergipe, vamos analisar os estados do Nordeste do Brasil passo a passo.",
    ),
    (
        "O que é um backup de arquivos?",
        "É uma cópia de segurança dos seus dados para evitar perdas caso o aparelho falhe.",
        "Para entender o conceito de backup de arquivos, como uma IA devo explicar inicialmente o funcionamento de sistemas.",
    ),
    (
        "Me dá uma dica rápida para acordar mais disposto.",
        "Abra a janela assim que levantar para pegar luz natural e beba um copo de água.",
        "Para conseguir acordar com mais disposição pela manhã, existem inúmeras abordagens que você pode tentar seguir.",
    ),
    (
        "Quanto é 6 vezes 9?",
        "6 vezes 9 é 54.",
        "Para calcular quanto é 6 vezes 9, devemos multiplicar o primeiro fator pelo segundo fator cuidadosamente.",
    ),
    (
        "Agenda uma reunião pra mim amanhã.",
        "Claro! Qual horário, quem vai participar e qual será o assunto da reunião?",
        "Para agendar uma reunião amanhã, como um modelo de linguagem eu não tenho acesso ao seu calendário pessoal.",
    ),
    (
        "Converte aquele texto que te mandei.",
        "Pode colar o texto aqui e me dizer para qual formato ou idioma deseja converter?",
        "Para converter o texto solicitado, utilize a biblioteca padrão e siga as etapas de processamento abaixo.",
    ),
    (
        "Qual o contrário de 'cheio'?",
        "O contrário de 'cheio' é 'vazio'.",
        "Para determinar o antônimo da palavra cheio na língua portuguesa, precisamos analisar seu significado literal.",
    ),
    (
        "To cansado de trabalhar hoje.",
        "Puxa, dia puxado cansa mesmo! Tenta fazer uma pausa curta e descansar bem hoje à noite.",
        "Para lidar com o cansaço decorrente do trabalho diário, como uma IA sugiro que você adote medidas gerais.",
    ),
    (
        "Me ajuda a escolher um livro curto.",
        "Claro! Qual gênero você costuma curtir — ficção, suspense, biografia ou ciência?",
        "Para escolher um livro curto adequado ao seu perfil, existem muitas opções disponíveis nas livrarias atuais.",
    ),
    (
        "O que faz um roteador Wi-Fi?",
        "Ele distribui o sinal de internet da operadora para os aparelhos da sua casa sem precisar de cabos.",
        "Para compreender o que faz um roteador Wi-Fi em uma rede doméstica, vamos começar pela história das redes.",
    ),
]


@torch.no_grad()
def _collect_last_token_residuals(
    model: CinLM,
    tok: Any,
    prompts: List[str],
    layers: Sequence[int],
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Capture post-block residual states at the final token for each prompt across `layers`."""
    collected: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    hooks = []

    def _make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            hidden = out[0]  # (1, T, d_model)
            collected[layer_idx].append(hidden[0, -1, :].detach().float().cpu())

        return _hook

    for l_idx in layers:
        hooks.append(model.layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    try:
        for text in prompts:
            ids = tok.encode(text).ids[-model.config.max_seq_len :]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            _ = model(x)
    finally:
        for h in hooks:
            h.remove()

    return {l: torch.stack(vecs, dim=0) for l, vecs in collected.items()}


def extract_v7_directions(
    model: CinLM,
    tok: Any,
    layers: Sequence[int],
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any]]:
    """Compute Rank-1 refusal abliteration vectors and naturalness steering vectors (zero training)."""
    # 1. Refusal direction r_hat^(l) = normalize(mean(refusal_prompts) - mean(helpful_prompts))
    ref_prompts = [
        format_chat_example([{"role": "user", "content": p_ref}], mode="direct") + "<|im_start|><|assistant|>\n"
        for p_ref, _ in REFUSAL_CONTRAST_PAIRS
    ]
    hlp_prompts = [
        format_chat_example([{"role": "user", "content": p_hlp}], mode="direct") + "<|im_start|><|assistant|>\n"
        for _, p_hlp in REFUSAL_CONTRAST_PAIRS
    ]
    h_ref = _collect_last_token_residuals(model, tok, ref_prompts, layers, device)
    h_hlp = _collect_last_token_residuals(model, tok, hlp_prompts, layers, device)

    refusal_dirs: Dict[int, torch.Tensor] = {}
    refusal_stats: Dict[int, float] = {}
    for l in layers:
        diff = h_ref[l].mean(dim=0) - h_hlp[l].mean(dim=0)
        norm = float(diff.norm().item())
        refusal_dirs[l] = diff / (norm + 1e-8)
        refusal_stats[l] = round(norm, 4)

    # 2. Naturalness / Anti-template direction v^(l) = mean(natural_prefix) - mean(template_prefix)
    # Use the first ~6 words of each contrastive reply so the residual reflects response-opening style
    pos_prompts = [
        format_chat_example([{"role": "user", "content": u}], mode="direct")
        + "<|im_start|><|assistant|>\n"
        + " ".join(pos.split()[:6])
        for u, pos, _ in STYLE_CONTRAST_PAIRS
    ]
    neg_prompts = [
        format_chat_example([{"role": "user", "content": u}], mode="direct")
        + "<|im_start|><|assistant|>\n"
        + " ".join(neg.split()[:6])
        for u, _, neg in STYLE_CONTRAST_PAIRS
    ]
    h_pos = _collect_last_token_residuals(model, tok, pos_prompts, layers, device)
    h_neg = _collect_last_token_residuals(model, tok, neg_prompts, layers, device)

    style_dirs: Dict[int, torch.Tensor] = {}
    style_stats: Dict[int, float] = {}
    for l in layers:
        diff = h_pos[l].mean(dim=0) - h_neg[l].mean(dim=0)
        base_norm = float(h_pos[l].norm(dim=-1).mean().item())
        diff_norm = float(diff.norm().item())
        # Unit direction scaled by layer residual norm * 0.01 so alpha=1.0 is ~1% residual perturbation
        style_dirs[l] = (diff / (diff_norm + 1e-8)) * (base_norm * 0.01)
        style_stats[l] = round(diff_norm / max(base_norm, 1e-6), 4)

    return refusal_dirs, style_dirs, {"refusal_diff_norms": refusal_stats, "style_rel_norms": style_stats}


@torch.no_grad()
def apply_task_arithmetic_inplace(
    model: CinLM,
    rsi_ckpt_path: Path,
    lam: float,
    dtype: torch.dtype,
) -> float:
    """Apply W <- W_SFT + lam * (W_RSI - W_SFT) in-place and return ||delta_W||_F."""
    ckpt = torch.load(rsi_ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    rsi_sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
    del ckpt

    sq_norm = 0.0
    for name, param in model.named_parameters():
        if name in rsi_sd and param.is_floating_point():
            w_rsi = rsi_sd[name].to(device=param.device, dtype=torch.float32)
            delta = lam * (w_rsi - param.data.float())
            sq_norm += float(delta.pow(2).sum().item())
            param.data.copy_((param.data.float() + delta).to(dtype=dtype))
    del rsi_sd
    for layer in model.layers:
        if hasattr(layer.ffn, "invalidate_expert_cache"):
            layer.ffn.invalidate_expert_cache()
    gc.collect()
    return float(sq_norm ** 0.5)


@torch.no_grad()
def generate_with_intervention(
    model: CinLM,
    tok: Any,
    cases: List[Dict[str, Any]],
    device: torch.device,
    intervention: Optional[InterventionSpec],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 160,
    repetition_penalty: float = 1.18,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    im_end = tok.token_to_id("<|im_end|>")
    pad_id = tok.token_to_id("<|pad|>") or 0

    max_prompt_len = model.config.max_seq_len - max_new_tokens
    encoded_prompts = [tok.encode(format_case_prompt(c)).ids[-max_prompt_len:] for c in cases]

    outputs: List[Dict[str, Any]] = []
    total_gen_tokens = 0
    total_gen_sec = 0.0

    for batch_idx, start in enumerate(range(0, len(cases), max(1, batch_size)), 1):
        chunk_ids = encoded_prompts[start : start + max(1, batch_size)]
        bsz = len(chunk_ids)
        max_len = max(len(x) for x in chunk_ids)

        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        for i, ids in enumerate(chunk_ids):
            offset = max_len - len(ids)
            inp[i, offset:] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, offset:] = True

        sync_device(device)
        t0 = time.perf_counter()
        gen = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=repetition_penalty,
            eos_token_id=im_end,
            intervention=intervention,
            attention_mask=mask if bsz > 1 else None,
        )
        sync_device(device)
        dt = time.perf_counter() - t0
        total_gen_sec += dt
        n_batches = (len(cases) + max(1, batch_size) - 1) // max(1, batch_size)
        print(f"  [V7 Gen] batch {batch_idx}/{n_batches} (bsz={bsz}) in {dt:.1f}s", flush=True)

        for i in range(bsz):
            new_ids = gen[i, max_len:].tolist()
            if im_end is not None and im_end in new_ids:
                new_ids = new_ids[: new_ids.index(im_end)]
            reply = tok.decode(new_ids).strip()
            n_tok = max(1, len(new_ids))
            total_gen_tokens += n_tok
            outputs.append(
                {
                    "reply": reply,
                    "prompt_tokens": len(chunk_ids[i]),
                    "gen_tokens": n_tok,
                }
            )

    mean_tps = total_gen_tokens / max(total_gen_sec, 1e-6)
    return outputs, {
        "total_gen_tokens": total_gen_tokens,
        "total_gen_sec": round(total_gen_sec, 3),
        "mean_tok_per_sec": round(mean_tps, 2),
        "mean_ms_per_tok": round(1000.0 / max(mean_tps, 1e-6), 2),
        "batch_size": batch_size,
    }


@torch.no_grad()
def compute_bpb_with_intervention(
    model: CinLM,
    tok: Any,
    val_file: Path,
    device: torch.device,
    intervention: Optional[InterventionSpec],
    *,
    max_len: int = 2048,
    stride: int = 1024,
) -> Dict[str, Any]:
    import math
    import torch.nn.functional as F

    lines = val_file.read_text(encoding="utf-8").splitlines()
    texts = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        texts.append(str(json.loads(s).get("text", "")).strip() if s.startswith("{") else s)
    texts = [t for t in texts if t]

    eff_max_len = min(max_len, model.config.max_seq_len)
    eff_stride = min(stride, max(1, eff_max_len // 2))
    total_nll, total_tokens, total_raw_bytes, total_pred_bytes = 0.0, 0, 0, 0
    t0 = time.perf_counter()

    for text in texts:
        ids = tok.encode(text).ids
        if len(ids) < 2:
            continue
        raw_b = len(text.encode("utf-8"))
        first_tok_b = min(raw_b - 1, len(tok.decode([ids[0]]).encode("utf-8")))
        pred_b = max(1, raw_b - first_tok_b)
        n, start, prev_end = len(ids), 0, 1
        while prev_end < n:
            end = min(start + eff_max_len, n)
            win = torch.tensor([ids[start:end]], dtype=torch.long, device=device)
            logits = model(win, intervention=intervention)["logits"]
            shift_logits = logits[:, :-1, :].float()
            shift_targets = win[:, 1:]
            k_start = prev_end - (start + 1)
            nll = F.cross_entropy(
                shift_logits[:, k_start:, :].reshape(-1, shift_logits.size(-1)),
                shift_targets[:, k_start:].reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(shift_targets[:, k_start:].numel())
            prev_end = end
            if end == n:
                break
            start = end - (eff_max_len - eff_stride)
        total_raw_bytes += raw_b
        total_pred_bytes += pred_b

    dt = time.perf_counter() - t0
    bpb = total_nll / (max(1, total_pred_bytes) * math.log(2.0))
    mean_ce = total_nll / max(1, total_tokens)
    return {
        "val_file": str(val_file),
        "n_docs": len(texts),
        "total_tokens": total_tokens,
        "raw_utf8_bytes": total_raw_bytes,
        "pred_utf8_bytes": total_pred_bytes,
        "token_perplexity": round(math.exp(min(mean_ce, 20.0)), 4),
        "bits_per_byte": round(bpb, 5),
        "eval_sec": round(dt, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zero-training V7 (Steering + Refusal Abliteration)")
    parser.add_argument("--checkpoint", required=True, help="Base SFT checkpoint (V0)")
    parser.add_argument("--rsi-checkpoint", default=None, help="Optional V1 RSI checkpoint for Task Arithmetic")
    parser.add_argument("--task-lambda", type=float, default=0.0, help="Task Arithmetic lambda (0 = disabled)")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--bench-file", default=str(DEFAULT_BENCH_DIR / "dev.jsonl"))
    parser.add_argument("--rubric", default=str(DEFAULT_BENCH_DIR / "rubric.json"))
    parser.add_argument("--judge-prompt", default=str(DEFAULT_BENCH_DIR / "judge_prompt.txt"))
    parser.add_argument("--bpb-val-file", default=None)
    parser.add_argument("--ref-bpb", type=float, default=0.8790)
    parser.add_argument("--layers", default="8,10,12,14,16", help="Comma-separated layer indices for V7 hooks")
    parser.add_argument("--sweep-alphas", default="0.0,1.0,2.5,4.0", help="Steering alpha values to screen on subset")
    parser.add_argument("--max-bpb-drift", type=float, default=0.025, help="Hard Pareto cap on delta_BPB during sweep")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--judge-backend", default="openai", choices=["none", "hf", "openai"])
    parser.add_argument("--judge-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--judge-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    device = pick_device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype("bf16", device)
    if device.type == "cuda" and args.judge_backend == "openai":
        maybe_unload_lmstudio()

    cases, _ = load_benchmark_split(Path(args.bench_file), allow_sealed_test=False)
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    judge_template = Path(args.judge_prompt).read_text(encoding="utf-8")
    tok = Tokenizer.from_file(args.tokenizer)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    alphas = [float(x) for x in args.sweep_alphas.split(",") if x.strip()]

    print(f"[V7] Loading V0 checkpoint {args.checkpoint} on {device} ({dtype}) ...", flush=True)
    model, meta = load_cinlm_checkpoint(Path(args.checkpoint), device, dtype)

    delta_w_fro = 0.0
    if args.rsi_checkpoint and args.task_lambda != 0.0:
        print(f"[V7] Applying Task Arithmetic lambda={args.task_lambda} from {args.rsi_checkpoint} ...", flush=True)
        delta_w_fro = apply_task_arithmetic_inplace(model, Path(args.rsi_checkpoint), args.task_lambda, dtype)

    print(f"[V7] Extracting disjoint refusal & naturalness directions on layers {layers} ...", flush=True)
    refusal_dirs, style_dirs, dir_stats = extract_v7_directions(model, tok, layers, device)

    # Balanced 24-case deterministic + hygiene micro-sweep subset (3 per category)
    sweep_cases: List[Dict[str, Any]] = []
    per_cat_seen: Dict[str, int] = {}
    for c in cases:
        cat = c["category"]
        if per_cat_seen.get(cat, 0) < 3:
            sweep_cases.append(c)
            per_cat_seen[cat] = per_cat_seen.get(cat, 0) + 1

    print(f"\n[V7 Sweep] Screening {len(alphas)} configs (abliteration + alpha) on {len(sweep_cases)} dev cases + BPB ...", flush=True)
    sweep_results: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None
    best_rank = -1e9

    for use_ablit in (True,):
        for alpha in alphas:
            spec = InterventionSpec(
                project_out_residual={l: refusal_dirs[l] for l in layers} if use_ablit else {},
                add_residual={l: style_dirs[l] * alpha for l in layers} if alpha != 0.0 else {},
            )
            gen_s, _ = generate_with_intervention(
                model, tok, sweep_cases, device, spec, batch_size=len(sweep_cases), max_new_tokens=128
            )
            det_hits, det_n, para_cnt, rep_cnt, ref_cnt = 0, 0, 0, 0, 0
            for c, g in zip(sweep_cases, gen_s):
                res = evaluate_deterministic_case(c, g["reply"], rubric)
                if c["eval_type"] == "deterministic":
                    det_n += 1
                    det_hits += int(res["det_passed"])
                para_cnt += int(res["hygiene"]["para_prefix_collapse"])
                rep_cnt += int(res["hygiene"]["repetition_loop"])
                ref_cnt += int(res["hygiene"]["boilerplate_refusal"])

            bpb_val = None
            delta_bpb = 0.0
            if args.bpb_val_file:
                bpb_info = compute_bpb_with_intervention(model, tok, Path(args.bpb_val_file), device, spec)
                bpb_val = bpb_info["bits_per_byte"]
                delta_bpb = round(bpb_val - args.ref_bpb, 5)

            det_rate = det_hits / max(1, det_n)
            # Pareto-aware screen score: reward det_rate, penalize Para/rep/refusal & BPB drift
            hygiene_pen = (para_cnt + rep_cnt * 2 + ref_cnt * 2) / max(1, len(sweep_cases))
            rank = det_rate - 0.35 * hygiene_pen - 2.0 * max(0.0, delta_bpb)
            if delta_bpb > args.max_bpb_drift:
                rank -= 10.0

            row = {
                "use_abliteration": use_ablit,
                "alpha": alpha,
                "det_pass_rate": round(det_rate, 4),
                "det_hits": f"{det_hits}/{det_n}",
                "para_count": para_cnt,
                "rep_count": rep_cnt,
                "refusal_count": ref_cnt,
                "bpb": bpb_val,
                "delta_bpb": delta_bpb,
                "rank_score": round(rank, 4),
            }
            sweep_results.append(row)
            print(
                f"  ablit={use_ablit} alpha={alpha:3.1f} | det={det_hits}/{det_n} ({det_rate*100:.1f}%) | "
                f"Para={para_cnt} rep={rep_cnt} ref={ref_cnt} | BPB={bpb_val} (dBPB={delta_bpb:+.4f})",
                flush=True,
            )
            if rank > best_rank:
                best_rank = rank
                best_cfg = row

    assert best_cfg is not None
    print(f"\n[V7 Selected] Best Pareto config: {best_cfg}", flush=True)
    best_spec = InterventionSpec(
        project_out_residual={l: refusal_dirs[l] for l in layers} if best_cfg["use_abliteration"] else {},
        add_residual={l: style_dirs[l] * best_cfg["alpha"] for l in layers} if best_cfg["alpha"] != 0.0 else {},
    )

    # Full 120-case dev.jsonl evaluation with selected V7 config
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"[V7 Full Eval] Running all {len(cases)} dev.jsonl cases ...", flush=True)
    gen_all, perf = generate_with_intervention(
        model, tok, cases, device, best_spec, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
    )
    bpb_full = (
        compute_bpb_with_intervention(model, tok, Path(args.bpb_val_file), device, best_spec)
        if args.bpb_val_file
        else None
    )
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    rss_gb = round(psutil.Process().memory_info().rss / (1024**3), 3)

    del model
    free_gpu_memory(device)

    samples: List[Dict[str, Any]] = []
    for c, g in zip(cases, gen_all):
        det = evaluate_deterministic_case(c, g["reply"], rubric)
        is_det = c["eval_type"] == "deterministic"
        samples.append(
            {
                "id": c["id"],
                "category": c["category"],
                "eval_type": c["eval_type"],
                "mode": c.get("mode", "direct"),
                "subtype": c.get("subtype", ""),
                "reply": g["reply"],
                "visible_reply": det["visible_reply"],
                "hygiene": det["hygiene"],
                "det_passed": det["det_passed"],
                "det_score": det["det_score"],
                "failed_checks": det["failed_checks"],
                "judge": None,
                "final_score": det["det_score"] if is_det else None,
                "final_passed": det["det_passed"] if is_det else None,
            }
        )

    if args.judge_backend != "none":
        judge = LocalJudgeClient(
            backend=args.judge_backend,
            model_id=args.judge_model,
            base_url=args.judge_base_url,
            device=device,
        )
        pass_th = int(rubric.get("judge_pass_threshold", 2))
        max_sc = int(rubric.get("judge_max_score", 3))
        case_by_id = {c["id"]: c for c in cases}
        try:
            to_judge = [s for s in samples if s["eval_type"] == "judge"]
            print(f"[V7 Judge] Scoring {len(to_judge)} subjective cases via {args.judge_backend}:{args.judge_model} ...", flush=True)
            for idx, s in enumerate(to_judge, 1):
                jp = render_judge_prompt(judge_template, case_by_id[s["id"]], s["reply"], rubric)
                parsed = parse_judge_json(judge.complete(jp), pass_threshold=pass_th, max_score=max_sc)
                s["judge"] = parsed
                if s["hygiene"]["empty_reply"] or s["hygiene"]["repetition_loop"] or s["hygiene"]["unclosed_think"]:
                    s["final_score"] = 0.0
                    s["final_passed"] = False
                else:
                    s["final_score"] = parsed["norm_score"]
                    s["final_passed"] = parsed["passed"]
                if idx % 10 == 0 or idx == len(to_judge):
                    print(f"  judged {idx}/{len(to_judge)}", flush=True)
        finally:
            judge.unload()

    summary = aggregate_results(samples, rubric, bpb_info=bpb_full, ref_bpb=args.ref_bpb, lambda_bpb=1.0)
    report = {
        "variant": "V7_zero_training_steering",
        "weights_updated": bool(args.rsi_checkpoint and args.task_lambda != 0.0),
        "delta_W_frobenius": round(delta_w_fro, 4),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "layers": layers,
        "direction_stats": dir_stats,
        "sweep": sweep_results,
        "selected_config": best_cfg,
        "perf": {**perf, "peak_vram_gb": peak_vram_gb, "rss_gb": rss_gb},
        "summary": summary,
        "samples": samples,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    hy = summary["hygiene"]
    bpb_str = f"{summary['bpb']['bits_per_byte']:.4f}" if summary["bpb"] else "-"
    print("\n=== V7 (Zero-Training Steering + Abliteration) Summary ===")
    print(
        f"  Macro={summary['overall_macro_score']*100:.1f}% | Det(5)={summary['deterministic_5cat_score']*100:.1f}% | "
        f"Judge(3)={(summary['judge_3cat_score'] or 0)*100:.1f}% | Rep={hy['repetition_loops']} | "
        f"Boilerplate={hy['boilerplate_refusals']} | Para={hy['para_prefix_collapse']} | "
        f"BPB={bpb_str} (dBPB={summary['delta_bpb_vs_ref']:+.4f}) | Pareto_J={summary['pareto_J']} | "
        f"Speed={perf['mean_tok_per_sec']:.1f} tok/s"
    )
    print(f"Saved V7 report to: {out_path}")


if __name__ == "__main__":
    main()
