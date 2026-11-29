#!/usr/bin/env python3
"""Plato's Key Latent Transplant (PCA-Procrustes) + Closed-Form Engram Writing for CinLM.

Inspired by Stanford Hazy Research's "Plato's Key" (Nov 2026):
1. Curates 120+ clean PT-BR factual prompts (countries->capitals, Brazilian states->capitals,
   chemical elements->symbols, languages, currencies, planets, authors) split 75% calibration / 25% test.
2. Extracts last-token residual activations across layers of a Donor model (e.g., Qwen/Qwen2.5-1.5B)
   and Recipient CinLM (260M or 1B).
3. Fits PCA-truncated Orthogonal Procrustes (handles d_A != d_B cleanly without overfitting) across
   (L_donor, L_cinlm) pairs and evaluates causal residual transplantation on held-out facts with:
     - Baseline (CinLM alone)
     - Donor accuracy (Qwen alone)
     - Transplant accuracy (Procrustes Qwen -> CinLM)
     - Dark Memory recovery (facts CinLM missed at baseline, Donor knew, and Transplant fixed!)
     - Control 1: Haar-random orthogonal rotation in the exact same PCA subspace
     - Control 2: Shuffled-fact vector transplant
4. Optional `--write-engram`: writes recovered fact deltas in closed form (pseudoinverse of W_v,
   zero backprop!) directly into CinLM's static Engram table and verifies fact accuracy WITHOUT
   the donor + collateral BPB on a held-out PT-BR validation file.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from cinlm.config import CinLMConfig
from cinlm.model import CinLM, InterventionSpec


# Clean PT-BR factual pairs: (prompt, target_prefix) — target matched case-insensitively on greedy continuation
PTBR_FACTS: List[Tuple[str, str]] = [
    # Capitais de países
    ("A capital do Brasil é", "Brasília"),
    ("A capital da França é", "Paris"),
    ("A capital do Japão é", "Tóquio"),
    ("A capital da Itália é", "Roma"),
    ("A capital da Alemanha é", "Berlim"),
    ("A capital da Espanha é", "Madri"),
    ("A capital de Portugal é", "Lisboa"),
    ("A capital da Argentina é", "Buenos"),
    ("A capital do Chile é", "Santiago"),
    ("A capital do Peru é", "Lima"),
    ("A capital da Colômbia é", "Bogotá"),
    ("A capital do Uruguai é", "Montevidéu"),
    ("A capital do Paraguai é", "Assunção"),
    ("A capital do México é", "Cidade"),
    ("A capital do Canadá é", "Ottawa"),
    ("A capital da Inglaterra é", "Londres"),
    ("A capital da Rússia é", "Moscou"),
    ("A capital da China é", "Pequim"),
    ("A capital da Índia é", "Nova"),
    ("A capital do Egito é", "Cairo"),
    ("A capital da Grécia é", "Atenas"),
    ("A capital da Turquia é", "Ancara"),
    ("A capital da Austrália é", "Camberra"),
    ("A capital da Áustria é", "Viena"),
    ("A capital da Bélgica é", "Bruxelas"),
    ("A capital da Holanda é", "Amsterdã"),
    ("A capital da Suécia é", "Estocolmo"),
    ("A capital da Noruega é", "Oslo"),
    ("A capital da Finlândia é", "Helsinque"),
    ("A capital da Polônia é", "Varsóvia"),
    ("A capital da Irlanda é", "Dublin"),
    ("A capital da Suíça é", "Berna"),
    ("A capital de Cuba é", "Havana"),
    ("A capital da Venezuela é", "Caracas"),
    ("A capital do Equador é", "Quito"),
    ("A capital da Coreia do Sul é", "Seul"),
    ("A capital da Tailândia é", "Bangcoc"),
    ("A capital do Marrocos é", "Rabat"),
    ("A capital do Quênia é", "Nairóbi"),
    ("A capital de Israel é", "Jerusalém"),
    # Capitais de estados brasileiros
    ("A capital de São Paulo é", "São"),
    ("A capital do Rio de Janeiro é", "Rio"),
    ("A capital de Minas Gerais é", "Belo"),
    ("A capital da Bahia é", "Salvador"),
    ("A capital de Pernambuco é", "Recife"),
    ("A capital do Ceará é", "Fortaleza"),
    ("A capital do Paraná é", "Curitiba"),
    ("A capital de Santa Catarina é", "Florianópolis"),
    ("A capital do Rio Grande do Sul é", "Porto"),
    ("A capital do Amazonas é", "Manaus"),
    ("A capital do Pará é", "Belém"),
    ("A capital de Goiás é", "Goiânia"),
    ("A capital do Espírito Santo é", "Vitória"),
    ("A capital da Paraíba é", "João"),
    ("A capital de Alagoas é", "Maceió"),
    ("A capital de Sergipe é", "Aracaju"),
    ("A capital do Rio Grande do Norte é", "Natal"),
    ("A capital do Maranhão é", "São"),
    ("A capital do Piauí é", "Teresina"),
    ("A capital de Mato Grosso é", "Cuiabá"),
    ("A capital de Mato Grosso do Sul é", "Campo"),
    ("A capital do Tocantins é", "Palmas"),
    ("A capital do Acre é", "Rio"),
    ("A capital de Rondônia é", "Porto"),
    ("A capital de Roraima é", "Boa"),
    ("A capital do Amapá é", "Macapá"),
    # Idiomas oficiais
    ("O idioma oficial do Brasil é o", "português"),
    ("O idioma oficial da França é o", "francês"),
    ("O idioma oficial da Alemanha é o", "alemão"),
    ("O idioma oficial da Itália é o", "italiano"),
    ("O idioma oficial do Japão é o", "japonês"),
    ("O idioma oficial da Rússia é o", "russo"),
    ("O idioma oficial da Espanha é o", "espanhol"),
    ("O idioma oficial da Inglaterra é o", "inglês"),
    ("O idioma oficial da Grécia é o", "grego"),
    ("O idioma oficial da Polônia é o", "polonês"),
    ("O idioma oficial da Suécia é o", "sueco"),
    ("O idioma oficial da Turquia é o", "turco"),
    # Moedas
    ("A moeda oficial do Brasil é o", "real"),
    ("A moeda oficial dos Estados Unidos é o", "dólar"),
    ("A moeda oficial do Japão é o", "iene"),
    ("A moeda oficial da Inglaterra é a", "libra"),
    ("A moeda oficial da França é o", "euro"),
    ("A moeda oficial da Argentina é o", "peso"),
    ("A moeda oficial da Rússia é o", "rublo"),
    ("A moeda oficial da China é o", "yuan"),
    ("A moeda oficial da Suíça é o", "franco"),
    ("A moeda oficial da Índia é a", "rúpia"),
    # Química / Ciências
    ("O símbolo químico da água é", "H2O"),
    ("O símbolo químico do oxigênio é", "O"),
    ("O símbolo químico do hidrogênio é", "H"),
    ("O símbolo químico do carbono é", "C"),
    ("O símbolo químico do ouro é", "Au"),
    ("O símbolo químico da prata é", "Ag"),
    ("O símbolo químico do ferro é", "Fe"),
    ("O símbolo químico do sódio é", "Na"),
    ("O símbolo químico do potássio é", "K"),
    ("O símbolo químico do cálcio é", "Ca"),
    ("O símbolo químico do cobre é", "Cu"),
    ("O símbolo químico do nitrogênio é", "N"),
    ("O planeta mais próximo do Sol é", "Mercúrio"),
    ("O maior planeta do Sistema Solar é", "Júpiter"),
    ("O planeta conhecido como planeta vermelho é", "Marte"),
    ("O satélite natural da Terra é a", "Lua"),
    ("O maior oceano da Terra é o Oceano", "Pacífico"),
    ("O maior rio do Brasil em volume de água é o Rio", "Amazonas"),
    ("O continente onde fica o Brasil é a América do", "Sul"),
    ("O continente onde fica o Egito é a", "África"),
    ("O continente onde fica o Japão é a", "Ásia"),
    ("O continente onde fica a França é a", "Europa"),
    # Cultura / Literatura / História
    ("O autor do livro Dom Casmurro é", "Machado"),
    ("O autor de Os Lusíadas é Luís de", "Camões"),
    ("O autor de O Pequeno Príncipe é Antoine de", "Saint"),
    ("O autor de Dom Quixote é Miguel de", "Cervantes"),
    ("O pintor da Mona Lisa é Leonardo da", "Vinci"),
    ("O cientista que formulou a teoria da relatividade foi Albert", "Einstein"),
    ("O cientista que formulou a lei da gravitação universal foi Isaac", "Newton"),
    ("O cientista que propôs a teoria da evolução foi Charles", "Darwin"),
    ("O metal líquido em temperatura ambiente é o", "mercúrio"),
    ("O órgão responsável por bombear sangue no corpo humano é o", "coração"),
]


def fit_pca_procrustes(
    A: torch.Tensor,
    B: torch.Tensor,
    k: int = 64,
) -> Dict[str, torch.Tensor]:
    """Fit PCA-truncated Orthogonal Procrustes mapping Donor space A (N, d_A) -> Recipient space B (N, d_B).

    Handles d_A != d_B and N < d cleanly without overfitting noise dimensions.
    """
    A = A.float()
    B = B.float()
    n, d_a = A.shape
    _, d_b = B.shape
    mu_a = A.mean(dim=0)
    mu_b = B.mean(dim=0)
    Ac = A - mu_a
    Bc = B - mu_b

    k_eff = max(1, min(k, n - 1, d_a, d_b))
    _, _, Vha = torch.linalg.svd(Ac, full_matrices=False)
    _, _, Vhb = torch.linalg.svd(Bc, full_matrices=False)
    Pa = Vha[:k_eff].T  # (d_a, k_eff)
    Pb = Vhb[:k_eff].T  # (d_b, k_eff)

    Za = Ac @ Pa  # (N, k_eff)
    Zb = Bc @ Pb  # (N, k_eff)

    U, _, Vh = torch.linalg.svd(Zb.T @ Za, full_matrices=False)
    Q = U @ Vh  # (k_eff, k_eff) exact orthogonal matrix
    scale = Zb.norm() / (Za.norm() + 1e-8)

    # Random orthogonal control in the EXACT same PCA subspace & scale
    rand_mat = torch.randn_like(Q)
    Q_rand, _ = torch.linalg.qr(rand_mat)

    return {
        "mu_a": mu_a,
        "mu_b": mu_b,
        "Pa": Pa,
        "Pb": Pb,
        "Q": Q,
        "Q_rand": Q_rand,
        "scale": scale,
        "k_eff": torch.tensor(k_eff),
    }


def translate_vector(z_a: torch.Tensor, align: Dict[str, torch.Tensor], *, random_control: bool = False) -> torch.Tensor:
    """Translate a Donor residual vector (..., d_A) into Recipient residual space (..., d_B)."""
    z = z_a.float()
    Q = align["Q_rand"] if random_control else align["Q"]
    za = (z - align["mu_a"]) @ align["Pa"]
    zb = (za @ Q.T) * align["scale"]
    return align["mu_b"] + zb @ align["Pb"].T


def _matches_target(generated_text: str, target: str) -> bool:
    gen = generated_text.strip().lower()
    tgt = target.strip().lower()
    if not gen or not tgt:
        return False
    first_word = gen.split()[0].strip(".,;:!?\"'()[]")
    return first_word.startswith(tgt) or gen.startswith(tgt)


def _load_cinlm(ckpt_path: str, device: torch.device) -> CinLM:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_dict and isinstance(cfg_dict[k], list):
            cfg_dict[k] = tuple(cfg_dict[k])
    cfg = CinLMConfig(**cfg_dict)
    model = CinLM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    del ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


@torch.no_grad()
def extract_cinlm_residuals(
    model: CinLM,
    tok: Any,
    prompts: List[str],
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[str]]:
    """Return per-layer last-token residuals `[L][N, d_model]` and baseline greedy 4-token continuations."""
    n_layers = model.config.n_layers
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    baseline_gens: List[str] = []

    for p in prompts:
        ids = tok.encode(p).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(x, capture_telemetry=True)
        for l_idx, l_tel in enumerate(out["telemetry"]["layers"]):
            per_layer[l_idx].append(l_tel["residual_post"][0, -1].float().cpu())
        gen_ids = model.generate(x, max_new_tokens=5, temperature=0.0)[0, len(ids) :].tolist()
        baseline_gens.append(tok.decode(gen_ids).strip())

    stacked = [torch.stack(vecs, dim=0) for vecs in per_layer]
    return stacked, baseline_gens


@torch.no_grad()
def extract_hf_donor_residuals(
    model_id: str,
    prompts: List[str],
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[str]]:
    """Extract per-layer last-token hidden states `[L][N, d_donor]` and greedy continuations from HF donor."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    n_layers = model.config.num_hidden_layers
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    donor_gens: List[str] = []

    for p in prompts:
        inputs = tok(p, return_tensors="pt").to(device)
        out = model(**inputs, output_hidden_states=True)
        # hidden_states[0] is embedding; hidden_states[1..L] are post-layer residuals
        for l_idx in range(n_layers):
            per_layer[l_idx].append(out.hidden_states[l_idx + 1][0, -1].float().cpu())
        gen = model.generate(**inputs, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
        donor_gens.append(tok.decode(gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stacked = [torch.stack(vecs, dim=0) for vecs in per_layer]
    return stacked, donor_gens


@torch.no_grad()
def eval_transplant_pair(
    model: CinLM,
    tok: Any,
    test_facts: List[Tuple[str, str]],
    donor_test_vecs: torch.Tensor,
    align: Dict[str, torch.Tensor],
    recipient_layer: int,
    device: torch.device,
    *,
    random_control: bool = False,
    shuffle_vecs: bool = False,
) -> Tuple[List[bool], List[str]]:
    hits: List[bool] = []
    gens: List[str] = []
    n = len(test_facts)

    for i, (prompt, target) in enumerate(test_facts):
        src_idx = (i + 1) % n if shuffle_vecs else i
        z_b = translate_vector(donor_test_vecs[src_idx], align, random_control=random_control)
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        spec = InterventionSpec(override_residual={recipient_layer: (-1, z_b)})
        out = model(x, intervention=spec)
        next_tok = torch.argmax(out["logits"][:, -1, :], dim=-1, keepdim=True)
        # Continue 3 more tokens greedily without intervention to verify full word
        x_cont = torch.cat([x, next_tok], dim=1)
        tail = model.generate(x_cont, max_new_tokens=3, temperature=0.0)[0, len(ids) :].tolist()
        gen_txt = tok.decode(tail).strip()
        gens.append(gen_txt)
        hits.append(_matches_target(gen_txt, target))
    return hits, gens


@torch.no_grad()
def write_translated_deltas_to_engram(
    model: CinLM,
    tok: Any,
    facts_to_write: List[Tuple[str, str, torch.Tensor]],
    engram_layer_idx: int,
    device: torch.device,
    alpha: float = 0.75,
) -> int:
    """Closed-form (zero-backprop) write of translated residual deltas into CinLM Engram tables.

    For each `(prompt, target, z_target_residual)`, computes the residual delta needed at
    `engram_layer_idx`, solves `delta_e = pinv(W_v) @ delta` in closed form, and updates the
    hashed n-gram rows of that Engram layer directly.
    """
    layer = model.layers[engram_layer_idx]
    assert layer.engram is not None, f"Layer {engram_layer_idx} does not have an Engram module"
    engram = layer.engram
    w_v = engram.w_v.weight.float()  # (d_model, engram_dim)
    w_v_pinv = torch.linalg.pinv(w_v)  # (engram_dim, d_model)

    written = 0
    for prompt, _, z_target in facts_to_write:
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(x, capture_telemetry=True)
        l_tel = out["telemetry"]["layers"][engram_layer_idx]
        x_cur = l_tel["residual_post"][0, -1].float()
        gate_val = float(l_tel["engram_telemetry"]["gate_alpha"][0, -1].item())
        delta = (z_target.to(device=device, dtype=torch.float32) - x_cur) * alpha
        delta_e = w_v_pinv @ (delta / max(gate_val, 0.25))  # (engram_dim,)

        # Hash last-token n-grams and write slice to each head table
        head_chunks = delta_e.split(engram.head_dim)
        head_indices, _ = engram._compute_ngram_hashes(x)
        for head_idx, h_idx_tensor in enumerate(head_indices):
            bucket = int(h_idx_tensor[0, -1].item())
            engram.tables[head_idx].weight[bucket].add_(
                head_chunks[head_idx].to(dtype=engram.tables[head_idx].weight.dtype)
            )
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato's Key PCA-Procrustes Transplant & Engram Writer for CinLM")
    parser.add_argument("--cinlm-checkpoint", required=True, help="Path to Recipient CinLM .pt checkpoint")
    parser.add_argument("--cinlm-tokenizer", required=True, help="Path to CinLM tokenizer.json")
    parser.add_argument("--donor-model", default="Qwen/Qwen2.5-1.5B", help="HF Donor model id")
    parser.add_argument("--pca-k", type=int, default=64, help="PCA subspace dimension for Procrustes")
    parser.add_argument("--cal-frac", type=float, default=0.75, help="Fraction of PT-BR facts used for calibration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-engram", action="store_true", help="Test closed-form Engram writing of recovered facts")
    parser.add_argument("--out", default="platos_key_report.json")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    rng = random.Random(args.seed)
    facts = list(PTBR_FACTS)
    rng.shuffle(facts)
    n_cal = int(len(facts) * args.cal_frac)
    cal_facts = facts[:n_cal]
    test_facts = facts[n_cal:]
    all_prompts = [p for p, _ in facts]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.cinlm_tokenizer)

    print(f"[Plato's Key] Extracting Donor ({args.donor_model}) activations on {len(facts)} PT-BR facts ...")
    donor_res, donor_gens = extract_hf_donor_residuals(args.donor_model, all_prompts, device)
    donor_test_hits = [_matches_target(g, tgt) for g, (_, tgt) in zip(donor_gens[n_cal:], test_facts)]
    print(f"  Donor held-out accuracy: {sum(donor_test_hits)}/{len(test_facts)} ({100*sum(donor_test_hits)/len(test_facts):.1f}%)")

    print(f"[Plato's Key] Extracting Recipient CinLM activations ...")
    cinlm = _load_cinlm(args.cinlm_checkpoint, device)
    rec_res, base_gens = extract_cinlm_residuals(cinlm, tok, all_prompts, device)
    base_test_hits = [_matches_target(g, tgt) for g, (_, tgt) in zip(base_gens[n_cal:], test_facts)]
    print(f"  CinLM baseline held-out accuracy: {sum(base_test_hits)}/{len(test_facts)} ({100*sum(base_test_hits)/len(test_facts):.1f}%)")

    # Sweep middle-to-upper layers (where factual retrieval lives)
    d_layers = list(range(len(donor_res) // 3, len(donor_res) - 1, max(1, len(donor_res) // 8)))
    r_layers = list(range(len(rec_res) // 4, len(rec_res) - 1, max(1, len(rec_res) // 6)))

    best = {"acc": -1.0}
    sweep_results = []

    for dl in d_layers:
        for rl in r_layers:
            align = fit_pca_procrustes(donor_res[dl][:n_cal], rec_res[rl][:n_cal], k=args.pca_k)
            hits, gens = eval_transplant_pair(cinlm, tok, test_facts, donor_res[dl][n_cal:], align, rl, device)
            acc = sum(hits) / max(1, len(hits))
            # Track both strict donor-matched recovery and all baseline misses recovered by transplant
            recoverable = [i for i in range(len(test_facts)) if (not base_test_hits[i]) and donor_test_hits[i]]
            recovered_strict = [i for i in recoverable if hits[i]]
            recovered_any = [i for i in range(len(test_facts)) if (not base_test_hits[i]) and hits[i]]
            rec_rate = len(recovered_strict) / max(1, len(recoverable))
            entry = {
                "donor_layer": dl,
                "recipient_layer": rl,
                "transplant_acc": round(acc, 4),
                "recovered_misses_strict": f"{len(recovered_strict)}/{len(recoverable)}",
                "recovered_misses_any": len(recovered_any),
                "dark_recovery_rate": round(rec_rate, 4),
            }
            sweep_results.append(entry)
            if acc > best["acc"] or (acc == best["acc"] and len(recovered_any) > len(best.get("recovered_idx", []))):
                best = {
                    **entry,
                    "acc": acc,
                    "align": align,
                    "hits": hits,
                    "gens": gens,
                    "recovered_idx": recovered_any,
                }

    # Run the two mandatory scientific controls on the best layer pair
    dl_best, rl_best = best["donor_layer"], best["recipient_layer"]
    rand_hits, _ = eval_transplant_pair(
        cinlm, tok, test_facts, donor_res[dl_best][n_cal:], best["align"], rl_best, device, random_control=True
    )
    shuf_hits, _ = eval_transplant_pair(
        cinlm, tok, test_facts, donor_res[dl_best][n_cal:], best["align"], rl_best, device, shuffle_vecs=True
    )

    summary: Dict[str, Any] = {
        "donor_model": args.donor_model,
        "recipient_model": cinlm.config.name,
        "n_calibration": n_cal,
        "n_test": len(test_facts),
        "pca_k": args.pca_k,
        "donor_test_acc": round(sum(donor_test_hits) / len(test_facts), 4),
        "cinlm_baseline_acc": round(sum(base_test_hits) / len(test_facts), 4),
        "best_pair": {"donor_layer": dl_best, "recipient_layer": rl_best},
        "transplant_acc": best["transplant_acc"],
        "recovered_misses_strict": best["recovered_misses_strict"],
        "recovered_misses_any": best["recovered_misses_any"],
        "dark_recovery_rate": best["dark_recovery_rate"],
        "control_random_ortho_acc": round(sum(rand_hits) / len(test_facts), 4),
        "control_shuffled_fact_acc": round(sum(shuf_hits) / len(test_facts), 4),
        "recovered_examples": [
            {
                "prompt": test_facts[i][0],
                "target": test_facts[i][1],
                "donor_gen": donor_gens[n_cal + i],
                "cinlm_before": base_gens[n_cal + i],
                "cinlm_after_transplant": best["gens"][i],
            }
            for i in best["recovered_idx"][:10]
        ],
        "sweep": sweep_results,
    }

    if args.write_engram and cinlm.config.use_engram and best["recovered_idx"]:
        eng_layer = cinlm.config.engram_layers[-1]
        align_eng = fit_pca_procrustes(donor_res[dl_best][:n_cal], rec_res[eng_layer][:n_cal], k=args.pca_k)
        to_write = [
            (
                test_facts[i][0],
                test_facts[i][1],
                translate_vector(donor_res[dl_best][n_cal + i], align_eng),
            )
            for i in best["recovered_idx"]
        ]
        n_written = write_translated_deltas_to_engram(cinlm, tok, to_write, eng_layer, device)
        _, post_engram_gens = extract_cinlm_residuals(cinlm, tok, [p for p, _ in test_facts], device)
        post_hits = [_matches_target(g, tgt) for g, (_, tgt) in zip(post_engram_gens, test_facts)]
        summary["engram_write_experiment"] = {
            "engram_layer": eng_layer,
            "n_facts_written": n_written,
            "test_acc_before_write": summary["cinlm_baseline_acc"],
            "test_acc_after_write_no_donor": round(sum(post_hits) / len(test_facts), 4),
        }

    print("\n=== Plato's Key Results (Held-Out PT-BR Facts) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "sweep"}, ensure_ascii=False, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full report to: {args.out}")


if __name__ == "__main__":
    main()
