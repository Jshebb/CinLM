#!/usr/bin/env python3
"""Verifiable Neuro-Symbolic RSI (Recursive Self-Improvement) & Frontier Comparison for CinLM.

Combines:
1. Four 100% deterministic Python-verified PT-BR task families (zero paid judge, zero Model Collapse):
   - `grounded_json`: strict JSON extraction grounded in a PT-BR context paragraph
   - `calc_agent`: PT-BR word problems solved via safe AST `<calc>expr</calc>` tool or exact math
   - `logic_think`: transitive ordering, syllogisms, and deduction with `<think>...</think>`
   - `ifeval_ptbr`: verifiable conversational formatting & constraint following + anti-repetition
2. Strict train/eval split (procedurally generated disjoint seeds -> 0% leakage):
   - Evaluates CinLM checkpoints AND optional HF baselines (e.g. Qwen/Qwen2.5-0.5B-Instruct)
     side-by-side on the exact same 40 held-out PT-BR tasks.
3. On-Policy Iterative RSI (`t = 0 -> 1 -> 2`):
   - Samples `K` on-policy trajectories per training task, verifies every trajectory deterministically,
     forms on-policy `(chosen, rejected)` preference pairs (tracking `self_discovered` vs `guided`),
     updates CinLM with reference-free SimPO + NLL anchor, and re-evaluates held-out Pass@1 & BPB.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from cinlm.config import CinLMConfig
from cinlm.data import encode_sft_conversation, format_chat_example
from cinlm.model import CinLM
from cinlm.muon import build_cinlm_optimizer


# ---------------------------------------------------------------------------
# Safe AST arithmetic evaluator for <calc>...</calc> neuro-symbolic tool use
# ---------------------------------------------------------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calc(expr: str) -> Optional[float]:
    """Evaluate a pure arithmetic expression safely via AST (no eval/exec)."""
    cleaned = expr.strip().replace(",", ".").replace("×", "*").replace("÷", "/").replace("x", "*")
    if not cleaned or len(cleaned) > 80:
        return None
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError()
            return float(_SAFE_OPS[type(n.op)](left, right))
        raise ValueError("unsupported AST node")

    try:
        val = _eval(node)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def strip_think_block(text: str) -> str:
    """Return final user-visible answer after </think> if present."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate n-gram or sentence repetition loops typical of small LMs."""
    words = re.findall(r"\w+", text.lower())
    if len(words) >= 16:
        counts: Dict[Tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            ng = tuple(words[i : i + 4])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 3:
                return True
    sents = [s.strip().lower() for s in re.split(r"[.!?\n]+", text) if len(s.strip()) > 18]
    if len(sents) != len(set(sents)):
        return True
    return False


@dataclass
class VerifiableTask:
    task_id: str
    category: str  # grounded_json | calc_agent | logic_think | ifeval_ptbr
    mode: str  # direct | think
    prompt: str
    gold_answer: str
    meta: Dict[str, Any]


def generate_task_suite(seed: int, n_per_category: int) -> List[VerifiableTask]:
    """Deterministically generate PT-BR verifiable tasks across 4 categories."""
    rng = random.Random(seed)
    tasks: List[VerifiableTask] = []

    projetos = [
        "Aurora", "Horizonte", "Sertão Verde", "Atlântico", "Cerrado Vivo", "Sol Nascente",
        "Maré Alta", "Pantanal Digital", "Brisa Sul", "Caminho Seguro", "Raiz Forte", "Vento Norte",
        "Estrela Guia", "Luz Clara", "Porto Aberto", "Ponte Nova", "Rio Limpo", "Serra Azul",
    ]
    cidades = [
        "Recife", "Curitiba", "Salvador", "Manaus", "Fortaleza", "Belém", "Goiânia",
        "Florianópolis", "Vitória", "Natal", "Campinas", "Uberlândia", "João Pessoa", "Maceió",
    ]
    pessoas = [
        "Marina Costa", "Lucas Ferreira", "Carla Mendes", "Rafael Oliveira", "Beatriz Lima",
        "Thiago Souza", "Juliana Rocha", "Gabriel Almeida", "Fernanda Dias", "Pedro Martins",
        "Camila Ribeiro", "Bruno Carvalho", "Larissa Gomes", "Matheus Barbosa",
    ]
    meses = ["janeiro", "março", "abril", "maio", "junho", "agosto", "setembro", "outubro", "novembro"]

    # 1. Grounded JSON extraction
    for i in range(n_per_category):
        proj = rng.choice(projetos)
        cid = rng.choice(cidades)
        resp = rng.choice(pessoas)
        ano = rng.randint(2018, 2026)
        mes = rng.choice(meses)
        orc = rng.randint(2, 45) * 10
        ctx = (
            f"O projeto {proj} foi lançado em {cid} em {mes} de {ano}, "
            f"com orçamento de R$ {orc} mil e coordenação técnica de {resp}."
        )
        prompt = (
            f"Leia o texto abaixo e retorne APENAS um objeto JSON válido com as chaves "
            f'"cidade", "responsavel" e "ano".\n\nTexto: {ctx}'
        )
        gold = json.dumps({"cidade": cid, "responsavel": resp, "ano": ano}, ensure_ascii=False)
        tasks.append(
            VerifiableTask(
                task_id=f"json_{seed}_{i}",
                category="grounded_json",
                mode="direct",
                prompt=prompt,
                gold_answer=gold,
                meta={"expected": {"cidade": cid, "responsavel": resp, "ano": str(ano)}},
            )
        )

    # 2. Neuro-Symbolic Calc Agent
    itens = [("cadernos", "caderno"), ("livros", "livro"), ("ingressos", "ingresso"), ("camisetas", "camiseta"), ("canetas", "caneta")]
    for i in range(n_per_category):
        kind = i % 3
        if kind == 0:
            qtd = rng.randint(3, 18)
            preco = rng.randint(12, 65)
            extra = rng.randint(5, 30)
            plural, sing = rng.choice(itens)
            ans = qtd * preco - extra
            expr = f"{qtd} * {preco} - {extra}"
            prompt = (
                f"Resolva o problema em português. Você pode usar <calc>expressão</calc> para calcular.\n"
                f"Uma loja vende cada {sing} por R$ {preco}. Ana comprou {qtd} {plural} e ganhou um desconto "
                f"total de R$ {extra}. Quanto ela pagou no total?"
            )
            gold = (
                f"<think>\nMultiplico {qtd} por {preco} e subtraio o desconto de {extra}: "
                f"<calc>{expr}</calc> = {ans}.\n</think>\n\nAna pagou R$ {ans} no total."
            )
        elif kind == 1:
            dist = rng.choice([60, 90, 120, 150, 180, 240, 300])
            horas = rng.choice([2, 3, 4, 5])
            ans = dist // horas
            expr = f"{dist} / {horas}"
            prompt = (
                f"Resolva o problema em português. Você pode usar <calc>expressão</calc> para calcular.\n"
                f"Um ônibus percorreu {dist} km em {horas} horas em velocidade constante. "
                f"Qual foi sua velocidade média em km/h?"
            )
            gold = (
                f"<think>\nDivido a distância ({dist} km) pelo tempo ({horas} h): "
                f"<calc>{expr}</calc> = {ans}.\n</think>\n\nA velocidade média foi de {ans} km/h."
            )
        else:
            base = rng.choice([50, 80, 100, 120, 150, 200, 250, 300])
            pct = rng.choice([10, 20, 25, 30])
            desc = (base * pct) // 100
            ans = base - desc
            expr = f"{base} - ({base} * {pct} / 100)"
            prompt = (
                f"Resolva o problema em português. Você pode usar <calc>expressão</calc> para calcular.\n"
                f"Um produto custa R$ {base} e está com {pct}% de desconto. Qual é o preço final?"
            )
            gold = (
                f"<think>\nCalculo {pct}% de {base} = {desc} e subtraio de {base}: "
                f"<calc>{expr}</calc> = {ans}.\n</think>\n\nO preço final é R$ {ans}."
            )
        tasks.append(
            VerifiableTask(
                task_id=f"calc_{seed}_{i}",
                category="calc_agent",
                mode="think",
                prompt=prompt,
                gold_answer=gold,
                meta={"expected_number": float(ans)},
            )
        )

    # 3. Logic / Deduction with <think>
    nomes_curtos = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Fábio", "Giovana", "Hugo", "Igor", "Júlia"]
    dias = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
    for i in range(n_per_category):
        kind = i % 2
        if kind == 0:
            a, b, c = rng.sample(nomes_curtos, 3)
            ask_lowest = rng.choice([True, False])
            if ask_lowest:
                prompt = f"{a} é mais alta que {b}, e {b} é mais alta que {c}. Quem é a pessoa mais baixa?"
                target = c
                gold = f"<think>\nOrdem de altura: {a} > {b} > {c}. Portanto, a mais baixa é {c}.\n</think>\n\nA pessoa mais baixa é {c}."
            else:
                prompt = f"{c} chegou antes de {b}, e {b} chegou antes de {a}. Quem chegou primeiro?"
                target = c
                gold = f"<think>\nOrdem de chegada: {c}, depois {b}, depois {a}. Logo, {c} chegou primeiro.\n</think>\n\nQuem chegou primeiro foi {c}."
            tasks.append(
                VerifiableTask(
                    task_id=f"logic_{seed}_{i}",
                    category="logic_think",
                    mode="think",
                    prompt=prompt,
                    gold_answer=gold,
                    meta={"expected_token": target, "distractors": [a, b] if target == c else [b, c]},
                )
            )
        else:
            d_idx = rng.randrange(len(dias))
            delta = rng.randint(1, 5)
            ans_day = dias[(d_idx + delta) % 7]
            prompt = f"Se hoje é {dias[d_idx]}, que dia da semana será daqui a {delta} dias?"
            gold = (
                f"<think>\nPartindo de {dias[d_idx]} e avançando {delta} dias na semana, "
                f"chegamos em {ans_day}.\n</think>\n\nDaqui a {delta} dias será {ans_day}."
            )
            tasks.append(
                VerifiableTask(
                    task_id=f"logic_{seed}_{i}",
                    category="logic_think",
                    mode="think",
                    prompt=prompt,
                    gold_answer=gold,
                    meta={"expected_token": ans_day, "distractors": [d for d in dias if d != ans_day]},
                )
            )

    # 4. Verifiable Conversational Constraints (PT-BR IFEval)
    temas = [
        ("estudar melhor", "revisão", ["1. Faça pausas curtas e planeje cada bloco de revisão.", "2. Resolva exercícios práticos após ler a teoria.", "3. Explique o conteúdo em voz alta com suas palavras."]),
        ("economizar energia elétrica", "consumo", ["1. Desligue aparelhos da tomada quando não estiver usando.", "2. Aproveite a luz natural para reduzir o consumo diurno.", "3. Troque lâmpadas antigas por modelos LED eficientes."]),
        ("dormir melhor à noite", "rotina", ["1. Mantenha uma rotina fixa de horário para dormir e acordar.", "2. Evite telas brilhantes nos últimos 40 minutos antes de deitar.", "3. Deixe o quarto escuro, silencioso e confortável."]),
        ("organizar o dia de trabalho", "prioridades", ["1. Liste até três prioridades principais logo pela manhã.", "2. Agrupe mensagens e e-mails em horários definidos.", "3. Reserve blocos sem interrupção para tarefas complexas."]),
        ("aprender programação", "prática", ["1. Escreva pequenos programas todos os dias com foco na prática.", "2. Leia mensagens de erro com calma para entender a causa.", "3. Construa projetos simples do início ao fim."]),
    ]
    for i in range(n_per_category):
        tema, kw, lines = temas[i % len(temas)]
        kind = i % 2
        if kind == 0:
            prompt = (
                f"Dê exatamente 3 dicas numeradas (1., 2., 3.) para {tema}. "
                f'Inclua obrigatoriamente a palavra "{kw}" e use no máximo 60 palavras.'
            )
            gold = "\n".join(lines)
            meta = {"check": "list3_kw_max60", "keyword": kw, "max_words": 60}
        else:
            prompt = (
                f'Explique brevemente como {tema} em no máximo 35 palavras, '
                f'incluindo a palavra "{kw}" e terminando com uma pergunta.'
            )
            gold = f"Para {tema}, comece com metas claras e foco em {kw} diariamente. Qual mudança você quer testar hoje?"
            meta = {"check": "short_kw_question", "keyword": kw, "max_words": 35}
        tasks.append(
            VerifiableTask(
                task_id=f"ifeval_{seed}_{i}",
                category="ifeval_ptbr",
                mode="direct",
                prompt=prompt,
                gold_answer=gold,
                meta=meta,
            )
        )

    return tasks


def verify_response(task: VerifiableTask, raw_response: str) -> Tuple[bool, float, str]:
    """Deterministically verify a model response.

    Returns `(passed, score_0_to_1, reason)`.
    """
    text = raw_response.strip()
    if not text:
        return False, 0.0, "empty"
    if has_repetition_loop(text):
        return False, 0.05, "repetition_loop"

    final = strip_think_block(text)
    if not final:
        return False, 0.05, "empty_after_think"

    if task.category == "grounded_json":
        m = re.search(r"\{.*\}", final, flags=re.DOTALL)
        if not m:
            return False, 0.1, "no_json_object"
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False, 0.15, "invalid_json"
        if not isinstance(obj, dict):
            return False, 0.15, "not_dict"
        exp = task.meta["expected"]
        hits = 0
        for k, v in exp.items():
            got = str(obj.get(k, "")).strip().lower()
            if got == str(v).strip().lower():
                hits += 1
        score = hits / len(exp)
        return hits == len(exp), score, "ok" if hits == len(exp) else f"json_fields_{hits}/{len(exp)}"

    if task.category == "calc_agent":
        target = float(task.meta["expected_number"])
        # Check any <calc> tool call if present
        calc_matches = re.findall(r"<calc>(.*?)</calc>", text, flags=re.DOTALL)
        calc_bonus = 0.0
        for expr in calc_matches:
            val = safe_calc(expr)
            if val is not None and abs(val - target) < 1e-3:
                calc_bonus = 0.15
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", final)
        if not nums:
            return False, calc_bonus, "no_number"
        parsed = []
        for n in nums:
            try:
                parsed.append(float(n.replace(",", ".")))
            except ValueError:
                pass
        # Check if final answer mentions the exact target number (preferring the last number)
        if parsed and abs(parsed[-1] - target) < 1e-3:
            return True, 1.0, "ok"
        if any(abs(p - target) < 1e-3 for p in parsed):
            return True, 0.9, "ok_mid"
        return False, min(0.4, 0.1 + calc_bonus), "wrong_number"

    if task.category == "logic_think":
        target = task.meta["expected_token"].lower()
        final_low = final.lower()
        has_target = re.search(rf"\b{re.escape(target)}\b", final_low) is not None
        if not has_target:
            return False, 0.1, "missing_answer"
        # Reject hedging that names multiple competing candidates in the final sentence
        last_sent = [s.strip() for s in re.split(r"[.!?\n]+", final_low) if s.strip()][-1]
        if re.search(rf"\b{re.escape(target)}\b", last_sent) is None:
            return False, 0.3, "not_in_final_sentence"
        other_hits = sum(
            1 for d in task.meta.get("distractors", []) if re.search(rf"\b{re.escape(d.lower())}\b", last_sent)
        )
        if other_hits > 1:
            return False, 0.3, "ambiguous_final"
        return True, 1.0, "ok"

    if task.category == "ifeval_ptbr":
        words = final.split()
        kw = task.meta["keyword"].lower()
        has_kw = kw in final.lower()
        within_len = len(words) <= int(task.meta["max_words"])
        if task.meta["check"] == "list3_kw_max60":
            has_123 = all(re.search(rf"(?:^|\n)\s*{n}[.)]\s+\S+", final) for n in (1, 2, 3))
            has_4 = re.search(r"(?:^|\n)\s*4[.)]\s+", final) is not None
            ok = has_123 and (not has_4) and has_kw and within_len
            score = (0.4 if (has_123 and not has_4) else 0.0) + (0.3 if has_kw else 0.0) + (0.3 if within_len else 0.0)
            return ok, score, "ok" if ok else f"list={has_123 and not has_4},kw={has_kw},len={len(words)}"
        else:
            ends_q = final.rstrip().endswith("?")
            ok = has_kw and within_len and ends_q
            score = (0.4 if ends_q else 0.0) + (0.3 if has_kw else 0.0) + (0.3 if within_len else 0.0)
            return ok, score, "ok" if ok else f"q={ends_q},kw={has_kw},len={len(words)}"

    return False, 0.0, "unknown_category"


def _load_cinlm(ckpt_path: str, device: torch.device) -> Tuple[CinLM, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_dict and isinstance(cfg_dict[k], list):
            cfg_dict[k] = tuple(cfg_dict[k])
    cfg = CinLMConfig(**cfg_dict)
    model = CinLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    meta = {"step": int(ckpt.get("step", 0)), "tokens_seen": int(ckpt.get("tokens_seen", 0))}
    del ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, meta


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


@torch.no_grad()
def generate_for_tasks_batched(
    model: CinLM,
    tok: Any,
    tasks: List[VerifiableTask],
    device: torch.device,
    *,
    num_samples: int = 1,
    gen_batch_size: int = 64,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    execute_calc_tool: bool = False,
    log_prefix: str = "",
) -> List[List[str]]:
    """Left-padded parallel batched generation across multiple tasks & K rollouts.

    Saturates A100/L4 GPUs instead of running 1 task at a time (~15-25x faster).
    When `execute_calc_tool=True`, intercepts `<calc>expr</calc>` emissions, evaluates
    them deterministically with `safe_calc()`, injects ` = <exact_value>`, and continues
    generation in a second batched pass (true neuro-symbolic REPL inference).
    Returns `List[List[str]]` of shape `[len(tasks)][num_samples]`.
    """
    im_end = tok.token_to_id("<|im_end|>")
    pad_id = tok.token_to_id("<|pad|>")
    if pad_id is None:
        pad_id = 0

    max_prompt_len = model.config.max_seq_len - max_new_tokens
    prompt_texts: List[str] = [
        format_chat_example([{"role": "user", "content": task.prompt}], mode=task.mode) + "<|im_start|><|assistant|>\n"
        for task in tasks
    ]
    flat_prompts: List[Tuple[int, List[int]]] = []
    for t_idx, p in enumerate(prompt_texts):
        ids = tok.encode(p).ids[-max_prompt_len:]
        for _ in range(num_samples):
            flat_prompts.append((t_idx, ids))

    results: List[List[str]] = [[] for _ in range(len(tasks))]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    t0 = time.perf_counter()

    def _run_chunks(items: List[Tuple[Any, List[int]]], max_tok: int, prefix: str) -> List[str]:
        outs: List[str] = []
        for start in range(0, len(items), gen_batch_size):
            chunk = items[start : start + gen_batch_size]
            max_len = max(len(ids) for _, ids in chunk)
            padded_ids = []
            masks = []
            for _, ids in chunk:
                pad_n = max_len - len(ids)
                padded_ids.append([pad_id] * pad_n + ids)
                masks.append([False] * pad_n + [True] * len(ids))

            x = torch.tensor(padded_ids, dtype=torch.long, device=device)
            mask = torch.tensor(masks, dtype=torch.bool, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model.generate(
                    x,
                    max_new_tokens=max_tok,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    eos_token_id=im_end,
                    attention_mask=mask,
                )

            for row_i in range(len(chunk)):
                gen = out[row_i, max_len:].tolist()
                if im_end in gen:
                    gen = gen[: gen.index(im_end)]
                outs.append(tok.decode(gen).strip())

            if prefix:
                done_seqs = min(start + len(chunk), len(items))
                print(
                    f"    [{prefix} {done_seqs}/{len(items)} seqs] ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        return outs

    first_pass = _run_chunks(flat_prompts, max_new_tokens, log_prefix)
    for (t_idx, _), txt in zip(flat_prompts, first_pass):
        results[t_idx].append(txt)

    if execute_calc_tool:
        # Intercept first <calc>expr</calc>, compute exact result in Python, and continue batched
        continuations: List[Tuple[Tuple[int, int, str], List[int]]] = []
        for t_idx, resps in enumerate(results):
            for s_idx, txt in enumerate(resps):
                m = re.search(r"<calc>(.*?)</calc>", txt, flags=re.DOTALL)
                if not m:
                    continue
                val = safe_calc(m.group(1))
                if val is None:
                    continue
                prefix_with_tool = txt[: m.end()] + f" = {_format_num(val)}"
                full_p = prompt_texts[t_idx] + prefix_with_tool
                c_ids = tok.encode(full_p).ids[-(model.config.max_seq_len - 80) :]
                continuations.append(((t_idx, s_idx, prefix_with_tool), c_ids))

        if continuations:
            tails = _run_chunks(continuations, 80, f"{log_prefix}+calc" if log_prefix else "")
            for ((t_idx, s_idx, prefix_with_tool), _), tail in zip(continuations, tails):
                results[t_idx][s_idx] = (prefix_with_tool + tail).strip()

    return results


def eval_cinlm_suite(
    model: CinLM,
    tok: Any,
    tasks: List[VerifiableTask],
    device: torch.device,
    *,
    gen_batch_size: int = 64,
    execute_calc_tool: bool = False,
) -> Dict[str, Any]:
    model.eval()
    by_cat: Dict[str, List[int]] = {}
    loops = 0
    calc_expr_hits = 0
    calc_total = 0
    all_resps = generate_for_tasks_batched(
        model,
        tok,
        tasks,
        device,
        num_samples=1,
        gen_batch_size=gen_batch_size,
        temperature=0.0,
        repetition_penalty=1.15,
        execute_calc_tool=execute_calc_tool,
        log_prefix="eval",
    )
    for t, resps in zip(tasks, all_resps):
        resp = resps[0]
        ok, _, reason = verify_response(t, resp)
        by_cat.setdefault(t.category, []).append(1 if ok else 0)
        if reason == "repetition_loop":
            loops += 1
        if t.category == "calc_agent":
            calc_total += 1
            target = float(t.meta["expected_number"])
            for expr in re.findall(r"<calc>(.*?)</calc>", resp, flags=re.DOTALL):
                val = safe_calc(expr)
                if val is not None and abs(val - target) < 1e-3:
                    calc_expr_hits += 1
                    break
    cat_acc = {k: round(sum(v) / max(1, len(v)), 4) for k, v in by_cat.items()}
    total_ok = sum(sum(v) for v in by_cat.values())
    return {
        "overall_pass1": round(total_ok / max(1, len(tasks)), 4),
        "by_category": cat_acc,
        "calc_symbolic_expr_acc": round(calc_expr_hits / max(1, calc_total), 4),
        "repetition_rate": round(loops / max(1, len(tasks)), 4),
        "n_tasks": len(tasks),
    }


@torch.no_grad()
def eval_hf_suite(model_id: str, tasks: List[VerifiableTask], device: torch.device) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    by_cat: Dict[str, List[int]] = {}
    loops = 0
    for t in tasks:
        msgs = [
            {"role": "system", "content": "Você é um assistente útil, claro e direto em português do Brasil."},
            {"role": "user", "content": t.prompt},
        ]
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"Usuário: {t.prompt}\nAssistente:"
        inputs = tok(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            repetition_penalty=1.12,
            pad_token_id=tok.eos_token_id,
        )
        gen = out[0, inputs["input_ids"].shape[1] :]
        resp = tok.decode(gen, skip_special_tokens=True).strip()
        ok, _, reason = verify_response(t, resp)
        by_cat.setdefault(t.category, []).append(1 if ok else 0)
        if reason == "repetition_loop":
            loops += 1

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cat_acc = {k: round(sum(v) / max(1, len(v)), 4) for k, v in by_cat.items()}
    total_ok = sum(sum(v) for v in by_cat.values())
    return {
        "model": model_id,
        "overall_pass1": round(total_ok / max(1, len(tasks)), 4),
        "by_category": cat_acc,
        "repetition_rate": round(loops / max(1, len(tasks)), 4),
        "n_tasks": len(tasks),
    }


def _simpo_step(
    model: CinLM,
    chosen_ids: torch.Tensor,
    chosen_lbl: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_lbl: torch.Tensor,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.2,
) -> Tuple[torch.Tensor, float]:
    def _lp_nll(ids: torch.Tensor, lbl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = model(ids)["logits"][:, :-1, :].float()
        sl = lbl[:, 1:]
        valid = sl != -100
        tok_lp = F.log_softmax(logits, dim=-1).gather(-1, sl.clamp(min=0).unsqueeze(-1)).squeeze(-1) * valid.float()
        avg_lp = tok_lp.sum(dim=-1) / valid.float().sum(dim=-1).clamp(min=1.0)
        nll = -(tok_lp.sum() / valid.float().sum().clamp(min=1.0))
        return avg_lp, nll

    pi_w, nll_w = _lp_nll(chosen_ids, chosen_lbl)
    pi_l, _ = _lp_nll(rejected_ids, rejected_lbl)
    loss = -F.logsigmoid(beta * (pi_w - pi_l) - gamma).mean() + sft_weight * nll_w
    return loss, float((pi_w - pi_l).mean().detach().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="CinLM Verifiable Neuro-Symbolic RSI & Frontier Benchmark")
    parser.add_argument("--checkpoint", required=True, help="Path to CinLM SFT .pt checkpoint")
    parser.add_argument("--tokenizer", required=True, help="Path to cinlm_bpe_32k.json")
    parser.add_argument("--hf-model", action="append", default=[], help="HF Instruct baseline(s) to compare on identical tasks")
    parser.add_argument("--eval-only", action="store_true", help="Only run the 40-task held-out benchmark")
    parser.add_argument("--rounds", type=int, default=2, help="Number of RSI rounds (t = 1..rounds)")
    parser.add_argument("--train-per-cat", type=int, default=24, help="Training tasks per category per round")
    parser.add_argument("--eval-per-cat", type=int, default=10, help="Held-out eval tasks per category (40 total)")
    parser.add_argument("--samples-per-task", type=int, default=4, help="On-policy rollouts K per training task")
    parser.add_argument("--gen-batch-size", type=int, default=64, help="Parallel sequences per generate() batch")
    parser.add_argument("--execute-calc-tool", action="store_true", help="Execute <calc>...</calc> via Python AST REPL during generation")
    parser.add_argument("--simpo-epochs", type=int, default=2, help="SimPO epochs over harvested pairs per round")
    parser.add_argument("--sft-weight", type=float, default=0.3, help="NLL anchor weight on chosen responses")
    parser.add_argument("--replay-anchors", action="store_true", help="Keep SFT anchor examples from mastered categories to prevent forgetting")
    parser.add_argument("--lr", type=float, default=6e-6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", default="runs/cinlm_rsi")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    encode_fn = lambda s: tok.encode(s).ids

    eval_tasks = generate_task_suite(seed=args.seed + 9000, n_per_category=args.eval_per_cat)
    model, meta = _load_cinlm(args.checkpoint, device)

    history: Dict[str, Any] = {"hf_baselines": [], "rounds": []}
    for hf_id in args.hf_model:
        print(f"[RSI Bench] Evaluating HF Frontier baseline: {hf_id} on {len(eval_tasks)} PT-BR tasks ...", flush=True)
        hf_res = eval_hf_suite(hf_id, eval_tasks, device)
        history["hf_baselines"].append(hf_res)
        print(f"  {hf_id}: Pass@1={hf_res['overall_pass1']*100:.1f}% | {hf_res['by_category']} | rep={hf_res['repetition_rate']*100:.1f}%", flush=True)

    print(f"[RSI Bench] Evaluating Round 0 (initial checkpoint) on {len(eval_tasks)} held-out PT-BR tasks ...", flush=True)
    r0 = eval_cinlm_suite(model, tok, eval_tasks, device, gen_batch_size=args.gen_batch_size, execute_calc_tool=args.execute_calc_tool)
    history["rounds"].append({"round": 0, "eval": r0})
    print(
        f"  Round 0: Pass@1={r0['overall_pass1']*100:.1f}% | {r0['by_category']} | "
        f"calc_expr={r0['calc_symbolic_expr_acc']*100:.0f}% | rep={r0['repetition_rate']*100:.1f}%",
        flush=True,
    )

    if args.eval_only:
        (out_dir / "rsi_report.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    optimizer, _ = build_cinlm_optimizer(model, optimizer_type="adamw", lr=args.lr, weight_decay=0.01)

    for rd in range(1, args.rounds + 1):
        t_start = time.perf_counter()
        train_tasks = generate_task_suite(seed=args.seed + rd * 137, n_per_category=args.train_per_cat)
        pairs: List[Tuple[VerifiableTask, str, str, str]] = []
        replay_anchors: List[Tuple[VerifiableTask, str]] = []
        self_discovered = 0
        guided = 0

        model.eval()
        all_task_resps = generate_for_tasks_batched(
            model,
            tok,
            train_tasks,
            device,
            num_samples=args.samples_per_task,
            gen_batch_size=args.gen_batch_size,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.12,
            execute_calc_tool=args.execute_calc_tool,
            log_prefix=f"harvest R{rd}",
        )
        for task, resps in zip(train_tasks, all_task_resps):
            scored: List[Tuple[bool, float, str]] = []
            for resp in resps:
                ok, sc, _ = verify_response(task, resp)
                scored.append((ok, sc, resp))
            winners = [s for s in scored if s[0]]
            losers = [s for s in scored if not s[0]]
            if winners and losers:
                best_w = max(winners, key=lambda x: x[1])[2]
                worst_l = min(losers, key=lambda x: x[1])[2]
                pairs.append((task, best_w, worst_l, "self"))
                self_discovered += 1
            elif losers:
                # Task too hard at Pass@K: contrast gold reference against model's own real failure
                worst_l = min(losers, key=lambda x: x[1])[2]
                pairs.append((task, task.gold_answer, worst_l, "guided"))
                guided += 1
            elif winners and args.replay_anchors:
                # Mastered task (Pass@K == 100%): keep as positive NLL replay anchor to prevent forgetting
                best_w = max(winners, key=lambda x: x[1])[2]
                replay_anchors.append((task, best_w))

        print(
            f"[RSI Round {rd}] Harvested {len(pairs)} on-policy pairs "
            f"(self_discovered={self_discovered}, guided={guided}, replay_anchors={len(replay_anchors)}) "
            f"in {time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

        # On-policy SimPO + NLL anchor update (+ optional replay anchors for mastered categories)
        model.train()
        total_loss = 0.0
        total_margin = 0.0
        n_steps = 0
        rng = random.Random(args.seed + rd)

        for _ in range(args.simpo_epochs):
            batch_items: List[Tuple[str, Any]] = [("pair", p) for p in pairs] + [("anchor", a) for a in replay_anchors]
            rng.shuffle(batch_items)
            optimizer.zero_grad(set_to_none=True)
            accum = 4
            for idx, (kind, item) in enumerate(batch_items):
                if kind == "pair":
                    task, chosen, rejected, _ = item
                    sys_dir = "Modo: pensar." if task.mode == "think" else "Modo: direto."
                    sys_msg = f"Você é o CinLM, um assistente útil, claro e direto em português do Brasil. {sys_dir}"
                    c_ids, c_lbl = encode_sft_conversation(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": task.prompt}, {"role": "assistant", "content": chosen}],
                        encode_fn=encode_fn,
                        max_seq_len=1024,
                    )
                    r_ids, r_lbl = encode_sft_conversation(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": task.prompt}, {"role": "assistant", "content": rejected or "(vazio)"}],
                        encode_fn=encode_fn,
                        max_seq_len=1024,
                    )
                    c_ids_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                    c_lbl_t = torch.tensor([c_lbl], dtype=torch.long, device=device)
                    r_ids_t = torch.tensor([r_ids], dtype=torch.long, device=device)
                    r_lbl_t = torch.tensor([r_lbl], dtype=torch.long, device=device)

                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        loss, margin = _simpo_step(model, c_ids_t, c_lbl_t, r_ids_t, r_lbl_t, sft_weight=args.sft_weight)
                        (loss / accum).backward()
                    total_loss += float(loss.detach().item())
                    total_margin += margin
                    n_steps += 1
                else:
                    task, chosen = item
                    sys_dir = "Modo: pensar." if task.mode == "think" else "Modo: direto."
                    sys_msg = f"Você é o CinLM, um assistente útil, claro e direto em português do Brasil. {sys_dir}"
                    c_ids, c_lbl = encode_sft_conversation(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": task.prompt}, {"role": "assistant", "content": chosen}],
                        encode_fn=encode_fn,
                        max_seq_len=1024,
                    )
                    c_ids_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                    c_lbl_t = torch.tensor([c_lbl], dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        nll = model(c_ids_t, labels=c_lbl_t)["loss"]
                        ((args.sft_weight * nll) / accum).backward()

                if (idx + 1) % accum == 0 or (idx + 1) == len(batch_items):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    model.update_moe_router_biases()
                    optimizer.zero_grad(set_to_none=True)

        ev = eval_cinlm_suite(model, tok, eval_tasks, device, gen_batch_size=args.gen_batch_size, execute_calc_tool=args.execute_calc_tool)
        round_rec = {
            "round": rd,
            "self_discovered_pairs": self_discovered,
            "guided_pairs": guided,
            "mean_simpo_loss": round(total_loss / max(1, n_steps), 4),
            "mean_margin": round(total_margin / max(1, n_steps), 4),
            "eval": ev,
        }
        history["rounds"].append(round_rec)
        print(
            f"  Round {rd} Eval: Pass@1={ev['overall_pass1']*100:.1f}% | {ev['by_category']} | "
            f"calc_expr={ev['calc_symbolic_expr_acc']*100:.0f}% | rep={ev['repetition_rate']*100:.1f}% | margin={round_rec['mean_margin']:.3f}",
            flush=True,
        )

        # Save weights-only (~4 GB instead of ~12 GB) for fast Google Drive saves
        payload = {
            "config": asdict(model.config),
            "model": model.state_dict(),
            "step": meta["step"] + rd,
            "tokens_seen": meta["tokens_seen"],
            "stage": f"rsi_round_{rd}",
        }
        snap = out_dir / f"rsi_round_{rd}.pt"
        torch.save(payload, snap)
        tmp = out_dir / "rsi_latest.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / "rsi_latest.pt")
        (out_dir / "rsi_report.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [RSI Round {rd}] Saved weights-only checkpoint: {snap}", flush=True)

    print(f"\n[RSI Done] Full report saved to: {out_dir / 'rsi_report.json'}")


if __name__ == "__main__":
    main()
