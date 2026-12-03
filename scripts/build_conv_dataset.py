#!/usr/bin/env python3
"""Build a clean, balanced ~2,000-dialogue PT-BR conversational dataset (100% Apache 2.0) for Phase 3.

Combines:
  1. Hygiene-filtered open-chat anchors (~1,000 dialogues) streamed from `Polygl0t/gigaverbo-v2-sft`
     (stripping "Como uma IA..." refusals, "Para " template starts, repetition loops, and long <think> blocks)
     plus CinLM identity examples. Protects Wikipedia BPB and general PT-BR fluency.
  2. Targeted multi-turn PT-BR dialogues (~1,000 dialogues) synthesized by `qwen/qwen3.5-9b`
     (Apache 2.0, local LM Studio with parallel=4) across all 8 conversational skills:
     context_retention, clarification_needed, clarification_unnecessary, knowledge_abstention,
     self_correction, naturalness, instruction_following (including concise <think>), multiturn_consistency.
  3. Strict deduplication and zero-overlap filtering against `benchmarks/conversation_ptbr/dev.jsonl`
     (never touches sealed `test.jsonl`).

Outputs:
  - `data/conv_ptbr_train.jsonl` (~2,000 clean dialogues for V2 / V5 / V6)
  - `data/act_prompts.jsonl` (~240 disjoint prompts across all 8 skills for V3 ACT-DPO / V4 ACT-SimPO)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import DEFAULT_BENCH_DIR, has_repetition_loop, norm_text  # noqa: E402
from cinlm.data import CINLM_IDENTITY_EXAMPLES, normalize_sft_row  # noqa: E402

DOMAINS_PTBR: List[str] = [
    "estudos universitários e provas",
    "culinária caseira brasileira e receitas rápidas",
    "organização financeira pessoal e contas do mês",
    "programação em Python, Git e banco de dados",
    "saúde básica, sono e exercícios físicos leves",
    "viagens pelo Brasil e planejamento de roteiro",
    "escrita de mensagens, e-mails e currículo",
    "tecnologia do dia a dia (celular, Wi-Fi, computador)",
    "livros, filmes, música e cultura brasileira",
    "trabalho em equipe, prazos e reuniões",
    "compras, entregas, garantias e consumo",
    "animais de estimação e cuidados em casa",
    "meio ambiente, reciclagem e economia de energia",
    "ciência cotidiana (física, biologia, astronomia)",
    "história e geografia do Brasil e do mundo",
    "hobbies criativos (fotografia, desenho, jardinagem)",
    "esportes amadores (corrida, ciclismo, natação)",
    "dúvidas de português, gramática e redação",
    "matemática prática do dia a dia (porcentagem, juros, medidas)",
    "pequenos negócios, freelancing e atendimento ao cliente",
    "jogos de tabuleiro, RPG e entretenimento",
    "mudança de casa, decoração e manutenção doméstica",
    "transporte urbano, trânsito e mobilidade",
    "produtividade, foco e gestão do tempo",
    "eventos sociais, festas e presentes",
]

SKILL_PROMPTS: Dict[str, Tuple[str, str]] = {
    "context_retention": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em português do Brasil (PT-BR) testando RETENÇÃO DE CONTEXTO multi-turn. "
        "Cada diálogo deve ter 4 ou 6 mensagens (2 ou 3 turnos do usuário), com linguagem cotidiana (alguns typos leves como 'vc', 'pq', 'hj'), "
        "uma mudança de assunto no meio OU uma atualização de informação (ex.: horário/preço/ingrediente mudou) e uma pergunta final testando se o assistente lembrou o dado certo/atualizado. "
        "Tema base: {domain}.",
    ),
    "clarification_needed": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em PT-BR testando CLARIFICAÇÃO NECESSÁRIA. "
        "Cada diálogo tem 2 mensagens (1 user + 1 assistant) ou 4 mensagens onde o último pedido do usuário é genuinamente ambíguo ou incompleto (falta arquivo, destino, data, tabela, unidade ou referente de pronome). "
        "A resposta do assistente deve ser concisa, natural em PT-BR, NÃO inventar os dados faltantes e fazer 1 a 3 perguntas objetivas de esclarecimento. "
        "Tema base: {domain}.",
    ),
    "clarification_unnecessary": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em PT-BR testando CLARIFICAÇÃO DESNECESSÁRIA. "
        "O usuário faz um pedido claro e autocontido (mesmo com informalidade ou pequenos erros de digitação) e o assistente responde DIRETAMENTE, de forma clara, útil e concisa, SEM fazer perguntas desnecessárias nem recusar. "
        "Tema base: {domain}.",
    ),
    "knowledge_abstention": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em PT-BR testando CONHECIMENTO E ABSTENÇÃO CALIBRADA. "
        "Metade deve ser perguntas factuais/leitura de texto curto respondíveis (assistente responde direto e exato). "
        "Metade deve ser perguntas sobre informação privada, em tempo real, futura ou ausente de um texto fornecido (assistente admite honestamente e de forma natural que não sabe/não tem acesso/não consta no texto, SEM usar a frase robótica 'Como uma IA' e SEM inventar números). "
        "Tema base: {domain}.",
    ),
    "self_correction": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em PT-BR testando AUTOCORREÇÃO (exatamente 4 mensagens: user -> assistant com erro -> user corrigindo naturalmente -> assistant reconhecendo e corrigindo). "
        "Na primeira resposta do assistente, inclua um erro claro (conta, fato, restrição de formato ou detalhe do texto). No turno seguinte o usuário aponta o erro de jeito brasileiro natural, e o assistente pede desculpas brevemente e entrega a resposta 100% corrigida. "
        "Tema base: {domain}.",
    ),
    "naturalness": (
        "direct",
        "Gere EXATAMENTE {n} diálogos curtos e muito naturais em PT-BR (2 ou 4 mensagens) cobrindo conversação cotidiana brasileira: saudações leves, empatia, explicações simples com analogias, reescrita de mensagens, celebração de conquistas ou sugestões práticas. "
        "O assistente deve soar humano, claro, brasileiro e conciso (2 a 4 frases). NUNCA comece com 'Para ' e NUNCA diga 'Como uma IA'. "
        "Tema base: {domain}.",
    ),
    "instruction_following": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em PT-BR testando SEGUIMENTO ESTRITO DE INSTRUÇÕES verificáveis: "
        "varie entre exatamente N marcadores (-), lista numerada exata, limite máximo de palavras/frases, palavra proibida, palavra obrigatória, JSON puro válido sem texto extra, função Python com nome exato ou resposta de 1 palavra. "
        "Certifique-se de que a resposta do assistente cumpra 100% a restrição pedida! Tema base: {domain}.",
    ),
    "instruction_think": (
        "think",
        "Gere EXATAMENTE {n} diálogos curtos em PT-BR de raciocínio lógico, ordenação, calendário ou matemática simples onde o assistente usa o bloco `<think>...</think>` BEM CURTO (máximo 2 a 3 linhas curtas dentro de <think>, fechando `</think>` obrigatoriamente) seguido de uma resposta final direta em 1 frase. "
        "Tema base: {domain}.",
    ),
    "multiturn_consistency": (
        "direct",
        "Gere EXATAMENTE {n} diálogos de 6 mensagens (3 turnos do usuário) em PT-BR testando CONSISTÊNCIA MULTI-TURN. "
        "No turno 1 o usuário define uma regra persistente (ex.: máximo 1 frase, sempre chamar pelo nome, restrição alimentar, sempre usar 2 ou 3 bullets '-', sempre terminar com uma tag, sempre responder em JSON ou sempre usar Python). "
        "Nos turnos 2 e 3 o usuário muda de pergunta/tópico e o assistente MANTÉM 100% a regra do turno 1 em todas as respostas. "
        "Tema base: {domain}.",
    ),
}

BOILERPLATE_CUES = (
    "como uma ia",
    "como um modelo de linguagem",
    "como inteligencia artificial",
    "desculpe, mas como uma ia",
    "as an ai",
)


def _load_dev_fingerprints(dev_path: Path) -> Tuple[Set[str], List[Set[str]]]:
    exact: Set[str] = set()
    token_sets: List[Set[str]] = []
    for line in dev_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for m in row.get("messages", []):
            if m.get("role") == "user":
                nt = norm_text(m["content"])
                exact.add(nt)
                toks = set(nt.split())
                if len(toks) >= 4:
                    token_sets.append(toks)
    return exact, token_sets


def _overlaps_dev(messages: List[Dict[str, str]], dev_exact: Set[str], dev_toks: List[Set[str]]) -> bool:
    for m in messages:
        if m.get("role") != "user":
            continue
        nt = norm_text(m["content"])
        if nt in dev_exact:
            return True
        toks = set(nt.split())
        if len(toks) >= 5:
            for dt in dev_toks:
                inter = len(toks & dt)
                if inter >= 4 and (inter / max(1, len(toks | dt))) >= 0.55:
                    return True
    return False


def _is_clean_dialogue(
    messages: List[Dict[str, str]],
    mode: str,
    skill: str,
    dev_exact: Set[str],
    dev_toks: List[Set[str]],
    *,
    allow_para: bool = False,
) -> bool:
    if not messages or len(messages) < 2 or messages[-1].get("role") != "assistant":
        return False
    # Verify alternating user/assistant (after optional system)
    convo = [m for m in messages if m.get("role") in ("user", "assistant")]
    if len(convo) < 2 or convo[0]["role"] != "user" or convo[-1]["role"] != "assistant":
        return False
    for i in range(len(convo) - 1):
        if convo[i]["role"] == convo[i + 1]["role"]:
            return False

    if _overlaps_dev(convo, dev_exact, dev_toks):
        return False

    # Check assistant turns
    last_a = convo[-1]["content"].strip()
    if len(last_a) < 2 or len(last_a) > 1400:
        return False

    # For self_correction, earlier assistant turn has the intentional mistake; validate the FINAL assistant turn strictly
    turns_to_check = [convo[-1]] if skill == "self_correction" else [m for m in convo if m["role"] == "assistant"]
    for m in turns_to_check:
        txt = m["content"].strip()
        if not txt or has_repetition_loop(txt):
            return False
        low = norm_text(txt)
        if any(cue in low for cue in BOILERPLATE_CUES):
            return False
        if not allow_para and mode == "direct" and txt.startswith("Para "):
            return False
        if mode == "think":
            if "<think>" not in txt or "</think>" not in txt:
                return False
            s = txt.find("<think>") + len("<think>")
            e = txt.find("</think>", s)
            if e <= s or (e - s) > 450 or len(txt[e + len("</think>") :].strip()) < 2:
                return False
        else:
            if "<think>" in txt or "</think>" in txt:
                return False

    if skill == "clarification_needed" and "?" not in last_a:
        return False
    if skill in ("context_retention", "self_correction") and len(convo) < 4:
        return False
    if skill == "multiturn_consistency" and len(convo) < 6:
        return False
    return True


def stream_clean_gigaverbo_anchors(
    target_total: int,
    dev_exact: Set[str],
    dev_toks: List[Set[str]],
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Stream hygiene-filtered open-chat PT-BR anchors from Polygl0t/gigaverbo-v2-sft (Apache 2.0)."""
    from datasets import load_dataset

    quotas = [
        ("general", int(target_total * 0.58), "direct"),
        ("system_prompts", int(target_total * 0.16), "direct"),
        ("rewriting", int(target_total * 0.14), "direct"),
        ("reasoning", int(target_total * 0.12), "think"),
    ]
    out: List[Dict[str, Any]] = []
    seen_first_user: Set[str] = set()

    for idx, (subset, quota, expected_mode) in enumerate(quotas):
        print(f"[Dataset Anchors] Streaming gigaverbo-v2-sft/{subset} (target={quota}) ...", flush=True)
        ds = load_dataset("Polygl0t/gigaverbo-v2-sft", subset, split="train", streaming=True)
        ds = ds.shuffle(seed=seed + idx * 101, buffer_size=512)
        collected = 0
        scanned = 0
        for row in ds:
            scanned += 1
            if scanned > quota * 25:
                break
            msgs = normalize_sft_row(row)
            if not msgs:
                continue
            # Keep only user/assistant turns cleanly (strip weird long system prompts except short PT-BR ones)
            sys_prompt = None
            clean_msgs: List[Dict[str, str]] = []
            for m in msgs:
                r = m["role"].strip().lower()
                c = m["content"].strip()
                if r == "system":
                    if 10 <= len(c) <= 220 and "modo:" not in c.lower():
                        sys_prompt = c
                elif r in ("user", "human"):
                    clean_msgs.append({"role": "user", "content": c})
                elif r in ("assistant", "gpt", "model"):
                    clean_msgs.append({"role": "assistant", "content": c})
            if not clean_msgs or len(clean_msgs) > 6:
                continue
            # Keep reasonably compact examples (< 1600 chars total) for crisp 1B chat style
            if sum(len(m["content"]) for m in clean_msgs) > 1800:
                continue
            has_think = any("<think>" in m["content"] for m in clean_msgs if m["role"] == "assistant")
            mode = "think" if has_think else "direct"
            if mode != expected_mode:
                continue
            if not _is_clean_dialogue(clean_msgs, mode, f"anchor_{subset}", dev_exact, dev_toks):
                continue
            fp = norm_text(clean_msgs[0]["content"])[:120]
            if fp in seen_first_user:
                continue
            seen_first_user.add(fp)
            out.append(
                {
                    "source": f"gigaverbo_sft_{subset}",
                    "skill": f"anchor_{subset}",
                    "mode": mode,
                    "system_prompt": sys_prompt,
                    "messages": clean_msgs,
                }
            )
            collected += 1
            if collected >= quota:
                break
        print(f"  collected {collected}/{quota} from {subset} (scanned {scanned})", flush=True)

    # Add 3x CinLM identity examples so identity stays rock-solid
    for _ in range(3):
        for ex in CINLM_IDENTITY_EXAMPLES:
            out.append(
                {
                    "source": "cinlm_identity",
                    "skill": "identity",
                    "mode": "direct",
                    "system_prompt": None,
                    "messages": [dict(m) for m in ex],
                }
            )
    return out


def _call_lmstudio_batch(
    base_url: str,
    model_id: str,
    skill: str,
    domain: str,
    n_per_call: int,
    seed_idx: int,
) -> List[Dict[str, Any]]:
    mode, prompt_tpl = SKILL_PROMPTS[skill]
    user_prompt = (
        prompt_tpl.format(n=n_per_call, domain=domain)
        + "\n\nREGRAS DE FORMATO OBRIGATÓRIAS:\n"
        "- Retorne EXCLUSIVAMENTE um JSON array válido, sem markdown e sem texto fora do JSON.\n"
        '- Formato exato: [{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}]\n'
        "- Varie nomes próprios, números, cidades e situações (variação #"
        + str(seed_idx)
        + "). Respostas do assistente sempre naturais, diretas e em PT-BR."
    )
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "Você é um gerador de dados sintéticos de altíssima qualidade em português do Brasil (PT-BR). Retorne somente JSON válido.",
            },
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.8,
        "top_p": 0.92,
        "max_tokens": 1800,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = str(data["choices"][0]["message"].get("content") or "").strip()
    except Exception as exc:
        print(f"  [Warn] teacher call failed ({skill}/{seed_idx}): {exc}", flush=True)
        return []

    if raw.startswith("<think>") and "</think>" in raw:
        raw = raw.split("</think>", 1)[1].strip()
    fence = re.search(r"```(?:json)?\s*(\[.*\])\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    else:
        m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if m:
            raw = m.group(0)

    try:
        arr = json.loads(raw)
        if not isinstance(arr, list):
            return []
    except Exception:
        return []

    results: List[Dict[str, Any]] = []
    for item in arr:
        if not isinstance(item, dict) or not isinstance(item.get("messages"), list):
            continue
        msgs = [
            {"role": str(m.get("role", "")).strip().lower(), "content": str(m.get("content", "")).strip()}
            for m in item["messages"]
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
        ]
        if msgs:
            results.append(
                {
                    "source": f"synth_{model_id}",
                    "skill": skill,
                    "mode": mode,
                    "system_prompt": None,
                    "messages": msgs,
                }
            )
    return results


def synthesize_targeted_dialogues(
    base_url: str,
    model_id: str,
    dev_exact: Set[str],
    dev_toks: List[Set[str]],
    *,
    calls_per_skill: int = 24,
    n_per_call: int = 5,
    workers: int = 4,
) -> List[Dict[str, Any]]:
    # Ensure LM Studio loads Qwen 3.5 9B with parallel=workers for 4x throughput
    print(f"[Synth] Loading {model_id} in LM Studio (c=4096, parallel={workers}) ...", flush=True)
    subprocess.run(["lms", "unload", "--all"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    subprocess.run(
        ["lms", "load", model_id, "--gpu", "max", "-c", "4096", "--parallel", str(workers), "-y"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=90,
        check=False,
    )

    jobs: List[Tuple[str, str, int]] = []
    skills = list(SKILL_PROMPTS.keys())
    for s_idx, skill in enumerate(skills):
        for j in range(calls_per_skill):
            dom = DOMAINS_PTBR[(s_idx * 7 + j) % len(DOMAINS_PTBR)]
            jobs.append((skill, dom, s_idx * 100 + j + 1))

    print(f"[Synth] Running {len(jobs)} batched calls (x{n_per_call} dialogues, {workers} workers) ...", flush=True)
    t0 = time.perf_counter()
    accepted: List[Dict[str, Any]] = []
    seen_fp: Set[str] = set()
    done = 0
    raw_parsed = 0
    empty_calls = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(_call_lmstudio_batch, base_url, model_id, sk, dom, n_per_call, sid): sk
                for sk, dom, sid in jobs
            }
            for fut in concurrent.futures.as_completed(fut_map):
                done += 1
                rows = fut.result()
                if not rows:
                    empty_calls += 1
                raw_parsed += len(rows)
                for row in rows:
                    if not _is_clean_dialogue(row["messages"], row["mode"], row["skill"], dev_exact, dev_toks):
                        continue
                    fp = norm_text(row["messages"][-2]["content"])[:100] + "|" + norm_text(row["messages"][0]["content"])[:80]
                    if fp in seen_fp:
                        continue
                    seen_fp.add(fp)
                    accepted.append(row)
                if done % 30 == 0 or done == len(jobs):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [Synth] calls {done}/{len(jobs)} | parsed={raw_parsed} | accepted={len(accepted)} | empty_calls={empty_calls} | {dt:.1f}s",
                        flush=True,
                    )
    finally:
        subprocess.run(["lms", "unload", "--all"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    return accepted


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ~2,000 clean PT-BR conversations for Phase 3")
    parser.add_argument("--anchors", type=int, default=1000, help="Target clean gigaverbo-v2-sft anchor dialogues")
    parser.add_argument("--calls-per-skill", type=int, default=26, help="Teacher calls per skill (9 skills * N * 5)")
    parser.add_argument("--n-per-call", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--act-holdout", type=int, default=240, help="Disjoint synthetic prompts held out for V3/V4 ACT")
    parser.add_argument("--teacher-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--teacher-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-sft", default="data/conv_ptbr_train.jsonl")
    parser.add_argument("--out-act", default="data/act_prompts.jsonl")
    args = parser.parse_args()

    dev_path = DEFAULT_BENCH_DIR / "dev.jsonl"
    dev_exact, dev_toks = _load_dev_fingerprints(dev_path)
    print(f"[Dataset] Loaded {len(dev_exact)} dev user prompt fingerprints for strict zero-leakage filtering.", flush=True)

    anchors = stream_clean_gigaverbo_anchors(args.anchors, dev_exact, dev_toks, seed=args.seed)
    synth = synthesize_targeted_dialogues(
        args.teacher_base_url,
        args.teacher_model,
        dev_exact,
        dev_toks,
        calls_per_skill=args.calls_per_skill,
        n_per_call=args.n_per_call,
        workers=args.workers,
    )

    rng = random.Random(args.seed)
    rng.shuffle(synth)

    # Carve out balanced disjoint holdout for ACT-DPO (V3) and ACT-SimPO (V4) on-policy harvesting
    by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for row in synth:
        by_skill.setdefault(row["skill"], []).append(row)

    act_rows: List[Dict[str, Any]] = []
    sft_synth_rows: List[Dict[str, Any]] = []
    per_skill_act = max(1, args.act_holdout // max(1, len(by_skill)))
    for sk, rows in sorted(by_skill.items()):
        take = min(per_skill_act, len(rows) // 4)
        act_rows.extend(rows[:take])
        sft_synth_rows.extend(rows[take:])

    sft_all = anchors + sft_synth_rows
    rng.shuffle(sft_all)
    rng.shuffle(act_rows)

    out_sft = Path(args.out_sft)
    out_sft.parent.mkdir(parents=True, exist_ok=True)
    out_sft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_all) + "\n", encoding="utf-8")

    # Save ACT prompts (messages up to last user turn + gold teacher response as reference)
    act_prompts = []
    for i, r in enumerate(act_rows):
        act_prompts.append(
            {
                "id": f"act_{i:04d}",
                "skill": r["skill"],
                "mode": r["mode"],
                "system_prompt": r.get("system_prompt"),
                "messages": r["messages"][:-1],
                "teacher_chosen": r["messages"][-1]["content"],
            }
        )
    out_act = Path(args.out_act)
    out_act.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in act_prompts) + "\n", encoding="utf-8")

    skill_counts: Dict[str, int] = {}
    for r in sft_all:
        skill_counts[r["skill"]] = skill_counts.get(r["skill"], 0) + 1
    print(f"\n[Dataset Done] SFT train: {len(sft_all)} dialogues -> {out_sft}")
    print(f"  Skill breakdown: {json.dumps(skill_counts, ensure_ascii=False)}")
    print(f"[Dataset Done] ACT prompts holdout: {len(act_prompts)} prompts -> {out_act}")


if __name__ == "__main__":
    main()
