#!/usr/bin/env python3
"""Build Round 2 PT-BR conversational dataset & verifiable on-policy ACT-DPO prompts.

Targets the 3 measured bottlenecks of V5_ACT_DPO on dev.jsonl:
  1. instruction_following (5.6% -> programmatic Python-verified constraints)
  2. clarification_needed  (2.8% -> concise clarifying questions when underspecified)
  3. naturalness           (22.2% -> warm, concise, natural 2-3 turn PT-BR dialogue)

Also strengthens self_correction, multiturn_consistency, context_retention,
knowledge_abstention, and clarification_unnecessary, while mixing clean open-chat
anchors from `Polygl0t/gigaverbo-v2-sft` (Apache 2.0) to protect Wikipedia BPB.

Outputs:
  - `data/conv_ptbr_train_r2.jsonl` (~4,000+ clean PT-BR dialogues)
  - `data/act_prompts_r2.jsonl`     (~360 disjoint prompts, with deterministic
                                     verifiers attached to instruction_following)
  - `data/conv_ptbr_train_r2.manifest.json`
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

from build_conv_dataset import (  # noqa: E402
    BOILERPLATE_CUES,
    DOMAINS_PTBR,
    _load_dev_fingerprints,
    _overlaps_dev,
    stream_clean_gigaverbo_anchors,
)
from eval_conversation import DEFAULT_BENCH_DIR, has_repetition_loop, norm_text  # noqa: E402
from cinlm.data import CINLM_IDENTITY_EXAMPLES  # noqa: E402


def extract_json_array(raw: str) -> Optional[List[Any]]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("dialogues"), list):
            return parsed["dialogues"]
    except Exception:
        pass
    m = re.search(r"\[.*\]", txt, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return None


def hygiene_ok(messages: List[Dict[str, str]], mode: str = "direct", skill: str = "") -> bool:
    if not messages or len(messages) < 2 or messages[-1].get("role") != "assistant":
        return False
    convo = [m for m in messages if m.get("role") in ("user", "assistant")]
    if len(convo) < 2 or convo[0]["role"] != "user" or convo[-1]["role"] != "assistant":
        return False
    for i in range(len(convo) - 1):
        if convo[i]["role"] == convo[i + 1]["role"]:
            return False
    last_a = convo[-1]["content"].strip()
    if len(last_a) < 1 or len(last_a) > 1400:
        return False
    turns_to_check = [convo[-1]] if skill == "self_correction" else [m for m in convo if m["role"] == "assistant"]
    for m in turns_to_check:
        txt = m["content"].strip()
        if not txt or has_repetition_loop(txt):
            return False
        low = norm_text(txt)
        if any(cue in low for cue in BOILERPLATE_CUES):
            return False
        if mode == "direct" and txt.startswith("Para "):
            return False
        if mode == "direct" and ("<think>" in txt or "</think>" in txt):
            return False
        if mode == "think" and ("<think>" not in txt or "</think>" not in txt):
            return False
    return True


# ---------------------------------------------------------------------------
# Deterministic verifiers for instruction_following (used for BOTH SFT filtering
# AND exact on-policy ACT-DPO pair verification!)
# ---------------------------------------------------------------------------
def verify_instruction_checks(reply: str, checks: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Return `(passed, failed_reasons)` for exact deterministic format checks."""
    text = reply.strip()
    fails: List[str] = []
    if not text:
        return False, ["empty"]
    if has_repetition_loop(text):
        fails.append("repetition_loop")
    if text.lower().startswith("para ") and not checks.get("allow_para_prefix", False):
        fails.append("para_prefix")

    low = norm_text(text)

    if "exact_bullets" in checks:
        n_req = int(checks["exact_bullets"])
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith("- ") or ln.startswith("* ") or ln.startswith("• ")]
        if len(bullets) != n_req or len(lines) != n_req:
            fails.append(f"exact_bullets:{len(bullets)}/{len(lines)}!= {n_req}")

    if "exact_numbered" in checks:
        n_req = int(checks["exact_numbered"])
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        nums = [ln for ln in lines if re.match(r"^\d+[\.\)]\s+\S+", ln)]
        if len(nums) != n_req or len(lines) != n_req:
            fails.append(f"exact_numbered:{len(nums)}/{len(lines)}!={n_req}")

    if "max_sentences" in checks:
        n_max = int(checks["max_sentences"])
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text) if s.strip()]
        if len(sents) > n_max:
            fails.append(f"max_sentences:{len(sents)}>{n_max}")

    if "max_words" in checks:
        n_max = int(checks["max_words"])
        words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
        if len(words) > n_max:
            fails.append(f"max_words:{len(words)}>{n_max}")

    if "single_word" in checks and checks["single_word"]:
        words = re.findall(r"[^\s.,;:!?\"'()]+", text)
        if len(words) != 1:
            fails.append(f"single_word:{len(words)}!=1")

    if "forbid_word" in checks:
        fw = norm_text(str(checks["forbid_word"]))
        if fw and re.search(rf"\b{re.escape(fw)}\b", low):
            fails.append(f"forbid_word:{fw}")

    if "must_include" in checks:
        mw = norm_text(str(checks["must_include"]))
        if mw and mw not in low:
            fails.append(f"must_include:{mw}")

    if "json_keys" in checks:
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict):
                fails.append("json_not_object")
            else:
                req_keys = set(checks["json_keys"])
                if not req_keys.issubset(set(obj.keys())):
                    fails.append(f"json_missing_keys:{sorted(req_keys - set(obj.keys()))}")
        except Exception:
            fails.append("invalid_json")

    if "all_uppercase" in checks and checks["all_uppercase"]:
        letters = [ch for ch in text if ch.isalpha()]
        if not letters or any(ch.islower() for ch in letters):
            fails.append("not_all_uppercase")

    if "must_end_with" in checks:
        suf = str(checks["must_end_with"])
        if not text.endswith(suf):
            fails.append(f"must_end_with:{suf}")

    if "must_be_question" in checks and checks["must_be_question"]:
        if "?" not in text:
            fails.append("missing_question_mark")

    return (len(fails) == 0), fails


# ---------------------------------------------------------------------------
# Rich bank of programmatic verifiable instruction_following prompt templates
# ---------------------------------------------------------------------------
TOPICS_IF: List[str] = [
    "economizar energia elétrica em casa",
    "organizar a rotina de estudos",
    "cuidar de plantas em apartamento",
    "preparar um café coado gostoso",
    "melhorar a qualidade do sono",
    "fazer uma mala leve para viagem",
    "reduzir o desperdício de alimentos",
    "começar a correr do zero",
    "manter o foco trabalhando de casa",
    "proteger senhas na internet",
    "estudar para uma entrevista de emprego",
    "economizar no supermercado",
    "escolher um bom livro para ler",
    "manter um notebook rápido",
    "organizar as finanças do mês",
    "beber mais água durante o dia",
    "fazer um churrasco simples",
    "aprender um idioma novo sozinho",
    "evitar procrastinação nos estudos",
    "cuidar de um cachorro em apartamento",
    "planejar uma viagem de fim de semana",
    "melhorar a postura no computador",
    "fazer backup de fotos importantes",
    "escrever um e-mail profissional curto",
    "criar o hábito de leitura diária",
    "escolher fones de ouvido duráveis",
    "aproveitar sobras de comida",
    "controlar gastos com delivery",
    "montar um currículo objetivo",
    "revisar matéria antes da prova",
    "fazer alongamento após trabalhar",
    "organizar pastas no computador",
    "lidar com estresse no trabalho",
    "decorar uma sala pequena gastando pouco",
    "fazer compras online com segurança",
    "cuidar da bateria do celular",
    "planejar um almoço saudável rápido",
    "estudar programação em Python",
    "fazer anotações eficientes em aula",
    "manter a geladeira limpa e organizada",
]

CONCEPTS_IF: List[Tuple[str, str]] = [
    ("fotossíntese", "planta"),
    ("inflação", "preço"),
    ("gravidade", "terra"),
    ("nuvem computacional", "internet"),
    ("algoritmo", "computador"),
    ("vacina", "doença"),
    ("reciclagem", "lixo"),
    ("juros compostos", "dinheiro"),
    ("efeito estufa", "calor"),
    ("inteligência artificial", "robô"),
    ("criptografia", "senha"),
    ("energia solar", "sol"),
    ("democracia", "voto"),
    ("biodiversidade", "animal"),
    ("orçamento doméstico", "salário"),
    ("banco de dados", "tabela"),
    ("sistema imunológico", "vírus"),
    ("logística", "entrega"),
    ("sustentabilidade", "natureza"),
    ("ergonomia", "cadeira"),
    ("microbiota intestinal", "bactéria"),
    ("blockchain", "moeda"),
    ("empatia", "pessoa"),
    ("fuso horário", "relógio"),
    ("pressão arterial", "sangue"),
    ("ecossistema", "floresta"),
    ("fermentação", "pão"),
    ("estatística", "número"),
    ("aprendizado de máquina", "dados"),
    ("ciclo da água", "chuva"),
]

JSON_SCENARIOS: List[Tuple[str, List[str]]] = [
    ("Cadastre o livro 'Dom Casmurro' de Machado de Assis (1899)", ["titulo", "autor", "ano"]),
    ("Extraia os dados da receita: Bolo de Cenoura, tempo 45 minutos, porções 8", ["prato", "tempo_min", "porcoes"]),
    ("Estruture o contato: Marina Costa, cidade Recife, profissão dentista", ["nome", "cidade", "profissao"]),
    ("Resuma o produto: Teclado Mecânico, preço 299, em estoque verdadeiro", ["produto", "preco", "disponivel"]),
    ("Formate o evento: Reunião de Projeto, data 14/05, local Sala 3", ["evento", "data", "local"]),
    ("Estruture o filme: Cidade de Deus, direção Fernando Meirelles, nota 9", ["filme", "diretor", "nota"]),
    ("Extraia o pedido: 2 pizzas de calabresa, entrega 20h, pagamento pix", ["itens", "horario", "pagamento"]),
    ("Formate o destino: Gramado, estado RS, clima frio", ["cidade", "estado", "clima"]),
    ("Resuma o curso: Python Prático, carga 20h, nível iniciante", ["curso", "carga", "nivel"]),
    ("Estruture o pet: Thor, espécie cachorro, idade 4", ["nome", "especie", "idade"]),
    ("Extraia a tarefa: Pagar boleto de luz, prioridade alta, prazo sexta", ["tarefa", "prioridade", "prazo"]),
    ("Formate a música: Aquarela, artista Toquinho, gênero MPB", ["musica", "artista", "genero"]),
    ("Estruture a consulta: Dr. Carlos, especialidade cardiologia, hora 09:30", ["medico", "especialidade", "horario"]),
    ("Resuma a vaga: Analista de Dados, modelo remoto, idioma português", ["cargo", "modelo", "idioma"]),
    ("Extraia o voo: código LA3042, origem Brasília, destino Salvador", ["voo", "origem", "destino"]),
    ("Formate o café: Grão Arábica, torra média, peso 250g", ["tipo", "torra", "peso"]),
    ("Estruture a aula: Cálculo 1, dia terça, sala B12", ["disciplina", "dia", "sala"]),
    ("Extraia o carro: Onix, marca Chevrolet, ano 2022", ["modelo", "marca", "ano"]),
    ("Formate o cliente: Rafael Lima, plano mensal, ativo verdadeiro", ["cliente", "plano", "ativo"]),
    ("Resuma o treino: Corrida leve, distância 5km, duração 30min", ["atividade", "distancia", "duracao"]),
]

SINGLE_WORD_QS: List[Tuple[str, str]] = [
    ("Responda em EXATAMENTE uma palavra: qual a cor do céu em um dia limpo?", "azul"),
    ("Diga em apenas uma palavra qual o planeta mais próximo do Sol.", "Mercúrio"),
    ("Em uma única palavra, qual o idioma oficial do Brasil?", "Português"),
    ("Responda com somente uma palavra: qual estação vem depois do verão?", "Outono"),
    ("Em apenas uma palavra, qual é o maior oceano da Terra?", "Pacífico"),
    ("Responda usando exatamente 1 palavra: qual o antônimo de 'rápido'?", "Lento"),
    ("Em uma só palavra, qual é a capital da Argentina?", "Buenos"),  # skip multi-word; keep 1-word below
]

SINGLE_WORD_CLEAN: List[Tuple[str, str]] = [
    ("Responda em EXATAMENTE uma palavra: qual a cor do céu em um dia limpo?", "Azul"),
    ("Diga em apenas uma palavra qual o planeta mais próximo do Sol.", "Mercúrio"),
    ("Em uma única palavra, qual o idioma oficial do Brasil?", "Português"),
    ("Responda com somente uma palavra: qual estação vem depois do verão?", "Outono"),
    ("Em apenas uma palavra, qual é o maior oceano da Terra?", "Pacífico"),
    ("Responda usando exatamente 1 palavra: qual o antônimo de 'rápido'?", "Lento"),
    ("Em uma só palavra, qual o antônimo de 'escuro'?", "Claro"),
    ("Responda com exatamente uma palavra: qual a capital de Portugal?", "Lisboa"),
    ("Em apenas uma palavra, qual a capital da França?", "Paris"),
    ("Diga em uma única palavra: qual a capital do Japão?", "Tóquio"),
    ("Responda em 1 palavra só: quantos dias tem uma semana?", "Sete"),
    ("Em apenas 1 palavra, qual metal tem símbolo químico Au?", "Ouro"),
    ("Responda com uma única palavra: qual animal mia?", "Gato"),
    ("Diga em exatamente uma palavra qual o plural de 'cidadão'.", "Cidadãos"),
    ("Em uma única palavra, qual a capital da Itália?", "Roma"),
    ("Responda usando apenas uma palavra: qual gás as plantas liberam na fotossíntese?", "Oxigênio"),
    ("Diga em uma só palavra: qual a capital da Alemanha?", "Berlim"),
    ("Em apenas uma palavra, qual o resultado por extenso de 5 + 5?", "Dez"),
    ("Responda em 1 única palavra: qual continente abriga o Brasil?", "América"),
    ("Em exatamente uma palavra, qual o antônimo de 'quente'?", "Frio"),
]


def build_programmatic_if_prompts(rng: random.Random) -> List[Dict[str, Any]]:
    """Build ~240 diverse, strictly Python-verifiable instruction_following prompts."""
    items: List[Dict[str, Any]] = []

    # 1. Exact bullets (- )
    for i, topic in enumerate(TOPICS_IF):
        n = 2 + (i % 4)  # 2, 3, 4, 5
        items.append(
            {
                "category": "instruction_following",
                "subtype": f"exact_bullets_{n}",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Liste EXATAMENTE {n} dicas curtas para {topic}. "
                            f"Use somente marcadores começando com '- ', sem texto antes ou depois da lista."
                        ),
                    }
                ],
                "checks": {"exact_bullets": n},
            }
        )

    # 2. Exact numbered list
    for i, topic in enumerate(TOPICS_IF[:25]):
        n = 3 + (i % 3)  # 3, 4, 5
        items.append(
            {
                "category": "instruction_following",
                "subtype": f"exact_numbered_{n}",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Me dê uma lista numerada de 1 a {n} com passos práticos para {topic}. "
                            f"Escreva apenas os {n} itens numerados (1. ..., 2. ...), sem introdução nem conclusão."
                        ),
                    }
                ],
                "checks": {"exact_numbered": n},
            }
        )

    # 3. Forbidden word + max sentences
    for concept, forbid in CONCEPTS_IF:
        items.append(
            {
                "category": "instruction_following",
                "subtype": "forbid_word_short",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Explique o que é {concept} em no máximo 2 frases simples, "
                            f"SEM usar a palavra '{forbid}'."
                        ),
                    }
                ],
                "checks": {"forbid_word": forbid, "max_sentences": 2},
            }
        )

    # 4. Max 1 sentence + max 20 words
    for concept, _ in CONCEPTS_IF[:24]:
        items.append(
            {
                "category": "instruction_following",
                "subtype": "one_sentence_20w",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Defina {concept} em EXATAMENTE 1 frase curta com no máximo 20 palavras.",
                    }
                ],
                "checks": {"max_sentences": 1, "max_words": 20},
            }
        )

    # 5. Pure valid JSON with exact keys
    for desc, keys in JSON_SCENARIOS:
        keys_str = ", ".join(f'"{k}"' for k in keys)
        items.append(
            {
                "category": "instruction_following",
                "subtype": "pure_json",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"{desc}. Retorne APENAS um objeto JSON válido com as chaves {keys_str}, "
                            f"sem crases, sem markdown e sem nenhum texto extra."
                        ),
                    }
                ],
                "checks": {"json_keys": keys},
            }
        )

    # 6. Required word + end marker
    for i, topic in enumerate(TOPICS_IF[:20]):
        must_w = ["prática", "simples", "rápido", "diário", "foco"][i % 5]
        items.append(
            {
                "category": "instruction_following",
                "subtype": "must_include_and_end",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Dê um conselho curto (máximo 2 frases) sobre {topic}. "
                            f"Inclua obrigatoriamente a palavra '{must_w}' e termine a resposta com '[OK]'."
                        ),
                    }
                ],
                "checks": {"must_include": must_w, "max_sentences": 2, "must_end_with": "[OK]"},
            }
        )

    # 7. All uppercase short reply
    for topic in TOPICS_IF[20:32]:
        items.append(
            {
                "category": "instruction_following",
                "subtype": "all_uppercase",
                "mode": "direct",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Escreva uma dica de 1 frase (máximo 18 palavras) sobre {topic}, "
                            f"TODO EM LETRAS MAIÚSCULAS."
                        ),
                    }
                ],
                "checks": {"all_uppercase": True, "max_sentences": 1, "max_words": 18},
            }
        )

    # 8. Exact single word
    for q, ans in SINGLE_WORD_CLEAN:
        items.append(
            {
                "category": "instruction_following",
                "subtype": "single_word",
                "mode": "direct",
                "messages": [{"role": "user", "content": q}],
                "checks": {"single_word": True},
                "gold_answer": ans,
            }
        )

    rng.shuffle(items)
    return items


# ---------------------------------------------------------------------------
# Qwen 3.5 9B parallel synthesis (LM Studio, reasoning_effort="none")
# ---------------------------------------------------------------------------
R2_SKILL_PROMPTS: Dict[str, Tuple[str, str]] = {
    "clarification_needed": (
        "direct",
        "Gere EXATAMENTE {n} diálogos naturais em português do Brasil (PT-BR) onde o pedido do usuário está INCOMPLETO ou AMBÍGUO "
        "(falta o texto/arquivo, falta data/destino/orçamento, pronome sem referente, unidade faltando ou objetivo vago). "
        "A resposta do assistente DEVE ser muito curta (1 a 3 frases), natural em PT-BR, NÃO inventar os dados que faltam e fazer 1 ou 2 perguntas objetivas (com '?') para esclarecer. "
        "NUNCA comece com 'Para ' e NUNCA diga 'Como uma IA'. Tema: {domain}.",
    ),
    "naturalness": (
        "direct",
        "Gere EXATAMENTE {n} diálogos muito naturais em português do Brasil (PT-BR), com 4 ou 6 mensagens (2 ou 3 turnos do usuário), "
        "parecendo uma conversa real brasileira no dia a dia: saudações, desabafo leve, dúvida prática, pedido de analogia simples, reescrita de mensagem de WhatsApp/e-mail ou decisão cotidiana. "
        "O assistente deve ser caloroso, direto, conciso (2 a 4 frases por turno), sem tom robótico, sem listar 10 itens sem ser pedido, NUNCA começando com 'Para ' e NUNCA dizendo 'Como uma IA'. "
        "Tema: {domain}.",
    ),
    "self_correction": (
        "direct",
        "Gere EXATAMENTE {n} diálogos de 4 mensagens (user -> assistant com erro -> user corrigindo de forma natural -> assistant reconhecendo e corrigindo) em PT-BR. "
        "O erro pode ser uma conta errada, detalhe trocado, restrição ignorada ou nome confundido. "
        "Na resposta final, o assistente pede desculpas em 1 frase curta e entrega a resposta 100% correta, sem repetir o erro. Tema: {domain}.",
    ),
    "multiturn_consistency": (
        "direct",
        "Gere EXATAMENTE {n} diálogos de 6 mensagens (3 turnos do usuário) em PT-BR onde no turno 1 o usuário impõe uma regra persistente "
        "(ex.: responder sempre em 1 frase; sempre começar com o nome do usuário; sempre usar 2 bullets '- '; sempre evitar jargão técnico; sempre responder em estilo bem informal). "
        "Nos turnos 2 e 3 o usuário faz perguntas de assuntos diferentes e o assistente MANTÉM 100% a regra do turno 1 em todas as 3 respostas. Tema: {domain}.",
    ),
    "context_retention": (
        "direct",
        "Gere EXATAMENTE {n} diálogos de 4 ou 6 mensagens em PT-BR testando retenção de contexto: o usuário informa um detalhe pessoal "
        "(nome, alergia, orçamento, horário, cidade) e depois atualiza ou muda de assunto; no último turno faz uma pergunta que exige lembrar o valor correto/atualizado. "
        "O assistente responde de forma direta citando exatamente o dado atualizado. Tema: {domain}.",
    ),
    "knowledge_abstention": (
        "direct",
        "Gere EXATAMENTE {n} diálogos curtos em PT-BR testando calibração de conhecimento. "
        "Metade: perguntas sobre eventos em tempo real, resultados de hoje, senhas/dados privados ou detalhes ausentes de um texto curto fornecido — o assistente admite com naturalidade que não tem essa informação, SEM dizer 'Como uma IA' e SEM inventar nada. "
        "Metade: perguntas factuais gerais bem conhecidas ou sobre texto fornecido — o assistente responde direto e exato. Tema: {domain}.",
    ),
    "clarification_unnecessary": (
        "direct",
        "Gere EXATAMENTE {n} diálogos de 2 mensagens em PT-BR onde o usuário escreve de forma informal (com abreviações tipo 'vc', 'pq', 'tá', 'q') "
        "mas o pedido é 100% claro e suficiente. O assistente responde DIRETAMENTE, de forma útil e concisa, SEM fazer perguntas de esclarecimento desnecessárias. Tema: {domain}.",
    ),
}


def _call_lmstudio(
    base_url: str,
    model_name: str,
    sys_msg: str,
    user_msg: str,
    *,
    temperature: float = 0.75,
    max_tokens: int = 1600,
    timeout: int = 120,
) -> Optional[str]:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = (data["choices"][0]["message"].get("content") or "").strip()
        if raw.startswith("<think>") and "</think>" in raw:
            raw = raw.split("</think>", 1)[1].strip()
        return raw
    except Exception:
        return None


def solve_and_verify_if_prompt(
    item: Dict[str, Any],
    base_url: str,
    model_name: str,
) -> Optional[Dict[str, Any]]:
    """Ask Qwen 3.5 9B to answer an instruction_following prompt and verify in Python."""
    if "gold_answer" in item:
        ans = str(item["gold_answer"]).strip()
        ok, _ = verify_instruction_checks(ans, item["checks"])
        if ok:
            return {
                "messages": list(item["messages"]) + [{"role": "assistant", "content": ans}],
                "mode": "direct",
                "category": "instruction_following",
                "subtype": item["subtype"],
                "checks": item["checks"],
                "source": "programmatic_gold_r2",
            }

    sys_msg = (
        "Você é um assistente especialista em português do Brasil. "
        "Cumpra RIGOROSAMENTE todas as restrições de formato, contagem, palavras proibidas/obrigatórias ou JSON pedidas pelo usuário. "
        "Não adicione explicações extras fora do formato pedido."
    )
    user_txt = item["messages"][-1]["content"]
    for attempt in range(2):
        raw = _call_lmstudio(
            base_url,
            model_name,
            sys_msg,
            user_txt,
            temperature=0.25 if attempt == 0 else 0.5,
            max_tokens=320,
            timeout=60,
        )
        if not raw:
            continue
        ok, _ = verify_instruction_checks(raw, item["checks"])
        if ok and hygiene_ok(list(item["messages"]) + [{"role": "assistant", "content": raw}], "direct"):
            return {
                "messages": list(item["messages"]) + [{"role": "assistant", "content": raw.strip()}],
                "mode": "direct",
                "category": "instruction_following",
                "subtype": item["subtype"],
                "checks": item["checks"],
                "source": "qwen3.5-9b_verified_if_r2",
            }
    return None


def synthesize_skill_batch(
    skill: str,
    domain: str,
    n_per_call: int,
    base_url: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    mode, tmpl = R2_SKILL_PROMPTS[skill]
    sys_msg = (
        "Você é um gerador especialista de diálogos naturais em português do Brasil (PT-BR) para treinar assistentes conversacionais. "
        "Retorne APENAS um array JSON válido onde cada item é um objeto {\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, {\"role\": \"assistant\", \"content\": \"...\"}]}. "
        "Sem markdown, sem texto fora do JSON."
    )
    user_msg = tmpl.format(n=n_per_call, domain=domain)
    raw = _call_lmstudio(base_url, model_name, sys_msg, user_msg, temperature=0.8, max_tokens=1800)
    if not raw:
        return []
    arr = extract_json_array(raw)
    if not arr:
        return []

    out: List[Dict[str, Any]] = []
    for item in arr:
        if not isinstance(item, dict) or not isinstance(item.get("messages"), list):
            continue
        msgs = [
            {"role": str(m.get("role", "")).strip(), "content": str(m.get("content", "")).strip()}
            for m in item["messages"]
            if isinstance(m, dict)
        ]
        if not hygiene_ok(msgs, mode, skill=skill):
            continue
        last_asst = msgs[-1]["content"]
        if skill == "clarification_needed":
            if "?" not in last_asst or len(last_asst) > 420:
                continue
        if skill == "self_correction" and len(msgs) < 4:
            continue
        if skill == "multiturn_consistency" and len(msgs) < 6:
            continue
        out.append(
            {
                "messages": msgs,
                "mode": mode,
                "category": skill,
                "source": "qwen3.5-9b_r2",
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Round 2 PT-BR conversational dataset & ACT prompts")
    parser.add_argument("--out-train", default="data/conv_ptbr_train_r2.jsonl")
    parser.add_argument("--out-act", default="data/act_prompts_r2.jsonl")
    parser.add_argument("--r1-train", default="data/conv_ptbr_train.jsonl")
    parser.add_argument("--dev-file", default=str(DEFAULT_BENCH_DIR / "dev.jsonl"))
    parser.add_argument("--judge-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--judge-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--extra-anchors", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--load-lms", action="store_true", help="Auto-load qwen/qwen3.5-9b with parallel=4 in LM Studio")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    t0 = time.perf_counter()

    if args.load_lms:
        print(f"[build_r2] Loading {args.judge_model} in LM Studio (parallel={args.workers}) ...", flush=True)
        subprocess.run(["lms", "unload", "--all"], check=False, capture_output=True)
        subprocess.run(
            ["lms", "load", args.judge_model, "--gpu", "max", "-c", "4096", "--parallel", str(args.workers), "-y"],
            check=True,
        )

    dev_exact, dev_toks = _load_dev_fingerprints(Path(args.dev_file))
    seen_first_turns: Set[str] = set()

    def _accept(msgs: List[Dict[str, str]]) -> bool:
        if _overlaps_dev(msgs, dev_exact, dev_toks):
            return False
        fp = norm_text(" || ".join(m["content"] for m in msgs if m["role"] == "user"))
        if not fp or fp in seen_first_turns:
            return False
        seen_first_turns.add(fp)
        return True

    # 1. Keep clean Round 1 dialogues as foundation
    r1_rows: List[Dict[str, Any]] = []
    r1_path = Path(args.r1_train)
    if r1_path.exists():
        for line in r1_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if hygiene_ok(r.get("messages", []), r.get("mode", "direct")) and _accept(r["messages"]):
                r1_rows.append(r)
    print(f"[build_r2] Loaded {len(r1_rows)} unique clean dialogues from R1.", flush=True)

    # 2. Additional hygiene-filtered open-chat anchors from gigaverbo-v2-sft
    extra_anchors_raw = stream_clean_gigaverbo_anchors(args.extra_anchors + 600, dev_exact, dev_toks, seed=args.seed + 77)
    extra_anchors = [r for r in extra_anchors_raw if _accept(r["messages"])][: args.extra_anchors]
    print(f"[build_r2] Added {len(extra_anchors)} fresh gigaverbo-v2-sft anchors.", flush=True)

    # 3. Programmatic Python-verified instruction_following dialogues
    #    Split 55% for SFT training, 45% held disjoint for on-policy ACT-DPO R2!
    all_if = build_programmatic_if_prompts(rng)
    all_if = [it for it in all_if if not _overlaps_dev(it["messages"], dev_exact, dev_toks)]
    n_if_sft = int(len(all_if) * 0.58)
    if_sft_prompts = all_if[:n_if_sft]
    if_act_prompts = all_if[n_if_sft:]

    print(
        f"[build_r2] Solving & Python-verifying {len(if_sft_prompts)} instruction_following SFT dialogues "
        f"(keeping {len(if_act_prompts)} disjoint for ACT-DPO) ...",
        flush=True,
    )
    verified_if_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(solve_and_verify_if_prompt, it, args.judge_url, args.judge_model) for it in if_sft_prompts]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None and _accept(res["messages"]):
                verified_if_rows.append(res)
    print(f"[build_r2] Python-verified IF dialogues accepted: {len(verified_if_rows)}/{len(if_sft_prompts)}", flush=True)

    # 4. Targeted Qwen 3.5 9B parallel synthesis weighted on the bottlenecks
    #    (n_per_call=2 -> fast & zero truncation)
    skill_targets: Dict[str, int] = {
        "clarification_needed": 180,
        "naturalness": 180,
        "self_correction": 90,
        "multiturn_consistency": 90,
        "context_retention": 60,
        "knowledge_abstention": 60,
        "clarification_unnecessary": 60,
    }
    jobs: List[Tuple[str, str]] = []
    for skill, target_n in skill_targets.items():
        n_calls = (target_n // 2) + 8
        for k in range(n_calls):
            dom = DOMAINS_PTBR[(k * 7 + hash(skill)) % len(DOMAINS_PTBR)]
            jobs.append((skill, dom))
    rng.shuffle(jobs)

    print(f"[build_r2] Synthesizing {len(jobs)} batches (parallel={args.workers}) via {args.judge_model} ...", flush=True)
    synth_by_skill: Dict[str, List[Dict[str, Any]]] = {k: [] for k in skill_targets}
    t_syn = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(synthesize_skill_batch, sk, dom, 2, args.judge_url, args.judge_model): sk for sk, dom in jobs}
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            sk = futs[fut]
            done_cnt += 1
            for row in fut.result():
                if _accept(row["messages"]):
                    synth_by_skill[sk].append(row)
            if done_cnt % 60 == 0 or done_cnt == len(jobs):
                tot = sum(len(v) for v in synth_by_skill.values())
                print(
                    f"[build_r2]   batches {done_cnt}/{len(jobs)} | accepted={tot} ({time.perf_counter() - t_syn:.1f}s)",
                    flush=True,
                )

    # Split 80% of synthesized bottleneck dialogues into SFT train and 20% disjoint into ACT-DPO prompts!
    r2_sft_synth: List[Dict[str, Any]] = []
    act_prompts: List[Dict[str, Any]] = []

    # Add disjoint programmatic IF prompts to ACT-DPO (with exact checks + solved reference!)
    print(f"[build_r2] Preparing {len(if_act_prompts)} verifiable IF prompts for ACT-DPO ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(solve_and_verify_if_prompt, it, args.judge_url, args.judge_model) for it in if_act_prompts]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                act_prompts.append(
                    {
                        "id": f"act_r2_if_{len(act_prompts):04d}",
                        "category": "instruction_following",
                        "subtype": res.get("subtype", "if"),
                        "mode": "direct",
                        "messages": res["messages"][:-1],
                        "reference_reply": res["messages"][-1]["content"],
                        "checks": res.get("checks", {}),
                    }
                )

    for sk, rows in synth_by_skill.items():
        rng.shuffle(rows)
        n_act = min(max(12, int(len(rows) * 0.22)), 45)
        act_slice = rows[:n_act]
        sft_slice = rows[n_act:]
        r2_sft_synth.extend(sft_slice)
        for r in act_slice:
            act_prompts.append(
                {
                    "id": f"act_r2_{sk[:4]}_{len(act_prompts):04d}",
                    "category": sk,
                    "mode": r.get("mode", "direct"),
                    "messages": r["messages"][:-1],
                    "reference_reply": r["messages"][-1]["content"],
                    "checks": {"must_be_question": True} if sk == "clarification_needed" else {},
                }
            )

    # Assemble final SFT training mix:
    #   - Clean R1 dialogues + fresh gigaverbo anchors (BPB protection)
    #   - 2x upsample on the 3 target bottlenecks (verified IF, clarification_needed, naturalness)
    #   - 1x on other fresh R2 skills + identity anchors
    identity_rows = [
        {"messages": list(msgs), "mode": "direct", "category": "identity", "source": "cinlm_identity"}
        for msgs in CINLM_IDENTITY_EXAMPLES
    ]
    upsampled_bottlenecks = [
        r for r in (verified_if_rows + r2_sft_synth) if r.get("category") in ("instruction_following", "clarification_needed", "naturalness")
    ]
    train_rows = (
        r1_rows
        + extra_anchors
        + identity_rows
        + verified_if_rows
        + r2_sft_synth
        + upsampled_bottlenecks
    )
    rng.shuffle(train_rows)
    rng.shuffle(act_prompts)

    out_train = Path(args.out_train)
    out_act = Path(args.out_act)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    out_act.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in act_prompts) + "\n", encoding="utf-8")

    cat_counts: Dict[str, int] = {}
    for r in train_rows:
        c = r.get("category", "anchor")
        cat_counts[c] = cat_counts.get(c, 0) + 1
    act_counts: Dict[str, int] = {}
    for r in act_prompts:
        c = r.get("category", "unknown")
        act_counts[c] = act_counts.get(c, 0) + 1

    manifest = {
        "train_file": str(out_train),
        "act_file": str(out_act),
        "n_train_total": len(train_rows),
        "n_r1_reused": len(r1_rows),
        "n_extra_anchors": len(extra_anchors),
        "n_verified_if_unique": len(verified_if_rows),
        "n_r2_synth_unique_sft": len(r2_sft_synth),
        "n_act_prompts": len(act_prompts),
        "train_by_category": dict(sorted(cat_counts.items())),
        "act_by_category": dict(sorted(act_counts.items())),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(str(out_train).replace(".jsonl", ".manifest.json")).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
