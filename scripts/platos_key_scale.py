#!/usr/bin/env python3
"""Phase 4b — Plato's Key Latent Transplant + Closed-Form Engram Writing at Scale (N=200).

Addresses Limitation #6 of the preliminary CinLM report by scaling Plato's Key & closed-form
Engram writing to N=200 PT-BR factual entries (140 calibration / 60 held-out test), each
paired with an UNSEEN paraphrase prompt, measuring:
  1. Donor vs Recipient baseline vs PCA-Procrustes Transplant (with Haar-random & shuffled controls)
     and exact two-sided McNemar p-value on canonical & unseen paraphrase prompts.
  2. Closed-form Layer-7 Engram writing (`pinv(W_v)`, zero backprop, Donor UNLOADED) across
     edit scales M in {5, 10, 20, all_recovered}, measuring:
       - Direct edit accuracy (canonical prompts, no donor)
       - Paraphrase generalization (unseen paraphrases, no donor)
       - Exact collateral delta-BPB on zero-truncation Wikipedia PT-BR (`val_wiki_ptbr_local.jsonl`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import (  # noqa: E402
    compute_bpb_on_loaded_model,
    free_gpu_memory,
    get_git_commit,
    load_cinlm_checkpoint,
    maybe_unload_lmstudio,
    pick_device,
    pick_dtype,
)
from platos_key_transplant import (  # noqa: E402
    _matches_target,
    eval_transplant_pair,
    extract_cinlm_residuals,
    extract_hf_donor_residuals,
    fit_pca_procrustes,
    translate_vector,
    write_translated_deltas_to_engram,
)


def build_200_ptbr_facts_with_paraphrases() -> List[Tuple[str, str, str]]:
    """Return exactly 200 distinct PT-BR facts as `(canonical_prompt, paraphrase_prompt, target)`."""
    facts: List[Tuple[str, str, str]] = []

    # 1. Capitais de países (56)
    world_capitals = [
        ("do Brasil", "no Brasil", "Brasília"),
        ("da França", "na França", "Paris"),
        ("do Japão", "no Japão", "Tóquio"),
        ("da Itália", "na Itália", "Roma"),
        ("da Alemanha", "na Alemanha", "Berlim"),
        ("da Espanha", "na Espanha", "Madri"),
        ("de Portugal", "em Portugal", "Lisboa"),
        ("da Argentina", "na Argentina", "Buenos"),
        ("do Chile", "no Chile", "Santiago"),
        ("do Peru", "no Peru", "Lima"),
        ("da Colômbia", "na Colômbia", "Bogotá"),
        ("do Uruguai", "no Uruguai", "Montevidéu"),
        ("do Paraguai", "no Paraguai", "Assunção"),
        ("do México", "no México", "Cidade"),
        ("do Canadá", "no Canadá", "Ottawa"),
        ("da Inglaterra", "na Inglaterra", "Londres"),
        ("da Rússia", "na Rússia", "Moscou"),
        ("da China", "na China", "Pequim"),
        ("da Índia", "na Índia", "Nova"),
        ("do Egito", "no Egito", "Cairo"),
        ("da Grécia", "na Grécia", "Atenas"),
        ("da Turquia", "na Turquia", "Ancara"),
        ("da Austrália", "na Austrália", "Camberra"),
        ("da Áustria", "na Áustria", "Viena"),
        ("da Bélgica", "na Bélgica", "Bruxelas"),
        ("da Holanda", "na Holanda", "Amsterdã"),
        ("da Suécia", "na Suécia", "Estocolmo"),
        ("da Noruega", "na Noruega", "Oslo"),
        ("da Finlândia", "na Finlândia", "Helsinque"),
        ("da Polônia", "na Polônia", "Varsóvia"),
        ("da Irlanda", "na Irlanda", "Dublin"),
        ("da Suíça", "na Suíça", "Berna"),
        ("de Cuba", "em Cuba", "Havana"),
        ("da Venezuela", "na Venezuela", "Caracas"),
        ("do Equador", "no Equador", "Quito"),
        ("da Coreia do Sul", "na Coreia do Sul", "Seul"),
        ("da Tailândia", "na Tailândia", "Bangcoc"),
        ("do Marrocos", "no Marrocos", "Rabat"),
        ("do Quênia", "no Quênia", "Nairóbi"),
        ("de Israel", "em Israel", "Jerusalém"),
        ("da Dinamarca", "na Dinamarca", "Copenhague"),
        ("da Hungria", "na Hungria", "Budapeste"),
        ("da Romênia", "na Romênia", "Bucareste"),
        ("da Ucrânia", "na Ucrânia", "Kiev"),
        ("da República Tcheca", "na República Tcheca", "Praga"),
        ("da Croácia", "na Croácia", "Zagreb"),
        ("da Bulgária", "na Bulgária", "Sófia"),
        ("da Sérvia", "na Sérvia", "Belgrado"),
        ("da Islândia", "na Islândia", "Reykjavik"),
        ("da Nova Zelândia", "na Nova Zelândia", "Wellington"),
        ("do Vietnã", "no Vietnã", "Hanói"),
        ("da Indonésia", "na Indonésia", "Jacarta"),
        ("das Filipinas", "nas Filipinas", "Manila"),
        ("da Arábia Saudita", "na Arábia Saudita", "Riade"),
        ("do Irã", "no Irã", "Teerã"),
        ("da Bolívia", "na Bolívia", "Sucre"),
    ]
    for gen, loc, cap in world_capitals:
        facts.append((f"A capital {gen} é", f"A sede do governo {loc} fica na cidade de", cap))

    # 2. Capitais dos 26 estados brasileiros (26)
    br_states = [
        ("de São Paulo", "em São Paulo", "São"),
        ("do Rio de Janeiro", "no Rio de Janeiro", "Rio"),
        ("de Minas Gerais", "em Minas Gerais", "Belo"),
        ("da Bahia", "na Bahia", "Salvador"),
        ("de Pernambuco", "em Pernambuco", "Recife"),
        ("do Ceará", "no Ceará", "Fortaleza"),
        ("do Paraná", "no Paraná", "Curitiba"),
        ("de Santa Catarina", "em Santa Catarina", "Florianópolis"),
        ("do Rio Grande do Sul", "no Rio Grande do Sul", "Porto"),
        ("do Amazonas", "no Amazonas", "Manaus"),
        ("do Pará", "no Pará", "Belém"),
        ("de Goiás", "em Goiás", "Goiânia"),
        ("do Espírito Santo", "no Espírito Santo", "Vitória"),
        ("da Paraíba", "na Paraíba", "João"),
        ("de Alagoas", "em Alagoas", "Maceió"),
        ("de Sergipe", "em Sergipe", "Aracaju"),
        ("do Rio Grande do Norte", "no Rio Grande do Norte", "Natal"),
        ("do Maranhão", "no Maranhão", "São"),
        ("do Piauí", "no Piauí", "Teresina"),
        ("de Mato Grosso", "em Mato Grosso", "Cuiabá"),
        ("de Mato Grosso do Sul", "em Mato Grosso do Sul", "Campo"),
        ("do Tocantins", "no Tocantins", "Palmas"),
        ("do Acre", "no Acre", "Rio"),
        ("de Rondônia", "em Rondônia", "Porto"),
        ("de Roraima", "em Roraima", "Boa"),
        ("do Amapá", "no Amapá", "Macapá"),
    ]
    for gen, loc, cap in br_states:
        facts.append((f"A capital {gen} é", f"O governo estadual {loc} tem sede em", cap))

    # 3. Idiomas oficiais (22)
    langs = [
        ("do Brasil", "no Brasil", "português"),
        ("da França", "na França", "francês"),
        ("da Alemanha", "na Alemanha", "alemão"),
        ("da Itália", "na Itália", "italiano"),
        ("do Japão", "no Japão", "japonês"),
        ("da Rússia", "na Rússia", "russo"),
        ("da Espanha", "na Espanha", "espanhol"),
        ("da Inglaterra", "na Inglaterra", "inglês"),
        ("da Grécia", "na Grécia", "grego"),
        ("da Polônia", "na Polônia", "polonês"),
        ("da Suécia", "na Suécia", "sueco"),
        ("da Turquia", "na Turquia", "turco"),
        ("de Portugal", "em Portugal", "português"),
        ("da Argentina", "na Argentina", "espanhol"),
        ("do México", "no México", "espanhol"),
        ("da China", "na China", "mandarim"),
        ("da Coreia do Sul", "na Coreia do Sul", "coreano"),
        ("da Holanda", "na Holanda", "holandês"),
        ("da Noruega", "na Noruega", "norueguês"),
        ("da Dinamarca", "na Dinamarca", "dinamarquês"),
        ("da Hungria", "na Hungria", "húngaro"),
        ("do Egito", "no Egito", "árabe"),
    ]
    for gen, loc, lang in langs:
        facts.append((f"O idioma oficial {gen} é o", f"A língua principal falada {loc} é o", lang))

    # 4. Moedas (20)
    currencies = [
        ("do Brasil", "no Brasil", "o", "real"),
        ("dos Estados Unidos", "nos Estados Unidos", "o", "dólar"),
        ("do Japão", "no Japão", "o", "iene"),
        ("da Inglaterra", "na Inglaterra", "a", "libra"),
        ("da França", "na França", "o", "euro"),
        ("da Alemanha", "na Alemanha", "o", "euro"),
        ("da Itália", "na Itália", "o", "euro"),
        ("de Portugal", "em Portugal", "o", "euro"),
        ("da Espanha", "na Espanha", "o", "euro"),
        ("da Argentina", "na Argentina", "o", "peso"),
        ("do México", "no México", "o", "peso"),
        ("da Rússia", "na Rússia", "o", "rublo"),
        ("da China", "na China", "o", "yuan"),
        ("da Suíça", "na Suíça", "o", "franco"),
        ("da Índia", "na Índia", "a", "rúpia"),
        ("da Coreia do Sul", "na Coreia do Sul", "o", "won"),
        ("da Suécia", "na Suécia", "a", "coroa"),
        ("da Turquia", "na Turquia", "a", "lira"),
        ("da África do Sul", "na África do Sul", "o", "rand"),
        ("de Israel", "em Israel", "o", "shekel"),
    ]
    for gen, loc, art, cur in currencies:
        facts.append((f"A moeda oficial {gen} é {art}", f"O dinheiro utilizado {loc} chama-se", cur))

    # 5. Elementos químicos -> símbolos (26)
    elements = [
        ("da água", "da molécula de água", "H2O"),
        ("do oxigênio", "para o elemento oxigênio", "O"),
        ("do hidrogênio", "para o elemento hidrogênio", "H"),
        ("do carbono", "para o elemento carbono", "C"),
        ("do ouro", "para o elemento ouro", "Au"),
        ("da prata", "para o elemento prata", "Ag"),
        ("do ferro", "para o elemento ferro", "Fe"),
        ("do sódio", "para o elemento sódio", "Na"),
        ("do potássio", "para o elemento potássio", "K"),
        ("do cálcio", "para o elemento cálcio", "Ca"),
        ("do cobre", "para o elemento cobre", "Cu"),
        ("do nitrogênio", "para o elemento nitrogênio", "N"),
        ("do hélio", "para o elemento hélio", "He"),
        ("do cloro", "para o elemento cloro", "Cl"),
        ("do zinco", "para o elemento zinco", "Zn"),
        ("do chumbo", "para o elemento chumbo", "Pb"),
        ("do mercúrio", "para o elemento mercúrio", "Hg"),
        ("do alumínio", "para o elemento alumínio", "Al"),
        ("do silício", "para o elemento silício", "Si"),
        ("do fósforo", "para o elemento fósforo", "P"),
        ("do enxofre", "para o elemento enxofre", "S"),
        ("do magnésio", "para o elemento magnésio", "Mg"),
        ("do lítio", "para o elemento lítio", "Li"),
        ("do níquel", "para o elemento níquel", "Ni"),
        ("da platina", "para o elemento platina", "Pt"),
        ("do urânio", "para o elemento urânio", "U"),
    ]
    for gen, para, sym in elements:
        facts.append((f"O símbolo químico {gen} é", f"Na tabela periódica, a sigla {para} é", sym))

    # 6. Ciências, Geografia, Cultura e História (50)
    misc = [
        ("O planeta mais próximo do Sol é", "No Sistema Solar, o primeiro planeta a partir do Sol é", "Mercúrio"),
        ("O maior planeta do Sistema Solar é", "Entre todos os planetas do Sistema Solar, o maior é", "Júpiter"),
        ("O planeta conhecido como planeta vermelho é", "O astro apelidado de planeta vermelho chama-se", "Marte"),
        ("O planeta famoso por seus anéis visíveis é", "Conhecido pelos grandes anéis ao seu redor, o planeta é", "Saturno"),
        ("O satélite natural da Terra é a", "O corpo celeste que orbita naturalmente a Terra é a", "Lua"),
        ("O maior oceano da Terra é o Oceano", "Em extensão marítima, o maior oceano do planeta é o", "Pacífico"),
        ("O maior rio do Brasil em volume de água é o Rio", "No norte brasileiro corre o rio mais caudaloso do mundo, o Rio", "Amazonas"),
        ("O continente onde fica o Brasil é a América do", "Geograficamente, o Brasil pertence à América do", "Sul"),
        ("O continente onde fica o Egito é a", "O Egito localiza-se principalmente no continente chamado", "África"),
        ("O continente onde fica o Japão é a", "O arquipélago japonês faz parte do continente conhecido como", "Ásia"),
        ("O continente onde fica a França é a", "A França é um país situado no continente da", "Europa"),
        ("O continente onde fica a Austrália é a", "A Austrália integra o continente denominado", "Oceania"),
        ("O maior deserto quente do mundo é o Deserto do", "Localizado no norte da África, o maior deserto quente é o", "Saara"),
        ("A montanha mais alta da Terra é o Monte", "No Himalaia fica o pico mais alto do planeta, chamado", "Everest"),
        ("O autor do livro Dom Casmurro é", "O clássico romance Dom Casmurro foi escrito por", "Machado"),
        ("O autor de Os Lusíadas é Luís de", "A epopeia portuguesa Os Lusíadas tem como autor Luís de", "Camões"),
        ("O autor de O Pequeno Príncipe é Antoine de", "O famoso livro O Pequeno Príncipe foi escrito por Antoine de", "Saint"),
        ("O autor de Dom Quixote é Miguel de", "A obra espanhola Dom Quixote foi escrita por Miguel de", "Cervantes"),
        ("O autor de Vidas Secas é", "O romance nordestino Vidas Secas foi escrito por", "Graciliano"),
        ("O autor de Grande Sertão: Veredas é João Guimarães", "A obra Grande Sertão: Veredas foi escrita por Guimarães", "Rosa"),
        ("O autor de Memórias Póstumas de Brás Cubas é", "Brás Cubas é personagem do livro escrito por", "Machado"),
        ("O autor de Romeu e Julieta é William", "A tragédia Romeu e Julieta foi escrita por William", "Shakespeare"),
        ("O pintor da Mona Lisa é Leonardo da", "A famosa tela Mona Lisa foi pintada por Leonardo da", "Vinci"),
        ("O pintor de A Noite Estrelada é Vincent van", "O quadro A Noite Estrelada foi criado por Vincent van", "Gogh"),
        ("O pintor de Guernica é Pablo", "A célebre pintura Guernica foi feita por Pablo", "Picasso"),
        ("O cientista que formulou a teoria da relatividade foi Albert", "A famosa equação E=mc² e a relatividade foram propostas por Albert", "Einstein"),
        ("O cientista que formulou a lei da gravitação universal foi Isaac", "As leis do movimento e da gravitação foram escritas por Isaac", "Newton"),
        ("O cientista que propôs a teoria da evolução foi Charles", "A seleção natural e a evolução das espécies foram descritas por Charles", "Darwin"),
        ("A cientista pioneira na radioatividade foi Marie", "Ganhadora de dois prêmios Nobel pela radioatividade, ela se chamava Marie", "Curie"),
        ("O inventor brasileiro associado ao avião 14-Bis foi Santos", "O pioneiro da aviação que voou o 14-Bis em Paris foi Santos", "Dumont"),
        ("O metal líquido em temperatura ambiente é o", "Entre os metais, o único líquido à temperatura ambiente é o", "mercúrio"),
        ("O órgão responsável por bombear sangue no corpo humano é o", "No sistema circulatório humano, o sangue é bombeado pelo", "coração"),
        ("O processo pelo qual as plantas produzem energia com luz solar é a", "As folhas convertem luz solar em energia química por meio da", "fotossíntese"),
        ("A unidade básica estrutural dos seres vivos é a", "Todo organismo vivo é formado por unidades microscópicas chamadas de", "célula"),
        ("O gás mais abundante na atmosfera terrestre é o", "Quase 78% do ar que respiramos é composto pelo gás", "nitrogênio"),
        ("O gás essencial para a respiração humana é o", "Para sobreviver, os pulmões humanos absorvem do ar o gás", "oxigênio"),
        ("A estrela no centro do nosso Sistema Solar é o", "Todos os planetas do nosso sistema orbitam a estrela chamada", "Sol"),
        ("O número de estados federativos do Brasil (sem o DF) é", "Além do Distrito Federal, o Brasil possui quantos estados? São", "26"),
        ("O ano da Proclamação da Independência do Brasil foi", "Dom Pedro I declarou a independência brasileira no ano de", "1822"),
        ("O ano da Proclamação da República no Brasil foi", "A república brasileira foi proclamada em 15 de novembro de", "1889"),
        ("O ano da chegada de Pedro Álvares Cabral ao Brasil foi", "A esquadra portuguesa liderada por Cabral chegou ao Brasil em", "1500"),
        ("O ano da abolição da escravidão no Brasil pela Lei Áurea foi", "A Princesa Isabel assinou a Lei Áurea no ano de", "1888"),
        ("O instrumento musical de seis cordas muito popular no Brasil é o", "Muito usado na MPB e no samba, o instrumento acústico de 6 cordas é o", "violão"),
        ("A maior floresta tropical do mundo é a Floresta", "Ocupando grande parte da América do Sul, a maior mata tropical é a", "Amazônica"),
        ("O monumento famoso no topo do Morro do Corcovado no Rio é o Cristo", "Um dos cartões-postais mais conhecidos do Rio de Janeiro é o Cristo", "Redentor"),
        ("A torre metálica mais famosa de Paris é a Torre", "Símbolo máximo da capital francesa, ela se chama Torre", "Eiffel"),
        ("As antigas tumbas monumentais do Egito são chamadas de", "Em Gizé ficam as célebres construções triangulares conhecidas como", "pirâmides"),
        ("O maior mamífero vivo do planeta é a baleia", "Nos oceanos vive o maior animal da Terra, chamado baleia", "azul"),
        ("O animal terrestre mais rápido do mundo é o", "Capaz de superar 100 km/h em corrida curta, o felino mais veloz é o", "guepardo"),
        ("A estação do ano mais fria é o", "Entre as quatro estações, aquela com temperaturas mais baixas é o", "inverno"),
    ]
    facts.extend(misc)
    assert len(facts) == 200, f"Expected 200 facts, got {len(facts)}"
    return facts


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided McNemar binomial p-value (zero scipy dependency)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


@torch.no_grad()
def eval_engram_no_donor(
    model: CinLM,
    tok: Any,
    prompts_targets: List[Tuple[str, str]],
    device: torch.device,
) -> Tuple[int, List[bool]]:
    hits: List[bool] = []
    for p, tgt in prompts_targets:
        ids = tok.encode(p).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(x, max_new_tokens=5, temperature=0.0)[0, len(ids) :].tolist()
        txt = tok.decode(gen).strip()
        hits.append(_matches_target(txt, tgt))
    return sum(hits), hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4b: Plato's Key + Engram Write at Scale (N=200 + paraphrases + dBPB)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--donor-model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--val-bpb-file", default="data/val_wiki_ptbr_local.jsonl")
    parser.add_argument("--donor-layer", type=int, default=12)
    parser.add_argument("--recipient-layer", type=int, default=5)
    parser.add_argument("--engram-layer", type=int, default=7)
    parser.add_argument("--pca-k", type=int, default=64)
    parser.add_argument("--n-test", type=int, default=60)
    parser.add_argument("--write-beta", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="eval_outputs/phase4_platos_key_scale200.json")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype("bf16" if device.type == "cuda" else "auto", device)
    if device.type == "cuda":
        maybe_unload_lmstudio()

    all_facts = build_200_ptbr_facts_with_paraphrases()
    rng = random.Random(args.seed)
    order = list(range(len(all_facts)))
    rng.shuffle(order)
    test_idx = set(order[: args.n_test])
    cal_facts = [all_facts[i] for i in range(len(all_facts)) if i not in test_idx]
    test_facts = [all_facts[i] for i in range(len(all_facts)) if i in test_idx]
    print(f"[Plato200] Split: {len(cal_facts)} calibration / {len(test_facts)} held-out test (each + unseen paraphrase).", flush=True)

    cal_canon = [f[0] for f in cal_facts]
    test_canon = [f[0] for f in test_facts]
    test_para = [f[1] for f in test_facts]
    all_prompts_for_donor = cal_canon + test_canon + test_para

    # Stage 1: Donor extraction (unloaded immediately after to keep peak VRAM < 4 GB!)
    print(f"[Plato200] Stage 1: Extracting Donor ({args.donor_model}) residuals on {len(all_prompts_for_donor)} prompts ...", flush=True)
    t0 = time.perf_counter()
    donor_layers, donor_gens = extract_hf_donor_residuals(args.donor_model, all_prompts_for_donor, device)
    free_gpu_memory(device)
    n_cal = len(cal_canon)
    n_tst = len(test_canon)
    donor_cal_L = donor_layers[args.donor_layer][:n_cal]
    donor_tst_canon_L = donor_layers[args.donor_layer][n_cal : n_cal + n_tst]
    donor_tst_para_L = donor_layers[args.donor_layer][n_cal + n_tst :]
    donor_canon_hits = [_matches_target(g, f[2]) for g, f in zip(donor_gens[n_cal : n_cal + n_tst], test_facts)]
    donor_para_hits = [_matches_target(g, f[2]) for g, f in zip(donor_gens[n_cal + n_tst :], test_facts)]
    print(
        f"  Donor done in {time.perf_counter()-t0:.1f}s | Test canonical={sum(donor_canon_hits)}/{n_tst} "
        f"| Test paraphrase={sum(donor_para_hits)}/{n_tst}",
        flush=True,
    )

    # Stage 2: Recipient CinLM baseline extraction + BPB baseline
    print(f"[Plato200] Stage 2: Loading CinLM ({args.checkpoint}) & extracting residuals ...", flush=True)
    tok = Tokenizer.from_file(args.tokenizer)
    model, meta = load_cinlm_checkpoint(Path(args.checkpoint), device, dtype)

    cinlm_layers, cinlm_gens = extract_cinlm_residuals(model, tok, all_prompts_for_donor, device)
    cinlm_cal_L = cinlm_layers[args.recipient_layer][:n_cal]
    cinlm_cal_eng = cinlm_layers[args.engram_layer][:n_cal]
    cinlm_tst_eng = cinlm_layers[args.engram_layer][n_cal : n_cal + n_tst]

    base_canon_hits = [_matches_target(g, f[2]) for g, f in zip(cinlm_gens[n_cal : n_cal + n_tst], test_facts)]
    base_para_hits = [_matches_target(g, f[2]) for g, f in zip(cinlm_gens[n_cal + n_tst :], test_facts)]
    print(
        f"  CinLM Baseline | Test canonical={sum(base_canon_hits)}/{n_tst} ({100*sum(base_canon_hits)/n_tst:.1f}%) "
        f"| Test paraphrase={sum(base_para_hits)}/{n_tst} ({100*sum(base_para_hits)/n_tst:.1f}%)",
        flush=True,
    )

    val_bpb_path = Path(args.val_bpb_file)
    bpb_base = compute_bpb_on_loaded_model(model, tok, val_bpb_path, device, max_len=2048, stride=1024)
    print(f"  Baseline Wikipedia PT-BR BPB = {bpb_base['bits_per_byte']:.5f}", flush=True)

    # Stage 3: Fit PCA-Procrustes (Donor L12 -> CinLM L5) & evaluate canonical + paraphrase + controls
    align_rec = fit_pca_procrustes(donor_cal_L, cinlm_cal_L, k=args.pca_k)
    test_canon_pairs = [(f[0], f[2]) for f in test_facts]
    test_para_pairs = [(f[1], f[2]) for f in test_facts]

    tr_canon_hits, tr_canon_gens = eval_transplant_pair(
        model, tok, test_canon_pairs, donor_tst_canon_L, align_rec, args.recipient_layer, device
    )
    tr_para_hits, tr_para_gens = eval_transplant_pair(
        model, tok, test_para_pairs, donor_tst_para_L, align_rec, args.recipient_layer, device
    )
    ctrl_rand_hits, _ = eval_transplant_pair(
        model, tok, test_canon_pairs, donor_tst_canon_L, align_rec, args.recipient_layer, device, random_control=True
    )
    ctrl_shuf_hits, _ = eval_transplant_pair(
        model, tok, test_canon_pairs, donor_tst_canon_L, align_rec, args.recipient_layer, device, shuffle_vecs=True
    )

    gained_idx = [i for i in range(n_tst) if (not base_canon_hits[i]) and tr_canon_hits[i]]
    lost_idx = [i for i in range(n_tst) if base_canon_hits[i] and (not tr_canon_hits[i])]
    p_canon = mcnemar_exact_p(len(gained_idx), len(lost_idx))

    gained_para = [i for i in range(n_tst) if (not base_para_hits[i]) and tr_para_hits[i]]
    lost_para = [i for i in range(n_tst) if base_para_hits[i] and (not tr_para_hits[i])]
    p_para = mcnemar_exact_p(len(gained_para), len(lost_para))

    print(
        f"\n[Plato200 Transplant L{args.donor_layer}->L{args.recipient_layer}, k={args.pca_k}]"
        f"\n  Canonical : {sum(base_canon_hits)}/{n_tst} -> {sum(tr_canon_hits)}/{n_tst} "
        f"(+{len(gained_idx)}/-{len(lost_idx)}, McNemar p={p_canon:.4f}) | rand={sum(ctrl_rand_hits)}/{n_tst} | shuf={sum(ctrl_shuf_hits)}/{n_tst}"
        f"\n  Paraphrase: {sum(base_para_hits)}/{n_tst} -> {sum(tr_para_hits)}/{n_tst} "
        f"(+{len(gained_para)}/-{len(lost_para)}, McNemar p={p_para:.4f})",
        flush=True,
    )

    # Stage 4: Closed-Form Layer-7 Engram Write Scaling Curve (WITHOUT donor!) + Paraphrase + Collateral dBPB
    # Fit Donor L12 -> CinLM Layer 7 Engram space on the 140 calibration facts
    align_eng = fit_pca_procrustes(donor_cal_L, cinlm_cal_eng, k=args.pca_k)
    # Candidate edits: facts where Donor knows the answer and CinLM baseline missed it
    edit_candidates = [i for i in range(n_tst) if donor_canon_hits[i] and (not base_canon_hits[i])]
    # Put transplant-recovered facts first
    edit_candidates.sort(key=lambda i: (0 if tr_canon_hits[i] else 1, i))

    engram_table_backups = [tbl.weight.detach().clone() for tbl in model.layers[args.engram_layer].engram.tables]
    scales = [m for m in (5, 10, 20, len(edit_candidates)) if 0 < m <= len(edit_candidates)]
    scales = sorted(set(scales))
    engram_scaling_results: List[Dict[str, Any]] = []

    print(
        f"\n[Plato200 Engram Write] Testing closed-form Layer-{args.engram_layer} Engram writes "
        f"(beta={args.write_beta}, candidates={len(edit_candidates)}, scales={scales}) ...",
        flush=True,
    )
    for m_edits in scales:
        # Restore pristine Engram tables before each scale point
        for tbl, orig_w in zip(model.layers[args.engram_layer].engram.tables, engram_table_backups):
            tbl.weight.data.copy_(orig_w)

        chosen = edit_candidates[:m_edits]
        write_items: List[Tuple[str, str, torch.Tensor]] = []
        for i in chosen:
            z_hat_eng = translate_vector(donor_tst_canon_L[i], align_eng)
            delta_h = args.write_beta * (z_hat_eng - cinlm_tst_eng[i])
            write_items.append((test_facts[i][0], test_facts[i][2], delta_h))

        n_written = write_translated_deltas_to_engram(model, tok, write_items, args.engram_layer, device)

        # Evaluate WITHOUT donor on: (1) all 60 canonical, (2) edited subset canonical, (3) edited subset unseen paraphrases, (4) collateral BPB
        canon_total, canon_mask = eval_engram_no_donor(model, tok, test_canon_pairs, device)
        para_total, para_mask = eval_engram_no_donor(model, tok, test_para_pairs, device)
        edited_canon_ok = sum(1 for i in chosen if canon_mask[i])
        edited_para_ok = sum(1 for i in chosen if para_mask[i])
        unedited_base_ok = sum(1 for i in range(n_tst) if i not in chosen and base_canon_hits[i])
        unedited_after_ok = sum(1 for i in range(n_tst) if i not in chosen and canon_mask[i])

        bpb_after = compute_bpb_on_loaded_model(model, tok, val_bpb_path, device, max_len=2048, stride=1024)
        dbpb = round(bpb_after["bits_per_byte"] - bpb_base["bits_per_byte"], 5)

        rec = {
            "n_edits": n_written,
            "all_canon_acc": f"{canon_total}/{n_tst}",
            "all_canon_rate": round(canon_total / n_tst, 4),
            "edited_canon_success": f"{edited_canon_ok}/{len(chosen)}",
            "edited_canon_rate": round(edited_canon_ok / max(1, len(chosen)), 4),
            "edited_paraphrase_transfer": f"{edited_para_ok}/{len(chosen)}",
            "edited_paraphrase_rate": round(edited_para_ok / max(1, len(chosen)), 4),
            "all_para_acc": f"{para_total}/{n_tst}",
            "unedited_retention": f"{unedited_after_ok}/{unedited_base_ok}",
            "bpb_after": bpb_after["bits_per_byte"],
            "delta_bpb": dbpb,
        }
        engram_scaling_results.append(rec)
        print(
            f"  M={n_written:2d} edits | AllCanon={canon_total}/{n_tst} (base={sum(base_canon_hits)}) | "
            f"EditedOK={edited_canon_ok}/{len(chosen)} | ParaTransfer={edited_para_ok}/{len(chosen)} | "
            f"UneditedRet={unedited_after_ok}/{unedited_base_ok} | BPB={bpb_after['bits_per_byte']:.5f} (dBPB={dbpb:+.5f})",
            flush=True,
        )

    report = {
        "experiment": "platos_key_and_engram_write_scale200",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "checkpoint": args.checkpoint,
        "donor_model": args.donor_model,
        "n_total_facts": len(all_facts),
        "n_calibration": n_cal,
        "n_test": n_tst,
        "layers": {"donor": args.donor_layer, "recipient": args.recipient_layer, "engram": args.engram_layer},
        "pca_k": args.pca_k,
        "bpb_baseline": bpb_base,
        "transplant": {
            "donor_canonical": f"{sum(donor_canon_hits)}/{n_tst}",
            "donor_paraphrase": f"{sum(donor_para_hits)}/{n_tst}",
            "baseline_canonical": f"{sum(base_canon_hits)}/{n_tst}",
            "baseline_paraphrase": f"{sum(base_para_hits)}/{n_tst}",
            "transplant_canonical": f"{sum(tr_canon_hits)}/{n_tst}",
            "transplant_canonical_gained": len(gained_idx),
            "transplant_canonical_lost": len(lost_idx),
            "mcnemar_p_canonical": round(p_canon, 5),
            "transplant_paraphrase": f"{sum(tr_para_hits)}/{n_tst}",
            "transplant_paraphrase_gained": len(gained_para),
            "transplant_paraphrase_lost": len(lost_para),
            "mcnemar_p_paraphrase": round(p_para, 5),
            "control_haar_random": f"{sum(ctrl_rand_hits)}/{n_tst}",
            "control_shuffled": f"{sum(ctrl_shuf_hits)}/{n_tst}",
        },
        "engram_write_scaling": engram_scaling_results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Plato200 Done] Saved reproducible report to {out_path}", flush=True)

    del model
    gc.collect()
    free_gpu_memory(device)


if __name__ == "__main__":
    main()
