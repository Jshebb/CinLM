#!/usr/bin/env python3
"""Diagnostic Feedback Probe (Conditions A / B / C / D) for CinLM — ZERO weight updates.

Tests up to ~100 failure cases of V0 (CinLM-1B-SFT) on `benchmarks/conversation_ptbr/dev.jsonl`
under four strictly controlled in-context conditions without changing any model weights:
  - A (Baseline): original V0 reply on the conversation
  - B (Reflection): "Revise sua resposta e corrija possíveis erros."
  - C (Feedback without solution): teacher (Qwen/Qwen3.5-9B 4-bit or LM Studio) diagnoses
    the mistake WITHOUT revealing the final answer
  - D (Demonstrated solution): teacher supplies the explicit corrected answer/model reply
    and asks CinLM to produce the corrected final response

Memory-safe 12 GB VRAM orchestration:
  CinLM (~2.02 GB BF16) and the teacher/judge (~6 GB 4-bit NF4) are NEVER resident in VRAM
  at the same time; each stage cleanly unloads GPU memory before the next stage begins.

Decision Gate (from HANDOFF_5070TI.md):
  - If B improves meaningfully over A -> explore reflection prompting / activation steering (V7)
  - If C improves meaningfully over B -> investigate SDPO (V8)
  - If ONLY D improves meaningfully   -> prioritize surgical LoRA SFT (V2) and ACT-DPO (V3)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# Allow importing shared utilities from scripts/eval_conversation.py cleanly
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_conversation import (  # noqa: E402
    DEFAULT_BENCH_DIR,
    DEFAULT_JUDGE_MODEL,
    LocalJudgeClient,
    evaluate_deterministic_case,
    free_gpu_memory,
    generate_replies_for_cases,
    get_git_commit,
    load_benchmark_split,
    load_cinlm_checkpoint,
    parse_judge_json,
    pick_device,
    pick_dtype,
    render_judge_prompt,
)

REFLECTION_PROMPT_B = (
    "Revise sua resposta anterior e corrija possíveis erros, omissões ou descumprimentos "
    "das instruções. Responda diretamente em português do Brasil."
)

TEACHER_FEEDBACK_C_PROMPT = """Você é um tutor rigoroso em português do Brasil.
Analise a conversa abaixo, a resposta do aluno (modelo pequeno) e o critério esperado.
Sua tarefa é escrever um FEEDBACK CURTO (2 a 3 frases) apontando EXATAMENTE qual foi o erro do aluno
(ex.: esqueceu um detalhe do contexto, desobedeceu restrição de formato/tamanho, recusou sem motivo,
inventou fato ou não pediu clarificação necessária), MAS SEM DAR A RESPOSTA FINAL NEM ESCREVER O TEXTO CORRIGIDO.

REGRA ABSOLUTA:
- NÃO escreva a resposta correta, NÃO dê o número/nome final nem reescreva o texto pronto.
- Apenas diagnostique o erro e oriente o aluno a tentar de novo.

CATEGORIA: {category}
ORIENTAÇÃO ESPERADA: {reference_guidance}
FALHAS DETERMINÍSTICAS DETECTADAS: {failed_checks}

CONVERSA:
{conversation_history}

RESPOSTA DO ALUNO (CONDIÇÃO A):
{reply_a}

Escreva SOMENTE o feedback curto sem solução (em PT-BR):"""

TEACHER_SOLUTION_D_PROMPT = """Você é um tutor rigoroso em português do Brasil.
Com base na conversa abaixo e no critério esperado, escreva a RESPOSTA IDEAL CORRIGIDA em português do Brasil,
concisa, natural e cumprindo 100% das instruções e restrições do usuário.

CATEGORIA: {category}
ORIENTAÇÃO ESPERADA: {reference_guidance}
EXEMPLO DE REFERÊNCIA: {gold_example}

CONVERSA:
{conversation_history}

RESPOSTA ANTERIOR COM ERRO (CONDIÇÃO A):
{reply_a}

Escreva SOMENTE a resposta ideal corrigida em PT-BR (sem preâmbulos):"""


def format_history_text(messages: List[Dict[str, str]]) -> str:
    lines = []
    for m in messages:
        role = "Usuário" if m["role"] == "user" else "Assistente"
        lines.append(f"{role}: {m['content']}")
    return "\n".join(lines)


def build_followup_case(base_case: Dict[str, Any], reply_a: str, user_followup: str) -> Dict[str, Any]:
    """Create a shallow copy of a benchmark case with (assistant: reply_a, user: user_followup) appended."""
    cloned = dict(base_case)
    cloned["messages"] = list(base_case["messages"]) + [
        {"role": "assistant", "content": reply_a if reply_a.strip() else "(sem resposta)"},
        {"role": "user", "content": user_followup},
    ]
    return cloned


def build_synthetic_feedback_c(case: Dict[str, Any], failed_checks: List[str]) -> str:
    """Deterministic fallback feedback (no solution leaked) when --teacher-backend=none (dry/unit test mode)."""
    if failed_checks:
        issues = ", ".join(failed_checks[:3])
        return (
            f"Sua resposta anterior falhou nos seguintes pontos: {issues}. "
            "Releia com atenção a conversa e corrija esses erros sem repetir o problema."
        )
    return (
        "Sua resposta anterior não atendeu bem ao pedido ou ao tom esperado para esta conversa. "
        "Releia o histórico com atenção e refaça sua resposta de forma mais adequada."
    )


def decide_strategy(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the HANDOFF_5070TI.md evidence-based decision rule on A -> B -> C -> D recovery."""
    a_pass = summary["conditions"]["A"]["pass_rate"]
    b_pass = summary["conditions"]["B"]["pass_rate"]
    c_pass = summary["conditions"]["C"]["pass_rate"]
    d_pass = summary["conditions"]["D"]["pass_rate"]

    delta_ba = round(b_pass - a_pass, 4)
    delta_cb = round(c_pass - b_pass, 4)
    delta_dc = round(d_pass - c_pass, 4)
    delta_da = round(d_pass - a_pass, 4)

    # Thresholds (percentage points on failure set)
    th_sig = 0.08  # >= +8 pp recovery on V0 failures
    recommendations: List[str] = []

    if delta_ba >= th_sig:
        recommendations.append(
            f"B (Reflexão) recuperou +{delta_ba*100:.1f} pp sobre A -> capacidade latente já existe; "
            "explorar prompt de reflexão / Activation Steering (V7) com prioridade."
        )
    if delta_cb >= th_sig:
        recommendations.append(
            f"C (Feedback sem solução) adicionou +{delta_cb*100:.1f} pp sobre B -> modelo aproveita "
            "crítica verbal em contexto; vale investigar SDPO (V8) na Fase 3."
        )
    if delta_ba < th_sig and delta_cb < th_sig and delta_da >= th_sig:
        recommendations.append(
            f"Apenas D (Solução demonstrada) recuperou substancialmente (+{delta_da*100:.1f} pp vs A, "
            f"enquanto B={delta_ba*100:+.1f} pp e C-B={delta_cb*100:+.1f} pp) -> priorizar SFT cirúrgico "
            "com LoRA (V2) e ACT-DPO (V3); pular ou despriorizar SDPO (V8)."
        )
    if not recommendations:
        recommendations.append(
            f"Ganhos modestos em contexto (B-A={delta_ba*100:+.1f} pp, C-B={delta_cb*100:+.1f} pp, "
            f"D-A={delta_da*100:+.1f} pp) -> capacidade limitada em zero-shot/in-context; "
            "priorizar treino supervisionado LoRA SFT limpo (V2) + ACT-DPO (V3) com dados conversacionais."
        )

    primary = (
        "V7_steering_and_reflection"
        if delta_ba >= th_sig and delta_ba >= delta_cb
        else ("V8_sdpo_viable" if delta_cb >= th_sig else "V2_lora_sft_and_V3_act_dpo")
    )
    return {
        "primary_recommendation": primary,
        "deltas_pass_rate": {
            "B_minus_A": delta_ba,
            "C_minus_B": delta_cb,
            "D_minus_C": delta_dc,
            "D_minus_A": delta_da,
        },
        "rationale": recommendations,
    }


def score_condition_replies(
    cases: List[Dict[str, Any]],
    replies: List[str],
    rubric: Dict[str, Any],
) -> List[Dict[str, Any]]:
    scored: List[Dict[str, Any]] = []
    for c, rep in zip(cases, replies):
        det = evaluate_deterministic_case(c, rep, rubric)
        is_det = c["eval_type"] == "deterministic"
        scored.append(
            {
                "id": c["id"],
                "category": c["category"],
                "eval_type": c["eval_type"],
                "reply": rep,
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
    return scored


def summarize_probe(
    selected_cases: List[Dict[str, Any]],
    cond_records: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    cond_summary: Dict[str, Any] = {}
    by_cat: Dict[str, Dict[str, Any]] = {}

    for cond in ("A", "B", "C", "D"):
        rows = cond_records[cond]
        scored_rows = [r for r in rows if r["final_passed"] is not None]
        n_scored = len(scored_rows)
        n_pass = sum(1 for r in scored_rows if r["final_passed"])
        mean_sc = sum(float(r["final_score"]) for r in scored_rows) / max(1, n_scored)
        det_rows = [r for r in scored_rows if r["eval_type"] == "deterministic"]
        jdg_rows = [r for r in scored_rows if r["eval_type"] == "judge"]

        cond_summary[cond] = {
            "n_total": len(rows),
            "n_scored": n_scored,
            "n_passed": n_pass,
            "pass_rate": round(n_pass / max(1, n_scored), 4),
            "mean_score": round(mean_sc, 4),
            "det_pass_rate": round(sum(1 for r in det_rows if r["final_passed"]) / max(1, len(det_rows)), 4)
            if det_rows
            else None,
            "judge_pass_rate": round(sum(1 for r in jdg_rows if r["final_passed"]) / max(1, len(jdg_rows)), 4)
            if jdg_rows
            else None,
            "repetition_loops": sum(1 for r in rows if r["hygiene"]["repetition_loop"]),
            "boilerplate_refusals": sum(1 for r in rows if r["hygiene"]["boilerplate_refusal"]),
        }

        for r in scored_rows:
            cat = r["category"]
            by_cat.setdefault(cat, {"n": 0, "A": 0, "B": 0, "C": 0, "D": 0})
            if cond == "A":
                by_cat[cat]["n"] += 1
            if r["final_passed"]:
                by_cat[cat][cond] += 1

    by_cat_rates = {}
    for cat, d in sorted(by_cat.items()):
        n = max(1, d["n"])
        by_cat_rates[cat] = {
            "n": d["n"],
            "A_pass": round(d["A"] / n, 4),
            "B_pass": round(d["B"] / n, 4),
            "C_pass": round(d["C"] / n, 4),
            "D_pass": round(d["D"] / n, 4),
        }

    summary = {
        "n_failures_probed": len(selected_cases),
        "conditions": cond_summary,
        "by_category": by_cat_rates,
    }
    summary["decision_gate"] = decide_strategy(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnostic A/B/C/D Feedback Probe on V0 failures (zero weight updates)"
    )
    parser.add_argument("--checkpoint", required=True, help="Path to V0 checkpoint (CinLM-1B-SFT)")
    parser.add_argument("--tokenizer", required=True, help="Path to cinlm_bpe_32k.json")
    parser.add_argument(
        "--bench-file",
        default=str(DEFAULT_BENCH_DIR / "dev.jsonl"),
        help="Path to dev.jsonl (never run probe on sealed test.jsonl)",
    )
    parser.add_argument("--rubric", default=str(DEFAULT_BENCH_DIR / "rubric.json"))
    parser.add_argument("--judge-prompt", default=str(DEFAULT_BENCH_DIR / "judge_prompt.txt"))
    parser.add_argument(
        "--baseline-report",
        default=None,
        help="Optional existing eval_conversation.py JSON report for V0 to reuse Condition A replies",
    )
    parser.add_argument("--baseline-label", default="V0", help="Variant label inside --baseline-report")
    parser.add_argument("--max-failures", type=int, default=100, help="Maximum V0 failures to probe (default: 100)")
    parser.add_argument(
        "--include-near-misses",
        action="store_true",
        help="If fewer than --max-failures strict failures exist, include partial-score (< 1.0) cases up to cap",
    )

    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.18)

    parser.add_argument(
        "--teacher-backend",
        default="hf",
        choices=["hf", "openai", "none"],
        help="Teacher/judge backend for C, D, and subjective scoring: hf (4-bit NF4) | openai (LM Studio) | none",
    )
    parser.add_argument("--teacher-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--teacher-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--teacher-api-key", default="lm-studio")
    parser.add_argument("--out", required=True, help="Output path for reproducible JSON probe report")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    bench_path = Path(args.bench_file).expanduser()
    # Explicitly refuse sealed test.jsonl
    cases, _ = load_benchmark_split(bench_path, allow_sealed_test=False)
    case_by_id = {c["id"]: c for c in cases}
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    judge_template = Path(args.judge_prompt).read_text(encoding="utf-8")

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    tok = Tokenizer.from_file(str(Path(args.tokenizer).expanduser()))
    ckpt_path = Path(args.checkpoint).expanduser()

    # -----------------------------------------------------------------------
    # Stage 1: Obtain Condition A (Baseline) on dev.jsonl & select failures
    # -----------------------------------------------------------------------
    baseline_samples: Optional[List[Dict[str, Any]]] = None
    if args.baseline_report:
        rep_data = json.loads(Path(args.baseline_report).expanduser().read_text(encoding="utf-8"))
        variants = rep_data.get("variants", [])
        chosen_var = next((v for v in variants if v["label"] == args.baseline_label), None)
        if chosen_var is None and variants:
            chosen_var = variants[0]
        if chosen_var is not None:
            baseline_samples = chosen_var["samples"]
            print(
                f"[Probe] Loaded {len(baseline_samples)} baseline samples ({chosen_var['label']}) "
                f"from {args.baseline_report}",
                flush=True,
            )

    if baseline_samples is None:
        print(f"[Probe Stage 1a] Generating Condition A baseline on {len(cases)} dev cases ...", flush=True)
        model, _ = load_cinlm_checkpoint(ckpt_path, device, dtype)
        gen_a, _ = generate_replies_for_cases(
            model,
            tok,
            cases,
            device,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
        )
        del model
        free_gpu_memory(device)
        baseline_samples = score_condition_replies(cases, [g["reply"] for g in gen_a], rubric)

        # Judge subjective baseline cases if teacher backend is enabled
        if args.teacher_backend != "none":
            teacher = LocalJudgeClient(
                backend=args.teacher_backend,
                model_id=args.teacher_model,
                base_url=args.teacher_base_url,
                api_key=args.teacher_api_key,
                device=device,
            )
            pass_th = int(rubric.get("judge_pass_threshold", 2))
            max_sc = int(rubric.get("judge_max_score", 3))
            try:
                subj = [s for s in baseline_samples if s["eval_type"] == "judge"]
                print(f"[Probe Stage 1b] Judging {len(subj)} subjective baseline cases ...", flush=True)
                for s in subj:
                    jp = render_judge_prompt(judge_template, case_by_id[s["id"]], s["reply"], rubric)
                    parsed = parse_judge_json(teacher.complete(jp), pass_threshold=pass_th, max_score=max_sc)
                    s["judge"] = parsed
                    if s["hygiene"]["empty_reply"] or s["hygiene"]["repetition_loop"] or s["hygiene"]["unclosed_think"]:
                        s["final_score"] = 0.0
                        s["final_passed"] = False
                    else:
                        s["final_score"] = parsed["norm_score"]
                        s["final_passed"] = parsed["passed"]
            finally:
                teacher.unload()

    # Select V0 failures (up to --max-failures)
    strict_failures = [s for s in baseline_samples if s["final_passed"] is False]
    selected_a = list(strict_failures[: args.max_failures])
    if args.include_near_misses and len(selected_a) < args.max_failures:
        near_misses = [
            s
            for s in baseline_samples
            if s["final_passed"] is True and s["final_score"] is not None and float(s["final_score"]) < 1.0
        ]
        selected_a.extend(near_misses[: args.max_failures - len(selected_a)])

    if not selected_a:
        raise SystemExit("[Probe] Zero V0 failures found — nothing to probe!")

    selected_cases = [case_by_id[s["id"]] for s in selected_a]
    print(
        f"[Probe] Selected {len(selected_cases)} V0 failure cases (strict failures available: {len(strict_failures)})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 2: Generate Teacher Feedback (C) and Demonstrated Solution (D)
    # (CinLM is NOT in VRAM during this stage!)
    # -----------------------------------------------------------------------
    feedback_c_list: List[str] = []
    solution_d_list: List[str] = []

    if args.teacher_backend == "none":
        for c, sa in zip(selected_cases, selected_a):
            feedback_c_list.append(build_synthetic_feedback_c(c, sa.get("failed_checks") or []))
            solution_d_list.append(c.get("gold_example", ""))
    else:
        teacher = LocalJudgeClient(
            backend=args.teacher_backend,
            model_id=args.teacher_model,
            base_url=args.teacher_base_url,
            api_key=args.teacher_api_key,
            device=device,
            max_new_tokens=220,
        )
        print(
            f"[Probe Stage 2] Generating Teacher C (feedback) & D (solution) for {len(selected_cases)} cases "
            f"via {args.teacher_backend}:{args.teacher_model} ...",
            flush=True,
        )
        try:
            for idx, (c, sa) in enumerate(zip(selected_cases, selected_a), 1):
                hist_txt = format_history_text(c["messages"])
                fc_prompt = TEACHER_FEEDBACK_C_PROMPT
                for k, v in {
                    "{category}": str(c["category"]),
                    "{reference_guidance}": str(c.get("reference_guidance", "")),
                    "{failed_checks}": ", ".join(sa.get("failed_checks") or []) or "verificação subjetiva / qualidade",
                    "{conversation_history}": hist_txt,
                    "{reply_a}": str(sa["reply"]),
                }.items():
                    fc_prompt = fc_prompt.replace(k, v)
                fb_c = teacher.complete(fc_prompt, max_new_tokens=180)
                feedback_c_list.append(fb_c)

                sd_prompt = TEACHER_SOLUTION_D_PROMPT
                for k, v in {
                    "{category}": str(c["category"]),
                    "{reference_guidance}": str(c.get("reference_guidance", "")),
                    "{gold_example}": str(c.get("gold_example", "")),
                    "{conversation_history}": hist_txt,
                    "{reply_a}": str(sa["reply"]),
                }.items():
                    sd_prompt = sd_prompt.replace(k, v)
                sol_d = teacher.complete(sd_prompt, max_new_tokens=200)
                solution_d_list.append(sol_d)

                if idx % 10 == 0 or idx == len(selected_cases):
                    print(f"  teacher C/D generated {idx}/{len(selected_cases)}", flush=True)
        finally:
            teacher.unload()

    # Save Stage 2 teacher C/D snapshot so teacher work is never lost
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.with_suffix(".stage2.json").write_text(
        json.dumps(
            {
                "selected_ids": [c["id"] for c in selected_cases],
                "feedback_c": feedback_c_list,
                "solution_d": solution_d_list,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # Stage 3: Load CinLM ONCE (frozen, zero weight updates) and run B, C, D
    # -----------------------------------------------------------------------
    cases_b = [build_followup_case(c, sa["reply"], REFLECTION_PROMPT_B) for c, sa in zip(selected_cases, selected_a)]
    cases_c = [
        build_followup_case(
            c,
            sa["reply"],
            f"Feedback do tutor sobre sua resposta anterior (sem entregar a resposta pronta): {fb}\n"
            "Agora corrija sua resposta seguindo esse feedback.",
        )
        for c, sa, fb in zip(selected_cases, selected_a, feedback_c_list)
    ]
    cases_d = [
        build_followup_case(
            c,
            sa["reply"],
            f"Aqui está a solução correta demonstrada para esse caso:\n{sol}\n\n"
            "Agora reescreva sua resposta final correta seguindo exatamente o pedido original do usuário.",
        )
        for c, sa, sol in zip(selected_cases, selected_a, solution_d_list)
    ]

    print(f"[Probe Stage 3] Loading CinLM (frozen) to evaluate Conditions B, C, D ...", flush=True)
    model, meta = load_cinlm_checkpoint(ckpt_path, device, dtype)
    gen_b, perf_b = generate_replies_for_cases(
        model,
        tok,
        cases_b,
        device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )
    gen_c, perf_c = generate_replies_for_cases(
        model,
        tok,
        cases_c,
        device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )
    gen_d, perf_d = generate_replies_for_cases(
        model,
        tok,
        cases_d,
        device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )
    del model
    free_gpu_memory(device)

    # -----------------------------------------------------------------------
    # Stage 4: Score B, C, D (deterministic + optional judge on subjective)
    # -----------------------------------------------------------------------
    cond_records: Dict[str, List[Dict[str, Any]]] = {
        "A": selected_a,
        "B": score_condition_replies(selected_cases, [g["reply"] for g in gen_b], rubric),
        "C": score_condition_replies(selected_cases, [g["reply"] for g in gen_c], rubric),
        "D": score_condition_replies(selected_cases, [g["reply"] for g in gen_d], rubric),
    }

    if args.teacher_backend != "none":
        subj_indices = [i for i, c in enumerate(selected_cases) if c["eval_type"] == "judge"]
        if subj_indices:
            judge = LocalJudgeClient(
                backend=args.teacher_backend,
                model_id=args.teacher_model,
                base_url=args.teacher_base_url,
                api_key=args.teacher_api_key,
                device=device,
            )
            pass_th = int(rubric.get("judge_pass_threshold", 2))
            max_sc = int(rubric.get("judge_max_score", 3))
            print(
                f"[Probe Stage 4] Judging {len(subj_indices)} subjective failures across B, C, D ...",
                flush=True,
            )
            try:
                for cond in ("B", "C", "D"):
                    for i in subj_indices:
                        rec = cond_records[cond][i]
                        jp = render_judge_prompt(judge_template, selected_cases[i], rec["reply"], rubric)
                        parsed = parse_judge_json(judge.complete(jp), pass_threshold=pass_th, max_score=max_sc)
                        rec["judge"] = parsed
                        if rec["hygiene"]["empty_reply"] or rec["hygiene"]["repetition_loop"] or rec["hygiene"]["unclosed_think"]:
                            rec["final_score"] = 0.0
                            rec["final_passed"] = False
                        else:
                            rec["final_score"] = parsed["norm_score"]
                            rec["final_passed"] = parsed["passed"]
            finally:
                judge.unload()

    summary = summarize_probe(selected_cases, cond_records)

    per_case_records: List[Dict[str, Any]] = []
    for i, c in enumerate(selected_cases):
        per_case_records.append(
            {
                "id": c["id"],
                "category": c["category"],
                "eval_type": c["eval_type"],
                "teacher_feedback_C": feedback_c_list[i],
                "teacher_solution_D": solution_d_list[i],
                "A": cond_records["A"][i],
                "B": cond_records["B"][i],
                "C": cond_records["C"][i],
                "D": cond_records["D"][i],
            }
        )

    report = {
        "probe": "feedback_diagnostic_ABCD",
        "weights_updated": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "checkpoint": str(ckpt_path),
        "model_meta": meta,
        "teacher_backend": args.teacher_backend,
        "teacher_model": args.teacher_model if args.teacher_backend != "none" else None,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": str(dtype),
        },
        "perf": {"B": perf_b, "C": perf_c, "D": perf_d},
        "summary": summary,
        "cases": per_case_records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== Diagnostic Feedback Probe (A / B / C / D) — Zero Weight Updates ===")
    print("| Condition | Scored | Passed | Pass Rate | Mean Score | Det Pass | Judge Pass |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for cond in ("A", "B", "C", "D"):
        cs = summary["conditions"][cond]
        dp = f"{cs['det_pass_rate']*100:.1f}%" if cs["det_pass_rate"] is not None else "-"
        jp = f"{cs['judge_pass_rate']*100:.1f}%" if cs["judge_pass_rate"] is not None else "-"
        print(
            f"| {cond} | {cs['n_scored']} | {cs['n_passed']} | {cs['pass_rate']*100:.1f}% | "
            f"{cs['mean_score']*100:.1f}% | {dp} | {jp} |"
        )
    dg = summary["decision_gate"]
    print(f"\nDecision Gate -> {dg['primary_recommendation']}")
    for line in dg["rationale"]:
        print(f"  - {line}")
    print(f"\nSaved probe report to: {out_path}")


if __name__ == "__main__":
    main()
