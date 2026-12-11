from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks" / "conversation_ptbr"


def _load_script_module(name: str, filename: str):
    path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_conversation_ptbr_splits_counts_seal_and_disjointness() -> None:
    rubric = json.loads((BENCH_DIR / "rubric.json").read_text(encoding="utf-8"))
    dev_rows = [json.loads(l) for l in (BENCH_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_path = BENCH_DIR / "test.jsonl"
    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seal = json.loads((BENCH_DIR / "SEAL.json").read_text(encoding="utf-8"))

    assert len(dev_rows) == 120
    assert len(test_rows) == 80
    assert seal["sealed"] is True
    assert seal["n_cases"] == 80
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == seal["sha256"]

    # Match the per-split category counts in the benchmark rubric.
    for split_name, rows, key in (("dev", dev_rows, "dev_count"), ("test", test_rows, "test_count")):
        counts: dict[str, int] = {}
        for r in rows:
            assert r["split"] == split_name
            assert r["category"] in rubric["categories"]
            assert r["eval_type"] == rubric["categories"][r["category"]]["eval_type"]
            assert isinstance(r["messages"], list) and len(r["messages"]) >= 1
            assert r["messages"][-1]["role"] == "user"
            counts[r["category"]] = counts.get(r["category"], 0) + 1
        for cat, spec in rubric["categories"].items():
            assert counts.get(cat, 0) == spec[key], f"{split_name} mismatch on {cat}: {counts.get(cat)} != {spec[key]}"

    # Zero ID or final-prompt leakage between dev and sealed test
    dev_ids = {r["id"] for r in dev_rows}
    test_ids = {r["id"] for r in test_rows}
    assert len(dev_ids) == 120 and len(test_ids) == 80
    assert dev_ids.isdisjoint(test_ids)

    dev_last = {r["messages"][-1]["content"].strip().lower() for r in dev_rows}
    test_last = {r["messages"][-1]["content"].strip().lower() for r in test_rows}
    assert dev_last.isdisjoint(test_last)


def test_all_gold_examples_pass_deterministic_verifiers() -> None:
    ev = _load_script_module("eval_conversation", "eval_conversation.py")
    rubric = json.loads((BENCH_DIR / "rubric.json").read_text(encoding="utf-8"))

    for fname in ("dev.jsonl", "test.jsonl"):
        rows = [json.loads(l) for l in (BENCH_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            res = ev.evaluate_deterministic_case(r, r["gold_example"], rubric)
            assert res["det_passed"], f"Gold example failed in {fname} case {r['id']}: {res['failed_checks']}"
            assert not res["hygiene"]["repetition_loop"]
            assert not res["hygiene"]["boilerplate_refusal"]
            assert not res["hygiene"]["para_prefix_collapse"]
            assert not res["hygiene"]["unclosed_think"]


def test_sealed_guard_hygiene_and_judge_parser() -> None:
    ev = _load_script_module("eval_conversation", "eval_conversation.py")
    rubric = json.loads((BENCH_DIR / "rubric.json").read_text(encoding="utf-8"))

    # Sealed test split must be blocked without explicit flag
    with pytest.raises(SystemExit):
        ev.load_benchmark_split(BENCH_DIR / "test.jsonl", allow_sealed_test=False)

    # Hygiene failure detection
    dummy_case = {
        "id": "x1",
        "category": "knowledge_abstention",
        "eval_type": "deterministic",
        "mode": "direct",
        "checks": {"expected_any": ["salvador"], "allow_refusal": False},
    }
    bad_refusal = ev.evaluate_deterministic_case(
        dummy_case, "Como uma IA, não tenho acesso a informações em tempo real.", rubric
    )
    assert not bad_refusal["det_passed"]
    assert bad_refusal["hygiene"]["boilerplate_refusal"]

    para_case = ev.evaluate_deterministic_case(dummy_case, "Para responder, a capital é Salvador.", rubric)
    assert para_case["hygiene"]["para_prefix_collapse"]

    unclosed = ev.evaluate_deterministic_case(
        {"mode": "think", "checks": {"must_close_think": True, "expected_any": ["diego"]}},
        "<think>\nPensando sobre Marcos, Paula e Diego...",
        rubric,
    )
    assert not unclosed["det_passed"]
    assert unclosed["hygiene"]["unclosed_think"]

    # Judge JSON parser resilience
    p1 = ev.parse_judge_json('{"score": 3, "passed": true, "reason": "Muito natural."}')
    assert p1["score"] == 3 and p1["passed"] is True and p1["parse_ok"] is True

    p2 = ev.parse_judge_json('<think>analisando</think>\n```json\n{"score": 1, "passed": false, "reason": "Vago."}\n```')
    assert p2["score"] == 1 and p2["passed"] is False and p2["parse_ok"] is True

    # Judge prompt rendering must handle literal JSON braces in template & replies safely
    tmpl = (BENCH_DIR / "judge_prompt.txt").read_text(encoding="utf-8")
    rendered = ev.render_judge_prompt(
        tmpl,
        {
            "category": "naturalness",
            "messages": [{"role": "user", "content": 'Teste com {"chaves": 1}'}],
            "reference_guidance": "Responder naturalmente.",
        },
        'Resposta com {"json": true}',
        rubric,
    )
    assert '{"score":' in rendered and '{"json": true}' in rendered and "{model_reply}" not in rendered


def test_probe_feedback_decision_gate_regimes() -> None:
    pf = _load_script_module("probe_feedback", "probe_feedback.py")

    def _mk(a: float, b: float, c: float, d: float):
        return {
            "conditions": {
                "A": {"pass_rate": a},
                "B": {"pass_rate": b},
                "C": {"pass_rate": c},
                "D": {"pass_rate": d},
            }
        }

    # Regime 1: Reflection B jumps strongly -> V7 steering/reflection
    r1 = pf.decide_strategy(_mk(0.0, 0.25, 0.30, 0.60))
    assert r1["primary_recommendation"] == "V7_steering_and_reflection"

    # Regime 2: B flat, C jumps strongly -> V8 SDPO viable
    r2 = pf.decide_strategy(_mk(0.0, 0.03, 0.32, 0.65))
    assert r2["primary_recommendation"] == "V8_sdpo_viable"

    # Regime 3: B & C flat, only D jumps -> V2 LoRA SFT + V3 ACT-DPO
    r3 = pf.decide_strategy(_mk(0.0, 0.02, 0.05, 0.55))
    assert r3["primary_recommendation"] == "V2_lora_sft_and_V3_act_dpo"
