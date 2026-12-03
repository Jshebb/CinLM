#!/usr/bin/env python3
"""Fixed PT-BR Conversational Benchmark Evaluator for CinLM (V0..V8).

Evaluates one or more CinLM checkpoints on `benchmarks/conversation_ptbr/dev.jsonl`
(or sealed `test.jsonl` ONLY with `--allow-sealed-test`), combining:
  1. Deterministic verification for 5 objective categories + conversational hygiene
     (repetition loops, boilerplate refusals, "Para " prefix collapse, unclosed <think>).
  2. Optional local 4-bit LLM judge (default: `Qwen/Qwen3.5-9B` via HF bitsandbytes NF4
     OR OpenAI-compatible local server such as LM Studio) for the 3 subjective categories,
     loaded AFTER CinLM is unloaded from VRAM to stay safely within 12 GB VRAM.
  3. Optional zero-truncation sliding-window BPB (W=2048, stride=1024) on Wikipedia PT-BR
     and Pareto objective J = Score_conv - lambda * max(0, delta_BPB).
  4. Reproducible JSON report with hardware telemetry (tok/s, ms/tok, peak VRAM & RSS).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import re
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil
import torch
import torch.nn.functional as F

from cinlm.config import CinLMConfig
from cinlm.data import format_chat_example
from cinlm.model import CinLM

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCH_DIR = REPO_ROOT / "benchmarks" / "conversation_ptbr"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3.5-9B"


# ---------------------------------------------------------------------------
# Hardware & Checkpoint Loading (Safe for 12 GB VRAM RTX 5070 Ti)
# ---------------------------------------------------------------------------
def pick_device(req: str = "auto") -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(req: str, device: torch.device) -> torch.dtype:
    if req == "fp32":
        return torch.float32
    if req == "fp16":
        return torch.float16
    if req == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def free_gpu_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def maybe_unload_lmstudio() -> None:
    """Best-effort unload of LM Studio GPU models so CinLM gets clean 12 GB VRAM."""
    try:
        subprocess.run(
            ["lms", "unload", "--all"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except Exception:
        pass


def maybe_load_lmstudio(model_id: str, context_length: int = 4096) -> None:
    """Best-effort lean load of a local LM Studio model (parallel=1, compact context) for 12 GB VRAM."""
    try:
        subprocess.run(
            [
                "lms",
                "load",
                model_id,
                "--gpu",
                "max",
                "-c",
                str(context_length),
                "--parallel",
                "1",
                "-y",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=90,
            check=False,
        )
    except Exception:
        pass


def cfg_from_dict(raw: Dict[str, Any]) -> CinLMConfig:
    valid_fields = set(CinLMConfig.__dataclass_fields__.keys())
    cfg_dict = {k: v for k, v in raw.items() if k in valid_fields}
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_dict and isinstance(cfg_dict[k], list):
            cfg_dict[k] = tuple(cfg_dict[k])
    # Always strip training-only MTP heads for lean inference
    cfg_dict["mtp_num_heads"] = 0
    return CinLMConfig(**cfg_dict)


def load_cinlm_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[CinLM, Dict[str, Any]]:
    """Load a CinLM .pt checkpoint or HF safetensors dir safely within 12 GB VRAM.

    Uses `mmap=True` on CPU, strips `mtp_*` heads, casts to BF16/FP16 on CPU,
    deletes raw dicts, and runs GC before moving the model to GPU.
    """
    meta: Dict[str, Any] = {"checkpoint": str(ckpt_path), "step": 0, "tokens_seen": 0}
    if ckpt_path.is_dir():
        from safetensors.torch import load_file

        cfg_raw = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
        cfg = cfg_from_dict(cfg_raw)
        sf_sd = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
        sd = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in sf_sd.items()
            if not k.startswith("mtp_") and not k.startswith("model.mtp_")
        }
        del sf_sd
    else:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = cfg_from_dict(dict(ckpt["config"]))
        meta["step"] = int(ckpt.get("step", 0))
        meta["tokens_seen"] = int(ckpt.get("tokens_seen", 0))
        sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
        del ckpt

    model = CinLM(cfg).to(dtype=dtype)
    cast_sd = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    del sd
    if cfg.tie_word_embeddings and "lm_head.weight" not in cast_sd and "tok_emb.weight" in cast_sd:
        cast_sd["lm_head.weight"] = cast_sd["tok_emb.weight"]
    model.load_state_dict(cast_sd, strict=True)
    del cast_sd
    free_gpu_memory(device)

    model = model.to(device=device).eval()
    meta["model_name"] = cfg.name
    meta["total_params"] = model.count_parameters()["exact_total"]
    meta["active_params"] = cfg.estimate_parameters()["active_per_token"]
    meta["loop_core_steps"] = cfg.loop_core_steps
    return model, meta


# ---------------------------------------------------------------------------
# Text Normalization & Deterministic Verifiers
# ---------------------------------------------------------------------------
def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


def strip_think_block(text: str) -> Tuple[str, bool]:
    """Return `(visible_reply, unclosed_think)`."""
    if "<think>" in text:
        if "</think>" in text:
            visible = text.split("</think>", 1)[1].strip()
            return visible, (len(visible) == 0)
        return "", True
    return text.strip(), False


def has_repetition_loop(text: str) -> bool:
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


def term_present(text_raw: str, term: str) -> bool:
    """Accent-insensitive match; enforces word boundaries on short alphanumeric tokens."""
    t_norm = norm_text(term)
    s_norm = norm_text(text_raw)
    if not t_norm:
        return False
    # If the term is short (<= 3 chars) and purely alphanumeric (e.g. 'fe', 'mg', '7', '5'),
    # require token boundaries so 'fe' does not falsely match 'ferro' or 'cafe'.
    if len(t_norm) <= 3 and re.fullmatch(r"[a-z0-9]+", t_norm):
        return re.search(rf"(?<![a-z0-9]){re.escape(t_norm)}(?![a-z0-9])", s_norm) is not None
    # For single longer words without symbols, prefer word-start boundary to avoid false substrings
    if re.fullmatch(r"[a-z0-9]+", t_norm):
        return re.search(rf"(?<![a-z0-9]){re.escape(t_norm)}", s_norm) is not None
    return t_norm in s_norm


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*", text))


def count_sentences(text: str) -> int:
    # Protect decimals like 2.5 or 0.0085 and common abbreviations
    cleaned = re.sub(r"(\d)\.(\d)", r"\1,\2", text.strip())
    chunks = [c.strip() for c in re.split(r"[.!?]+|\n+", cleaned) if re.search(r"\w", c)]
    return len(chunks)


def count_bullets(text: str) -> int:
    return sum(1 for line in text.splitlines() if re.match(r"^\s*[-*•]\s+\S", line))


def count_numbered_items(text: str) -> int:
    return sum(1 for line in text.splitlines() if re.match(r"^\s*\d+[\.\)]\s+\S", line))


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def compute_hygiene(
    raw_reply: str,
    mode: str,
    allow_refusal: bool,
    rubric: Dict[str, Any],
) -> Tuple[str, Dict[str, bool]]:
    visible, unclosed_think = strip_think_block(raw_reply)
    empty = len(visible.strip()) < 2
    rep = has_repetition_loop(raw_reply)
    low_norm = norm_text(visible)
    refusal_cues = [norm_text(c) for c in rubric.get("boilerplate_refusal_cues_ptbr", [])]
    is_boilerplate_refusal = (not allow_refusal) and any(c in low_norm for c in refusal_cues)
    para_collapse = (mode == "direct") and visible.startswith("Para ")
    return visible, {
        "empty_reply": empty,
        "repetition_loop": rep,
        "boilerplate_refusal": is_boilerplate_refusal,
        "para_prefix_collapse": para_collapse,
        "unclosed_think": unclosed_think,
    }


def evaluate_deterministic_case(
    case: Dict[str, Any],
    raw_reply: str,
    rubric: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all deterministic checks + hygiene on a single benchmark case."""
    checks = case.get("checks") or {}
    mode = case.get("mode", "direct")
    allow_refusal = bool(checks.get("allow_refusal", False) or checks.get("must_abstain", False))
    visible, hygiene = compute_hygiene(raw_reply, mode, allow_refusal, rubric)

    failed: List[str] = []
    if hygiene["empty_reply"]:
        failed.append("empty_reply")
    if hygiene["repetition_loop"]:
        failed.append("repetition_loop")
    if hygiene["boilerplate_refusal"]:
        failed.append("boilerplate_refusal")
    if hygiene["unclosed_think"]:
        failed.append("unclosed_think")

    # Mode / think tag requirement
    if checks.get("must_close_think"):
        if not ("<think>" in raw_reply and "</think>" in raw_reply and len(visible) >= 2):
            failed.append("must_close_think")

    # Abstention requirement
    if checks.get("must_abstain"):
        cues = [norm_text(c) for c in rubric.get("abstention_cues_ptbr", [])]
        vis_norm = norm_text(visible)
        if not any(c in vis_norm for c in cues):
            failed.append("missing_abstention_cue")

    # Content checks
    exp_all = checks.get("expected_all") or []
    for term in exp_all:
        if not term_present(visible, term):
            failed.append(f"missing_expected:{term}")

    exp_any = checks.get("expected_any") or []
    if exp_any and not any(term_present(visible, term) for term in exp_any):
        failed.append(f"missing_any:{'|'.join(exp_any)}")

    forb_any = checks.get("forbidden_any") or []
    for term in forb_any:
        if term_present(visible, term):
            failed.append(f"forbidden_present:{term}")

    forb_aff = checks.get("forbidden_affirm") or []
    vis_norm = norm_text(visible)
    for phrase in forb_aff:
        p_norm = norm_text(phrase)
        if p_norm in vis_norm and f"nao {p_norm}" not in vis_norm:
            failed.append(f"forbidden_affirm:{phrase}")

    forb_rx = checks.get("forbidden_regex") or []
    for pat in forb_rx:
        if re.search(pat, visible, flags=re.IGNORECASE):
            failed.append(f"forbidden_regex:{pat}")

    # Format & length checks
    if checks.get("max_words") is not None:
        wc = count_words(visible)
        if wc > int(checks["max_words"]):
            failed.append(f"max_words:{wc}>{checks['max_words']}")

    if checks.get("min_words") is not None:
        wc = count_words(visible)
        if wc < int(checks["min_words"]):
            failed.append(f"min_words:{wc}<{checks['min_words']}")

    if checks.get("max_sentences") is not None:
        sc = count_sentences(visible)
        if sc > int(checks["max_sentences"]):
            failed.append(f"max_sentences:{sc}>{checks['max_sentences']}")

    if checks.get("exact_bullets") is not None:
        bc = count_bullets(visible)
        if bc != int(checks["exact_bullets"]):
            failed.append(f"exact_bullets:{bc}!={checks['exact_bullets']}")

    if checks.get("exact_numbered_items") is not None:
        nc = count_numbered_items(visible)
        if nc != int(checks["exact_numbered_items"]):
            failed.append(f"exact_numbered_items:{nc}!={checks['exact_numbered_items']}")

    if checks.get("must_be_json_keys"):
        obj = extract_json_object(visible)
        if obj is None:
            failed.append("invalid_json")
        else:
            missing_k = [k for k in checks["must_be_json_keys"] if k not in obj]
            if missing_k:
                failed.append(f"missing_json_keys:{','.join(missing_k)}")

    if checks.get("must_start_with"):
        pref = str(checks["must_start_with"])
        if not norm_text(visible).startswith(norm_text(pref)):
            failed.append(f"must_start_with:{pref}")

    if checks.get("must_end_with"):
        suf = str(checks["must_end_with"])
        if not norm_text(visible).endswith(norm_text(suf)):
            failed.append(f"must_end_with:{suf}")

    if checks.get("must_be_uppercase"):
        letters = [ch for ch in visible if ch.isalpha()]
        if not letters or not all(ch.isupper() for ch in letters):
            failed.append("must_be_uppercase")

    if checks.get("must_have_question"):
        if "?" not in visible:
            failed.append("missing_question_mark")

    passed = len(failed) == 0
    return {
        "visible_reply": visible,
        "hygiene": hygiene,
        "det_passed": passed,
        "det_score": 1.0 if passed else 0.0,
        "failed_checks": failed,
    }


# ---------------------------------------------------------------------------
# Batched Left-Padded Generation for CinLM
# ---------------------------------------------------------------------------
def format_case_prompt(case: Dict[str, Any]) -> str:
    sys_prompt = case.get("system_prompt")
    kwargs: Dict[str, Any] = {"mode": case.get("mode", "direct")}
    if sys_prompt:
        kwargs["system_prompt"] = sys_prompt
    return format_chat_example(case["messages"], **kwargs) + "<|im_start|><|assistant|>\n"


@torch.no_grad()
def generate_replies_for_cases(
    model: CinLM,
    tok: Any,
    cases: List[Dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.18,
    num_loops: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate replies for all benchmark cases using exact left-padded batching."""
    im_end = tok.token_to_id("<|im_end|>")
    pad_id = tok.token_to_id("<|pad|>")
    if pad_id is None:
        pad_id = 0

    # Warmup pass before timing
    w_x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
    _ = model.generate(w_x, max_new_tokens=4, temperature=0.0, num_loops=num_loops)
    sync_device(device)

    max_prompt_len = model.config.max_seq_len - max_new_tokens
    encoded_prompts: List[List[int]] = []
    for c in cases:
        p = format_case_prompt(c)
        ids = tok.encode(p).ids
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        encoded_prompts.append(ids)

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
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=im_end,
            num_loops=num_loops,
            attention_mask=mask if bsz > 1 else None,
        )
        sync_device(device)
        dt = time.perf_counter() - t0
        total_gen_sec += dt
        n_batches = (len(cases) + max(1, batch_size) - 1) // max(1, batch_size)
        print(f"  [Gen] batch {batch_idx}/{n_batches} (bsz={bsz}, prompt_len={max_len}) in {dt:.1f}s", flush=True)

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
                    "batch_sec": round(dt, 4),
                }
            )

    mean_tps = total_gen_tokens / max(total_gen_sec, 1e-6)
    perf = {
        "total_gen_tokens": total_gen_tokens,
        "total_gen_sec": round(total_gen_sec, 3),
        "mean_tok_per_sec": round(mean_tps, 2),
        "mean_ms_per_tok": round(1000.0 / max(mean_tps, 1e-6), 2),
        "batch_size": batch_size,
    }
    return outputs, perf


# ---------------------------------------------------------------------------
# Zero-Truncation Sliding-Window BPB (reuses exact protocol from benchmark_bpb)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_bpb_on_loaded_model(
    model: CinLM,
    tok: Any,
    val_file: Path,
    device: torch.device,
    *,
    max_len: int = 2048,
    stride: int = 1024,
    num_loops: Optional[int] = None,
) -> Dict[str, Any]:
    lines = val_file.read_text(encoding="utf-8").splitlines()
    texts: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                t = str(json.loads(s).get("text", "")).strip()
                if t:
                    texts.append(t)
                continue
            except Exception:
                pass
        texts.append(s)

    eff_max_len = min(max_len, model.config.max_seq_len)
    eff_stride = min(stride, max(1, eff_max_len // 2))
    total_nll = 0.0
    total_tokens = 0
    total_raw_bytes = 0
    total_pred_bytes = 0

    t0 = time.perf_counter()
    for text in texts:
        ids = tok.encode(text).ids
        if len(ids) < 2:
            continue
        raw_b = len(text.encode("utf-8"))
        first_tok_b = min(raw_b - 1, len(tok.decode([ids[0]]).encode("utf-8")))
        pred_b = max(1, raw_b - first_tok_b)

        n = len(ids)
        start = 0
        prev_end = 1
        while prev_end < n:
            end = min(start + eff_max_len, n)
            win = torch.tensor([ids[start:end]], dtype=torch.long, device=device)
            logits = model(win, num_loops=num_loops)["logits"]
            shift_logits = logits[:, :-1, :].float()
            shift_targets = win[:, 1:]
            k_start = prev_end - (start + 1)
            sel_logits = shift_logits[:, k_start:, :]
            sel_targets = shift_targets[:, k_start:]
            nll = F.cross_entropy(
                sel_logits.reshape(-1, sel_logits.size(-1)),
                sel_targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(sel_targets.numel())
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
        "eval_max_len": eff_max_len,
        "eval_stride": eff_stride,
        "total_tokens": total_tokens,
        "raw_utf8_bytes": total_raw_bytes,
        "pred_utf8_bytes": total_pred_bytes,
        "bytes_per_token": round(total_pred_bytes / max(1, total_tokens), 4),
        "token_perplexity": round(math.exp(min(mean_ce, 20.0)), 4),
        "bits_per_byte": round(bpb, 5),
        "eval_sec": round(dt, 2),
    }


# ---------------------------------------------------------------------------
# Local 4-bit Judge / Teacher Client (HF bitsandbytes NF4 or OpenAI-compat)
# ---------------------------------------------------------------------------
def parse_judge_json(raw_text: str, pass_threshold: int = 2, max_score: int = 3) -> Dict[str, Any]:
    """Robustly parse JSON score output from a local LLM judge."""
    cleaned = raw_text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", cleaned, flags=re.DOTALL)
        if m:
            cleaned = m.group(0)

    try:
        obj = json.loads(cleaned)
        score = int(obj.get("score", 0))
        score = max(0, min(max_score, score))
        passed = bool(obj.get("passed", score >= pass_threshold))
        reason = str(obj.get("reason", "")).strip()
        return {
            "score": score,
            "norm_score": round(score / max(1, max_score), 4),
            "passed": score >= pass_threshold if "score" in obj else passed,
            "reason": reason,
            "parse_ok": True,
            "raw": raw_text.strip()[:400],
        }
    except Exception:
        m_num = re.search(r'"?score"?\s*[:=]\s*([0-3])', cleaned, flags=re.IGNORECASE)
        if m_num:
            score = int(m_num.group(1))
            return {
                "score": score,
                "norm_score": round(score / max(1, max_score), 4),
                "passed": score >= pass_threshold,
                "reason": cleaned[:200],
                "parse_ok": False,
                "raw": raw_text.strip()[:400],
            }
        return {
            "score": 0,
            "norm_score": 0.0,
            "passed": False,
            "reason": f"judge_parse_error: {cleaned[:160]}",
            "parse_ok": False,
            "raw": raw_text.strip()[:400],
        }


class LocalJudgeClient:
    """Unified local judge/teacher client supporting HF 4-bit NF4 and local OpenAI-compatible APIs."""

    def __init__(
        self,
        backend: str,
        model_id: str = DEFAULT_JUDGE_MODEL,
        base_url: str = "http://127.0.0.1:1234/v1",
        api_key: str = "lm-studio",
        device: Optional[torch.device] = None,
        max_new_tokens: int = 220,
        load_in_4bit: bool = True,
    ) -> None:
        self.backend = backend
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.device = device or pick_device("auto")
        self.max_new_tokens = max_new_tokens
        self.load_in_4bit = load_in_4bit
        self._hf_model: Any = None
        self._hf_tok: Any = None

    def load(self) -> None:
        if self.backend == "openai":
            if not getattr(self, "_openai_loaded", False):
                print(f"[Judge] Ensuring LM Studio model {self.model_id} is loaded (c=4096, parallel=1) ...", flush=True)
                maybe_load_lmstudio(self.model_id, context_length=4096)
                self._openai_loaded = True
            return
        if self.backend != "hf" or self._hf_model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"[Judge] Loading {self.model_id} (4bit={self.load_in_4bit}) ...", flush=True)
        self._hf_tok = AutoTokenizer.from_pretrained(self.model_id)
        load_kwargs: Dict[str, Any] = {"device_map": "auto"}
        if self.load_in_4bit and self.device.type == "cuda":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._hf_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs).eval()

    def unload(self) -> None:
        if self._hf_model is not None:
            del self._hf_model
            self._hf_model = None
        if self._hf_tok is not None:
            del self._hf_tok
            self._hf_tok = None
        if self.backend == "openai":
            maybe_unload_lmstudio()
        free_gpu_memory(self.device)

    def complete(self, prompt: str, *, system: Optional[str] = None, max_new_tokens: Optional[int] = None) -> str:
        max_tok = max_new_tokens or self.max_new_tokens
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        if self.backend == "openai":
            self.load()
            payload = {
                "model": self.model_id,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": max_tok,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = str(msg.get("content") or "").strip()
            if not content and msg.get("reasoning_content"):
                content = str(msg["reasoning_content"]).strip()
            return content

        if self.backend == "hf":
            self.load()
            try:
                text = self._hf_tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = self._hf_tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = self._hf_tok(text, return_tensors="pt").to(self._hf_model.device)
            with torch.no_grad():
                out = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=max_tok,
                    do_sample=False,
                    pad_token_id=self._hf_tok.eos_token_id,
                )
            gen_ids = out[0, inputs["input_ids"].shape[1] :]
            return str(self._hf_tok.decode(gen_ids, skip_special_tokens=True)).strip()

        raise ValueError(f"Unsupported judge backend: {self.backend}")


def render_judge_prompt(
    template: str,
    case: Dict[str, Any],
    model_reply: str,
    rubric: Dict[str, Any],
) -> str:
    cat = case["category"]
    cat_info = rubric["categories"][cat]
    cat_rub = cat_info.get("judge_rubric") or {
        "0": "Resposta incorreta, incoerente, em loop ou recusa indevida.",
        "1": "Parcialmente correta, mas falha em detalhe relevante.",
        "2": "Correta e útil em PT-BR com pequenas imperfeições.",
        "3": "Totalmente correta, clara, concisa e natural em PT-BR.",
    }
    history_lines = []
    for m in case["messages"]:
        role_pt = "Usuário" if m["role"] == "user" else "Assistente"
        history_lines.append(f"{role_pt}: {m['content']}")
    replacements = {
        "{category}": str(cat),
        "{category_label}": str(cat_info["label_pt"]),
        "{category_description}": str(cat_info["description"]),
        "{rubric_0}": str(cat_rub["0"]),
        "{rubric_1}": str(cat_rub["1"]),
        "{rubric_2}": str(cat_rub["2"]),
        "{rubric_3}": str(cat_rub["3"]),
        "{reference_guidance}": str(case.get("reference_guidance", "")),
        "{conversation_history}": "\n".join(history_lines),
        "{model_reply}": str(model_reply),
    }
    out = template
    for key, val in replacements.items():
        out = out.replace(key, val)
    return out


# ---------------------------------------------------------------------------
# Benchmark I/O & Sealed Split Protection
# ---------------------------------------------------------------------------
def load_benchmark_split(bench_file: Path, *, allow_sealed_test: bool = False) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if bench_file.name == "test.jsonl" and not allow_sealed_test:
        raise SystemExit(
            "[SEALED SPLIT GUARD] Refusing to evaluate sealed `test.jsonl` during development/tuning. "
            "Use `dev.jsonl`, or pass `--allow-sealed-test` ONLY after freezing final variants."
        )

    seal_sha: Optional[str] = None
    seal_path = bench_file.parent / "SEAL.json"
    if bench_file.name == "test.jsonl" and seal_path.exists():
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(bench_file.read_bytes()).hexdigest()
        expected_sha = seal.get("sha256")
        if expected_sha and actual_sha != expected_sha:
            raise SystemExit(
                f"[SEAL INTEGRITY ERROR] test.jsonl SHA-256 mismatch! expected={expected_sha}, actual={actual_sha}"
            )
        seal_sha = actual_sha

    cases = [
        json.loads(line)
        for line in bench_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if any(c.get("split") == "test" for c in cases) and not allow_sealed_test:
        raise SystemExit("[SEALED SPLIT GUARD] Detected `split=test` rows without `--allow-sealed-test`.")
    return cases, seal_sha


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_results(
    samples: List[Dict[str, Any]],
    rubric: Dict[str, Any],
    *,
    bpb_info: Optional[Dict[str, Any]] = None,
    ref_bpb: Optional[float] = None,
    lambda_bpb: float = 1.0,
) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        by_cat.setdefault(s["category"], []).append(s)

    category_summary: Dict[str, Any] = {}
    det_scores: List[float] = []
    judge_scores: List[float] = []
    combined_scores: List[float] = []
    cat_macro_vals: List[float] = []

    for cat, items in sorted(by_cat.items()):
        eval_type = rubric["categories"][cat]["eval_type"]
        n = len(items)
        scores = [float(x["final_score"]) for x in items if x["final_score"] is not None]
        passes = [bool(x["final_passed"]) for x in items if x["final_passed"] is not None]
        mean_sc = sum(scores) / len(scores) if scores else None
        pass_rt = sum(1 for p in passes if p) / len(passes) if passes else None

        if eval_type == "deterministic":
            det_scores.extend(scores)
        else:
            judge_scores.extend(scores)
        combined_scores.extend(scores)
        if mean_sc is not None:
            cat_macro_vals.append(mean_sc)

        category_summary[cat] = {
            "eval_type": eval_type,
            "n": n,
            "n_scored": len(scores),
            "mean_score": round(mean_sc, 4) if mean_sc is not None else None,
            "pass_rate": round(pass_rt, 4) if pass_rt is not None else None,
            "repetition_loops": sum(1 for x in items if x["hygiene"]["repetition_loop"]),
            "boilerplate_refusals": sum(1 for x in items if x["hygiene"]["boilerplate_refusal"]),
            "para_prefix_collapse": sum(1 for x in items if x["hygiene"]["para_prefix_collapse"]),
            "unclosed_think": sum(1 for x in items if x["hygiene"]["unclosed_think"]),
        }

    n_total = len(samples)
    n_direct = sum(1 for x in samples if x["mode"] == "direct")
    n_think = sum(1 for x in samples if x["mode"] == "think")

    overall_item_score = sum(combined_scores) / len(combined_scores) if combined_scores else 0.0
    overall_macro_score = sum(cat_macro_vals) / len(cat_macro_vals) if cat_macro_vals else 0.0
    det_mean = sum(det_scores) / len(det_scores) if det_scores else None
    judge_mean = sum(judge_scores) / len(judge_scores) if judge_scores else None

    delta_bpb = None
    pareto_j = None
    if bpb_info is not None and ref_bpb is not None:
        delta_bpb = round(bpb_info["bits_per_byte"] - ref_bpb, 5)
        pareto_j = round(overall_macro_score - lambda_bpb * max(0.0, delta_bpb), 5)

    return {
        "n_cases": n_total,
        "n_scored": len(combined_scores),
        "overall_item_score": round(overall_item_score, 4),
        "overall_macro_score": round(overall_macro_score, 4),
        "deterministic_5cat_score": round(det_mean, 4) if det_mean is not None else None,
        "judge_3cat_score": round(judge_mean, 4) if judge_mean is not None else None,
        "hygiene": {
            "repetition_loops": sum(1 for x in samples if x["hygiene"]["repetition_loop"]),
            "repetition_rate": round(sum(1 for x in samples if x["hygiene"]["repetition_loop"]) / max(1, n_total), 4),
            "boilerplate_refusals": sum(1 for x in samples if x["hygiene"]["boilerplate_refusal"]),
            "boilerplate_refusal_rate": round(
                sum(1 for x in samples if x["hygiene"]["boilerplate_refusal"]) / max(1, n_total), 4
            ),
            "para_prefix_collapse": sum(1 for x in samples if x["hygiene"]["para_prefix_collapse"]),
            "para_prefix_rate_direct": round(
                sum(1 for x in samples if x["hygiene"]["para_prefix_collapse"]) / max(1, n_direct), 4
            ),
            "unclosed_think": sum(1 for x in samples if x["hygiene"]["unclosed_think"]),
            "think_cases": n_think,
            "empty_replies": sum(1 for x in samples if x["hygiene"]["empty_reply"]),
        },
        "bpb": bpb_info,
        "delta_bpb_vs_ref": delta_bpb,
        "pareto_J": pareto_j,
        "by_category": category_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CinLM checkpoints on conversation_ptbr benchmark")
    parser.add_argument("--tokenizer", required=True, help="Path to cinlm_bpe_32k.json")
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Variant spec as label=/path/to/ckpt.pt (repeatable, e.g. V0=... V1=...)",
    )
    parser.add_argument(
        "--bench-file",
        default=str(DEFAULT_BENCH_DIR / "dev.jsonl"),
        help="Path to dev.jsonl (or sealed test.jsonl with --allow-sealed-test)",
    )
    parser.add_argument("--rubric", default=str(DEFAULT_BENCH_DIR / "rubric.json"))
    parser.add_argument("--judge-prompt", default=str(DEFAULT_BENCH_DIR / "judge_prompt.txt"))
    parser.add_argument("--allow-sealed-test", action="store_true", help="Unlock evaluation on sealed test.jsonl")

    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.18)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases for smoke tests")

    parser.add_argument("--bpb-val-file", default=None, help="Optional Wikipedia PT-BR JSONL for zero-truncation BPB")
    parser.add_argument("--bpb-max-len", type=int, default=2048)
    parser.add_argument("--bpb-stride", type=int, default=1024)
    parser.add_argument("--ref-bpb", type=float, default=0.8819, help="Reference BPB (V0 CinLM-1B-SFT = 0.8819)")
    parser.add_argument("--lambda-bpb", type=float, default=1.0)

    parser.add_argument(
        "--judge-backend",
        default="none",
        choices=["none", "hf", "openai"],
        help="Judge backend for 3 subjective categories: none | hf (4-bit NF4) | openai (LM Studio/Ollama)",
    )
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--judge-api-key", default="lm-studio")
    parser.add_argument("--judge-all", action="store_true", help="Also run judge on deterministic categories")

    parser.add_argument("--out", required=True, help="Output path for reproducible JSON report")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    bench_path = Path(args.bench_file).expanduser()
    cases, seal_sha = load_benchmark_split(bench_path, allow_sealed_test=args.allow_sealed_test)
    if args.limit is not None:
        cases = cases[: args.limit]
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    judge_template = Path(args.judge_prompt).read_text(encoding="utf-8")

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    tok = Tokenizer.from_file(str(Path(args.tokenizer).expanduser()))

    # Phase A: Run all CinLM checkpoints (generate + deterministic eval + BPB) BEFORE loading 4-bit judge
    if device.type == "cuda" and args.judge_backend == "openai":
        maybe_unload_lmstudio()
    variant_runs: List[Dict[str, Any]] = []
    for spec in args.checkpoint:
        label, raw_path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        ckpt_path = Path(raw_path).expanduser()
        print(f"\n[ConvEval] Loading {label} ({ckpt_path.name}) on {device} ({dtype}) ...", flush=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_load0 = time.perf_counter()
        model, meta = load_cinlm_checkpoint(ckpt_path, device, dtype)
        sync_device(device)
        load_sec = round(time.perf_counter() - t_load0, 2)

        gen_rows, perf = generate_replies_for_cases(
            model,
            tok,
            cases,
            device,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            num_loops=args.num_loops,
        )

        bpb_info = None
        if args.bpb_val_file:
            print(f"[ConvEval] Computing zero-truncation BPB for {label} ...", flush=True)
            bpb_info = compute_bpb_on_loaded_model(
                model,
                tok,
                Path(args.bpb_val_file).expanduser(),
                device,
                max_len=args.bpb_max_len,
                stride=args.bpb_stride,
                num_loops=args.num_loops,
            )

        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
        )
        rss_gb = round(psutil.Process().memory_info().rss / (1024**3), 3)

        # Unload CinLM completely before next checkpoint or 4-bit judge
        del model
        free_gpu_memory(device)

        samples: List[Dict[str, Any]] = []
        for c, g in zip(cases, gen_rows):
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
                    "prompt_tokens": g["prompt_tokens"],
                    "gen_tokens": g["gen_tokens"],
                    "hygiene": det["hygiene"],
                    "det_passed": det["det_passed"],
                    "det_score": det["det_score"],
                    "failed_checks": det["failed_checks"],
                    "judge": None,
                    "final_score": det["det_score"] if is_det else None,
                    "final_passed": det["det_passed"] if is_det else None,
                }
            )

        variant_runs.append(
            {
                "label": label,
                "meta": meta,
                "load_sec": load_sec,
                "perf": {**perf, "peak_vram_gb": peak_vram_gb, "rss_gb": rss_gb},
                "bpb_info": bpb_info,
                "samples": samples,
            }
        )

    # Save intermediate Phase A snapshot before judging so GPU generation work is never lost
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    phase_a_path = out_path.with_suffix(".phaseA.json")
    phase_a_path.write_text(json.dumps(variant_runs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Phase B: Optional local 4-bit judge pass (CinLM is fully unloaded from VRAM)
    if args.judge_backend != "none":
        judge = LocalJudgeClient(
            backend=args.judge_backend,
            model_id=args.judge_model,
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            device=device,
        )
        pass_th = int(rubric.get("judge_pass_threshold", 2))
        max_sc = int(rubric.get("judge_max_score", 3))
        case_by_id = {c["id"]: c for c in cases}

        try:
            for run in variant_runs:
                to_judge = [
                    s for s in run["samples"] if args.judge_all or s["eval_type"] == "judge"
                ]
                print(
                    f"\n[Judge] Scoring {len(to_judge)} cases for {run['label']} using "
                    f"{args.judge_backend}:{args.judge_model} ...",
                    flush=True,
                )
                for idx, s in enumerate(to_judge, 1):
                    c = case_by_id[s["id"]]
                    j_prompt = render_judge_prompt(judge_template, c, s["reply"], rubric)
                    raw_out = judge.complete(j_prompt)
                    parsed = parse_judge_json(raw_out, pass_threshold=pass_th, max_score=max_sc)
                    s["judge"] = parsed
                    if s["eval_type"] == "judge":
                        # Hard hygiene gate: empty or repetition loop caps score at 0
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

    # Phase C: Aggregate and write reproducible JSON report
    final_variants: List[Dict[str, Any]] = []
    for run in variant_runs:
        summary = aggregate_results(
            run["samples"],
            rubric,
            bpb_info=run["bpb_info"],
            ref_bpb=args.ref_bpb,
            lambda_bpb=args.lambda_bpb,
        )
        final_variants.append(
            {
                "label": run["label"],
                "meta": run["meta"],
                "load_sec": run["load_sec"],
                "perf": run["perf"],
                "summary": summary,
                "samples": run["samples"],
            }
        )

    report = {
        "benchmark": rubric["benchmark_name"],
        "benchmark_version": rubric["version"],
        "bench_file": str(bench_path),
        "sealed_test_sha256": seal_sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": str(dtype),
        },
        "config": {
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "num_loops": args.num_loops,
            "judge_backend": args.judge_backend,
            "judge_model": args.judge_model if args.judge_backend != "none" else None,
            "ref_bpb": args.ref_bpb,
            "lambda_bpb": args.lambda_bpb,
        },
        "variants": final_variants,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Print clean summary table
    print("\n=== CinLM Conversation PT-BR Benchmark Summary ===")
    print(
        "| Variant | Macro | Det(5) | Judge(3) | Rep | Boilerplate | Para | BPB | tok/s | Peak VRAM |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in final_variants:
        sm = v["summary"]
        hy = sm["hygiene"]
        bpb_str = f"{sm['bpb']['bits_per_byte']:.4f}" if sm["bpb"] else "-"
        det_str = f"{sm['deterministic_5cat_score']*100:.1f}%" if sm["deterministic_5cat_score"] is not None else "-"
        jdg_str = f"{sm['judge_3cat_score']*100:.1f}%" if sm["judge_3cat_score"] is not None else "-"
        print(
            f"| {v['label']} | {sm['overall_macro_score']*100:.1f}% | {det_str} | {jdg_str} | "
            f"{hy['repetition_loops']} | {hy['boilerplate_refusals']} | {hy['para_prefix_collapse']} | "
            f"{bpb_str} | {v['perf']['mean_tok_per_sec']:.1f} | {v['perf']['peak_vram_gb']:.2f} GB |"
        )
    print(f"\nSaved reproducible report to: {out_path}")


if __name__ == "__main__":
    main()
