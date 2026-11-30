#!/usr/bin/env python3
"""Interactive PT-BR multi-turn chat CLI for SFT/RSI CinLM checkpoints.

Supports CUDA, Apple Silicon MPS (MacBook / M-series / A-series), and CPU,
loading either `.pt` checkpoints or BF16 `safetensors` HF export folders in
low-memory BF16/FP16 (~2.02 GB for CinLM-1B-A200M) with optional neuro-symbolic
`<calc>expr</calc>` AST tool execution.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import operator
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch

from cinlm.config import CinLMConfig
from cinlm.data import format_chat_example
from cinlm.model import CinLM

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
            left, right = _eval(n.left), _eval(n.right)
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


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pick_dtype(req: str, device: torch.device) -> torch.dtype:
    if req == "fp32":
        return torch.float32
    if req == "fp16":
        return torch.float16
    if req == "bf16":
        return torch.bfloat16
    # auto: low-memory BF16 on CUDA/MPS (~2.02 GB for 1B), FP32 on CPU
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def _cfg_from_dict(raw: dict) -> CinLMConfig:
    valid_fields = set(CinLMConfig.__dataclass_fields__.keys())
    cfg_dict = {k: v for k, v in raw.items() if k in valid_fields}
    for k in ("engram_layers", "engram_ngram_orders", "engram_table_sizes"):
        if k in cfg_dict and isinstance(cfg_dict[k], list):
            cfg_dict[k] = tuple(cfg_dict[k])
    cfg_dict["mtp_num_heads"] = 0  # strip training-only MTP heads for lean inference
    return CinLMConfig(**cfg_dict)


def _load_model(ckpt_path: Path, device: torch.device, dtype: torch.dtype) -> CinLM:
    if ckpt_path.is_dir():
        from safetensors.torch import load_file

        cfg_raw = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
        cfg = _cfg_from_dict(cfg_raw)
        sf_sd = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
        sd = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in sf_sd.items()
            if not k.startswith("mtp_") and not k.startswith("model.mtp_")
        }
        del sf_sd
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = _cfg_from_dict(dict(ckpt["config"]))
        sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
        del ckpt

    # Instantiate on CPU in target dtype (~2.02 GB BF16) before moving to MPS/CUDA for 8 GB Macs
    model = CinLM(cfg).to(dtype=dtype)
    cast_sd = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    del sd
    if cfg.tie_word_embeddings and "lm_head.weight" not in cast_sd and "tok_emb.weight" in cast_sd:
        cast_sd["lm_head.weight"] = cast_sd["tok_emb.weight"]
    model.load_state_dict(cast_sd, strict=True)
    del cast_sd
    gc.collect()

    model = model.to(device=device).eval()
    return model


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat interactively with CinLM in PT-BR")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to CinLM .pt checkpoint OR exported HF safetensors directory",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Path to cinlm_bpe_32k.json (auto-detected if --checkpoint is an HF export dir)",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.18)
    parser.add_argument("--mode", default="direct", choices=["direct", "think", "auto"])
    parser.add_argument(
        "--calc-tool",
        action="store_true",
        help="Execute <calc>expr</calc> via Python AST REPL and continue generation",
    )
    args = parser.parse_args()

    from tokenizers import Tokenizer

    ckpt_path = Path(args.checkpoint)
    tok_path = Path(args.tokenizer) if args.tokenizer else (ckpt_path / "tokenizer.json")
    if not tok_path.exists():
        raise SystemExit(f"Tokenizer not found: {tok_path}. Pass --tokenizer /path/to/cinlm_bpe_32k.json")

    device = _pick_device(args.device)
    dtype = _pick_dtype(args.dtype, device)
    print(f"[CinLM Chat] Loading {ckpt_path.name} on {device} ({dtype}) ...", flush=True)

    tok = Tokenizer.from_file(str(tok_path))
    im_end_id = tok.token_to_id("<|im_end|>")
    model = _load_model(ckpt_path, device, dtype)

    history: List[Dict[str, str]] = []
    cur_mode = args.mode
    print(
        f"[CinLM Chat] Pronto! ({model.config.name}, mode={cur_mode}, calc_tool={args.calc_tool})\n"
        "Comandos: 'sair', 'limpar', '/think' (modo pensar), '/direct' (modo direto).\n"
    )

    def _gen(prompt_str: str, max_tok: int) -> str:
        prompt_ids = tok.encode(prompt_str).ids[-(model.config.max_seq_len - max_tok) :]
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(
                inp,
                max_new_tokens=max_tok,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=im_end_id,
            )
        new_ids = out[0, len(prompt_ids) :].tolist()
        if im_end_id in new_ids:
            new_ids = new_ids[: new_ids.index(im_end_id)]
        return tok.decode(new_ids).strip()

    while True:
        try:
            user_text = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in ("sair", "exit", "quit"):
            break
        if user_text.lower() == "limpar":
            history.clear()
            print("[Histórico limpo]\n")
            continue
        if user_text.lower() == "/think":
            cur_mode = "think"
            print("[Modo alterado para: pensar]\n")
            continue
        if user_text.lower() == "/direct":
            cur_mode = "direct"
            print("[Modo alterado para: direto]\n")
            continue

        history.append({"role": "user", "content": user_text})
        prompt = format_chat_example(history, mode=cur_mode) + "<|im_start|><|assistant|>\n"
        reply = _gen(prompt, args.max_new_tokens)

        if args.calc_tool:
            m = re.search(r"<calc>(.*?)</calc>", reply, flags=re.DOTALL)
            if m:
                val = safe_calc(m.group(1))
                if val is not None:
                    prefix = reply[: m.end()] + f" = {_format_num(val)}"
                    tail = _gen(prompt + prefix, 96)
                    reply = (prefix + tail).strip()

        history.append({"role": "assistant", "content": reply})
        print(f"CinLM: {reply}\n")


if __name__ == "__main__":
    main()
