"""Lightweight native PyTorch LoRA & selective-tuning utilities for CinLM (V2..V6).

Supports:
  - `broad` (V2/V3/V4): LoRA on Attention (q/k/v/o), Shared Expert (w_up/w_down), and Engram (w_k/w_v).
    Keeps routed experts as plain nn.Linear so Blackwell `torch._grouped_mm` stays active during training!
  - `expert_selective` (V5): LoRA ONLY on selected routed expert indices per layer.
  - `router_only` (V6): unfreezes ONLY MoE router weights (zero LoRA overhead).
  - Exact in-place weight merging (`merge_lora_inplace`) returning exact ||delta_W||_F for Pareto tracking.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cinlm.model import CinLM
from cinlm.moe import SparseReLU2MoE


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around a frozen nn.Linear layer (exact zero init at step 0)."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert isinstance(base, nn.Linear)
        assert rank >= 1
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        dev = base.weight.device
        # Keep LoRA adapters in fp32 for numerically clean AdamW updates while casting on forward
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_d = self.drop(x)
        lora_a = self.lora_A.to(dtype=x_d.dtype)
        lora_b = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, lora_a), lora_b) * self.scaling
        return base_out + delta

    @torch.no_grad()
    def merged_linear(self) -> Tuple[nn.Linear, float]:
        """Fold LoRA delta into base.weight and return `(base_linear, delta_sq_frobenius)`."""
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        sq_fro = float(delta.pow(2).sum().item())
        w_new = (self.base.weight.detach().float() + delta.to(device=self.base.weight.device)).to(
            dtype=self.base.weight.dtype
        )
        self.base.weight.copy_(w_new)
        return self.base, sq_fro


def _set_child_module(parent: nn.Module, attr: str, module: nn.Module) -> None:
    setattr(parent, attr, module)


def freeze_all_parameters(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def apply_cinlm_tuning_mode(
    model: CinLM,
    mode: str,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    selected_experts_by_layer: Optional[Dict[int, Sequence[int]]] = None,
) -> Dict[str, int]:
    """Configure CinLM trainable parameters for V2 (broad), V5 (expert_selective), or V6 (router_only)."""
    freeze_all_parameters(model)
    n_wrapped = 0

    if mode == "broad":
        for layer in model.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.attn, attr)
                _set_child_module(layer.attn, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
                n_wrapped += 1
            if layer.engram is not None:
                for attr in ("w_k", "w_v"):
                    lin = getattr(layer.engram, attr)
                    _set_child_module(layer.engram, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
                    n_wrapped += 1
            if isinstance(layer.ffn, SparseReLU2MoE):
                for attr in ("w_up", "w_down"):
                    lin = getattr(layer.ffn.shared_expert, attr)
                    _set_child_module(
                        layer.ffn.shared_expert, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout)
                    )
                    n_wrapped += 1
            else:
                for attr in ("w_up", "w_down"):
                    lin = getattr(layer.ffn, attr)
                    _set_child_module(layer.ffn, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
                    n_wrapped += 1

    elif mode == "expert_selective":
        assert selected_experts_by_layer is not None, "expert_selective mode requires selected_experts_by_layer"
        for l_idx, layer in enumerate(model.layers):
            if not isinstance(layer.ffn, SparseReLU2MoE):
                continue
            exp_ids = selected_experts_by_layer.get(l_idx, ())
            for e_id in exp_ids:
                exp_mod = layer.ffn.experts[int(e_id)]
                for attr in ("w_up", "w_down"):
                    lin = getattr(exp_mod, attr)
                    _set_child_module(exp_mod, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
                    n_wrapped += 1
            layer.ffn.invalidate_expert_cache()

    elif mode == "router_only":
        for layer in model.layers:
            if isinstance(layer.ffn, SparseReLU2MoE):
                layer.ffn.router.weight.requires_grad_(True)
                n_wrapped += 1

    elif mode == "global_attn_only":
        # Phase 4 Context Extension: LoRA ONLY on the 5 global layers (L3, 7, 11, 15, 19)
        for l_idx, layer in enumerate(model.layers):
            if not model.config.is_global_layer(l_idx):
                continue
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.attn, attr)
                _set_child_module(layer.attn, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
                n_wrapped += 1
            if isinstance(layer.ffn, SparseReLU2MoE):
                for attr in ("w_up", "w_down"):
                    lin = getattr(layer.ffn.shared_expert, attr)
                    _set_child_module(
                        layer.ffn.shared_expert, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout)
                    )
                    n_wrapped += 1

    else:
        raise ValueError(
            f"Unknown tuning mode: {mode} (expected 'broad' | 'expert_selective' | 'router_only' | 'global_attn_only')"
        )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "n_adapted_modules": n_wrapped,
        "trainable_params": trainable,
        "total_params": total,
    }


@torch.no_grad()
def merge_lora_inplace(model: CinLM) -> float:
    """Merge all LoRALinear wrappers back into plain nn.Linear modules and return ||delta_W||_F."""
    total_sq_fro = 0.0

    def _recurse(mod: nn.Module) -> None:
        nonlocal total_sq_fro
        for name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                merged, sq_fro = child.merged_linear()
                setattr(mod, name, merged)
                total_sq_fro += sq_fro
            else:
                _recurse(child)

    _recurse(model)
    for layer in model.layers:
        if isinstance(layer.ffn, SparseReLU2MoE):
            layer.ffn.invalidate_expert_cache()
    return float(total_sq_fro ** 0.5)


@torch.no_grad()
def compute_checkpoint_frobenius_diff(
    model: CinLM,
    base_ckpt_path: str,
) -> float:
    """Compute exact ||W_current - W_base||_F across all floating-point parameters."""
    ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    base_sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("mtp_")}
    del ckpt
    sq = 0.0
    seen_ptrs: Set[int] = set()
    for name, p in model.named_parameters():
        if not p.is_floating_point() or p.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(p.data_ptr())
        if name in base_sd:
            diff = p.detach().float().cpu() - base_sd[name].float()
            sq += float(diff.pow(2).sum().item())
    del base_sd
    return float(sq ** 0.5)
