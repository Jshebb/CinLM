from __future__ import annotations

import json
import torch

from cinlm.config import get_preset_config
from cinlm.interpretability import run_frontier_audit
from cinlm.model import CinLM, InterventionSpec
from cinlm.moe import SparseReLU2MoE


def test_parameter_counts_and_iso_active_ladder() -> None:
    """Verify analytical estimates match exact PyTorch parameter counts and that
    all 100M ablation presets stay tightly iso-active (~100M active/token).
    """
    for preset in ("smoke", "dense_global_100m", "dense_hybrid_100m", "hybrid_engram_100m", "full_260m_a100m"):
        cfg = get_preset_config(preset)  # type: ignore[arg-type]
        est = cfg.estimate_parameters()
        if preset == "smoke":
            model = CinLM(cfg)
            counts = model.count_parameters()
            assert counts["exact_total"] == counts["estimated_total"], (
                f"Mismatch for {preset}: {counts}"
            )
        else:
            # Verify ~100M active budget across the 100M ablation ladder (within 3%)
            assert 97_000_000 <= est["active_per_token"] <= 103_000_000, (
                f"Preset {preset} active_per_token={est['active_per_token']:,} outside ~100M band"
            )


def test_strict_causality_full_model() -> None:
    """Modifying any future token (> t) must not change logits at positions <= t
    (tests Hybrid Attention SWA/Global, Engram n-grams & conv, and Sparse MoE together).
    """
    torch.manual_seed(0)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 24))
    x2 = x1.clone()
    pivot = 12
    x2[:, pivot + 1 :] = (x2[:, pivot + 1 :] + 7) % cfg.vocab_size

    with torch.no_grad():
        logits1 = model(x1)["logits"]
        logits2 = model(x2)["logits"]

    max_diff = (logits1[:, : pivot + 1] - logits2[:, : pivot + 1]).abs().max().item()
    assert max_diff < 1e-5, f"Causality violation detected: max_diff={max_diff}"


def test_streaming_kv_and_engram_parity() -> None:
    """Token-by-token incremental decoding with Hybrid KV cache + EngramState
    must match a single full-sequence forward pass identically.
    """
    torch.manual_seed(1)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg).eval()

    x = torch.randint(0, cfg.vocab_size, (2, 28))
    with torch.no_grad():
        full_logits = model(x)["logits"]

        # Prefill 10 tokens, then decode 18 tokens one-by-one (crossing SWA window=16!)
        prefill = model(x[:, :10], use_cache=True)
        cache = prefill["cache"]
        step_logits = [prefill["logits"]]
        for t in range(10, 28):
            out = model(x[:, t : t + 1], cache=cache, use_cache=True)
            cache = out["cache"]
            step_logits.append(out["logits"])
        stream_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - stream_logits).abs().max().item()
    assert max_diff < 1e-4, f"Streaming/full parity mismatch: max_diff={max_diff}"


def test_sparse_moe_matches_naive_dense_reference() -> None:
    """Verify true sparse token dispatch in SparseReLU2MoE produces identical output
    to a naive loop computing every expert on every token.
    """
    torch.manual_seed(2)
    cfg = get_preset_config("smoke")
    moe = SparseReLU2MoE(cfg, layer_idx=0).eval()
    x = torch.randn(2, 11, cfg.d_model)

    with torch.no_grad():
        sparse_out, _ = moe(x)

        # Naive dense reference
        bsz, seq_len, d = x.shape
        x_flat = x.reshape(-1, d)
        shared_ref, _ = moe.shared_expert(x_flat)
        aff = torch.sigmoid(moe.router(x_flat).float())
        _, topk_idx = torch.topk(aff + moe.expert_bias.unsqueeze(0), k=moe.top_k, dim=-1)
        topk_w = torch.gather(aff, dim=-1, index=topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)).to(x.dtype)

        routed_ref = torch.zeros_like(x_flat)
        for tok in range(x_flat.shape[0]):
            for slot in range(moe.top_k):
                e_id = int(topk_idx[tok, slot].item())
                w = topk_w[tok, slot]
                e_out, _ = moe.experts[e_id](x_flat[tok : tok + 1])
                routed_ref[tok] += w * e_out.squeeze(0)
        dense_ref = (shared_ref + routed_ref).view(bsz, seq_len, d)

    max_diff = (sparse_out - dense_ref).abs().max().item()
    assert max_diff < 1e-5, f"Sparse MoE vs dense reference mismatch: {max_diff}"


def test_aux_loss_free_router_bias_updates() -> None:
    """Router bias update should nudge overloaded experts down and underloaded experts up,
    keeping mean bias at zero.
    """
    torch.manual_seed(3)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    _ = model(x)
    model.update_moe_router_biases()
    for layer in model.layers:
        if isinstance(layer.ffn, SparseReLU2MoE):
            assert abs(layer.ffn.expert_bias.mean().item()) < 1e-6


def test_frontier_audit_dla_exactness_and_causal_interventions() -> None:
    """Verify two core interpretability invariants:
    1. Sum of Direct Logit Attribution entries equals the exact model logit for top-1 token
       (proving the single additive residual stream has zero unaccounted leakage).
    2. Declarative InterventionSpec (ablating attention head, clamping Engram gate=0,
       ablating an expert) runs cleanly and measurably alters logits.
    """
    torch.manual_seed(4)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 20))
    decode = lambda tid: f"tok_{tid}"

    report = run_frontier_audit(model, x, decode_token=decode, target_pos=-1)
    # Valid JSON serialization
    payload = json.loads(report.to_json())
    assert payload["model_name"] == cfg.name
    assert len(payload["logit_lens_by_layer"]) == cfg.n_layers
    assert len(payload["engram_gates"]) == len(cfg.engram_layers)

    # Exact Direct Logit Attribution conservation check
    top1_logit = report.top_predictions[0]["logit"]
    dla_sum = sum(entry["logit_contribution"] for entry in report.direct_logit_attribution)
    assert abs(top1_logit - dla_sum) < 1e-2, (
        f"DLA does not sum to top-1 logit: top1={top1_logit}, sum={dla_sum}"
    )

    # Causal intervention test
    spec = InterventionSpec(
        ablate_attn_heads={3: [0, 1]},
        force_engram_gate={1: 0.0},
        ablate_experts={2: [0]},
    )
    intervened = run_frontier_audit(model, x, decode_token=decode, target_pos=-1, intervention=spec)
    assert intervened.engram_gates[0]["gate_at_target"] == 0.0
    assert intervened.top_predictions[0]["logit"] != report.top_predictions[0]["logit"]


def test_smoke_backward_pass() -> None:
    """Ensure gradients flow cleanly through Embeddings, Engram, Hybrid Attn, and Sparse MoE,
    and that gradient checkpointing matches uncheckpointed forward/backward.
    """
    torch.manual_seed(5)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 20))
    out = model(x, labels=x)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    grads_present = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert grads_present > 0

    # Verify gradient checkpointing parity
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    out_ckpt = model(x, labels=x)
    assert abs(out_ckpt["loss"].item() - loss.item()) < 1e-5
    out_ckpt["loss"].backward()
    grads_ckpt = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert grads_ckpt == grads_present


def test_sft_assistant_only_loss_masking() -> None:
    """Verify system & user tokens are masked (-100) while assistant reply + <|im_end|> are supervised."""
    from cinlm.data import encode_sft_conversation, normalize_sft_row

    # Toy deterministic word/char tokenizer for unit testing without external files
    vocab = {}

    def fake_encode(text: str) -> list[int]:
        out = []
        for ch in text:
            if ch not in vocab:
                vocab[ch] = len(vocab) + 1
            out.append(vocab[ch])
        return out

    row = {"instruction": "Qual a capital do Brasil?", "output": "Brasília."}
    msgs = normalize_sft_row(row)
    assert msgs is not None and len(msgs) == 2

    ids, labels = encode_sft_conversation(msgs, encode_fn=fake_encode, max_seq_len=512)
    assert len(ids) == len(labels)
    # System + user prefix must be strictly masked
    assistant_body = fake_encode("Brasília.<|im_end|>\n")
    n_body = len(assistant_body)
    assert all(l == -100 for l in labels[:-n_body])
    assert labels[-n_body:] == assistant_body
    assert ids[-n_body:] == assistant_body


def test_muon_optimizer_and_newton_schulz() -> None:
    """Verify Newton-Schulz orthogonalization, parameter routing, Engram LR multiplier,
    loss decrease, and checkpoint state_dict round-trip for MuonWithAuxAdam.
    """
    from cinlm.muon import build_cinlm_optimizer, zeropower_via_newtonschulz5

    torch.manual_seed(10)
    for shape in ((16, 32), (32, 16)):
        g = torch.randn(shape)
        u = zeropower_via_newtonschulz5(g, steps=5)
        assert u.shape == g.shape
        gram = u @ u.T if shape[0] <= shape[1] else u.T @ u
        eye = torch.eye(min(shape))
        # Quintic 5-step NS targets approximate semi-orthogonal matrix (singular values in ~[0.7, 1.3])
        assert (gram - eye).abs().max().item() < 0.45

    cfg = get_preset_config("smoke")
    model = CinLM(cfg)
    opt, counts = build_cinlm_optimizer(
        model, optimizer_type="muon", lr=3e-3, weight_decay=0.05, muon_lr_mult=1.0, engram_lr_mult=3.0
    )
    assert counts["muon_params"] > 0
    assert counts["engram_table_params"] > 0
    assert any(pg.get("use_muon") for pg in opt.param_groups)
    assert any(pg.get("lr_mult") == 3.0 and not pg.get("use_muon") for pg in opt.param_groups)

    x = torch.randint(0, cfg.vocab_size, (2, 24))
    losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = model(x, labels=x)["loss"]
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Muon failed to reduce loss: {losses}"

    # Verify state_dict round-trip
    sd = opt.state_dict()
    opt.load_state_dict(sd)


def test_looped_core_function_preservation_causality_and_streaming() -> None:
    """Verify Looped Core (Prelude -> Core x R -> Coda):
    1. Exact analytical parameter count.
    2. Mathematical function preservation at step 0 when branching from a v1 checkpoint.
    3. Gradient flows immediately into loop_res_scale at step 0, and into loop_step_emb when scale != 0.
    4. Strict causality and exact KV+Engram streaming parity at R=2.
    """
    torch.manual_seed(11)
    base_cfg = get_preset_config("smoke")
    base_model = CinLM(base_cfg).eval()

    loop_cfg = get_preset_config("smoke")
    loop_cfg.loop_core_steps = 2
    loop_cfg.loop_start_layer = 1
    loop_cfg.loop_end_layer = 3
    loop_cfg.loop_max_steps = 4
    loop_cfg.__post_init__()

    loop_model = CinLM(loop_cfg).eval()
    counts = loop_model.count_parameters()
    assert counts["exact_total"] == counts["estimated_total"], f"Loop param mismatch: {counts}"

    # Load base weights into looped model (function-preserving branch)
    res = loop_model.load_state_dict(base_model.state_dict(), strict=False)
    assert not res.unexpected_keys
    assert set(res.missing_keys) == {"loop_step_emb.weight", "loop_res_scale"}

    x = torch.randint(0, base_cfg.vocab_size, (2, 24))
    with torch.no_grad():
        base_logits = base_model(x)["logits"]
        r1_logits = loop_model(x, num_loops=1)["logits"]
        r2_logits = loop_model(x, num_loops=2)["logits"]

    assert (base_logits - r1_logits).abs().max().item() < 1e-6
    assert (base_logits - r2_logits).abs().max().item() < 1e-6

    # Verify gradient flows immediately to loop_res_scale[1] at step 0
    loop_model.train()
    out0 = loop_model(x, labels=x, num_loops=2)
    out0["loss"].backward()
    assert loop_model.loop_res_scale is not None
    assert loop_model.loop_res_scale.grad is not None
    assert loop_model.loop_res_scale.grad[1].abs().item() > 0.0

    # Activate loop gate & step embedding, then test strict causality + streaming KV/Engram parity at R=2
    with torch.no_grad():
        loop_model.loop_res_scale[1] = 0.35
        assert loop_model.loop_step_emb is not None
        loop_model.loop_step_emb.weight[1].normal_(0.0, 0.05)

    loop_model.eval()
    x2 = x.clone()
    pivot = 12
    x2[:, pivot + 1 :] = (x2[:, pivot + 1 :] + 5) % base_cfg.vocab_size
    with torch.no_grad():
        l1 = loop_model(x, num_loops=2)["logits"]
        l2 = loop_model(x2, num_loops=2)["logits"]
        assert (l1[:, : pivot + 1] - l2[:, : pivot + 1]).abs().max().item() < 1e-5

        # Prefill 10 tokens then decode 14 tokens one-by-one (crossing SWA window=16 at R=2!)
        prefill = loop_model(x[:, :10], use_cache=True, num_loops=2)
        cache = prefill["cache"]
        chunks = [prefill["logits"]]
        for t in range(10, 24):
            step_out = loop_model(x[:, t : t + 1], cache=cache, use_cache=True, num_loops=2)
            cache = step_out["cache"]
            chunks.append(step_out["logits"])
        stream_l = torch.cat(chunks, dim=1)
        assert (l1 - stream_l).abs().max().item() < 1e-4


def test_mtp_param_count_loss_and_backward() -> None:
    """Verify Multi-Token Prediction auxiliary head parameter count, exact combined loss,
    and clean gradient flow into MTP projections.
    """
    torch.manual_seed(12)
    cfg = get_preset_config("smoke")
    cfg.mtp_num_heads = 1
    cfg.mtp_loss_weight = 0.3
    cfg.__post_init__()

    model = CinLM(cfg)
    counts = model.count_parameters()
    assert counts["exact_total"] == counts["estimated_total"], f"MTP param mismatch: {counts}"

    x = torch.randint(0, cfg.vocab_size, (2, 20))
    out = model(x, labels=x)
    assert out["ntp_loss"] is not None and out["mtp_loss"] is not None
    expected = out["ntp_loss"] + 0.3 * out["mtp_loss"]
    assert abs(out["loss"].item() - expected.item()) < 1e-5

    out["loss"].backward()
    assert model.mtp_projs is not None
    assert model.mtp_projs[0].weight.grad is not None
    assert model.mtp_projs[0].weight.grad.abs().sum().item() > 0.0


def test_full_1b_a200m_preset_and_simpo_loss() -> None:
    """Verify CinLM-1B-A200M analytical count (~1.01B total / ~204M active) and SimPO loss step."""
    import importlib.util
    from pathlib import Path

    cfg_1b = get_preset_config("full_1b_a200m")
    est = cfg_1b.estimate_parameters()
    assert 1_000_000_000 <= est["total"] <= 1_020_000_000, f"Unexpected 1B total: {est['total']:,}"
    assert 195_000_000 <= est["active_per_token"] <= 215_000_000, f"Unexpected 1B active: {est['active_per_token']:,}"
    assert cfg_1b.n_layers == 20 and cfg_1b.global_attn_every == 4 and cfg_1b.use_engram and cfg_1b.use_moe

    # Verify SimPO loss decreases and increases chosen-vs-rejected reward margin on smoke model
    simpo_path = Path(__file__).resolve().parent.parent / "scripts" / "simpo_ptbr.py"
    spec = importlib.util.spec_from_file_location("simpo_ptbr", simpo_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(13)
    smoke = CinLM(get_preset_config("smoke"))
    opt = torch.optim.AdamW(smoke.parameters(), lr=5e-3)

    prompt = [1, 2, 3, 4]
    chosen_ids = torch.tensor([prompt + [10, 11, 12, 13]])
    chosen_lbl = torch.tensor([[-100, -100, -100, -100, 10, 11, 12, 13]])
    rejected_ids = torch.tensor([prompt + [20, 20, 20, 20]])
    rejected_lbl = torch.tensor([[-100, -100, -100, -100, 20, 20, 20, 20]])

    _, m0 = mod.compute_simpo_loss(smoke, chosen_ids, chosen_lbl, rejected_ids, rejected_lbl)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss, m_last = mod.compute_simpo_loss(smoke, chosen_ids, chosen_lbl, rejected_ids, rejected_lbl)
        loss.backward()
        opt.step()
    assert m_last["reward_margin"] > m0["reward_margin"]
    assert m_last["pref_acc"] == 1.0


def test_hybrid_thinking_mode_and_programmable_router_steering() -> None:
    """Verify Qwen3-style Hybrid Thinking SFT directives and programmable MoE router steering."""
    from cinlm.data import apply_hybrid_thinking_mode

    # 1. Direct example -> tagged Modo: direto.
    direct = apply_hybrid_thinking_mode(
        [{"role": "user", "content": "Qual a capital?"}, {"role": "assistant", "content": "Brasília."}]
    )
    assert direct is not None and direct[0]["role"] == "system"
    assert "Modo: direto." in direct[0]["content"]

    # 2. Concise <think> example -> tagged Modo: pensar.
    short_think = apply_hybrid_thinking_mode(
        [
            {"role": "user", "content": "Quanto é 2+2?"},
            {"role": "assistant", "content": "<think>\n2 + 2 = 4.\n</think>\n\n4."},
        ],
        max_think_chars=100,
    )
    assert short_think is not None and "Modo: pensar." in short_think[0]["content"]

    # 3. Overly long <think> monologue -> filtered out to keep 1B reasoning concise
    long_think = apply_hybrid_thinking_mode(
        [
            {"role": "user", "content": "Explique"},
            {"role": "assistant", "content": f"<think>\n{'passo ' * 100}\n</think>\n\nOk."},
        ],
        max_think_chars=100,
    )
    assert long_think is None

    # 4. Programmable Router Steering (Neural Skill Patch) deterministically steers expert selection
    torch.manual_seed(14)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 12))

    # Boost expert 3 strongly on layer 0 via declarative InterventionSpec
    patch = InterventionSpec(router_bias_patch={0: {3: 5.0}})
    with torch.no_grad():
        out = model(x, intervention=patch, capture_telemetry=True)
    topk_l0 = out["telemetry"]["layers"][0]["moe_telemetry"]["topk_experts"]  # (1, 12, 2)
    # Expert 3 must be selected on every single token in layer 0
    assert (topk_l0 == 3).any(dim=-1).all().item()

    # Dynamic think_intervention during generate() runs cleanly
    gen = model.generate(
        x[:, :6],
        max_new_tokens=6,
        temperature=0.0,
        think_intervention=patch,
        think_open_ids=[int(x[0, 5].item())],
        think_close_ids=[999],
    )
    assert gen.shape == (1, 12)


def test_rsi_verifiers_and_platos_key_procrustes() -> None:
    """Verify deterministic RSI verifiers (<calc>, JSON, logic, IFEval, anti-repetition)
    and Plato's Key PCA-Procrustes alignment + residual override hook.
    """
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent

    # 1. RSI task suite & deterministic verifiers
    rsi_spec = importlib.util.spec_from_file_location("rsi_agent_loop", root / "scripts" / "rsi_agent_loop.py")
    assert rsi_spec is not None and rsi_spec.loader is not None
    rsi = importlib.util.module_from_spec(rsi_spec)
    sys.modules["rsi_agent_loop"] = rsi
    rsi_spec.loader.exec_module(rsi)

    assert rsi.safe_calc("12 * 5 - 10") == 50.0
    assert rsi.safe_calc("__import__('os').system('echo x')") is None
    assert rsi.has_repetition_loop("a b c d a b c d a b c d e f g h i j")

    tasks = rsi.generate_task_suite(seed=77, n_per_category=3)
    assert len(tasks) == 12
    for t in tasks:
        ok, score, reason = rsi.verify_response(t, t.gold_answer)
        assert ok and score >= 0.9, f"Gold answer failed verifier for {t.task_id}: {reason}"

    # 2. Plato's Key PCA-Procrustes recovery on synthetic rotated subspace + override_residual hook
    pk_spec = importlib.util.spec_from_file_location("platos_key", root / "scripts" / "platos_key_transplant.py")
    assert pk_spec is not None and pk_spec.loader is not None
    pk = importlib.util.module_from_spec(pk_spec)
    sys.modules["platos_key"] = pk
    pk_spec.loader.exec_module(pk)

    torch.manual_seed(15)
    # Create synthetic B = 1.5 * A @ R_true + shift in different ambient dims (d_A=48, d_B=32)
    z_latent = torch.randn(80, 16)
    W_a, _ = torch.linalg.qr(torch.randn(48, 16))
    W_b, _ = torch.linalg.qr(torch.randn(32, 16))
    A = z_latent @ W_a.T + 0.5
    B = 1.5 * (z_latent @ W_b.T) - 0.3

    align = pk.fit_pca_procrustes(A[:60], B[:60], k=16)
    B_hat = pk.translate_vector(A[60:], align)
    B_rand = pk.translate_vector(A[60:], align, random_control=True)
    err_aligned = (B_hat - B[60:]).norm() / B[60:].norm()
    err_random = (B_rand - B[60:]).norm() / B[60:].norm()
    assert err_aligned < 1e-4, f"PCA-Procrustes failed exact recovery: err={err_aligned}"
    assert err_random > 0.5

    # Verify InterventionSpec.override_residual alters logits cleanly
    cfg = get_preset_config("smoke")
    model = CinLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        base_logits = model(x)["logits"]
        new_vec = torch.ones(cfg.d_model) * 2.0
        mod_logits = model(x, intervention=InterventionSpec(override_residual={1: (-1, new_vec)}))["logits"]
    assert (base_logits[:, -1] - mod_logits[:, -1]).abs().max().item() > 1e-2

    # Verify closed-form Engram write runs cleanly and updates hashed rows
    class _DummyTok:
        def encode(self, s: str):
            return type("Enc", (), {"ids": [1, 2, 3, 4, 5]})()

    eng_layer = cfg.engram_layers[0]
    before_w = model.layers[eng_layer].engram.tables[0].weight.detach().clone()
    n_written = pk.write_translated_deltas_to_engram(
        model, _DummyTok(), [("teste", "ok", torch.ones(cfg.d_model))], eng_layer, torch.device("cpu")
    )
    after_w = model.layers[eng_layer].engram.tables[0].weight.detach()
    assert n_written == 1
    assert (after_w - before_w).abs().max().item() > 1e-5

    # Verify left-padded batched generate() matches unpadded B=1 generate()
    p_short = torch.tensor([[7, 11, 13, 17, 19]], dtype=torch.long)
    p_long = torch.tensor([[3, 5, 7, 11, 13, 17, 19, 23]], dtype=torch.long)
    p_batched = torch.tensor(
        [
            [0, 0, 0, 7, 11, 13, 17, 19],
            [3, 5, 7, 11, 13, 17, 19, 23],
        ],
        dtype=torch.long,
    )
    mask_batched = torch.tensor(
        [
            [False, False, False, True, True, True, True, True],
            [True, True, True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    with torch.no_grad():
        g_short = model.generate(p_short, max_new_tokens=4, temperature=0.0)[:, 5:]
        g_long = model.generate(p_long, max_new_tokens=4, temperature=0.0)[:, 8:]
        g_batch = model.generate(p_batched, max_new_tokens=4, temperature=0.0, attention_mask=mask_batched)[:, 8:]
    assert torch.equal(g_short[0], g_batch[0]), f"Left-padded row 0 mismatch: {g_short[0]} vs {g_batch[0]}"
    assert torch.equal(g_long[0], g_batch[1]), f"Unpadded row 1 mismatch: {g_long[0]} vs {g_batch[1]}"
    with torch.no_grad():
        g_short_r = model.generate(p_short, max_new_tokens=4, temperature=0.0, repetition_penalty=1.18)[:, 5:]
        g_batch_r = model.generate(
            p_batched, max_new_tokens=4, temperature=0.0, repetition_penalty=1.18, attention_mask=mask_batched
        )[:, 8:]
    assert torch.equal(g_short_r[0], g_batch_r[0]), "Left-padded repetition_penalty mismatch"

    # Verify sliding-window BPB scores 100% of long docs (exact N-1 tokens, zero truncation/double-count)
    bpb_spec = importlib.util.spec_from_file_location("benchmark_bpb", root / "scripts" / "benchmark_bpb.py")
    assert bpb_spec is not None and bpb_spec.loader is not None
    bpb = importlib.util.module_from_spec(bpb_spec)
    sys.modules["benchmark_bpb"] = bpb
    bpb_spec.loader.exec_module(bpb)

    long_ids = torch.randint(1, cfg.vocab_size, (45,)).tolist()
    short_ids = long_ids[:16]
    with torch.no_grad():
        logits_fn = lambda inp: model(inp)["logits"]
        nll_sw_short, n_tok_short = bpb.score_token_ids_sliding_window(
            short_ids, logits_fn, torch.device("cpu"), max_len=16, stride=8
        )
        x_s = torch.tensor([short_ids], dtype=torch.long)
        ref_logits = model(x_s)["logits"][:, :-1, :].float()
        ref_nll = torch.nn.functional.cross_entropy(
            ref_logits.reshape(-1, ref_logits.size(-1)), x_s[:, 1:].reshape(-1), reduction="sum"
        ).item()
        assert n_tok_short == len(short_ids) - 1
        assert abs(nll_sw_short - ref_nll) < 1e-4

        nll_sw_long, n_tok_long = bpb.score_token_ids_sliding_window(
            long_ids, logits_fn, torch.device("cpu"), max_len=16, stride=8
        )
        assert n_tok_long == len(long_ids) - 1, f"Expected {len(long_ids)-1} scored tokens, got {n_tok_long}"
        assert nll_sw_long > nll_sw_short > 0.0


def test_grouped_moe_cuda_parity_and_v7_steering_hooks() -> None:
    """Verify V7 residual steering/abliteration hooks and CUDA BF16 grouped_mm MoE parity."""
    torch.manual_seed(21)
    cfg = get_preset_config("smoke")
    model = CinLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        base_out = model(x, capture_telemetry=True)
        r_dir = torch.randn(cfg.d_model)
        r_hat = r_dir / r_dir.norm()
        abl_out = model(
            x,
            intervention=InterventionSpec(project_out_residual={1: r_hat}),
            capture_telemetry=True,
        )
        # Layer 1 post-residual must be orthogonal to r_hat
        dot_after = (abl_out["telemetry"]["layers"][1]["residual_post"].float() @ r_hat).abs().max().item()
        assert dot_after < 1e-4, f"Rank-1 abliteration failed orthogonality: {dot_after}"

        steer_out = model(x, intervention=InterventionSpec(add_residual={1: torch.ones(cfg.d_model) * 0.5}))
        assert (steer_out["logits"] - base_out["logits"]).abs().max().item() > 1e-2

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dev = torch.device("cuda")
        moe = SparseReLU2MoE(cfg, layer_idx=0).to(device=dev, dtype=torch.bfloat16).eval()
        xc = torch.randn(2, 17, cfg.d_model, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            y_grouped, tel_g = moe(xc, return_telemetry=True)
            # Force fallback path and compare bit/BF16 parity
            orig = moe._can_use_grouped_mm
            moe._can_use_grouped_mm = lambda _t: False  # type: ignore[method-assign]
            y_loop, tel_l = moe(xc, return_telemetry=True)
            moe._can_use_grouped_mm = orig  # type: ignore[method-assign]
        max_diff = (y_grouped - y_loop).float().abs().max().item()
        assert max_diff < 5e-2, f"CUDA grouped_mm vs loop mismatch: {max_diff}"
        assert tel_g is not None and tel_l is not None
        assert (tel_g["routed_relu2_zero_frac"] - tel_l["routed_relu2_zero_frac"]).abs().max().item() < 1e-3


def test_lora_broad_expert_selective_router_only_and_exact_merge() -> None:
    """Verify V2 (broad LoRA), V5 (expert_selective LoRA), V6 (router_only), and exact weight merge."""
    from cinlm.lora import LoRALinear, apply_cinlm_tuning_mode, merge_lora_inplace

    torch.manual_seed(33)
    cfg = get_preset_config("smoke")
    x = torch.randint(0, cfg.vocab_size, (2, 16))

    # 1. Broad LoRA: zero-init exact parity -> train step -> exact merge parity
    m_broad = CinLM(cfg).eval()
    with torch.no_grad():
        base_logits = m_broad(x)["logits"].clone()
    stats = apply_cinlm_tuning_mode(m_broad, "broad", rank=4, alpha=8.0, dropout=0.0)
    assert stats["trainable_params"] > 0 and stats["trainable_params"] < stats["total_params"]
    with torch.no_grad():
        init_logits = m_broad(x)["logits"]
    assert (base_logits - init_logits).abs().max().item() < 1e-5

    m_broad.train()
    opt = torch.optim.AdamW([p for p in m_broad.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = m_broad(x, labels=x)["loss"]
        loss.backward()
        opt.step()

    m_broad.eval()
    with torch.no_grad():
        pre_merge = m_broad(x)["logits"].clone()
    delta_fro = merge_lora_inplace(m_broad)
    assert delta_fro > 0.0
    assert not any(isinstance(mod, LoRALinear) for mod in m_broad.modules())
    with torch.no_grad():
        post_merge = m_broad(x)["logits"]
    assert (pre_merge - post_merge).abs().max().item() < 1e-4

    # 2. Expert-selective LoRA (V5)
    m_exp = CinLM(cfg)
    sel = {i: [0, 1] for i in range(cfg.n_layers)}
    s5 = apply_cinlm_tuning_mode(m_exp, "expert_selective", rank=4, alpha=8.0, dropout=0.0, selected_experts_by_layer=sel)
    assert s5["n_adapted_modules"] == cfg.n_layers * 2 * 2
    loss5 = m_exp(x, labels=x)["loss"]
    loss5.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m_exp.parameters() if p.requires_grad)

    # 3. Router-only tuning (V6)
    m_rtr = CinLM(cfg)
    s6 = apply_cinlm_tuning_mode(m_rtr, "router_only")
    assert s6["trainable_params"] == cfg.n_layers * cfg.d_model * cfg.n_routed_experts
    loss6 = m_rtr(x, labels=x)["loss"]
    loss6.backward()
    assert all(p.grad is not None for p in m_rtr.parameters() if p.requires_grad)

    # 4. YaRN context extension + global_attn_only LoRA + gradient_checkpointing
    cfg_8k = get_preset_config("smoke")
    cfg_8k.max_seq_len = 512
    cfg_8k.rope_theta = 500000.0
    cfg_8k.rope_scaling_factor = 4.0
    cfg_8k.rope_orig_max_seq_len = 128
    cfg_8k.__post_init__()
    m_8k = CinLM(cfg_8k)
    m_8k.gradient_checkpointing = True
    s_glob = apply_cinlm_tuning_mode(m_8k, "global_attn_only", rank=4, alpha=8.0, dropout=0.0)
    assert s_glob["trainable_params"] > 0
    x_long = torch.randint(0, cfg_8k.vocab_size, (1, 192))
    loss_8k = m_8k(x_long, labels=x_long)["loss"]
    assert torch.isfinite(loss_8k)
    loss_8k.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m_8k.parameters() if p.requires_grad)
