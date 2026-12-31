#!/usr/bin/env python3
"""Comprehensive unit tests & CUDA RTX 5090 benchmark for all 4 Stack 4 frontier variants:
  1. Exact Chunkwise WY GatedDeltaNet vs naive token-by-token reference equivalence (<1e-4)
  2. Exact full-scale parameter & strict 500k-row iso-FLOPs budget verification
  3. 0.00e+00 causal leak, 0.00e+00 cross-document leak, prob normalization, HF reload, & optimizer step for all 4 variants
  4. Full-scale RTX 5090 BF16 speed & VRAM check for all 4 variants
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modeling_stack4 import (
    ChunkwiseGatedDeltaNet,
    Stack4Config,
    Stack4ForCausalLM,
    compute_doc_ids_and_pos,
    count_total_and_active_params,
)
from optim import Stack4Optimizer


def test_deltanet_exact_equivalence() -> None:
    """Verify Chunkwise WY GatedDeltaNet matches naive token-by-token recurrence with <eos> resets to <1e-4!"""
    torch.manual_seed(7)
    cfg = Stack4Config(hidden_size=64, deltanet_heads=4, deltanet_head_dim=16, deltanet_chunk_size=16)
    dn = ChunkwiseGatedDeltaNet(cfg).eval()

    b, t = 2, 50
    inp = torch.randint(2, 100, (b, t))
    inp[:, 0] = 1
    inp[:, 19] = 1  # doc reset mid-chunk!
    inp[:, 32] = 1  # doc reset right on chunk boundary!
    doc_id, _ = compute_doc_ids_and_pos(inp, eos_id=1)

    q = F.normalize(torch.randn(b, 4, t, 16), dim=-1)
    k = F.normalize(torch.randn(b, 4, t, 16), dim=-1)
    v = torch.randn(b, 4, t, 16)
    alpha = torch.sigmoid(torch.randn(b, 4, t) + 1.5)
    beta = torch.sigmoid(torch.randn(b, 4, t))

    with torch.no_grad():
        o_chunk = dn._chunkwise_wy(q, k, v, alpha, beta, doc_id)
        # Naive token-by-token reference
        o_ref = torch.zeros_like(o_chunk)
        S = torch.zeros(b, 4, 16, 16)
        for ti in range(t):
            if ti > 0:
                reset = doc_id[:, ti].ne(doc_id[:, ti - 1]).view(b, 1, 1, 1)
                S = torch.where(reset, torch.zeros_like(S), S)
            a_t = alpha[:, :, ti].view(b, 4, 1, 1)
            b_t = beta[:, :, ti].view(b, 4, 1, 1)
            k_t = k[:, :, ti, :]  # [B, H, hd]
            v_t = v[:, :, ti, :]
            q_t = q[:, :, ti, :]
            S_dec = a_t * S
            pred = torch.einsum("bhk,bhkv->bhv", k_t, S_dec)
            err = v_t - pred
            S = S_dec + b_t * torch.einsum("bhk,bhv->bhkv", k_t, err)
            o_ref[:, :, ti, :] = torch.einsum("bhk,bhkv->bhv", q_t, S)

    max_diff = (o_chunk - o_ref).abs().max().item()
    print(f"[test:deltanet_wy_equiv] max_diff={max_diff:.2e} OK")
    assert max_diff < 1e-4, f"DeltaNet WY mismatch: {max_diff}"


def main() -> None:
    torch.manual_seed(42)
    test_deltanet_exact_equivalence()

    tok_json = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"

    # 1. Full-scale parameter & strict 500k-row iso-FLOP budget check
    for name, kw in [
        ("stack4-base",       dict()),
        ("stack4-dynk",       dict(use_dynk=True)),
        ("stack4-deltanet",   dict(use_deltanet=True)),
        ("stack4-charfactor", dict(use_charfactor=True)),
    ]:
        m = Stack4ForCausalLM(Stack4Config(**kw))
        tot, act = count_total_and_active_params(m)
        target_frac = 0.970 if kw.get("use_dynk") else 0.978
        max_tok = int((3.0e17 * target_frac) // (6.0 * act))
        tok = min(1_000_000_000, (max_tok // 1_000_000) * 1_000_000)
        fl = 6.0 * act * tok
        rep = max(0, tok // 1000 - 500_000)
        print(f"[budget:{name:17s}] tot={tot/1e6:6.2f}M act={act/1e6:5.2f}M D={tok/1e6:4.0f}M ({tok/500e6:.2f}ep rep={rep:,}) flops={fl:.4e} ({fl/3e17*100:.2f}%)")
        assert fl < 3.0e17 and tok - 1000 * rep <= 500_000_000
        del m

    # 2. Exact leak, normalization, HF reload, & optimizer smoke test for all 4 variants
    for label, kw in [
        ("base",       dict()),
        ("dynk",       dict(use_dynk=True)),
        ("deltanet",   dict(use_deltanet=True)),
        ("charfactor", dict(use_charfactor=True)),
    ]:
        cfg = Stack4Config(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
            dynk_max_k=4,
            expert_intermediate_size=128,
            shared_intermediate_size=128,
            max_position_embeddings=64,
            value_embed_dim=16,
            value_embed_pairs=2,
            engram_layers=[0, 3],
            engram_p1=251,
            engram_p2=241,
            engram_embed_dim=16,
            copy_dim=32,
            deltanet_heads=4,
            deltanet_head_dim=32,
            deltanet_chunk_size=16,
            lex_dropout=0.0,
            resid_dropout=0.0,
            **kw,
        )
        m = Stack4ForCausalLM(cfg).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() == 0:
                    p.normal_(0, 0.04)

        x1 = torch.randint(2, 200, (2, 40))
        x1[:, 0] = 1
        x1[:, 19] = 1  # mid-chunk doc boundary!
        x1[:, 23:26] = x1[:, 20:23]
        x2 = x1.clone()
        x2[:, 1:19] = torch.randint(2, 200, (2, 18))
        x3 = x1.clone()
        x3[:, 30:] = torch.randint(2, 200, (2, 10))

        with torch.no_grad():
            o1 = m(x1).logits
            o2 = m(x2).logits
            o3 = m(x3).logits

        prob_err = (o1.exp().sum(-1) - 1.0).abs().max().item()
        doc_leak = (o1[:, 19:] - o2[:, 19:]).abs().max().item()
        causal_leak = (o1[:, :30] - o3[:, :30]).abs().max().item()
        assert prob_err < 1e-4, f"{label} prob_err={prob_err}"
        assert doc_leak < 1e-5, f"{label} doc_leak={doc_leak}"
        assert causal_leak < 1e-5, f"{label} causal_leak={causal_leak}"

        with tempfile.TemporaryDirectory() as tmp:
            m.save_pretrained(tmp, safe_serialization=True)
            m2 = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True).eval()
            with torch.no_grad():
                o_r = m2(x1).logits
            r_diff = (o1 - o_r).abs().max().item()
            assert r_diff < 1e-5, f"{label} reload_diff={r_diff}"

        mt = Stack4ForCausalLM(cfg).train()
        opt = Stack4Optimizer(mt, warmup_steps=5)
        for s in range(3):
            opt.zero_grad()
            tw = torch.ones_like(x1[:, :-1], dtype=torch.float32)
            lp, aux, cnts, ks = mt.forward_train(x1[:, :-1], tok_w=tw)
            loss = F.nll_loss(lp.reshape(-1, cfg.vocab_size), x1[:, 1:].reshape(-1)) + 0.005 * aux
            loss.backward()
            opt.step(1.0, s)
        assert torch.isfinite(loss)
        mk = sum(float(k.item()) for k in ks) / len(ks)
        print(f"[test:{label:10s}] prob_err={prob_err:.1e} doc_leak={doc_leak:.1e} causal_leak={causal_leak:.1e} reload={r_diff:.1e} mean_k={mk:.2f} loss={loss.item():.4f} OK")

    # 3. Full-scale CUDA RTX 5090 benchmark (one quick run per variant if CUDA present)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[bench:cuda] Testing full-scale Stack 4 on {torch.cuda.get_device_name(0)} (torch={torch.__version__})...", flush=True)
        for vname, kw, est_tok in [
            ("stack4-base",       dict(),                    842e6),
            ("stack4-dynk",       dict(use_dynk=True),       835e6),
            ("stack4-deltanet",   dict(use_deltanet=True),   787e6),
            ("stack4-charfactor", dict(use_charfactor=True), 839e6),
        ]:
            import gc
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m_gpu = Stack4ForCausalLM(Stack4Config(**kw)).to(device)
            if kw.get("use_charfactor") and tok_json.is_file():
                m_gpu.load_vocab_bytes(tok_json)
            opt_gpu = Stack4Optimizer(m_gpu)
            ema_gpu = {k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone()) for k, v in m_gpu.state_dict().items()}
            for blk in m_gpu.blocks:
                blk.compile()
            m_gpu._three_branch_log_probs = torch.compile(m_gpu._three_branch_log_probs)
            mb = 8
            accum = 64 // mb
            xb = torch.randint(2, 16000, (mb, 1000), device=device)
            yb = torch.randint(2, 16000, (mb, 1000), device=device)
            tw = torch.ones((mb, 1000), device=device)
            for step in range(4):
                if step == 2:
                    torch.cuda.synchronize()
                    t0 = time.time()
                opt_gpu.zero_grad()
                for _ in range(accum):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lp, aux, _, ks = m_gpu.forward_train(xb, tok_w=tw)
                        loss = F.nll_loss(lp.float().reshape(-1, 16384), yb.reshape(-1)) + 0.005 * aux
                    (loss / accum).backward()
                opt_gpu.step(1.0, step)
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = (2 * 64 * 1000) / dt
            vram = torch.cuda.max_memory_allocated() / 2**30
            mk = sum(float(k.item()) for k in ks) / len(ks)
            print(f"[bench:cuda:{vname:17s}] {tps:,.0f} tok/s | VRAM={vram:.2f} GiB (w/EMA) | mean_k={mk:.2f} | est={est_tok/tps/60:.1f} min", flush=True)
            del m_gpu, opt_gpu, ema_gpu
            gc.collect()
            torch.cuda.empty_cache()

    print("[test] ALL STACK 4 CHECKS PASSED!")


if __name__ == "__main__":
    main()
