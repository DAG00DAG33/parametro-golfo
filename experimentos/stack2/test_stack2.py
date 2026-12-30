#!/usr/bin/env python3
"""Unit tests for Stack 2: param budget, zero cross-doc <eos> leak, zero future leak,
exact probability normalization, HF AutoModel reload, and AdamW vs AdEMAMix steps."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modeling_stack2 import Stack2Config, Stack2ForCausalLM, count_params
from optim import Stack2Optimizer


def main() -> None:
    torch.manual_seed(42)
    # 1. Exact full-scale param & FLOPs budget check
    full_cfg = Stack2Config()
    full_m = Stack2ForCausalLM(full_cfg)
    n = count_params(full_m)
    flops = 6 * n * 500_000_000
    print(f"[test:stack2] full params={n:,}  500M_6ND={flops:.4e} ({flops/3e17*100:.2f}% of budget)")
    assert flops < 3.0e17, f"Exceeded 3e17 budget: {flops}"
    del full_m

    # 2. Small model for fast deterministic leak + reload + optimizer tests
    cfg = Stack2Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        max_position_embeddings=64,
        value_embed_dim=16,
        value_embed_pairs=2,
        bigram_p1=251,
        bigram_p2=241,
        bigram_embed_dim=16,
        copy_dim=32,
    )
    m = Stack2ForCausalLM(cfg).eval()
    # Non-zero init on output projections & bigram tables so any leak would show up loudly!
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)

    # Sequence with repeated tokens + <eos>=1 boundary at index 16
    x1 = torch.randint(2, 200, (2, 32))
    x1[:, 0] = 1
    x1[:, 16] = 1
    # Repeat a 3-gram inside doc 2 so suffix & copy branches fire strongly
    x1[:, 20:23] = x1[:, 17:20]
    x2 = x1.clone()
    x2[:, 1:16] = torch.randint(2, 200, (2, 15))  # completely different doc 1!

    with torch.no_grad():
        out1 = m(x1).logits
        out2 = m(x2).logits

    # Probability normalization check: exp(log_probs).sum(-1) == 1.0
    prob_sum_err = (out1.exp().sum(dim=-1) - 1.0).abs().max().item()
    print(f"[test:stack2] prob_sum max_err={prob_sum_err:.2e}")
    assert prob_sum_err < 1e-4, f"Probabilities don't sum to 1: {prob_sum_err}"

    # Cross-document <eos> leak check: doc 2 (pos 16..31) MUST be identical!
    doc_leak = (out1[:, 16:] - out2[:, 16:]).abs().max().item()
    print(f"[test:stack2] cross-doc <eos> leak max_diff={doc_leak:.2e}")
    assert doc_leak < 1e-5, f"Cross-document leak detected: {doc_leak}"

    # Strict causal future leak check: changing token at pos 24 MUST NOT affect logits at pos 0..23!
    x3 = x1.clone()
    x3[:, 24:] = torch.randint(2, 200, (2, 8))
    with torch.no_grad():
        out3 = m(x3).logits
    causal_leak = (out1[:, :24] - out3[:, :24]).abs().max().item()
    print(f"[test:stack2] causal future leak max_diff={causal_leak:.2e}")
    assert causal_leak < 1e-5, f"Causal future leak detected: {causal_leak}"

    # HF save_pretrained -> AutoModelForCausalLM.from_pretrained reload check
    with tempfile.TemporaryDirectory() as tmp:
        m.save_pretrained(tmp, safe_serialization=True)
        m2 = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True).eval()
        with torch.no_grad():
            out_r = m2(x1).logits
        reload_diff = (out1 - out_r).abs().max().item()
        print(f"[test:stack2] HF reload max_diff={reload_diff:.2e}")
        assert reload_diff < 1e-5, f"HF reload mismatch: {reload_diff}"

    # Optimizer smoke test: both AdamW (base) and AdEMAMix (dual-timescale)
    for use_ade in (False, True):
        mt = Stack2ForCausalLM(cfg).train()
        opt = Stack2Optimizer(mt, use_ademamix=use_ade, ademamix_warmup_steps=10)
        for s in range(3):
            opt.zero_grad()
            lp = mt(x1[:, :-1]).logits
            loss = F.nll_loss(lp.reshape(-1, cfg.vocab_size), x1[:, 1:].reshape(-1))
            loss.backward()
            opt.step(1.0, s)
        assert torch.isfinite(loss), f"Non-finite loss for use_ademamix={use_ade}"
        print(f"[test:stack2] optimizer use_ademamix={use_ade} 3 steps OK (loss={loss.item():.4f})")

    print("[test] ALL STACK 2 CHECKS PASSED!")


if __name__ == "__main__":
    main()
