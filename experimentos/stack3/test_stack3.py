#!/usr/bin/env python3
"""Unit tests & CUDA grouped_mm / torch.compile smoke test for all 4 Stack 3 MoE variants:
  1. stack3-moe-base
  2. stack3-moe-mhc (4-stream Birkhoff Hyper-Connections)
  3. stack3-moe-dualmom (AdEMAMix + Dual-Timescale NorMuon on 32 sparse experts)
  4. stack3-moe-mtp (DeepSeek-V3 Sequential MTP t+2)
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
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modeling_stack3 import Stack3Config, Stack3ForCausalLM, count_total_and_active_params
from optim import Stack3Optimizer


def main() -> None:
    torch.manual_seed(42)
    # 1. Exact full-scale parameter & iso-FLOP budget verification for all 4 configs
    for name, kw in [
        ("stack3-moe-base", dict(use_mhc=False, use_mtp=False)),
        ("stack3-moe-mhc", dict(use_mhc=True, use_mtp=False)),
        ("stack3-moe-mtp", dict(use_mhc=False, use_mtp=True)),
    ]:
        m = Stack3ForCausalLM(Stack3Config(**kw))
        tot, act, mtp_p = count_total_and_active_params(m)
        eff = act + (0.75 * mtp_p if kw["use_mtp"] else 0.0)
        max_tok = int((3.0e17 * 0.98) // (6.0 * eff))
        tok = min(1_000_000_000, (max_tok // 1_000_000) * 1_000_000)
        fl = 6.0 * eff * tok
        rep = max(0, tok // 1000 - 500_000)
        print(f"[budget:{name}] total={tot:,} active={act:,} mtp_extra={mtp_p:,} D={tok/1e6:.0f}M ({tok/500e6:.2f} ep, rep={rep:,}) flops={fl:.4e} ({fl/3e17*100:.2f}%)")
        assert fl < 3.0e17
        assert tok - 1000 * rep <= 500_000_000
        del m

    # 2. Exact leak, normalization, HF reload, & optimizer tests for all variants
    for label, use_mhc, use_dualmom, use_mtp in [
        ("base", False, False, False),
        ("mhc", True, False, False),
        ("dualmom", False, True, False),
        ("mtp", False, False, True),
    ]:
        cfg = Stack3Config(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
            expert_intermediate_size=128,
            shared_intermediate_size=128,
            max_position_embeddings=64,
            value_embed_dim=16,
            value_embed_pairs=2,
            bigram_p1=251,
            bigram_p2=241,
            bigram_embed_dim=16,
            copy_dim=32,
            use_mhc=use_mhc,
            use_mtp=use_mtp,
        )
        m = Stack3ForCausalLM(cfg).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.abs().max() == 0:
                    p.normal_(0, 0.04)

        x1 = torch.randint(2, 200, (2, 32))
        x1[:, 0] = 1
        x1[:, 16] = 1
        x1[:, 20:23] = x1[:, 17:20]
        x2 = x1.clone()
        x2[:, 1:16] = torch.randint(2, 200, (2, 15))
        x3 = x1.clone()
        x3[:, 24:] = torch.randint(2, 200, (2, 8))

        with torch.no_grad():
            o1 = m(x1).logits
            o2 = m(x2).logits
            o3 = m(x3).logits

        prob_err = (o1.exp().sum(-1) - 1.0).abs().max().item()
        doc_leak = (o1[:, 16:] - o2[:, 16:]).abs().max().item()
        causal_leak = (o1[:, :24] - o3[:, :24]).abs().max().item()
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

        # Optimizer + backward test (including MTP loss when use_mtp=True)
        mt = Stack3ForCausalLM(cfg).train()
        opt = Stack3Optimizer(mt, use_dualmom=use_dualmom, warmup_steps=5)
        for s in range(3):
            opt.zero_grad()
            lp, aux, cnts, mtp_l = mt.forward_train(x1[:, :-1], x1[:, 1:] if use_mtp else None)
            loss = F.nll_loss(lp.reshape(-1, cfg.vocab_size), x1[:, 1:].reshape(-1)) + 0.005 * aux
            if mtp_l is not None:
                loss = loss + 0.25 * F.cross_entropy(mtp_l.reshape(-1, cfg.vocab_size), x1[:, 2:].reshape(-1))
            loss.backward()
            opt.step(1.0, s)
        assert torch.isfinite(loss)
        print(f"[test:{label}] prob_err={prob_err:.1e} doc_leak={doc_leak:.1e} causal_leak={causal_leak:.1e} reload={r_diff:.1e} loss={loss.item():.4f} OK")

    # 3. If CUDA is available, benchmark real full-scale BF16 grouped_mm + torch.compile speed & VRAM for ALL variants!
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[bench:cuda] Testing full-scale BF16 grouped_mm on {torch.cuda.get_device_name(0)} (grouped_mm={hasattr(F, 'grouped_mm')}, torch={torch.__version__})...", flush=True)
        for vname, kw, dm, est_tok, mb, per_blk in [
            ("base+dualmom(mb32,b64)", dict(use_mhc=False, use_mtp=False), True, 1.000e9, 32, False),
            ("mtp(mb16,b64)", dict(use_mhc=False, use_mtp=True), False, 0.851e9, 16, True),
            ("mhc(mb16,b64)", dict(use_mhc=True, use_mtp=False), False, 0.979e9, 16, True),
        ]:
            torch._dynamo.reset()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m_gpu = Stack3ForCausalLM(Stack3Config(**kw)).to(device)
            opt_gpu = Stack3Optimizer(m_gpu, use_dualmom=dm)
            if per_blk:
                for blk in m_gpu.blocks:
                    blk.compile()
                if m_gpu.mtp_head is not None:
                    m_gpu.mtp_head.compile()
                m_gpu._three_branch_log_probs = torch.compile(m_gpu._three_branch_log_probs)
                fn = m_gpu.forward_train
            else:
                fn = torch.compile(m_gpu.forward_train)
            xb = torch.randint(2, 16000, (mb, 1000), device=device)
            yb = torch.randint(2, 16000, (mb, 1000), device=device)
            accum = 64 // mb
            for step in range(5):
                if step == 2:
                    torch.cuda.synchronize()
                    t0 = time.time()
                opt_gpu.zero_grad()
                for _ in range(accum):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lp, aux, _, mtp_l = fn(xb, yb if kw["use_mtp"] else None)
                        loss = F.nll_loss(lp.float().reshape(-1, 16384), yb.reshape(-1)) + 0.005 * aux
                        if mtp_l is not None:
                            loss = loss + 0.25 * F.cross_entropy(mtp_l.reshape(-1, 16384), yb[:, 1:].reshape(-1))
                    (loss / accum).backward()
                opt_gpu.step(1.0, step)
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = (3 * 64 * 1000) / dt
            vram = torch.cuda.max_memory_allocated() / 2**30
            print(f"[bench:cuda:{vname}] {tps:,.0f} tok/s | VRAM={vram:.2f} GiB | est run time={est_tok/tps/60:.1f} min", flush=True)
            del m_gpu, opt_gpu, fn
            torch.cuda.empty_cache()

    print("[test] ALL STACK 3 CHECKS PASSED!")


if __name__ == "__main__":
    main()
