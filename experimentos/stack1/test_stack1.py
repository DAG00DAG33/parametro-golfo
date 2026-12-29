#!/usr/bin/env python3
"""Quick self-test for Stack 1 (core & bigram-hash): params, FLOPs, grad step, <eos> isolation, HF reload."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(ROOT / "evals/bpb_heldout/tools"))

from evaluar_ejecucion import cargar_firma_tokenizador, validar_checkpoint
from modeling_stack1 import Stack1Config, Stack1ForCausalLM, count_params
from optim import Stack1Optimizer


def test_variant(bigram_hash: bool) -> None:
    mlp = 2656 if bigram_hash else 2880
    cfg = Stack1Config(
        intermediate_size=mlp,
        bigram_hash_size=65536 if bigram_hash else 0,
        bigram_embed_dim=64 if bigram_hash else 0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Stack1ForCausalLM(cfg).to(device)
    n = count_params(model)
    flops_full = 6 * n * 500_000_000
    label = "stack1-bigram" if bigram_hash else "stack1-core"
    print(f"[test:{label}] params={n:,}  full_500M_6ND={flops_full:.4e} ({100*flops_full/3e17:.2f}% of budget)")
    assert flops_full <= 3.0e17, f"{label} exceeds 3e17 FLOPs!"

    # Test forward/backward + NorMuon step
    opt = Stack1Optimizer(model)
    x = torch.randint(2, 16384, (2, 32), device=device)
    x[0, 15] = 1  # <eos> boundary mid-sequence
    out = model(x, labels=x)
    assert torch.isfinite(out.loss), "Non-finite loss"
    out.loss.backward()
    opt.step(lr_scale=1.0, step_idx=0)
    opt.zero_grad()

    # Test <eos> isolation: mutating tokens BEFORE <eos> must not affect logits AFTER <eos>
    model.eval()
    with torch.no_grad():
        x2 = x.clone()
        x2[0, :15] = 42  # completely different previous document
        l1 = model(x).logits[0, 15:]
        l2 = model(x2).logits[0, 15:]
        max_diff = (l1 - l2).abs().max().item()
        print(f"[test:{label}] cross-doc <eos> leak max_diff={max_diff:.2e}")
        assert max_diff < 1e-4, f"Cross-document leak detected: {max_diff}"

    # Test HF save_pretrained + official validar_checkpoint + AutoModel reload
    tok_path = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )
    firma = cargar_firma_tokenizador()
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ck_100"
        model.save_pretrained(ck, safe_serialization=True)
        tok.save_pretrained(ck)
        validar_checkpoint(ck, firma)
        reloaded = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True).to(device).eval()
        with torch.no_grad():
            l_orig = model(x).logits
            l_re = reloaded(x).logits
            rdiff = (l_orig - l_re).abs().max().item()
            print(f"[test:{label}] HF reload max_diff={rdiff:.2e}")
            assert rdiff < 1e-4, f"Reload mismatch: {rdiff}"


if __name__ == "__main__":
    test_variant(False)
    test_variant(True)
    print("[test] ALL STACK 1 CHECKS PASSED!")
