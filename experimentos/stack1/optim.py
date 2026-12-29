"""NorMuon (Polar Express + row-wise variance norm + Cautious Weight Decay) + AdamW.

2D hidden trunk matrices (Q, K, V split separately, O, MLP up/down, VE/Bigram projections)
are optimized with NorMuon. Embeddings, Bigram hash table, and 1D/scalar parameters use AdamW.
"""
from __future__ import annotations

import torch

# Polar Express 5-step polynomial coefficients (quintic Newton-Schulz refinement, modded-nanogpt)
POLAR_EXPRESS_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


@torch.no_grad()
def polar_express_ortho(g: torch.Tensor) -> torch.Tensor:
    """Orthogonalize a batch of 2D matrices [K, M, N] using 5 Polar Express iterations."""
    transposed = g.size(-2) > g.size(-1)
    x = g.mT if transposed else g
    x = x.bfloat16() if x.is_cuda else x.float()
    # Normalize spectral norm upper bound (Frobenius norm) with safety factor 1.02
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return (x.mT if transposed else x).float()


class Stack1Optimizer:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        muon_lr: float = 0.015,
        muon_wd: float = 0.04,
        emb_lr: float = 0.006,
        bigram_lr: float = 0.006,
        scalar_lr: float = 0.008,
        adam_wd: float = 0.01,
        batch_blocks: int = 32,
    ):
        self.muon_lr_peak = muon_lr
        self.muon_wd = muon_wd

        # Group 2D trunk matrices by exact shape for batched Polar Express orthogonalization
        self.muon_groups: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_embedding = ("embed_tokens" in name) or ("lm_head" in name) or ("ve_tables" in name) or ("bigram_emb" in name)
            is_tiny_gate = ("gate" in name) or (p.ndim != 2) or (min(p.shape) < 32)
            if p.ndim == 2 and not is_embedding and not is_tiny_gate:
                self.muon_groups.setdefault((p.size(0), p.size(1)), []).append(p)
            else:
                if "bigram_emb" in name:
                    lr, wd = bigram_lr, 0.02
                elif is_embedding:
                    lr, wd = emb_lr, adam_wd
                else:
                    lr, wd = scalar_lr, 0.0
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2 = 0.95 ** max(0.25, min(1.0, batch_blocks / 128.0))
        is_cuda = next(model.parameters()).is_cuda
        adam_param_groups = [
            {"params": ps, "lr": lr, "peak_lr": lr, "weight_decay": wd}
            for (lr, wd), ps in adam_buckets.items()
        ]
        self.adam = torch.optim.AdamW(adam_param_groups, betas=(0.9, beta2), eps=1e-8, fused=is_cuda)

        # Momentum & NorMuon row-variance buffers per shape group
        self.muon_shapes = sorted(self.muon_groups.keys())
        self.muon_params = [self.muon_groups[s] for s in self.muon_shapes]
        self.mom_bufs = [ps[0].new_zeros((len(ps), s[0], s[1]), dtype=torch.float32) for s, ps in zip(self.muon_shapes, self.muon_params)]
        self.var_bufs = [ps[0].new_ones((len(ps), s[0], 1), dtype=torch.float32) for s, ps in zip(self.muon_shapes, self.muon_params)]

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        for ps in self.muon_params:
            for p in ps:
                p.grad = None

    def state_dict(self) -> dict:
        return {
            "adam": self.adam.state_dict(),
            "mom_bufs": [b.cpu() for b in self.mom_bufs],
            "var_bufs": [b.cpu() for b in self.var_bufs],
        }

    def load_state_dict(self, state: dict) -> None:
        self.adam.load_state_dict(state["adam"])
        for dst, src in zip(self.mom_bufs, state["mom_bufs"], strict=True):
            dst.copy_(src.to(dst.device))
        for dst, src in zip(self.var_bufs, state["var_bufs"], strict=True):
            dst.copy_(src.to(dst.device))

    @torch.no_grad()
    def step(self, lr_scale: float, step_idx: int) -> float:
        # 1. AdamW step (embeddings, bigram hash, scalars/gates)
        for g in self.adam.param_groups:
            g["lr"] = g["peak_lr"] * lr_scale
        self.adam.step()

        # 2. NorMuon step (momentum warmup 0.85 -> 0.95 over first 300 steps)
        beta = min(0.95, 0.85 + 0.10 * (step_idx / 300.0))
        beta_v = 0.95
        lr = self.muon_lr_peak * lr_scale

        for (m, n), ps, mbuf, vbuf in zip(self.muon_shapes, self.muon_params, self.mom_bufs, self.var_bufs):
            grads = torch.stack([p.grad.float() for p in ps], dim=0)
            mbuf.lerp_(grads, 1.0 - beta)
            nesterov = grads.lerp(mbuf, beta)

            u = polar_express_ortho(nesterov)

            # NorMuon row-wise RMS normalization (stabilizes & equalizes output-neuron step sizes)
            row_mean_sq = (u * u).mean(dim=-1, keepdim=True)
            vbuf.lerp_(row_mean_sq, 1.0 - beta_v)
            u_norm = u / (vbuf.sqrt() + 1e-6)
            # Match original Frobenius norm of orthogonalized update
            orig_norm = u.norm(dim=(-2, -1), keepdim=True)
            new_norm = u_norm.norm(dim=(-2, -1), keepdim=True)
            u = u_norm * (orig_norm / (new_norm + 1e-6))

            # Aspect-ratio scaling
            scale = lr * (max(1.0, m / n) ** 0.5)
            for p, upd in zip(ps, u.unbind(dim=0)):
                # Cautious Weight Decay: only decay when update and weight share sign
                if self.muon_wd > 0:
                    mask = (upd * p.float() >= 0).to(p.dtype)
                    p.add_(p * mask, alpha=-lr * self.muon_wd)
                p.add_(upd.to(p.dtype), alpha=-scale)

        return lr
