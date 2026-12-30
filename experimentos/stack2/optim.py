"""Stack 2 Optimizer: NorMuon (2D trunk) + AdamW OR AdEMAMix (Dual-Timescale Momentum) on sparse/non-Muon params.

Clean single-variable A/B design:
  - use_ademamix=False: NorMuon (Polar Express 5-step + row RMS + CWD) + AdamW (β1=0.9, β2=0.95)
  - use_ademamix=True:  NorMuon (identical!) + AdEMAMix (β1=0.9, β2=0.95, β3=0.999, α=5.0 warmup)
    on embeddings, Value Embeddings, Dual Coprime Bigram tables, CanonConv, Copy/Suffix head, & scalars.

Reference: Pagliardini et al., "The AdEMAMix Optimizer: Better, Faster, Older" (ICLR 2025).
"""
from __future__ import annotations

import math
import torch
from torch import nn

# Optimal 5-step Polar Express coefficients (Amsel et al., 2025)
POLAR_EXPRESS_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


@torch.no_grad()
def polar_express_orthogonalize(g: torch.Tensor) -> torch.Tensor:
    transposed = g.size(0) > g.size(1)
    x = g.bfloat16().T if transposed else g.bfloat16()
    x = x / (x.norm() * 1.02 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        xxt = x @ x.T
        x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    return x.T if transposed else x


class Stack2Optimizer:
    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.015,
        muon_wd: float = 0.01,
        muon_beta: float = 0.95,
        muon_beta2: float = 0.95,
        emb_lr: float = 0.006,
        head_lr: float = 0.003,
        scalar_lr: float = 0.01,
        use_ademamix: bool = False,
        ademamix_alpha: float = 5.0,
        ademamix_beta3: float = 0.999,
        ademamix_warmup_steps: int = 4000,
    ):
        self.muon_base_lr = muon_lr
        self.muon_wd = muon_wd
        self.muon_beta = muon_beta
        self.muon_beta2 = muon_beta2

        self.use_ademamix = use_ademamix
        self.ademamix_alpha = ademamix_alpha
        self.ademamix_beta3 = ademamix_beta3
        self.ademamix_warmup_steps = max(1, ademamix_warmup_steps)

        muon_params: list[torch.nn.Parameter] = []
        emb_params: list[torch.nn.Parameter] = []
        head_params: list[torch.nn.Parameter] = []
        scalar_params: list[torch.nn.Parameter] = []

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or p.data_ptr() in seen:
                continue
            seen.add(p.data_ptr())
            if (
                "embed_tokens" in name
                or "lm_head" in name
                or "ve_tables" in name
                or "bigram_emb" in name
            ):
                emb_params.append(p)
            elif p.ndim == 2 and p.size(0) >= 64 and p.size(1) >= 64 and "blocks." in name:
                muon_params.append(p)
            elif p.ndim >= 2:
                head_params.append(p)
            else:
                scalar_params.append(p)

        self.muon_params = muon_params
        self.muon_state: dict[int, dict[str, torch.Tensor]] = {}

        # Non-Muon groups (trained with AdamW if use_ademamix=False, else AdEMAMix!)
        self.non_muon_groups = [
            {"name": "emb", "params": emb_params, "base_lr": emb_lr, "wd": 0.0},
            {"name": "head", "params": head_params, "base_lr": head_lr, "wd": 0.01},
            {"name": "scalar", "params": scalar_params, "base_lr": scalar_lr, "wd": 0.0},
        ]
        self.adam_state: dict[int, dict[str, torch.Tensor]] = {}
        self.beta1 = 0.9
        self.beta2 = 0.95
        self.eps = 1e-8

    def zero_grad(self) -> None:
        for p in self.muon_params:
            p.grad = None
        for g in self.non_muon_groups:
            for p in g["params"]:
                p.grad = None

    def _ademamix_schedules(self, step: int) -> tuple[float, float]:
        """Smooth alpha and beta3 warmup from Pagliardini et al. (ICLR 2025)."""
        t = min(1.0, (step + 1) / self.ademamix_warmup_steps)
        alpha_t = t * self.ademamix_alpha
        # Log-linear interpolation for beta3 from beta1 -> beta3_target
        log_b1 = math.log(self.beta1)
        log_b3 = math.log(self.ademamix_beta3)
        beta3_t = math.exp((1.0 - t) * log_b1 + t * log_b3)
        return alpha_t, beta3_t

    @torch.no_grad()
    def step(self, lr_scale: float, step_idx: int) -> float:
        t_step = step_idx + 1
        muon_lr = self.muon_base_lr * lr_scale
        beta = min(self.muon_beta, 0.85 + 0.10 * min(1.0, t_step / 300.0))

        # 1. NorMuon on 2D trunk matrices (identical between Run A and Run B!)
        for idx, p in enumerate(self.muon_params):
            g = p.grad
            if g is None:
                continue
            st = self.muon_state.get(idx)
            if st is None:
                st = {
                    "m": torch.zeros_like(p, dtype=torch.bfloat16),
                    "v": torch.zeros(p.size(0), 1, device=p.device, dtype=torch.float32),
                }
                self.muon_state[idx] = st

            m = st["m"]
            m.lerp_(g.bfloat16(), 1.0 - beta)
            nesterov = g.bfloat16().lerp(m, beta)
            u = polar_express_orthogonalize(nesterov).float()

            row_sq = u.square().mean(dim=-1, keepdim=True)
            v = st["v"]
            v.lerp_(row_sq, 1.0 - self.muon_beta2)
            v_hat = v / (1.0 - self.muon_beta2**t_step)
            u = u / (v_hat.sqrt() + 1e-6)
            u = u * (u.numel() ** 0.5 / (u.norm() + 1e-6)) * 0.2

            aspect = max(1.0, p.size(0) / p.size(1)) ** 0.5
            upd = u * (muon_lr * aspect)

            if self.muon_wd > 0:
                mask = (upd * p.float() > 0).to(p.dtype)
                p.mul_(1.0 - muon_lr * self.muon_wd * mask)
            p.sub_(upd.to(p.dtype))

        # 2. AdamW OR AdEMAMix (Dual-Timescale Momentum) on embeddings, VE, dual bigrams, heads, scalars
        bc1 = 1.0 - self.beta1**t_step
        bc2 = 1.0 - self.beta2**t_step
        alpha_t, beta3_t = self._ademamix_schedules(step_idx) if self.use_ademamix else (0.0, 0.0)

        pid = 0
        for grp in self.non_muon_groups:
            lr = grp["base_lr"] * lr_scale
            wd = grp["wd"]
            for p in grp["params"]:
                pid += 1
                g = p.grad
                if g is None:
                    continue
                gf = g.float()
                st = self.adam_state.get(pid)
                if st is None:
                    st = {
                        "m1": torch.zeros_like(p, dtype=torch.float32),
                        "v": torch.zeros_like(p, dtype=torch.float32),
                    }
                    if self.use_ademamix:
                        st["m2"] = torch.zeros_like(p, dtype=torch.float32)
                    self.adam_state[pid] = st

                m1 = st["m1"]
                v = st["v"]
                m1.mul_(self.beta1).add_(gf, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(gf, gf, value=1.0 - self.beta2)

                m_hat = m1 / bc1
                if self.use_ademamix:
                    m2 = st["m2"]
                    m2.mul_(beta3_t).add_(gf, alpha=1.0 - beta3_t)
                    num = m_hat + alpha_t * m2
                else:
                    num = m_hat

                denom = (v / bc2).sqrt().add_(self.eps)
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_((-lr * (num / denom)).to(p.dtype))

        return muon_lr

    def state_dict(self) -> dict:
        return {
            "muon": {k: {sk: sv.cpu() for sk, sv in v.items()} for k, v in self.muon_state.items()},
            "adam": {k: {sk: sv.cpu() for sk, sv in v.items()} for k, v in self.adam_state.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.muon_state = {
            int(k): {sk: sv.to(self.muon_params[int(k)].device) for sk, sv in v.items()}
            for k, v in state["muon"].items()
        }
        all_non = [p for g in self.non_muon_groups for p in g["params"]]
        self.adam_state = {
            int(k): {sk: sv.to(all_non[int(k) - 1].device) for sk, sv in v.items()}
            for k, v in state["adam"].items()
        }
