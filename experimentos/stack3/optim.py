"""Stack 3 Optimizer: Compiled Batched NorMuon (2D dense trunk + 3D MoE experts) + Foreach AdamW / Dual-Timescale Momentum.

Clean single-variable ablation (--use-dualmom):
  - use_dualmom=False:
      * 2D dense trunk + 3D MoE routed experts -> standard NorMuon (Polar Express 5-step + row RMS + CWD)
      * Sparse tables/routers/copy/mHC/scalars -> standard AdamW (β1=0.9, β2=0.95)
  - use_dualmom=True:
      * 2D dense trunk (Attention + Shared expert) -> standard NorMuon (identical!)
      * 3D sparsely-routed MoE experts (only activated ~6.25% per token!) -> Dual-Timescale NorMuon
        (m_fast β=0.95 + α_moe * m_slow β_slow=0.995 before batched Polar Express orthogonalization!)
      * Sparse tables/routers/copy/mHC/scalars -> AdEMAMix (β1=0.9, β3=0.999, α=5.0 warmup)
"""
from __future__ import annotations

import math
import torch
from torch import nn

POLAR_EXPRESS_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _polar_express_tall_or_wide(g: torch.Tensor, transpose: bool) -> torch.Tensor:
    """5-step Polar Express orthogonalization for 2D [M, N] or 3D [E, M, N] tensors."""
    x = g.bfloat16().transpose(-2, -1) if transpose else g.bfloat16()
    norm = x.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    x = x / (norm * 1.02 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        xxt = x @ x.transpose(-2, -1)
        x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    return x.transpose(-2, -1) if transpose else x


def _normuon_core(
    p: torch.Tensor,
    g: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    hp: torch.Tensor,  # [lr, wd, beta, beta2, bc2_inv, scale_lr_aspect]
    transpose: bool,
) -> None:
    lr, wd, beta, beta2, bc2_inv, lr_aspect = hp[0], hp[1], hp[2], hp[3], hp[4], hp[5]
    gb = g.bfloat16()
    m.lerp_(gb, (1.0 - beta).to(torch.bfloat16))
    nesterov = gb.lerp(m, beta.to(torch.bfloat16))
    u = _polar_express_tall_or_wide(nesterov, transpose).float()

    row_sq = u.square().mean(dim=-1, keepdim=True)
    v.lerp_(row_sq, 1.0 - beta2)
    u = u / ((v * bc2_inv).sqrt() + 1e-6)

    mat_numel = p.size(-2) * p.size(-1)
    mat_norm = u.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    u = u * ((mat_numel**0.5) / (mat_norm + 1e-6)) * 0.2

    upd = u * lr_aspect
    mask = (upd * p.float() > 0).to(p.dtype)
    p.mul_(1.0 - (lr * wd).to(p.dtype) * mask)
    p.sub_(upd.to(p.dtype))


def _normuon_dual_core(
    p: torch.Tensor,
    g: torch.Tensor,
    m: torch.Tensor,
    m_slow: torch.Tensor,
    v: torch.Tensor,
    hp: torch.Tensor,  # [lr, wd, beta, beta2, bc2_inv, lr_aspect, dual_alpha, dual_beta]
    transpose: bool,
) -> None:
    lr, wd, beta, beta2, bc2_inv, lr_aspect, dual_alpha, dual_beta = (
        hp[0], hp[1], hp[2], hp[3], hp[4], hp[5], hp[6], hp[7]
    )
    gb = g.bfloat16()
    m.lerp_(gb, (1.0 - beta).to(torch.bfloat16))
    m_slow.lerp_(gb, (1.0 - dual_beta).to(torch.bfloat16))
    nesterov = (gb.lerp(m, beta.to(torch.bfloat16)).float() + dual_alpha * m_slow.float()).bfloat16()
    u = _polar_express_tall_or_wide(nesterov, transpose).float()

    row_sq = u.square().mean(dim=-1, keepdim=True)
    v.lerp_(row_sq, 1.0 - beta2)
    u = u / ((v * bc2_inv).sqrt() + 1e-6)

    mat_numel = p.size(-2) * p.size(-1)
    mat_norm = u.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    u = u * ((mat_numel**0.5) / (mat_norm + 1e-6)) * 0.2

    upd = u * lr_aspect
    mask = (upd * p.float() > 0).to(p.dtype)
    p.mul_(1.0 - (lr * wd).to(p.dtype) * mask)
    p.sub_(upd.to(p.dtype))


def _nm_2d_f(p, g, m, v, hp):
    _normuon_core(p, g, m, v, hp, False)


def _nm_2d_t(p, g, m, v, hp):
    _normuon_core(p, g, m, v, hp, True)


def _nm_3d_f(p, g, m, v, hp):
    _normuon_core(p, g, m, v, hp, False)


def _nm_3d_t(p, g, m, v, hp):
    _normuon_core(p, g, m, v, hp, True)


def _nmd_3d_f(p, g, m, ms, v, hp):
    _normuon_dual_core(p, g, m, ms, v, hp, False)


def _nmd_3d_t(p, g, m, ms, v, hp):
    _normuon_dual_core(p, g, m, ms, v, hp, True)


_RAW_FNS = {
    (False, False, 2): _nm_2d_f,
    (False, True, 2): _nm_2d_t,
    (False, False, 3): _nm_3d_f,
    (False, True, 3): _nm_3d_t,
    (True, False, 3): _nmd_3d_f,
    (True, True, 3): _nmd_3d_t,
}
_COMPILED_FNS: dict[tuple[bool, bool, int], object] = {}


def _get_fn(is_cuda: bool, dual: bool, transpose: bool, ndim: int):
    key = (dual, transpose, ndim)
    raw = _RAW_FNS[key]
    if not is_cuda:
        return raw
    if key not in _COMPILED_FNS:
        _COMPILED_FNS[key] = torch.compile(raw, dynamic=True)
    return _COMPILED_FNS[key]


class Stack3Optimizer:
    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.015,
        muon_wd: float = 0.01,
        muon_beta: float = 0.95,
        muon_beta2: float = 0.95,
        emb_lr: float = 0.008,
        head_lr: float = 0.004,
        scalar_lr: float = 0.01,
        use_dualmom: bool = False,
        ademamix_alpha: float = 5.0,
        ademamix_beta3: float = 0.999,
        moe_slow_alpha: float = 2.0,
        moe_slow_beta: float = 0.995,
        warmup_steps: int = 4000,
    ):
        self.muon_base_lr = muon_lr
        self.muon_wd = muon_wd
        self.muon_beta = muon_beta
        self.muon_beta2 = muon_beta2

        self.use_dualmom = use_dualmom
        self.ademamix_alpha = ademamix_alpha
        self.ademamix_beta3 = ademamix_beta3
        self.moe_slow_alpha = moe_slow_alpha
        self.moe_slow_beta = moe_slow_beta
        self.warmup_steps = max(1, warmup_steps)

        dense_muon: list[torch.nn.Parameter] = []
        moe_muon: list[torch.nn.Parameter] = []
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
            elif p.ndim == 3 and ("routed_up" in name or "routed_down" in name):
                moe_muon.append(p)
            elif p.ndim == 2 and p.size(0) >= 64 and p.size(1) >= 64 and ("blocks." in name or "mtp_head." in name) and "mhc_" not in name and "router" not in name:
                dense_muon.append(p)
            elif p.ndim >= 2:
                head_params.append(p)
            else:
                scalar_params.append(p)

        self.dense_muon = dense_muon
        self.moe_muon = moe_muon
        self.muon_state: dict[str, dict[str, torch.Tensor]] = {}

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
        for p in self.dense_muon:
            p.grad = None
        for p in self.moe_muon:
            p.grad = None
        for g in self.non_muon_groups:
            for p in g["params"]:
                p.grad = None

    def _dual_sched(self, step: int, b_fast: float, b_slow: float, alpha_max: float) -> tuple[float, float]:
        t = min(1.0, (step + 1) / self.warmup_steps)
        alpha_t = t * alpha_max
        beta_t = math.exp((1.0 - t) * math.log(b_fast) + t * math.log(b_slow))
        return alpha_t, beta_t

    @torch.no_grad()
    def step(self, lr_scale: float, step_idx: int) -> float:
        t_step = step_idx + 1
        muon_lr = self.muon_base_lr * lr_scale
        beta = min(self.muon_beta, 0.85 + 0.10 * min(1.0, t_step / 300.0))
        bc2_inv = 1.0 / (1.0 - self.muon_beta2**t_step)
        device = self.dense_muon[0].device if self.dense_muon else self.non_muon_groups[0]["params"][0].device
        is_cuda = device.type == "cuda"

        # Cache per-aspect hp tensors on device (at most 3-4 unique aspect ratios -> zero dynamo recompiles!)
        hp_std_cache: dict[float, torch.Tensor] = {}
        hp_dual_cache: dict[float, torch.Tensor] = {}
        if self.use_dualmom:
            moe_a, moe_b = self._dual_sched(step_idx, self.muon_beta, self.moe_slow_beta, self.moe_slow_alpha)
        else:
            moe_a, moe_b = 0.0, 0.0

        # 1. Dense 2D trunk matrices (standard NorMuon in all runs)
        for idx, p in enumerate(self.dense_muon):
            if p.grad is None:
                continue
            key = f"d_{idx}"
            st = self.muon_state.get(key)
            if st is None:
                st = {
                    "m": torch.zeros_like(p, dtype=torch.bfloat16),
                    "v": torch.zeros((*p.shape[:-1], 1), device=p.device, dtype=torch.float32),
                }
                self.muon_state[key] = st
            aspect = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
            hp = hp_std_cache.get(aspect)
            if hp is None:
                hp = torch.tensor([muon_lr, self.muon_wd, beta, self.muon_beta2, bc2_inv, muon_lr * aspect], device=device, dtype=torch.float32)
                hp_std_cache[aspect] = hp
            _get_fn(is_cuda, False, p.size(-2) > p.size(-1), p.ndim)(p, p.grad, st["m"], st["v"], hp)

        # 2. Sparsely-routed 3D MoE experts (standard NorMuon OR Dual-Timescale NorMuon!)
        for idx, p in enumerate(self.moe_muon):
            if p.grad is None:
                continue
            key = f"m_{idx}"
            st = self.muon_state.get(key)
            if st is None:
                st = {
                    "m": torch.zeros_like(p, dtype=torch.bfloat16),
                    "v": torch.zeros((*p.shape[:-1], 1), device=p.device, dtype=torch.float32),
                }
                if self.use_dualmom:
                    st["m_slow"] = torch.zeros_like(p, dtype=torch.bfloat16)
                self.muon_state[key] = st
            aspect = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
            trans = p.size(-2) > p.size(-1)
            if self.use_dualmom:
                hp = hp_dual_cache.get(aspect)
                if hp is None:
                    hp = torch.tensor([muon_lr, self.muon_wd, beta, self.muon_beta2, bc2_inv, muon_lr * aspect, moe_a, moe_b], device=device, dtype=torch.float32)
                    hp_dual_cache[aspect] = hp
                _get_fn(is_cuda, True, trans, p.ndim)(p, p.grad, st["m"], st["m_slow"], st["v"], hp)
            else:
                hp = hp_std_cache.get(aspect)
                if hp is None:
                    hp = torch.tensor([muon_lr, self.muon_wd, beta, self.muon_beta2, bc2_inv, muon_lr * aspect], device=device, dtype=torch.float32)
                    hp_std_cache[aspect] = hp
                _get_fn(is_cuda, False, trans, p.ndim)(p, p.grad, st["m"], st["v"], hp)

        # 3. Sparse tables / routers / copy head / mHC / scalars (vectorized _foreach AdamW OR AdEMAMix!)
        bc1 = 1.0 - self.beta1**t_step
        bc2 = 1.0 - self.beta2**t_step
        alpha_t, beta3_t = self._dual_sched(step_idx, self.beta1, self.ademamix_beta3, self.ademamix_alpha) if self.use_dualmom else (0.0, 0.0)

        pid = 0
        for grp in self.non_muon_groups:
            lr = grp["base_lr"] * lr_scale
            wd = grp["wd"]
            ps, gs, m1s, vs, m2s = [], [], [], [], []
            for p in grp["params"]:
                pid += 1
                if p.grad is None:
                    continue
                st = self.adam_state.get(pid)
                if st is None:
                    st = {
                        "m1": torch.zeros_like(p, dtype=torch.float32),
                        "v": torch.zeros_like(p, dtype=torch.float32),
                    }
                    if self.use_dualmom:
                        st["m2"] = torch.zeros_like(p, dtype=torch.float32)
                    self.adam_state[pid] = st
                ps.append(p)
                gs.append(p.grad.float())
                m1s.append(st["m1"])
                vs.append(st["v"])
                if self.use_dualmom:
                    m2s.append(st["m2"])
            if not ps:
                continue

            torch._foreach_mul_(m1s, self.beta1)
            torch._foreach_add_(m1s, gs, alpha=1.0 - self.beta1)
            torch._foreach_mul_(vs, self.beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - self.beta2)

            if self.use_dualmom:
                torch._foreach_mul_(m2s, beta3_t)
                torch._foreach_add_(m2s, gs, alpha=1.0 - beta3_t)
                nums = torch._foreach_add(torch._foreach_div(m1s, bc1), m2s, alpha=alpha_t)
            else:
                nums = torch._foreach_div(m1s, bc1)

            denoms = torch._foreach_sqrt(torch._foreach_div(vs, bc2))
            torch._foreach_add_(denoms, self.eps)
            updates = torch._foreach_div(nums, denoms)
            if wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, updates, alpha=-lr)

        return muon_lr

    def state_dict(self) -> dict:
        return {
            "muon": {k: {sk: sv.cpu() for sk, sv in v.items()} for k, v in self.muon_state.items()},
            "adam": {k: {sk: sv.cpu() for sk, sv in v.items()} for k, v in self.adam_state.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        all_m = {f"d_{i}": p for i, p in enumerate(self.dense_muon)}
        all_m.update({f"m_{i}": p for i, p in enumerate(self.moe_muon)})
        self.muon_state = {
            k: {sk: sv.to(all_m[k].device) for sk, sv in v.items()}
            for k, v in state["muon"].items()
        }
        all_non = [p for g in self.non_muon_groups for p in g["params"]]
        self.adam_state = {
            int(k): {sk: sv.to(all_non[int(k) - 1].device) for sk, sv in v.items()}
            for k, v in state["adam"].items()
        }
