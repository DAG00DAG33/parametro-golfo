"""Stack 3: Ultra-Fine-Grained Low-Activation MoE-32 + 3 Untapped Frontier Ablations
(mHC · Dual-Timescale Momentum · Multi-Token Prediction) for Parámetro golfo.

Attributions:
  - Builds cleanly from scratch on open ideas proven in Parámetro golfo:
    low-activation MoE + F.grouped_mm (Machado #131, Diego #123, Engram-MoE #124,
    LexicalCopyMoE #136, Pícaro v2 #111), Tramontana/Pícaro (#81/#82),
    Cauce Léxico (#48), NorMuon V4 (#67), Brétema (#75–#77), and modded-nanogpt.
  - Controlled 1-variable ablations (all genuinely new on Parámetro golfo MoE):
      1. --use-mhc:     DeepSeek Manifold-Constrained Hyper-Connections (4-stream Birkhoff residuals)
      2. --use-dualmom: AdEMAMix (tables/routers/head) + Dual-Timescale NorMuon (32 sparse experts)
      3. --use-mtp:     DeepSeek-V3 Sequential Multi-Token Prediction (t+2 auxiliary head, annealed to 0)
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def build_rope_table(length: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    ang = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos + rot * sin).to(x.dtype)


def compute_doc_ids_and_pos(input_ids: torch.Tensor, eos_id: int):
    b, t = input_ids.shape
    is_start = input_ids.eq(eos_id)
    doc_id = is_start.cumsum(dim=-1)
    pos_global = torch.arange(t, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(b, t)
    start_pos = torch.where(is_start, pos_global, torch.zeros_like(pos_global))
    doc_start, _ = start_pos.cummax(dim=-1)
    local_pos = pos_global - doc_start
    return doc_id, local_pos


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 6) -> torch.Tensor:
    """Project [B, T, n, n] logits onto the Birkhoff polytope (doubly stochastic matrix).
    Guarantees spectral norm <= 1 so deep multi-stream residuals never diverge."""
    p = torch.exp(logits.float() - logits.float().amax(dim=-1, keepdim=True))
    for _ in range(iters):
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        p = p / p.sum(dim=-2, keepdim=True).clamp_min(1e-6)
    return p


class Stack3Config(PretrainedConfig):
    model_type = "stack3_moe"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 384,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 6,
        num_key_value_heads: int = 3,
        num_experts: int = 32,
        num_experts_per_tok: int = 2,
        expert_intermediate_size: int = 512,
        shared_intermediate_size: int = 768,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        logit_softcap: float = 30.0,
        value_embed_dim: int = 48,
        value_embed_pairs: int = 3,
        smear_gate_dim: int = 16,
        bigram_p1: int = 65521,
        bigram_p2: int = 65519,
        bigram_embed_dim: int = 32,
        copy_dim: int = 64,
        use_mhc: bool = False,
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 6,
        use_mtp: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        tie_word_embeddings: bool = True,
        use_cache: bool = False,
        **kwargs,
    ):
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.expert_intermediate_size = expert_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.logit_softcap = logit_softcap
        self.value_embed_dim = value_embed_dim
        self.value_embed_pairs = value_embed_pairs
        self.smear_gate_dim = smear_gate_dim
        self.bigram_p1 = bigram_p1
        self.bigram_p2 = bigram_p2
        self.bigram_embed_dim = bigram_embed_dim
        self.copy_dim = copy_dim
        self.use_mhc = use_mhc
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.use_mtp = use_mtp


class MHCSublayerWrapper(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connection around one sublayer (Attention or MoE).
    Expands residual state to n parallel streams [B, T, n, d] while sublayer runs at width d."""

    def __init__(self, d: int, n: int = 4, sinkhorn_iters: int = 6):
        super().__init__()
        self.n = n
        self.sinkhorn_iters = sinkhorn_iters
        self.proj_pre = nn.Linear(n * d, n, bias=False)
        self.proj_post = nn.Linear(n * d, n, bias=False)
        self.proj_res = nn.Linear(n * d, n * n, bias=False)

        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        # Initialize cleanly near identity residual mixing + uniform read/write
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        eye = torch.eye(n) * 4.0
        self.b_res = nn.Parameter(eye)

    def read(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_streams: [B, T, n, d]
        b, t, n, d = x_streams.shape
        x_flat = rms_norm(x_streams.reshape(b, t, n * d))
        h_pre = F.softmax(self.alpha_pre.float() * self.proj_pre(x_flat).float() + self.b_pre.float(), dim=-1)
        h_post = 2.0 * torch.sigmoid(self.alpha_post.float() * self.proj_post(x_flat).float() + self.b_post.float())
        res_logits = (self.alpha_res.float() * self.proj_res(x_flat).float()).view(b, t, n, n) + self.b_res.float()
        h_res = sinkhorn_knopp(res_logits, iters=self.sinkhorn_iters)
        h_in = (h_pre.to(x_streams.dtype).unsqueeze(-1) * x_streams).sum(dim=2)
        return h_in, h_post.to(x_streams.dtype), h_res.to(x_streams.dtype)

    def write(self, x_streams: torch.Tensor, y: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        mixed = torch.matmul(h_res, x_streams)
        return mixed + h_post.unsqueeze(-1) * y.unsqueeze(2)


def _xielu(z: torch.Tensor, raw_ap: torch.Tensor, raw_an: torch.Tensor) -> torch.Tensor:
    ap = F.softplus(raw_ap).to(z.dtype)
    an = F.softplus(raw_an).to(z.dtype)
    pos = ap * z.square() + 0.5 * z
    zc = z.clamp(max=0.0)
    neg = an * (torch.expm1(zc) - zc) + 0.5 * z
    return torch.where(z > 0, pos, neg)


class FineGrainedMoE(nn.Module):
    """MoE-32 (top-2 routed + 1 always-on shared expert) using native BF16 torch._grouped_mm on CUDA,
    with automatic pure-PyTorch fallback on CPU, plus DeepSeek aux-loss-free bias balancing."""

    def __init__(self, cfg: Stack3Config):
        super().__init__()
        d = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.e_ffn = cfg.expert_intermediate_size

        self.router = nn.Linear(d, self.num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))

        # Always-on shared expert (xIELU)
        self.shared_up = nn.Linear(d, cfg.shared_intermediate_size, bias=False)
        self.shared_down = nn.Linear(cfg.shared_intermediate_size, d, bias=False)
        self.shared_ap = nn.Parameter(torch.tensor(0.43))
        self.shared_an = nn.Parameter(torch.tensor(0.0))

        # 3D batched routed expert weights: [E, d, e_ffn] and [E, e_ffn, d] for fused F.grouped_mm!
        self.routed_up = nn.Parameter(torch.empty(self.num_experts, d, self.e_ffn))
        self.routed_down = nn.Parameter(torch.empty(self.num_experts, self.e_ffn, d))
        self.routed_ap = nn.Parameter(torch.tensor(0.43))
        self.routed_an = nn.Parameter(torch.tensor(0.0))

        nn.init.normal_(self.routed_up, mean=0.0, std=0.02)
        nn.init.zeros_(self.routed_down)

    def _grouped_experts(self, x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_flat: [N, d], topk_idx: [N, k], topk_w: [N, k]
        n_tok, d = x_flat.shape
        k = self.top_k
        e = self.num_experts

        flat_idx = topk_idx.reshape(-1)  # [N*k]
        flat_w = topk_w.reshape(-1, 1)   # [N*k, 1]

        # Sort assignments by expert ID for contiguous grouped GEMM
        order = torch.argsort(flat_idx, stable=False)
        sorted_e = flat_idx[order]
        token_ids = order // k
        x_sorted = x_flat[token_ids]  # [N*k, d]

        # Graph-break-free expert token counts (avoids torch.bincount Dynamo graph break!)
        ones = torch.ones_like(sorted_e, dtype=torch.int32)
        counts_i32 = torch.zeros(e, device=x_flat.device, dtype=torch.int32).scatter_add_(0, sorted_e, ones)
        offs = counts_i32.cumsum(0, dtype=torch.int32)

        use_grouped = (
            x_flat.is_cuda
            and hasattr(torch.nn.functional, "grouped_mm")
            and (x_flat.dtype == torch.bfloat16 or torch.is_autocast_enabled())
        )

        if use_grouped:
            h = F.grouped_mm(x_sorted.to(torch.bfloat16), self.routed_up.to(torch.bfloat16), offs=offs)
            h = _xielu(h, self.routed_ap, self.routed_an).to(torch.bfloat16)
            y_sorted = F.grouped_mm(h, self.routed_down.to(torch.bfloat16), offs=offs)
        else:
            # Clean CPU/fp32 fallback (identical math!)
            y_sorted = torch.empty_like(x_sorted)
            starts = F.pad(offs[:-1], (1, 0), value=0).tolist()
            ends = offs.tolist()
            w_up = self.routed_up.to(x_sorted.dtype)
            w_dn = self.routed_down.to(x_sorted.dtype)
            for ei in range(e):
                s, en = starts[ei], ends[ei]
                if en > s:
                    h_e = _xielu(x_sorted[s:en] @ w_up[ei], self.routed_ap, self.routed_an)
                    y_sorted[s:en] = h_e @ w_dn[ei]

        y_sorted = y_sorted * flat_w[order].to(y_sorted.dtype)
        out = torch.zeros(n_tok, d, device=x_flat.device, dtype=y_sorted.dtype)
        out.index_add_(0, token_ids, y_sorted)
        return out.to(x_flat.dtype), counts_i32.float()

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = h.shape
        x_flat = h.reshape(b * t, d)

        logits = self.router(x_flat).float()
        probs = F.softmax(logits, dim=-1)  # [N, E]
        guided = probs + self.expert_bias.unsqueeze(0)
        _, topk_idx = guided.topk(self.top_k, dim=-1)  # [N, k]
        topk_w = probs.gather(-1, topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        shared_out = self.shared_down(_xielu(self.shared_up(h), self.shared_ap, self.shared_an))
        routed_flat, counts = self._grouped_experts(x_flat, topk_idx, topk_w)
        routed_out = routed_flat.view(b, t, d)

        # Tiny Switch-style balance loss + detached counts for aux-loss-free bias update
        frac = counts / (b * t * self.top_k)
        mean_p = probs.mean(dim=0)
        aux_loss = self.num_experts * (frac * mean_p).sum()
        return shared_out + routed_out, aux_loss, counts.detach()


class Stack3Block(nn.Module):
    def __init__(self, cfg: Stack3Config, layer_idx: int, has_ve: bool):
        super().__init__()
        d = cfg.hidden_size
        self.layer_idx = layer_idx
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.kv_groups = self.heads // self.kv_heads
        self.head_dim = d // self.heads
        kv_d = self.kv_heads * self.head_dim
        self.use_mhc = cfg.use_mhc

        if self.use_mhc:
            self.mhc_attn = MHCSublayerWrapper(d, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
            self.mhc_moe = MHCSublayerWrapper(d, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
        else:
            self.mhc_attn = None
            self.mhc_moe = None

        canon_init = torch.zeros(4, d)
        canon_init[0] = 1.0
        self.canon_w = nn.Parameter(canon_init)

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_d, bias=False)
        self.v_proj = nn.Linear(d, kv_d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.q_gain = nn.Parameter(torch.full((1, self.heads, 1, 1), 1.2))
        self.attn_gate = nn.Linear(min(32, d), self.heads, bias=False)

        if layer_idx > 0:
            self.v0_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))
        else:
            self.v0_lambda = None

        self.has_ve = has_ve
        if has_ve and cfg.value_embed_dim > 0:
            self.ve_proj = nn.Linear(cfg.value_embed_dim, kv_d, bias=False)
            self.ve_gate = nn.Linear(min(32, d), self.kv_heads, bias=False)
        else:
            self.ve_proj = None
            self.ve_gate = None

        self.moe = FineGrainedMoE(cfg)

    def _canon_conv(self, h: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = h.size(1)
        w = self.canon_w.to(h.dtype)
        out = h * w[0]
        if t > 1:
            m1 = doc_id[:, 1:].eq(doc_id[:, :-1]).unsqueeze(-1).to(h.dtype)
            out = out + F.pad(h[:, :-1] * m1, (0, 0, 1, 0)) * w[1]
        if t > 2:
            m2 = doc_id[:, 2:].eq(doc_id[:, :-2]).unsqueeze(-1).to(h.dtype)
            out = out + F.pad(h[:, :-2] * m2, (0, 0, 2, 0)) * w[2]
        if t > 3:
            m3 = doc_id[:, 3:].eq(doc_id[:, :-3]).unsqueeze(-1).to(h.dtype)
            out = out + F.pad(h[:, :-3] * m3, (0, 0, 3, 0)) * w[3]
        return out

    def _attn(self, x_in: torch.Tensor, doc_id: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None, v_emb: torch.Tensor | None, v0: torch.Tensor | None):
        b, t, d = x_in.shape
        h_raw = rms_norm(x_in)
        h = self._canon_conv(h_raw, doc_id)

        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if v0 is None:
            v0 = v
        elif self.v0_lambda is not None:
            lam = torch.sigmoid(self.v0_lambda).to(v.dtype) * 0.5
            v = (1.0 - lam) * v + lam * v0

        if v_emb is not None and self.ve_proj is not None and self.ve_gate is not None:
            ve = self.ve_proj(rms_norm(v_emb)).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            g = torch.sigmoid(self.ve_gate(h_raw[..., : self.ve_gate.in_features]) - 1.0)
            v = v + g.transpose(1, 2).unsqueeze(-1).to(v.dtype) * ve

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        q = rms_norm(q) * self.q_gain.to(q.dtype)
        k = rms_norm(k)

        k_exp = k.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else k
        v_exp = v.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else v

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask.to(q.dtype), is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)

        # Exclusive Self-Attention (XSA)
        v_hat = F.normalize(v_exp.float(), dim=-1, eps=1e-6).to(a.dtype)
        a = a - (a * v_hat).sum(dim=-1, keepdim=True) * v_hat

        # Gated Attention
        ag = torch.sigmoid(self.attn_gate(h_raw[..., : self.attn_gate.in_features]) + 1.0)
        a = a * ag.transpose(1, 2).unsqueeze(-1).to(a.dtype)

        return self.o_proj(a.transpose(1, 2).reshape(b, t, d)), v0

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None, v_emb: torch.Tensor | None, v0: torch.Tensor | None):
        if self.use_mhc:
            assert self.mhc_attn is not None and self.mhc_moe is not None
            h_in, hp_a, hr_a = self.mhc_attn.read(x)
            y_a, v0 = self._attn(h_in, doc_id, cos, sin, attn_mask, v_emb, v0)
            x = self.mhc_attn.write(x, y_a, hp_a, hr_a)

            h_in2, hp_m, hr_m = self.mhc_moe.read(x)
            y_m, aux_loss, counts = self.moe(rms_norm(h_in2))
            x = self.mhc_moe.write(x, y_m, hp_m, hr_m)
            return x, v0, aux_loss, counts
        else:
            y_a, v0 = self._attn(x, doc_id, cos, sin, attn_mask, v_emb, v0)
            x = x + y_a
            y_m, aux_loss, counts = self.moe(rms_norm(x))
            x = x + y_m
            return x, v0, aux_loss, counts


class Stack3MTPHead(nn.Module):
    """DeepSeek-V3 Sequential Multi-Token Prediction (t+2) auxiliary head (training only, 0 eval cost!)."""

    def __init__(self, cfg: Stack3Config):
        super().__init__()
        d = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.kv_groups = self.heads // self.kv_heads
        self.head_dim = d // self.heads
        kv_d = self.kv_heads * self.head_dim

        self.fuse = nn.Linear(2 * d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_d, bias=False)
        self.v_proj = nn.Linear(d, kv_d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, cfg.shared_intermediate_size * 2, bias=False)
        self.down = nn.Linear(cfg.shared_intermediate_size * 2, d, bias=False)
        self.ap = nn.Parameter(torch.tensor(0.43))
        self.an = nn.Parameter(torch.tensor(0.0))

    def forward(self, h_trunk: torch.Tensor, next_emb: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        # h_trunk, next_emb: [B, T-1, d]
        b, t, d = h_trunk.shape
        x = self.fuse(torch.cat([rms_norm(h_trunk), rms_norm(next_emb)], dim=-1))
        h = rms_norm(x)
        q = apply_rope(self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rms_norm(q), rms_norm(k)
        k_exp = k.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else k
        v_exp = v.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else v
        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask.to(q.dtype), is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, d))
        x = x + self.down(_xielu(self.up(rms_norm(x)), self.ap, self.an))
        return rms_norm(x)


class Stack3ForCausalLM(PreTrainedModel):
    config_class = Stack3Config
    _tied_weights_keys = ["lm_head.weight"]
    _supports_sdpa = True

    def __init__(self, config: Stack3Config):
        super().__init__(config)
        c = config
        d = c.hidden_size
        n_layers = c.num_hidden_layers
        self.n_enc = n_layers // 2

        self.embed_tokens = nn.Embedding(c.vocab_size, d)

        # Smear Gate (t-1 -> t) + Lag-2 Smear (t-2 -> t)
        self.smear_gate = nn.Linear(c.smear_gate_dim, 1, bias=False)
        self.smear_scale = nn.Parameter(torch.tensor(0.0))
        self.lag2_gate = nn.Linear(c.smear_gate_dim, 1, bias=False)
        self.lag2_scale = nn.Parameter(torch.tensor(-1.0))

        # Collision-free Dual Coprime BigramHash (65521x32 + 65519x32)
        self.bigram_emb1 = nn.Embedding(c.bigram_p1, c.bigram_embed_dim)
        self.bigram_emb2 = nn.Embedding(c.bigram_p2, c.bigram_embed_dim)
        self.bigram_proj = nn.Linear(2 * c.bigram_embed_dim, d, bias=False)
        self.bigram_gate = nn.Linear(min(32, d), 1, bias=False)

        # 3 U-Net paired low-rank Value Embeddings
        n_ve = min(c.value_embed_pairs, self.n_enc) if c.value_embed_dim > 0 else 0
        self.ve_tables = nn.ModuleList(nn.Embedding(c.vocab_size, c.value_embed_dim) for _ in range(n_ve))
        self.ve_layer_map: dict[int, int] = {}
        for i in range(n_ve):
            self.ve_layer_map[i] = i
            self.ve_layer_map[n_layers - 1 - i] = i

        self.blocks = nn.ModuleList(
            Stack3Block(c, layer_idx=i, has_ve=(i in self.ve_layer_map)) for i in range(n_layers)
        )

        # Standard U-Net + x0 residual mixing (used when use_mhc=False)
        if not c.use_mhc:
            self.resid_lambdas = nn.Parameter(torch.ones(n_layers))
            self.x0_lambdas = nn.Parameter(torch.full((n_layers,), 0.1))
            self.skip_weights = nn.Parameter(torch.zeros(self.n_enc))
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None
            self.skip_weights = None

        self.lm_head = nn.Linear(d, c.vocab_size, bias=False)

        # 3-Branch Causal Output Head (Generation + Intra-Doc Pointer Copy + 1..4-gram Suffix Continuation)
        self.copy_q = nn.Linear(d, c.copy_dim, bias=False)
        self.copy_k = nn.Linear(d, c.copy_dim, bias=False)
        self.copy_null_logit = nn.Parameter(torch.tensor(1.5))

        self.suffix_gram_w = nn.Parameter(torch.tensor([1.0, 1.5, 2.0, 2.5]))
        self.suffix_decay = nn.Parameter(torch.tensor(0.35))
        self.suffix_null_logit = nn.Parameter(torch.tensor(2.0))
        self.branch_gate = nn.Linear(d, 3, bias=True)

        # Optional DeepSeek-V3 MTP (t+2) head (used ONLY during training when mtp_targets is passed!)
        self.mtp_head = Stack3MTPHead(c) if c.use_mtp else None

        cos, sin = build_rope_table(c.max_position_embeddings, d // c.num_attention_heads, torch.device("cpu"), c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.post_init()
        self._apply_custom_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_custom_init(self) -> None:
        nn.init.zeros_(self.bigram_emb1.weight)
        nn.init.zeros_(self.bigram_emb2.weight)
        nn.init.zeros_(self.bigram_proj.weight)
        for ve in self.ve_tables:
            nn.init.normal_(ve.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.zeros_(blk.o_proj.weight)
            nn.init.zeros_(blk.attn_gate.weight)
            nn.init.zeros_(blk.moe.shared_down.weight)
            nn.init.zeros_(blk.moe.routed_down)
            if blk.ve_proj is not None:
                nn.init.zeros_(blk.ve_proj.weight)
            if blk.mhc_attn is not None:
                nn.init.zeros_(blk.mhc_attn.proj_pre.weight)
                nn.init.zeros_(blk.mhc_attn.proj_post.weight)
                nn.init.zeros_(blk.mhc_attn.proj_res.weight)
                nn.init.zeros_(blk.mhc_moe.proj_pre.weight)
                nn.init.zeros_(blk.mhc_moe.proj_post.weight)
                nn.init.zeros_(blk.mhc_moe.proj_res.weight)
        if self.mtp_head is not None:
            nn.init.zeros_(self.mtp_head.o_proj.weight)
            nn.init.zeros_(self.mtp_head.down.weight)
        nn.init.zeros_(self.branch_gate.weight)
        with torch.no_grad():
            self.branch_gate.bias.copy_(torch.tensor([2.0, -0.3, -0.3]))

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def _get_rope(self, local_pos: torch.Tensor, seq_len: int, device: torch.device, dtype: torch.dtype):
        if seq_len > self.rope_cos.size(0):
            cos, sin = build_rope_table(seq_len, self.config.hidden_size // self.config.num_attention_heads, device, self.config.rope_theta)
            self.rope_cos = cos
            self.rope_sin = sin
        cos = self.rope_cos.to(device=device)[local_pos].unsqueeze(1).to(dtype)
        sin = self.rope_sin.to(device=device)[local_pos].unsqueeze(1).to(dtype)
        return cos, sin

    def _three_branch_log_probs(self, h_final: torch.Tensor, input_ids: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        b, t, _ = h_final.shape
        raw_logits = self.lm_head(h_final).float()
        cap = self.config.logit_softcap
        if cap and cap > 0:
            raw_logits = cap * torch.tanh(raw_logits / cap)
        p_gen = F.softmax(raw_logits, dim=-1)

        if t <= 1:
            return torch.log(p_gen.clamp_min(1e-7))

        idx = torch.arange(t, device=input_ids.device)
        strict_causal = idx.unsqueeze(1) > idx.unsqueeze(0)
        same_doc = doc_id.unsqueeze(2).eq(doc_id.unsqueeze(1))
        valid_pair = same_doc & strict_causal.unsqueeze(0)

        next_ids = torch.cat([input_ids[:, 1:], input_ids[:, -1:]], dim=1)
        next_ids_exp = next_ids.unsqueeze(1).expand(b, t, t)

        # Branch 2: Causal Pointer Copy
        pq = rms_norm(self.copy_q(h_final)).float()
        pk = rms_norm(self.copy_k(h_final)).float()
        copy_scores = torch.bmm(pq, pk.transpose(1, 2)) * (1.0 / math.sqrt(self.config.copy_dim))
        copy_scores = copy_scores.masked_fill(~valid_pair, -1e4)
        null_c = self.copy_null_logit.float().view(1, 1, 1).expand(b, t, 1)
        copy_w = F.softmax(torch.cat([copy_scores, null_c], dim=-1), dim=-1)[..., :-1] * valid_pair.float()
        mass_copy = copy_w.sum(dim=-1, keepdim=True)

        # Branch 3: Exact 1..4-gram Causal Suffix Continuation
        x0 = input_ids
        m1 = valid_pair & x0.unsqueeze(2).eq(x0.unsqueeze(1))

        def _shift1(a: torch.Tensor):
            return F.pad(a[:, :-1], (1, 0), value=-1)

        d_p1 = _shift1(doc_id)
        d_p2 = _shift1(d_p1)
        d_p3 = _shift1(d_p2)
        ok1 = doc_id.eq(d_p1)
        ok2 = ok1 & doc_id.eq(d_p2)
        ok3 = ok2 & doc_id.eq(d_p3)
        x_p1 = _shift1(x0)
        x_p2 = _shift1(x_p1)
        x_p3 = _shift1(x_p2)

        m2 = m1 & x_p1.unsqueeze(2).eq(x_p1.unsqueeze(1)) & ok1.unsqueeze(2) & ok1.unsqueeze(1)
        m3 = m2 & x_p2.unsqueeze(2).eq(x_p2.unsqueeze(1)) & ok2.unsqueeze(2) & ok2.unsqueeze(1)
        m4 = m3 & x_p3.unsqueeze(2).eq(x_p3.unsqueeze(1)) & ok3.unsqueeze(2) & ok3.unsqueeze(1)

        gw = F.softplus(self.suffix_gram_w.float())
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0).float()
        recency = -F.softplus(self.suffix_decay.float()) * torch.log1p(dist).unsqueeze(0)
        suf_scores = (gw[0] * m1.float() + gw[1] * m2.float() + gw[2] * m3.float() + gw[3] * m4.float() + recency).masked_fill(~m1, -1e4)
        null_s = self.suffix_null_logit.float().view(1, 1, 1).expand(b, t, 1)
        suf_w = F.softmax(torch.cat([suf_scores, null_s], dim=-1), dim=-1)[..., :-1] * m1.float()
        mass_suf = suf_w.sum(dim=-1, keepdim=True)

        # Single fused scatter_add (exact algebraic identity: w_gen*p_gen + scatter(g_copy*copy_w + g_suf*suf_w))
        gates = F.softmax(self.branch_gate(h_final).float(), dim=-1)
        g_copy = gates[..., 1:2]
        g_suf = gates[..., 2:3]
        w_gen = (1.0 - g_copy * mass_copy - g_suf * mass_suf).clamp(min=1e-6)
        combined_w = g_copy * copy_w + g_suf * suf_w
        probs = (w_gen * p_gen).scatter_add(dim=-1, index=next_ids_exp, src=combined_w)
        return torch.log(probs.clamp_min(1e-7))

    def forward_train(
        self,
        input_ids: torch.LongTensor,
        next_ids_for_mtp: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
        """Training forward returning (log_probs, mean_aux_loss, per_layer_counts, mtp_logits_or_None)."""
        b, t = input_ids.shape
        device = input_ids.device
        eos_id = self.config.eos_token_id

        doc_id, local_pos = compute_doc_ids_and_pos(input_ids, eos_id)
        x = self.embed_tokens(input_ids)

        if t > 1:
            g1 = torch.sigmoid(self.smear_gate(x[..., : self.config.smear_gate_dim]) + self.smear_scale).to(x.dtype)
            m1 = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]).unsqueeze(-1).to(x.dtype), (0, 0, 1, 0))
            x_smeared = x + g1 * m1 * F.pad(x[:, :-1], (0, 0, 1, 0))
        else:
            x_smeared = x
        if t > 2:
            g2 = torch.sigmoid(self.lag2_gate(x[..., : self.config.smear_gate_dim]) + self.lag2_scale).to(x.dtype)
            m2 = F.pad(doc_id[:, 2:].eq(doc_id[:, :-2]).unsqueeze(-1).to(x.dtype), (0, 0, 2, 0))
            x_smeared = x_smeared + g2 * m2 * F.pad(x[:, :-2], (0, 0, 2, 0))
        x = x_smeared

        # Dual Coprime BigramHash
        prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=eos_id)
        same_bg = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]), (1, 0), value=False)
        prev_clean = torch.where(same_bg, prev_ids, torch.full_like(prev_ids, eos_id))
        h1 = (prev_clean * 1315423911 + input_ids * 2654435761).remainder(self.config.bigram_p1)
        h2 = (prev_clean * 2246822519 + input_ids * 3266489917).remainder(self.config.bigram_p2)
        bg = torch.cat([self.bigram_emb1(h1), self.bigram_emb2(h2)], dim=-1)
        bg_g = torch.sigmoid(self.bigram_gate(x[..., : self.bigram_gate.in_features])).to(x.dtype)
        x = x + bg_g * self.bigram_proj(bg)

        x = rms_norm(x)
        cos, sin = self._get_rope(local_pos, t, device, x.dtype)

        causal = torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))
        same_doc = doc_id.unsqueeze(2).eq(doc_id.unsqueeze(1))
        allow = same_doc & causal.unsqueeze(0)
        attn_bias = torch.zeros((b, 1, t, t), device=device, dtype=torch.float32)
        attn_bias.masked_fill_(~allow.unsqueeze(1), float("-inf"))

        ve_cache = [tbl(input_ids) for tbl in self.ve_tables]

        aux_total = torch.zeros((), device=device, dtype=torch.float32)
        layer_counts: list[torch.Tensor] = []
        v0: torch.Tensor | None = None

        if self.config.use_mhc:
            # Expand residual state to n parallel streams [B, T, n, d]
            x_state = x.unsqueeze(2).expand(b, t, self.config.mhc_streams, self.config.hidden_size).contiguous()
            for i, blk in enumerate(self.blocks):
                v_emb = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
                x_state, v0, aux_l, cnt = blk(x_state, doc_id, cos, sin, attn_bias, v_emb, v0)
                aux_total = aux_total + aux_l
                layer_counts.append(cnt)
            h_final = rms_norm(x_state.mean(dim=2))
        else:
            x0 = x
            enc_states: list[torch.Tensor] = []
            for i, blk in enumerate(self.blocks):
                if i >= self.n_enc:
                    mirror = self.config.num_hidden_layers - 1 - i
                    x = x + self.skip_weights[mirror].to(x.dtype) * enc_states[mirror]
                x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
                v_emb = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
                x, v0, aux_l, cnt = blk(x, doc_id, cos, sin, attn_bias, v_emb, v0)
                aux_total = aux_total + aux_l
                layer_counts.append(cnt)
                if i < self.n_enc:
                    enc_states.append(x)
            h_final = rms_norm(x)

        log_probs = self._three_branch_log_probs(h_final, input_ids, doc_id)

        mtp_logits = None
        if self.mtp_head is not None and next_ids_for_mtp is not None and t > 1:
            next_emb = self.embed_tokens(next_ids_for_mtp[:, :-1])
            h_mtp = self.mtp_head(
                h_final[:, :-1],
                next_emb,
                cos[:, :, :-1],
                sin[:, :, :-1],
                attn_bias[:, :, :-1, :-1],
            )
            mtp_raw = self.lm_head(h_mtp).float()
            cap = self.config.logit_softcap
            if cap and cap > 0:
                mtp_raw = cap * torch.tanh(mtp_raw / cap)
            mtp_logits = mtp_raw

        return log_probs, aux_total / len(self.blocks), layer_counts, mtp_logits

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        # Clean inference/lm_eval forward (also supports attention_mask for padded eval batches!)
        if attention_mask is None:
            log_probs, _, _, _ = self.forward_train(input_ids, next_ids_for_mtp=None)
        else:
            b, t = input_ids.shape
            device = input_ids.device
            eos_id = self.config.eos_token_id
            doc_id, local_pos = compute_doc_ids_and_pos(input_ids, eos_id)
            x = self.embed_tokens(input_ids)
            if t > 1:
                g1 = torch.sigmoid(self.smear_gate(x[..., : self.config.smear_gate_dim]) + self.smear_scale).to(x.dtype)
                m1 = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]).unsqueeze(-1).to(x.dtype), (0, 0, 1, 0))
                x_smeared = x + g1 * m1 * F.pad(x[:, :-1], (0, 0, 1, 0))
            else:
                x_smeared = x
            if t > 2:
                g2 = torch.sigmoid(self.lag2_gate(x[..., : self.config.smear_gate_dim]) + self.lag2_scale).to(x.dtype)
                m2 = F.pad(doc_id[:, 2:].eq(doc_id[:, :-2]).unsqueeze(-1).to(x.dtype), (0, 0, 2, 0))
                x_smeared = x_smeared + g2 * m2 * F.pad(x[:, :-2], (0, 0, 2, 0))
            x = x_smeared
            prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=eos_id)
            same_bg = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]), (1, 0), value=False)
            prev_clean = torch.where(same_bg, prev_ids, torch.full_like(prev_ids, eos_id))
            h1 = (prev_clean * 1315423911 + input_ids * 2654435761).remainder(self.config.bigram_p1)
            h2 = (prev_clean * 2246822519 + input_ids * 3266489917).remainder(self.config.bigram_p2)
            bg = torch.cat([self.bigram_emb1(h1), self.bigram_emb2(h2)], dim=-1)
            x = x + torch.sigmoid(self.bigram_gate(x[..., : self.bigram_gate.in_features])).to(x.dtype) * self.bigram_proj(bg)
            x = rms_norm(x)
            cos, sin = self._get_rope(local_pos, t, device, x.dtype)
            causal = torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))
            allow = (doc_id.unsqueeze(2).eq(doc_id.unsqueeze(1)) & causal.unsqueeze(0) & attention_mask[:, None, :].bool())
            eye = torch.eye(t, device=device, dtype=torch.bool).unsqueeze(0)
            allow = allow | eye
            attn_bias = torch.zeros((b, 1, t, t), device=device, dtype=torch.float32)
            attn_bias.masked_fill_(~allow.unsqueeze(1), float("-inf"))
            ve_cache = [tbl(input_ids) for tbl in self.ve_tables]
            v0 = None
            if self.config.use_mhc:
                x_state = x.unsqueeze(2).expand(b, t, self.config.mhc_streams, self.config.hidden_size).contiguous()
                for i, blk in enumerate(self.blocks):
                    v_emb = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
                    x_state, v0, _, _ = blk(x_state, doc_id, cos, sin, attn_bias, v_emb, v0)
                h_final = rms_norm(x_state.mean(dim=2))
            else:
                x0 = x
                enc_states = []
                for i, blk in enumerate(self.blocks):
                    if i >= self.n_enc:
                        mirror = self.config.num_hidden_layers - 1 - i
                        x = x + self.skip_weights[mirror].to(x.dtype) * enc_states[mirror]
                    x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
                    v_emb = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
                    x, v0, _, _ = blk(x, doc_id, cos, sin, attn_bias, v_emb, v0)
                    if i < self.n_enc:
                        enc_states.append(x)
                h_final = rms_norm(x)
            log_probs = self._three_branch_log_probs(h_final, input_ids, doc_id)

        loss = None
        if labels is not None:
            loss = F.nll_loss(log_probs[:, :-1].reshape(-1, self.config.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=log_probs)


def count_total_and_active_params(model: Stack3ForCausalLM) -> tuple[int, int, int]:
    """Return (total_params, active_params_eval, mtp_extra_train_params).
    Active params strictly include tied embed_tokens/lm_head, all attention/shared/copy/mHC params,
    and top-k routed experts (excluding inactive E-k experts, O(1) lookup tables, and eval-discarded MTP head)."""
    cfg = model.config
    seen = set()
    total = 0
    active = 0
    mtp_params = 0
    for name, p in model.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        n = p.numel()
        total += n
        if name.startswith("mtp_head."):
            mtp_params += n
        elif "routed_up" in name or "routed_down" in name:
            active += (n // cfg.num_experts) * cfg.num_experts_per_tok
        elif "bigram_emb" in name or "ve_tables" in name:
            # Sparse O(1) lookup tables (not dense matmuls)
            pass
        else:
            active += n
    # MTP also runs an extra lm_head matmul (V * d) when active during training
    mtp_flops_params = mtp_params + (cfg.vocab_size * cfg.hidden_size if cfg.use_mtp else 0)
    return total, active, mtp_flops_params


Stack3Config.register_for_auto_class()
Stack3ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
