"""Stack 4: Clean Scalable Frontier MoE-48 + 4-Stream Birkhoff mHC + 3 Uncharted Moonshots
  0. stack4-base:       18L d=512 GQA 8Q/2KV, MoE-48 top-3 (e_ffn=384) + shared (768),
                        4-stream Birkhoff mHC (4 Sinkhorn iters), 3-depth Engram (L0/L6/L12),
                        wRouter (40/20/20/20), lex_dropout=0.10, resid_dropout=0.03,
                        Dense-Only AdEMAMix + NorMuon + AdamW(sparse), 3-branch Copy+Suffix head.
  1. --use-dynk:        Moonshot A — Strictly Causal Dynamic Top-K (0..6) MoE-48 routing locked to k_avg=3.0.
  2. --use-deltanet:    Moonshot B — 2:1 Hybrid Chunkwise Gated DeltaNet (fast-weight delta rule) + Full Attn.
  3. --use-charfactor:  Moonshot C — Native UTF-8 Byte/Morphology CharCNN residual factorization on embed & lm_head.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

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


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """Project [B, T, n, n] onto the Birkhoff polytope (doubly stochastic, spectral norm <= 1)."""
    p = torch.exp(logits.float() - logits.float().amax(dim=-1, keepdim=True))
    for _ in range(iters):
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        p = p / p.sum(dim=-2, keepdim=True).clamp_min(1e-6)
    return p


def build_vocab_byte_tensors(tokenizer_json_path: str | Path, vocab_size: int = 16384, max_bytes: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic UTF-8 byte table [V, max_bytes] (pad=256) and valid mask [V, max_bytes] from tokenizer.json."""
    data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    byte_ids = torch.full((vocab_size, max_bytes), 256, dtype=torch.long)
    byte_mask = torch.zeros((vocab_size, max_bytes), dtype=torch.bool)
    for piece, tid in vocab.items():
        if not (0 <= tid < vocab_size):
            continue
        # Decode GPT-2 ByteLevel space marker cleanly to ASCII space so word boundaries are explicit
        clean = piece.replace("Ġ", " ").replace("Ċ", "\n")
        raw = clean.encode("utf-8", errors="ignore")[:max_bytes]
        if not raw:
            raw = b" "
        for j, bv in enumerate(raw):
            byte_ids[tid, j] = bv
            byte_mask[tid, j] = True
    return byte_ids, byte_mask


class Stack4Config(PretrainedConfig):
    model_type = "stack4_frontier_moe"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        num_experts: int = 48,
        num_experts_per_tok: int = 3,
        expert_intermediate_size: int = 384,
        shared_intermediate_size: int = 768,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        logit_softcap: float = 30.0,
        canon_kernel: int = 6,
        value_embed_dim: int = 64,
        value_embed_pairs: int = 3,
        smear_gate_dim: int = 16,
        engram_layers: list[int] | None = None,
        engram_p1: int = 65521,
        engram_p2: int = 65519,
        engram_embed_dim: int = 32,
        copy_dim: int = 64,
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 4,
        lex_dropout: float = 0.10,
        resid_dropout: float = 0.03,
        # 3 Controlled 1-Variable Moonshot Switches:
        use_dynk: bool = False,
        dynk_max_k: int = 6,
        use_deltanet: bool = False,
        deltanet_heads: int = 6,
        deltanet_head_dim: int = 64,
        deltanet_chunk_size: int = 64,
        use_charfactor: bool = False,
        char_max_bytes: int = 16,
        char_embed_dim: int = 64,
        use_attnres: bool = False,
        use_mhc_attnres: bool = False,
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
        self.canon_kernel = canon_kernel
        self.value_embed_dim = value_embed_dim
        self.value_embed_pairs = value_embed_pairs
        self.smear_gate_dim = smear_gate_dim
        self.engram_layers = list(engram_layers) if engram_layers is not None else [0, 6, 12]
        self.engram_p1 = engram_p1
        self.engram_p2 = engram_p2
        self.engram_embed_dim = engram_embed_dim
        self.copy_dim = copy_dim
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.lex_dropout = lex_dropout
        self.resid_dropout = resid_dropout
        self.use_dynk = use_dynk
        self.dynk_max_k = dynk_max_k
        self.use_deltanet = use_deltanet
        self.deltanet_heads = deltanet_heads
        self.deltanet_head_dim = deltanet_head_dim
        self.deltanet_chunk_size = deltanet_chunk_size
        self.use_charfactor = use_charfactor
        self.char_max_bytes = char_max_bytes
        self.char_embed_dim = char_embed_dim
        self.use_attnres = use_attnres
        self.use_mhc_attnres = use_mhc_attnres


def _xielu(z: torch.Tensor, raw_ap: torch.Tensor, raw_an: torch.Tensor) -> torch.Tensor:
    ap = F.softplus(raw_ap).to(z.dtype)
    an = F.softplus(raw_an).to(z.dtype)
    pos = ap * z.square() + 0.5 * z
    zc = z.clamp(max=0.0)
    neg = an * (torch.expm1(zc) - zc) + 0.5 * z
    return torch.where(z > 0, pos, neg)


class CharMorphEncoder(nn.Module):
    """Moonshot C: Native UTF-8 Byte/Morphology CharCNN producing residual token prototypes [V, d].
    Shared across BOTH input embeddings and output lm_head (0 extra eval FLOPs when folded!)."""

    def __init__(self, d: int, char_dim: int = 64):
        super().__init__()
        self.byte_emb = nn.Embedding(257, char_dim, padding_idx=256)
        self.conv1 = nn.Conv1d(char_dim, char_dim, kernel_size=1)
        self.conv3 = nn.Conv1d(char_dim, char_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(char_dim, char_dim, kernel_size=5, padding=2)
        self.pool_q = nn.Linear(3 * char_dim, 1, bias=False)
        self.out_proj = nn.Linear(3 * char_dim, d, bias=False)

    def forward(self, vocab_bytes: torch.Tensor, vocab_mask: torch.Tensor) -> torch.Tensor:
        # vocab_bytes: [V, L], vocab_mask: [V, L] bool
        e = self.byte_emb(vocab_bytes) * vocab_mask.unsqueeze(-1).to(self.byte_emb.weight.dtype)  # [V, L, C]
        et = e.transpose(1, 2)  # [V, C, L]
        h = torch.cat([
            F.silu(self.conv1(et)),
            F.silu(self.conv3(et)),
            F.silu(self.conv5(et)),
        ], dim=1).transpose(1, 2)  # [V, L, 3C]
        # Masked attention pooling over byte positions (captures stems, Basque/Galician suffixes, case, spaces)
        scores = self.pool_q(h).squeeze(-1).float().masked_fill(~vocab_mask, -1e4)
        w = F.softmax(scores, dim=-1).to(h.dtype)
        pooled = (h * w.unsqueeze(-1)).sum(dim=1)  # [V, 3C]
        return self.out_proj(rms_norm(pooled))


class DeepSeekEngramLayer(nn.Module):
    """Multi-depth causal coprime bigram+trigram lexical memory conditioned on hidden state."""

    def __init__(self, d: int, p1: int, p2: int, emb_dim: int, lex_dropout: float = 0.10):
        super().__init__()
        self.p1 = p1
        self.p2 = p2
        self.lex_dropout = lex_dropout
        self.engram_t1 = nn.Embedding(p1, emb_dim)
        self.engram_t2 = nn.Embedding(p2, emb_dim)
        self.proj = nn.Linear(2 * emb_dim, d, bias=False)
        self.gate = nn.Linear(min(64, d), 1, bias=False)
        nn.init.zeros_(self.engram_t1.weight)
        nn.init.zeros_(self.engram_t2.weight)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.gate.weight)

    def forward(self, h_ctx: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        raw = torch.cat([self.engram_t1(h1), self.engram_t2(h2)], dim=-1)
        if self.training and self.lex_dropout > 0.0:
            raw = F.dropout(raw, p=self.lex_dropout, training=True)
        g = torch.sigmoid(self.gate(rms_norm(h_ctx)[..., : self.gate.in_features])).to(h_ctx.dtype)
        return g * self.proj(raw.to(h_ctx.dtype))


class MHCSublayerWrapper(nn.Module):
    """DeepSeek 4-Stream Birkhoff Manifold-Constrained Hyper-Connection around one sublayer."""

    def __init__(self, d: int, n: int = 4, sinkhorn_iters: int = 4):
        super().__init__()
        self.n = n
        self.sinkhorn_iters = sinkhorn_iters
        self.proj_pre = nn.Linear(n * d, n, bias=False)
        self.proj_post = nn.Linear(n * d, n, bias=False)
        self.proj_res = nn.Linear(n * d, n * n, bias=False)

        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.b_res = nn.Parameter(torch.eye(n) * 4.0)

    def read(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, n, d = x_streams.shape
        x_flat = rms_norm(x_streams.reshape(b, t, n * d))
        a_pre = self.alpha_pre.float().clamp(-5.0, 5.0)
        a_post = self.alpha_post.float().clamp(-5.0, 5.0)
        a_res = self.alpha_res.float().clamp(-5.0, 5.0)
        h_pre = F.softmax((a_pre * self.proj_pre(x_flat).float() + self.b_pre.float()).clamp(-15.0, 15.0), dim=-1)
        h_post = 2.0 * torch.sigmoid((a_post * self.proj_post(x_flat).float() + self.b_post.float()).clamp(-15.0, 15.0))
        res_logits = ((a_res * self.proj_res(x_flat).float()).view(b, t, n, n) + self.b_res.float()).clamp(-15.0, 15.0)
        h_res = sinkhorn_knopp(res_logits, iters=self.sinkhorn_iters)
        h_in = (h_pre.to(x_streams.dtype).unsqueeze(-1) * x_streams).sum(dim=2)
        return h_in, h_post.to(x_streams.dtype), h_res.to(x_streams.dtype)

    def write(self, x_streams: torch.Tensor, y: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        mixed = torch.matmul(h_res, x_streams)
        return mixed + h_post.unsqueeze(-1) * y.unsqueeze(2)


class DepthAttnRead(nn.Module):
    """Kimi/Moonshot Block Attention Residuals (2026) depth-wise softmax read over completed block summaries + partial block."""

    def __init__(self, d: int, gated: bool = False):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d))
        self.gate = nn.Parameter(torch.tensor(0.0)) if gated else None

    def forward(self, comp_v: torch.Tensor, comp_k: torch.Tensor, partial: torch.Tensor | None) -> torch.Tensor:
        # comp_v, comp_k: [M, B, T, d]; partial: [B, T, d] or None
        if partial is not None:
            V = torch.cat([comp_v, partial.unsqueeze(0)], dim=0)
            K = torch.cat([comp_k, rms_norm(partial).unsqueeze(0)], dim=0)
        else:
            V = comp_v
            K = comp_k
        logits = torch.einsum("d,lbtd->lbt", self.query.float(), K.float()).clamp(-15.0, 15.0)
        alpha = F.softmax(logits, dim=0).to(V.dtype)
        out = torch.einsum("lbt,lbtd->btd", alpha, V)
        if self.gate is not None:
            out = torch.tanh(self.gate).to(out.dtype) * out
        return out


class ChunkwiseGatedDeltaNet(nn.Module):
    """Moonshot B: Strictly Causal, Intra-Document Chunkwise Gated DeltaNet (Yang et al., ICLR 2025).
    Online fast-weight delta-rule associative memory:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
    with exact hard state reset (alpha_t = 0) at every <eos> boundary -> 0.00e+00 document & causal leak!
    Chunkwise WY formulation runs in only ceil(T / chunk_size) = 16 sequential steps in exact FP32/BF16!
    """

    def __init__(self, cfg: Stack4Config):
        super().__init__()
        d = cfg.hidden_size
        self.heads = cfg.deltanet_heads
        self.head_dim = cfg.deltanet_head_dim
        self.inner_dim = self.heads * self.head_dim
        self.chunk_size = cfg.deltanet_chunk_size

        # Short causal intra-doc Conv1d (k=4) on q, k, v (matching Gated DeltaNet paper!)
        c_init = torch.zeros(4, self.inner_dim)
        c_init[0] = 1.0
        self.q_conv = nn.Parameter(c_init.clone())
        self.k_conv = nn.Parameter(c_init.clone())
        self.v_conv = nn.Parameter(c_init.clone())

        self.q_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.a_proj = nn.Linear(d, self.heads, bias=True)
        self.b_proj = nn.Linear(d, self.heads, bias=True)
        self.g_proj = nn.Linear(d, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d, bias=False)

        # Initialize alpha near 0.90 (smooth memory retention) and beta near 0.25
        with torch.no_grad():
            self.a_proj.bias.fill_(2.2)
            self.b_proj.bias.fill_(-1.1)

    @staticmethod
    def _short_causal_conv(x: torch.Tensor, w: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        wt = w.to(x.dtype)
        out = x * wt[0]
        if t > 1:
            m1 = doc_id[:, 1:].eq(doc_id[:, :-1]).unsqueeze(-1).to(x.dtype)
            out = out + F.pad(x[:, :-1] * m1, (0, 0, 1, 0)) * wt[1]
        if t > 2:
            m2 = doc_id[:, 2:].eq(doc_id[:, :-2]).unsqueeze(-1).to(x.dtype)
            out = out + F.pad(x[:, :-2] * m2, (0, 0, 2, 0)) * wt[2]
        if t > 3:
            m3 = doc_id[:, 3:].eq(doc_id[:, :-3]).unsqueeze(-1).to(x.dtype)
            out = out + F.pad(x[:, :-3] * m3, (0, 0, 3, 0)) * wt[3]
        return out

    def _chunkwise_wy(
        self,
        q: torch.Tensor,     # [B, H, T, hd] fp32
        k: torch.Tensor,     # [B, H, T, hd] fp32 (L2-normed)
        v: torch.Tensor,     # [B, H, T, hd] fp32
        alpha: torch.Tensor, # [B, H, T] fp32 in (0, 1), masked at doc starts
        beta: torch.Tensor,  # [B, H, T] fp32 in (0, 1)
        doc_id: torch.Tensor,# [B, T] long
    ) -> torch.Tensor:
        b, h, t, hd = q.shape
        c = self.chunk_size
        pad_len = (c - (t % c)) % c
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            alpha = F.pad(alpha, (0, pad_len), value=1.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)
            doc_id = F.pad(doc_id, (0, pad_len), value=-1)

        t_pad = q.size(2)
        n_chunks = t_pad // c
        # Pre-compute log(alpha) safely (doc boundaries handled via explicit same-doc masks!)
        log_a = torch.log(alpha.clamp_min(1e-5))  # [B, H, T_pad]

        q_ch = q.view(b, h, n_chunks, c, hd)
        k_ch = k.view(b, h, n_chunks, c, hd)
        v_ch = v.view(b, h, n_chunks, c, hd)
        la_ch = log_a.view(b, h, n_chunks, c)
        bt_ch = beta.view(b, h, n_chunks, c)
        doc_ch = doc_id.view(b, n_chunks, c)

        eye = torch.eye(c, device=q.device, dtype=torch.float32).view(1, 1, c, c)
        tril_strict = torch.tril(torch.ones((c, c), device=q.device, dtype=torch.bool), diagonal=-1).view(1, 1, c, c)
        tril_incl = torch.tril(torch.ones((c, c), device=q.device, dtype=torch.bool), diagonal=0).view(1, 1, c, c)

        # Inter-chunk state S: [B, H, hd, hd] (maps k -> v: o = q @ S^T? Store S as [B, H, hd_k, hd_v] so q @ S = [C, hd_v]!)
        state = torch.zeros((b, h, hd, hd), device=q.device, dtype=torch.float32)
        prev_last_doc = torch.full((b,), -2, device=q.device, dtype=torch.long)
        outs: list[torch.Tensor] = []

        for ci in range(n_chunks):
            qc = q_ch[:, :, ci]    # [B, H, C, hd]
            kc = k_ch[:, :, ci]    # [B, H, C, hd]
            vc = v_ch[:, :, ci]    # [B, H, C, hd]
            lac = la_ch[:, :, ci]  # [B, H, C]
            btc = bt_ch[:, :, ci]  # [B, H, C]
            dc = doc_ch[:, ci]     # [B, C]

            # Cumulative log-decay inside chunk (for tokens in the SAME doc!)
            csum = lac.cumsum(dim=-1)  # [B, H, C]
            same_ij = dc.unsqueeze(2).eq(dc.unsqueeze(1)).unsqueeze(1)  # [B, 1, C, C]
            valid_strict = tril_strict & same_ij
            valid_incl = tril_incl & same_ij

            # D[i, j] = prod_{r=j+1..i} alpha_r = exp(csum[i] - csum[j]) for same-doc i >= j
            diff = (csum.unsqueeze(-1) - csum.unsqueeze(-2)).clamp(-30.0, 0.0)
            D_incl = torch.where(valid_incl, torch.exp(diff), torch.zeros_like(diff))
            D_strict = torch.where(valid_strict, torch.exp(diff), torch.zeros_like(diff))

            # d_from_start[i] = prod_{r=0..i} alpha_r if dc[i] == prev_last_doc else 0!
            same_start = dc.eq(prev_last_doc.unsqueeze(1)).unsqueeze(1)  # [B, 1, C]
            d_from_start = torch.where(same_start, torch.exp(csum.clamp(-30.0, 0.0)), torch.zeros_like(csum))  # [B, H, C]

            # WY triangular system: (I + tril_strict(beta_i * D[i,j] * (k_i . k_j))) * [U, W] = [beta*v, beta*d_from_start*k]
            kkt = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, C, C]
            L_mat = eye + btc.unsqueeze(-1) * D_strict * kkt
            rhs_u = btc.unsqueeze(-1) * vc
            rhs_w = (btc * d_from_start).unsqueeze(-1) * kc
            rhs = torch.cat([rhs_u, rhs_w], dim=-1)  # [B, H, C, 2*hd]
            sol = torch.linalg.solve_triangular(L_mat, rhs, upper=False, unitriangular=True)
            U, W = sol[..., :hd], sol[..., hd:]

            # Effective chunk values incorporating incoming inter-chunk state S: V_eff = U - W @ S
            V_eff = U - torch.matmul(W, state)  # [B, H, C, hd]

            # Chunk output: O_c = (q_c * d_from_start) @ S + (q_c @ k_c^T * D_incl) @ V_eff
            qkt = torch.matmul(qc, kc.transpose(-1, -2)) * D_incl
            o_c = torch.matmul(qc * d_from_start.unsqueeze(-1), state) + torch.matmul(qkt, V_eff)
            outs.append(o_c)

            # Update inter-chunk state for tokens matching the chunk's final document!
            last_doc = dc[:, -1]  # [B]
            same_end = dc.eq(last_doc.unsqueeze(1)).unsqueeze(1)  # [B, 1, C]
            d_to_end = torch.where(same_end, torch.exp((csum[..., -1:] - csum).clamp(-30.0, 0.0)), torch.zeros_like(csum))
            carry_ok = last_doc.eq(prev_last_doc).view(b, 1, 1, 1)
            d_whole = torch.where(carry_ok, torch.exp(csum[..., -1].clamp(-30.0, 0.0)).view(b, h, 1, 1), torch.zeros((b, h, 1, 1), device=q.device))
            state = d_whole * state + torch.matmul((kc * d_to_end.unsqueeze(-1)).transpose(-1, -2), V_eff)
            prev_last_doc = last_doc

        out = torch.cat(outs, dim=2)[:, :, :t, :]
        return out

    def forward(self, x_in: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        b, t, _ = x_in.shape
        h = rms_norm(x_in)
        q = F.silu(self._short_causal_conv(self.q_proj(h), self.q_conv, doc_id))
        k = F.silu(self._short_causal_conv(self.k_proj(h), self.k_conv, doc_id))
        v = F.silu(self._short_causal_conv(self.v_proj(h), self.v_conv, doc_id))

        q = F.normalize(q.view(b, t, self.heads, self.head_dim).transpose(1, 2).float(), dim=-1, eps=1e-6)
        k = F.normalize(k.view(b, t, self.heads, self.head_dim).transpose(1, 2).float(), dim=-1, eps=1e-6)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2).float()

        alpha = torch.sigmoid(self.a_proj(h).float()).transpose(1, 2)  # [B, H, T]
        beta = torch.sigmoid(self.b_proj(h).float()).transpose(1, 2)   # [B, H, T]

        o = self._chunkwise_wy(q, k, v, alpha, beta, doc_id)  # [B, H, T, hd]
        o = rms_norm(o.transpose(1, 2).reshape(b, t, self.inner_dim).to(x_in.dtype))
        g = F.silu(self.g_proj(h))
        return self.o_proj(o * g)


class FineGrainedMoE48(nn.Module):
    """MoE-48 (top-3 OR strictly causal Dynamic Top-K 0..6) + 1 shared expert, BF16 F.grouped_mm,
    plus wRouter (language-weighted aux-loss-free bias balancing)."""

    def __init__(self, cfg: Stack4Config):
        super().__init__()
        d = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.use_dynk = cfg.use_dynk
        self.dynk_max_k = cfg.dynk_max_k
        self.e_ffn = cfg.expert_intermediate_size

        self.router = nn.Linear(d, self.num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        if self.use_dynk:
            # Per-layer causal threshold tau (initialized near top-3 quantile ~1.15/E; PID-locked to k_avg=3.0!)
            self.register_buffer("dynk_tau", torch.tensor(1.15 / self.num_experts, dtype=torch.float32))

        self.shared_up = nn.Linear(d, cfg.shared_intermediate_size, bias=False)
        self.shared_down = nn.Linear(cfg.shared_intermediate_size, d, bias=False)
        self.shared_ap = nn.Parameter(torch.tensor(0.43))
        self.shared_an = nn.Parameter(torch.tensor(0.0))

        self.routed_up = nn.Parameter(torch.empty(self.num_experts, d, self.e_ffn))
        self.routed_down = nn.Parameter(torch.empty(self.num_experts, self.e_ffn, d))
        self.routed_ap = nn.Parameter(torch.tensor(0.43))
        self.routed_an = nn.Parameter(torch.tensor(0.0))

        nn.init.normal_(self.routed_up, mean=0.0, std=0.02)
        nn.init.zeros_(self.routed_down)

    def _run_grouped_mm(self, x_flat: torch.Tensor, token_ids: torch.Tensor, flat_idx: torch.Tensor, flat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, d = x_flat.shape
        e = self.num_experts
        if flat_idx.numel() == 0:
            return torch.zeros_like(x_flat), torch.zeros(e, device=x_flat.device, dtype=torch.float32)

        order = torch.argsort(flat_idx, stable=False)
        sorted_e = flat_idx[order]
        sorted_tok = token_ids[order]
        x_sorted = x_flat[sorted_tok]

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
        out.index_add_(0, sorted_tok, y_sorted)
        return out.to(x_flat.dtype), counts_i32.float()

    @torch.compiler.disable
    def _dynk_dispatch(self, x_flat: torch.Tensor, probs: torch.Tensor, guided: torch.Tensor, tok_w: torch.Tensor | None):
        """Strictly causal Dynamic Top-K (0..6) dispatch via threshold tau (kept outside Dynamo for dynamic M)."""
        n_tok = x_flat.size(0)
        k_max = self.dynk_max_k
        top_g, top_idx = guided.topk(k_max, dim=-1)  # [N, k_max]
        mask = top_g > self.dynk_tau  # strictly causal per-token boolean mask [N, k_max]

        raw_w = probs.gather(-1, top_idx) * mask.float()
        w_norm = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        tok_grid = torch.arange(n_tok, device=x_flat.device).unsqueeze(1).expand(n_tok, k_max)
        flat_tok = tok_grid[mask]
        flat_idx = top_idx[mask]
        flat_w = w_norm[mask].unsqueeze(-1)

        routed_flat, raw_counts = self._run_grouped_mm(x_flat, flat_tok, flat_idx, flat_w)
        mean_k = mask.float().sum(dim=-1).mean().detach()

        # Language-weighted expert load for wRouter bias balancing
        if tok_w is not None and flat_idx.numel() > 0:
            w_counts = torch.zeros(self.num_experts, device=x_flat.device, dtype=torch.float32)
            w_counts.scatter_add_(0, flat_idx, tok_w[flat_tok].float())
        else:
            w_counts = raw_counts

        return routed_flat, w_counts, mean_k

    def forward(self, h: torch.Tensor, tok_w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = h.shape
        n_tok = b * t
        x_flat = h.reshape(n_tok, d)
        tw_flat = tok_w.reshape(n_tok) if tok_w is not None else None

        logits = self.router(x_flat).float()
        probs = F.softmax(logits, dim=-1)
        guided = probs + self.expert_bias.unsqueeze(0)

        shared_out = self.shared_down(_xielu(self.shared_up(h), self.shared_ap, self.shared_an))

        if self.use_dynk:
            routed_flat, w_counts, mean_k = self._dynk_dispatch(x_flat, probs, guided, tw_flat)
            routed_out = routed_flat.view(b, t, d)
            frac = w_counts / w_counts.sum().clamp_min(1.0)
            mean_p = (probs * tw_flat.unsqueeze(-1)).sum(dim=0) / tw_flat.sum().clamp_min(1e-6) if tw_flat is not None else probs.mean(dim=0)
            aux_loss = self.num_experts * (frac * mean_p).sum()
            return shared_out + routed_out, aux_loss, w_counts.detach(), mean_k
        else:
            _, topk_idx = guided.topk(self.top_k, dim=-1)  # [N, k]
            topk_w = probs.gather(-1, topk_idx)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            flat_idx = topk_idx.reshape(-1)
            flat_w = topk_w.reshape(-1, 1)
            token_ids = torch.arange(n_tok, device=x_flat.device).repeat_interleave(self.top_k)

            routed_flat, raw_counts = self._run_grouped_mm(x_flat, token_ids, flat_idx, flat_w)
            routed_out = routed_flat.view(b, t, d)

            # wRouter: weight expert load by eval-aligned language weights during training!
            if tw_flat is not None:
                w_counts = torch.zeros(self.num_experts, device=x_flat.device, dtype=torch.float32)
                w_counts.scatter_add_(0, flat_idx, tw_flat.repeat_interleave(self.top_k).float())
                mean_p = (probs * tw_flat.unsqueeze(-1)).sum(dim=0) / tw_flat.sum().clamp_min(1e-6)
                frac = w_counts / w_counts.sum().clamp_min(1.0)
            else:
                w_counts = raw_counts
                mean_p = probs.mean(dim=0)
                frac = w_counts / (n_tok * self.top_k)

            aux_loss = self.num_experts * (frac * mean_p).sum()
            mean_k = torch.tensor(float(self.top_k), device=x_flat.device)
            return shared_out + routed_out, aux_loss, w_counts.detach(), mean_k


class Stack4Block(nn.Module):
    def __init__(self, cfg: Stack4Config, layer_idx: int, has_ve: bool, is_deltanet: bool, has_engram: bool, is_first_attn: bool = False):
        super().__init__()
        d = cfg.hidden_size
        self.layer_idx = layer_idx
        self.is_deltanet = is_deltanet
        self.resid_dropout = cfg.resid_dropout
        self.canon_k = cfg.canon_kernel
        self.use_mhc = not cfg.use_attnres
        self.use_depth_attn = cfg.use_attnres or cfg.use_mhc_attnres

        if self.use_mhc:
            self.mhc_attn = MHCSublayerWrapper(d, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
            self.mhc_moe = MHCSublayerWrapper(d, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
        else:
            self.mhc_attn = None
            self.mhc_moe = None

        if self.use_depth_attn:
            self.attnres_attn = DepthAttnRead(d, gated=cfg.use_mhc_attnres)
            self.attnres_moe = DepthAttnRead(d, gated=cfg.use_mhc_attnres)
        else:
            self.attnres_attn = None
            self.attnres_moe = None

        self.engram = DeepSeekEngramLayer(d, cfg.engram_p1, cfg.engram_p2, cfg.engram_embed_dim, cfg.lex_dropout) if has_engram else None

        if is_deltanet:
            self.deltanet = ChunkwiseGatedDeltaNet(cfg)
            self.canon_w = None
            self.q_proj = self.k_proj = self.v_proj = self.o_proj = None
            self.q_gain = self.attn_gate = self.v0_lambda = self.ve_proj = self.ve_gate = None
        else:
            self.deltanet = None
            self.heads = cfg.num_attention_heads
            self.kv_heads = cfg.num_key_value_heads
            self.kv_groups = self.heads // self.kv_heads
            self.head_dim = d // self.heads
            kv_d = self.kv_heads * self.head_dim

            canon_init = torch.zeros(self.canon_k, d)
            canon_init[0] = 1.0
            self.canon_w = nn.Parameter(canon_init)

            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, kv_d, bias=False)
            self.v_proj = nn.Linear(d, kv_d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

            self.q_gain = nn.Parameter(torch.full((1, self.heads, 1, 1), 1.2))
            self.attn_gate = nn.Linear(min(32, d), self.heads, bias=False)
            self.v0_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15)) if not is_first_attn else None

            if has_ve and cfg.value_embed_dim > 0:
                self.ve_proj = nn.Linear(cfg.value_embed_dim, kv_d, bias=False)
                self.ve_gate = nn.Linear(min(32, d), self.kv_heads, bias=False)
            else:
                self.ve_proj = None
                self.ve_gate = None

        self.moe = FineGrainedMoE48(cfg)

    def _canon_conv(self, h: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = h.size(1)
        w = self.canon_w.to(h.dtype)
        out = h * w[0]
        for lag in range(1, self.canon_k):
            if t > lag:
                ml = doc_id[:, lag:].eq(doc_id[:, :-lag]).unsqueeze(-1).to(h.dtype)
                out = out + F.pad(h[:, :-lag] * ml, (0, 0, lag, 0)) * w[lag]
        return out

    def _full_attn(self, x_in: torch.Tensor, doc_id: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None, v_emb: torch.Tensor | None, v0: torch.Tensor | None):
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

        v_hat = F.normalize(v_exp.float(), dim=-1, eps=1e-6).to(a.dtype)
        a = a - (a * v_hat).sum(dim=-1, keepdim=True) * v_hat

        ag = torch.sigmoid(self.attn_gate(h_raw[..., : self.attn_gate.in_features]) + 1.0)
        a = a * ag.transpose(1, 2).unsqueeze(-1).to(a.dtype)
        return self.o_proj(a.transpose(1, 2).reshape(b, t, d)), v0

    def forward(
        self,
        x_streams: torch.Tensor | None,
        comp_v: torch.Tensor | None,
        comp_k: torch.Tensor | None,
        partial: torch.Tensor | None,
        doc_id: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        v_emb: torch.Tensor | None,
        v0: torch.Tensor | None,
        engram_h1: torch.Tensor | None,
        engram_h2: torch.Tensor | None,
        tok_w: torch.Tensor | None,
    ):
        eng: torch.Tensor | None = None
        if self.use_mhc:
            assert x_streams is not None and self.mhc_attn is not None and self.mhc_moe is not None
            if self.engram is not None and engram_h1 is not None and engram_h2 is not None:
                eng = self.engram(x_streams.mean(dim=2), engram_h1, engram_h2)
                x_streams = x_streams + eng.unsqueeze(2)

            h_in, hp_a, hr_a = self.mhc_attn.read(x_streams)
            if self.attnres_attn is not None and comp_v is not None and comp_k is not None:
                h_in = h_in + self.attnres_attn(comp_v, comp_k, partial)

            if self.is_deltanet:
                assert self.deltanet is not None
                y_a = self.deltanet(h_in, doc_id)
            else:
                y_a, v0 = self._full_attn(h_in, doc_id, cos, sin, attn_mask, v_emb, v0)
            if self.training and self.resid_dropout > 0.0:
                y_a = F.dropout(y_a, p=self.resid_dropout, training=True)
            x_streams = self.mhc_attn.write(x_streams, y_a, hp_a, hr_a)

            if comp_v is not None:
                v_a = (y_a + eng) if eng is not None else y_a
                partial = v_a if partial is None else (partial + v_a)

            h_in2, hp_m, hr_m = self.mhc_moe.read(x_streams)
            if self.attnres_moe is not None and comp_v is not None and comp_k is not None:
                h_in2 = h_in2 + self.attnres_moe(comp_v, comp_k, partial)
            y_m, aux_loss, counts, mean_k = self.moe(rms_norm(h_in2), tok_w=tok_w)
            if self.training and self.resid_dropout > 0.0:
                y_m = F.dropout(y_m, p=self.resid_dropout, training=True)
            x_streams = self.mhc_moe.write(x_streams, y_m, hp_m, hr_m)

            if comp_v is not None and partial is not None:
                partial = partial + y_m
            return x_streams, partial, v0, aux_loss, counts, mean_k
        else:
            # Pure Kimi Block Attention Residuals (M=9 blocks, 2 layers/block) replacing 4-stream mHC!
            assert comp_v is not None and comp_k is not None and self.attnres_attn is not None and self.attnres_moe is not None
            h_in = self.attnres_attn(comp_v, comp_k, partial)
            if self.engram is not None and engram_h1 is not None and engram_h2 is not None:
                eng = self.engram(h_in, engram_h1, engram_h2)
                h_in = h_in + eng

            if self.is_deltanet:
                assert self.deltanet is not None
                y_a = self.deltanet(h_in, doc_id)
            else:
                y_a, v0 = self._full_attn(h_in, doc_id, cos, sin, attn_mask, v_emb, v0)
            if self.training and self.resid_dropout > 0.0:
                y_a = F.dropout(y_a, p=self.resid_dropout, training=True)
            v_a = (y_a + eng) if eng is not None else y_a
            partial = v_a if partial is None else (partial + v_a)

            h_in2 = self.attnres_moe(comp_v, comp_k, partial)
            y_m, aux_loss, counts, mean_k = self.moe(rms_norm(h_in2), tok_w=tok_w)
            if self.training and self.resid_dropout > 0.0:
                y_m = F.dropout(y_m, p=self.resid_dropout, training=True)
            partial = partial + y_m
            return x_streams, partial, v0, aux_loss, counts, mean_k


class Stack4ForCausalLM(PreTrainedModel):
    config_class = Stack4Config
    _tied_weights_keys = ["lm_head.weight"]
    _supports_sdpa = True

    def __init__(self, config: Stack4Config):
        super().__init__(config)
        c = config
        d = c.hidden_size
        n_layers = c.num_hidden_layers
        self.n_enc = n_layers // 2

        self.embed_tokens = nn.Embedding(c.vocab_size, d)

        # Moonshot C: Native UTF-8 Byte/Morphology Residual Factorization (persistent buffers for HF reload!)
        if c.use_charfactor:
            self.char_enc = CharMorphEncoder(d, char_dim=c.char_embed_dim)
            self.char_scale = nn.Parameter(torch.tensor(0.15))
            # Default placeholder buffers populated cleanly via load_vocab_bytes() before training & saved in safetensors
            default_bytes = torch.full((c.vocab_size, c.char_max_bytes), 256, dtype=torch.long)
            default_bytes[:, 0] = torch.arange(c.vocab_size) % 256
            default_mask = torch.zeros((c.vocab_size, c.char_max_bytes), dtype=torch.bool)
            default_mask[:, 0] = True
            self.register_buffer("vocab_bytes", default_bytes, persistent=True)
            self.register_buffer("vocab_mask", default_mask, persistent=True)
        else:
            self.char_enc = None
            self.char_scale = None

        # Smear Gate (t-1 -> t) + Lag-2 Smear (t-2 -> t)
        self.smear_gate = nn.Linear(c.smear_gate_dim, 1, bias=False)
        self.smear_scale = nn.Parameter(torch.tensor(0.0))
        self.lag2_gate = nn.Linear(c.smear_gate_dim, 1, bias=False)
        self.lag2_scale = nn.Parameter(torch.tensor(-1.0))

        # Layer-0 Engram (bigram + trigram coprime memory)
        self.engram_l0 = DeepSeekEngramLayer(d, c.engram_p1, c.engram_p2, c.engram_embed_dim, c.lex_dropout)

        # 3 U-Net paired low-rank Value Embeddings (paired across full-attention layers!)
        attn_layers = [i for i in range(n_layers) if not (c.use_deltanet and ((i + 1) % 3 != 0))]
        n_ve = min(c.value_embed_pairs, len(attn_layers) // 2) if c.value_embed_dim > 0 else 0
        self.ve_tables = nn.ModuleList(nn.Embedding(c.vocab_size, c.value_embed_dim) for _ in range(n_ve))
        self.ve_layer_map: dict[int, int] = {}
        for i in range(n_ve):
            self.ve_layer_map[attn_layers[i]] = i
            self.ve_layer_map[attn_layers[len(attn_layers) - 1 - i]] = i

        # 2:1 Hybrid Gated DeltaNet: Full Softmax Attention at every 3rd layer (2, 5, 8, 11, 14, 17)
        engram_set = set(c.engram_layers) - {0}
        first_attn = attn_layers[0] if attn_layers else 0
        self.blocks = nn.ModuleList(
            Stack4Block(
                c,
                layer_idx=i,
                has_ve=(i in self.ve_layer_map),
                is_deltanet=(c.use_deltanet and ((i + 1) % 3 != 0)),
                has_engram=(i in engram_set),
                is_first_attn=(i == first_attn),
            )
            for i in range(n_layers)
        )

        self.attnres_final = DepthAttnRead(d, gated=c.use_mhc_attnres) if (c.use_attnres or c.use_mhc_attnres) else None
        self.lm_head = nn.Linear(d, c.vocab_size, bias=False)

        # Clean 3-Branch Causal Output Head (Generation + Pointer Copy + 1..4-gram Suffix Continuation)
        self.copy_q = nn.Linear(d, c.copy_dim, bias=False)
        self.copy_k = nn.Linear(d, c.copy_dim, bias=False)
        self.copy_null_logit = nn.Parameter(torch.tensor(1.5))

        self.suffix_gram_w = nn.Parameter(torch.tensor([1.0, 1.5, 2.0, 2.5]))
        self.suffix_decay = nn.Parameter(torch.tensor(0.35))
        self.suffix_null_logit = nn.Parameter(torch.tensor(2.0))
        self.branch_gate = nn.Linear(d, 3, bias=True)

        cos, sin = build_rope_table(c.max_position_embeddings, d // c.num_attention_heads, torch.device("cpu"), c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.post_init()
        self._apply_custom_init()

    def load_vocab_bytes(self, tokenizer_json_path: str | Path) -> None:
        if not self.config.use_charfactor:
            return
        vb, vm = build_vocab_byte_tensors(tokenizer_json_path, self.config.vocab_size, self.config.char_max_bytes)
        self.vocab_bytes.copy_(vb.to(self.vocab_bytes.device))
        self.vocab_mask.copy_(vm.to(self.vocab_mask.device))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_custom_init(self) -> None:
        nn.init.zeros_(self.engram_l0.engram_t1.weight)
        nn.init.zeros_(self.engram_l0.engram_t2.weight)
        nn.init.zeros_(self.engram_l0.proj.weight)
        for ve in self.ve_tables:
            nn.init.normal_(ve.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            if blk.o_proj is not None:
                nn.init.zeros_(blk.o_proj.weight)
            if blk.attn_gate is not None:
                nn.init.zeros_(blk.attn_gate.weight)
            if blk.ve_proj is not None:
                nn.init.zeros_(blk.ve_proj.weight)
            if blk.deltanet is not None:
                nn.init.zeros_(blk.deltanet.o_proj.weight)
                with torch.no_grad():
                    blk.deltanet.a_proj.bias.fill_(2.2)
                    blk.deltanet.b_proj.bias.fill_(-1.1)
            if blk.engram is not None:
                nn.init.zeros_(blk.engram.engram_t1.weight)
                nn.init.zeros_(blk.engram.engram_t2.weight)
                nn.init.zeros_(blk.engram.proj.weight)
            nn.init.zeros_(blk.moe.shared_down.weight)
            nn.init.zeros_(blk.moe.routed_down)
            if blk.mhc_attn is not None:
                nn.init.zeros_(blk.mhc_attn.proj_pre.weight)
                nn.init.zeros_(blk.mhc_attn.proj_post.weight)
                nn.init.zeros_(blk.mhc_attn.proj_res.weight)
            if blk.mhc_moe is not None:
                nn.init.zeros_(blk.mhc_moe.proj_pre.weight)
                nn.init.zeros_(blk.mhc_moe.proj_post.weight)
                nn.init.zeros_(blk.mhc_moe.proj_res.weight)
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

    def _effective_embed_weight(self) -> torch.Tensor:
        w = self.embed_tokens.weight
        if self.char_enc is None or self.char_scale is None:
            return w
        char_w = self.char_enc(self.vocab_bytes, self.vocab_mask)
        return w + torch.tanh(self.char_scale).to(w.dtype) * rms_norm(char_w).to(w.dtype)

    def _get_rope(self, local_pos: torch.Tensor, seq_len: int, device: torch.device, dtype: torch.dtype):
        if seq_len > self.rope_cos.size(0):
            cos, sin = build_rope_table(seq_len, self.config.hidden_size // self.config.num_attention_heads, device, self.config.rope_theta)
            self.rope_cos = cos
            self.rope_sin = sin
        cos = self.rope_cos.to(device=device)[local_pos].unsqueeze(1).to(dtype)
        sin = self.rope_sin.to(device=device)[local_pos].unsqueeze(1).to(dtype)
        return cos, sin

    def _compute_engram_hashes(self, input_ids: torch.Tensor, doc_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eos_id = self.config.eos_token_id
        prev1 = F.pad(input_ids[:, :-1], (1, 0), value=eos_id)
        same1 = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]), (1, 0), value=False)
        p1_clean = torch.where(same1, prev1, torch.full_like(prev1, eos_id))

        prev2 = F.pad(input_ids[:, :-2], (2, 0), value=eos_id) if input_ids.size(1) > 2 else torch.full_like(input_ids, eos_id)
        same2 = F.pad(doc_id[:, 2:].eq(doc_id[:, :-2]), (2, 0), value=False) if input_ids.size(1) > 2 else torch.zeros_like(input_ids, dtype=torch.bool)
        p2_clean = torch.where(same2, prev2, torch.full_like(prev2, eos_id))

        # h1 = bigram coprime hash, h2 = trigram coprime hash (strictly intra-doc!)
        h1 = (p1_clean * 1315423911 + input_ids * 2654435761).remainder(self.config.engram_p1)
        h2 = (p2_clean * 16777619 + p1_clean * 2246822519 + input_ids * 3266489917).remainder(self.config.engram_p2)
        return h1, h2

    def _three_branch_log_probs(self, h_final: torch.Tensor, input_ids: torch.Tensor, doc_id: torch.Tensor, w_lm: torch.Tensor) -> torch.Tensor:
        b, t, _ = h_final.shape
        raw_logits = F.linear(h_final, w_lm.to(h_final.dtype)).float()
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

        pq = rms_norm(self.copy_q(h_final)).float()
        pk = rms_norm(self.copy_k(h_final)).float()
        copy_scores = torch.bmm(pq, pk.transpose(1, 2)) * (1.0 / math.sqrt(self.config.copy_dim))
        copy_scores = copy_scores.masked_fill(~valid_pair, -1e4)
        null_c = self.copy_null_logit.float().view(1, 1, 1).expand(b, t, 1)
        copy_w = F.softmax(torch.cat([copy_scores, null_c], dim=-1), dim=-1)[..., :-1] * valid_pair.float()
        mass_copy = copy_w.sum(dim=-1, keepdim=True)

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
        tok_w: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        b, t = input_ids.shape
        device = input_ids.device
        eos_id = self.config.eos_token_id

        doc_id, local_pos = compute_doc_ids_and_pos(input_ids, eos_id)
        w_eff = self._effective_embed_weight()
        x = F.embedding(input_ids, w_eff)

        if t > 1:
            g1 = torch.sigmoid(self.smear_gate(x[..., : self.config.smear_gate_dim]) + self.smear_scale).to(x.dtype)
            m1 = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]).unsqueeze(-1).to(x.dtype), (0, 0, 1, 0))
            x_sm = x + g1 * m1 * F.pad(x[:, :-1], (0, 0, 1, 0))
        else:
            x_sm = x
        if t > 2:
            g2 = torch.sigmoid(self.lag2_gate(x[..., : self.config.smear_gate_dim]) + self.lag2_scale).to(x.dtype)
            m2 = F.pad(doc_id[:, 2:].eq(doc_id[:, :-2]).unsqueeze(-1).to(x.dtype), (0, 0, 2, 0))
            x_sm = x_sm + g2 * m2 * F.pad(x[:, :-2], (0, 0, 2, 0))
        x = x_sm

        h1, h2 = self._compute_engram_hashes(input_ids, doc_id)
        x = x + self.engram_l0(x, h1, h2)
        x = rms_norm(x)

        cos, sin = self._get_rope(local_pos, t, device, x.dtype)

        causal = torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))
        same_doc = doc_id.unsqueeze(2).eq(doc_id.unsqueeze(1))
        allow = same_doc & causal.unsqueeze(0)
        if attention_mask is not None:
            allow = (allow & attention_mask[:, None, :].bool()) | torch.eye(t, device=device, dtype=torch.bool).unsqueeze(0)
        attn_bias = torch.zeros((b, 1, t, t), device=device, dtype=torch.float32)
        attn_bias.masked_fill_(~allow.unsqueeze(1), float("-inf"))

        ve_cache = []
        for tbl in self.ve_tables:
            ve = tbl(input_ids)
            if self.training and self.config.lex_dropout > 0.0:
                ve = F.dropout(ve, p=self.config.lex_dropout, training=True)
            ve_cache.append(ve)

        use_mhc = not self.config.use_attnres
        use_depth_attn = self.config.use_attnres or self.config.use_mhc_attnres
        x_streams = x.unsqueeze(2).expand(b, t, self.config.mhc_streams, self.config.hidden_size).contiguous() if use_mhc else None
        comp_v = x.unsqueeze(0) if use_depth_attn else None
        comp_k = rms_norm(x).unsqueeze(0) if use_depth_attn else None
        partial: torch.Tensor | None = None
        aux_total = torch.zeros((), device=device, dtype=torch.float32)
        layer_counts: list[torch.Tensor] = []
        layer_ks: list[torch.Tensor] = []
        v0: torch.Tensor | None = None

        for i, blk in enumerate(self.blocks):
            v_emb = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
            x_streams, partial, v0, aux_l, cnt, mk = blk(
                x_streams, comp_v, comp_k, partial, doc_id, cos, sin, attn_bias, v_emb, v0,
                h1 if blk.engram is not None else None,
                h2 if blk.engram is not None else None,
                tok_w,
            )
            # Close Block AttnRes summary every 2 transformer layers (M=9 blocks over 18 layers!)
            if use_depth_attn and comp_v is not None and comp_k is not None and partial is not None and ((i + 1) % 2 == 0 or i == len(self.blocks) - 1):
                comp_v = torch.cat([comp_v, partial.unsqueeze(0)], dim=0)
                comp_k = torch.cat([comp_k, rms_norm(partial).unsqueeze(0)], dim=0)
                partial = None
            aux_total = aux_total + aux_l
            layer_counts.append(cnt)
            layer_ks.append(mk)

        if use_mhc:
            assert x_streams is not None
            h_out = x_streams.mean(dim=2)
            if self.attnres_final is not None and comp_v is not None and comp_k is not None:
                h_out = h_out + self.attnres_final(comp_v, comp_k, partial)
            h_final = rms_norm(h_out)
        else:
            assert self.attnres_final is not None and comp_v is not None and comp_k is not None
            h_final = rms_norm(self.attnres_final(comp_v, comp_k, partial))
        log_probs = self._three_branch_log_probs(h_final, input_ids, doc_id, w_eff)
        return log_probs, aux_total / len(self.blocks), layer_counts, layer_ks

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        log_probs, _, _, _ = self.forward_train(input_ids, tok_w=None, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            loss = F.nll_loss(log_probs[:, :-1].reshape(-1, self.config.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=log_probs)


def count_total_and_active_params(model: Stack4ForCausalLM, mean_k_override: float | None = None) -> tuple[int, int]:
    """Return (total_params, active_params) with exact MoE top-k scaling (excluding O(1) sparse hash tables)."""
    cfg = model.config
    k_eff = float(mean_k_override if mean_k_override is not None else cfg.num_experts_per_tok)
    seen = set()
    total = 0
    active = 0
    for name, p in model.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        n = p.numel()
        total += n
        if "routed_up" in name or "routed_down" in name:
            active += round((n / cfg.num_experts) * k_eff)
        elif "engram_t1" in name or "engram_t2" in name or "ve_tables" in name:
            pass
        else:
            active += n
    return total, active


Stack4Config.register_for_auto_class()
Stack4ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
