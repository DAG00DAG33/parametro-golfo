"""Stack 2 (Performing Dense Baseline + AdEMAMix A/B architecture) for Parámetro golfo.

Clean, self-contained implementation combining proven dense architectural ideas from
modded-nanogpt and open Parámetro golfo submissions (with full attribution to
Tramontana #81, Pícaro #82, Cauce Léxico #48, NorMuon V4 #67, and Brétema #75–#77):

  - 16L, d=640, GQA 10Q/5KV (head_dim=64), xIELU MLP (ffn=2912 -> ~97.4M params)
  - Intra-document causal masking + per-document RoPE reset at <eos> (id=1)
  - Smear Gate (t-1 -> t) + Lag-2 Smear (t-2 -> t), strictly <eos>-blocked
  - Collision-free Dual Coprime BigramHash (65521x32 + 65519x32), strictly <eos>-blocked
  - 3 U-Net paired low-rank Value Embeddings (16384x64) + Value Residual (v0)
  - U-Net macro skip connections + x0 residual mixing
  - CanonConv (k=4 causal depthwise conv), strictly <eos>-masked per document
  - Split Q/K/V, QK-Norm + learnable q_gain, XSA (Exclusive Self-Attention), Gated Attention
  - Zero-initialized o_proj & mlp.down + logit softcap (±30)
  - 3-Branch Causal Output Head: Generation + Intra-Doc Pointer Copy + 1..4-gram Suffix Continuation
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
    """Assign document IDs (incrementing AT each <eos>, matching prefix_token_id=1)
    and per-document local positions (resetting to 0 at every <eos>)."""
    b, t = input_ids.shape
    is_start = input_ids.eq(eos_id)
    doc_id = is_start.cumsum(dim=-1)
    pos_global = torch.arange(t, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(b, t)
    start_pos = torch.where(is_start, pos_global, torch.zeros_like(pos_global))
    doc_start, _ = start_pos.cummax(dim=-1)
    local_pos = pos_global - doc_start
    return doc_id, local_pos


class Stack2Config(PretrainedConfig):
    model_type = "stack2_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 10,
        num_key_value_heads: int = 5,
        intermediate_size: int = 2912,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        logit_softcap: float = 30.0,
        value_embed_dim: int = 64,
        value_embed_pairs: int = 3,
        smear_gate_dim: int = 16,
        bigram_p1: int = 65521,
        bigram_p2: int = 65519,
        bigram_embed_dim: int = 32,
        copy_dim: int = 64,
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
        self.intermediate_size = intermediate_size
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


class Stack2Block(nn.Module):
    def __init__(self, cfg: Stack2Config, layer_idx: int, has_ve: bool):
        super().__init__()
        d = cfg.hidden_size
        self.layer_idx = layer_idx
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.kv_groups = self.heads // self.kv_heads
        self.head_dim = d // self.heads
        kv_d = self.kv_heads * self.head_dim

        # CanonConv (k=4 causal depthwise conv, identity-initialized, strictly intra-doc masked)
        canon_init = torch.zeros(4, d)
        canon_init[0] = 1.0
        self.canon_w = nn.Parameter(canon_init)

        # Split Q, K, V for clean NorMuon spectral orthogonalization
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_d, bias=False)
        self.v_proj = nn.Linear(d, kv_d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.q_gain = nn.Parameter(torch.full((1, self.heads, 1, 1), 1.2))
        self.attn_gate = nn.Linear(min(32, d), self.heads, bias=False)

        # Value residual from layer 0 (v0) into layers 1..L-1
        if layer_idx > 0:
            self.v0_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))
        else:
            self.v0_lambda = None

        # Optional U-Net paired low-rank Value Embedding
        self.has_ve = has_ve
        if has_ve and cfg.value_embed_dim > 0:
            self.ve_proj = nn.Linear(cfg.value_embed_dim, kv_d, bias=False)
            self.ve_gate = nn.Linear(min(32, d), self.kv_heads, bias=False)
        else:
            self.ve_proj = None
            self.ve_gate = None

        # xIELU MLP (2 matrices + 2 learnable smoothness scalars)
        self.up = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, d, bias=False)
        self.xielu_ap = nn.Parameter(torch.tensor(0.43))
        self.xielu_an = nn.Parameter(torch.tensor(0.0))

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

    def _xielu(self, z: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.xielu_ap).to(z.dtype)
        an = F.softplus(self.xielu_an).to(z.dtype)
        pos = ap * z.square() + 0.5 * z
        zc = z.clamp(max=0.0)
        neg = an * (torch.expm1(zc) - zc) + 0.5 * z
        return torch.where(z > 0, pos, neg)

    def forward(
        self,
        x: torch.Tensor,
        doc_id: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        v_emb: torch.Tensor | None,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        h_raw = rms_norm(x)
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

        # Exclusive Self-Attention (XSA): project out component parallel to own value vector
        v_hat = F.normalize(v_exp.float(), dim=-1, eps=1e-6).to(a.dtype)
        a = a - (a * v_hat).sum(dim=-1, keepdim=True) * v_hat

        # Gated Attention (per-head sigmoid output gate, centered ~0.73 at init via +1.0 bias)
        ag = torch.sigmoid(self.attn_gate(h_raw[..., : self.attn_gate.in_features]) + 1.0)
        a = a * ag.transpose(1, 2).unsqueeze(-1).to(a.dtype)

        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, d))
        x = x + self.down(self._xielu(self.up(rms_norm(x))))
        return x, v0


class Stack2ForCausalLM(PreTrainedModel):
    config_class = Stack2Config
    _tied_weights_keys = ["lm_head.weight"]
    _supports_sdpa = True

    def __init__(self, config: Stack2Config):
        super().__init__(config)
        c = config
        d = c.hidden_size
        n_layers = c.num_hidden_layers
        self.n_enc = n_layers // 2

        self.embed_tokens = nn.Embedding(c.vocab_size, d)

        # Smear Gate (t-1 -> t) + Lag-2 Smear (t-2 -> t), both strictly <eos>-blocked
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
            Stack2Block(c, layer_idx=i, has_ve=(i in self.ve_layer_map)) for i in range(n_layers)
        )

        # x0 residual mixing & U-Net macro skips
        self.resid_lambdas = nn.Parameter(torch.ones(n_layers))
        self.x0_lambdas = nn.Parameter(torch.full((n_layers,), 0.1))
        self.skip_weights = nn.Parameter(torch.zeros(self.n_enc))

        # Generation head (weight-tied with embed_tokens)
        self.lm_head = nn.Linear(d, c.vocab_size, bias=False)

        # 3-Branch Causal Copy + 1..4-gram Suffix Continuation Head
        self.copy_q = nn.Linear(d, c.copy_dim, bias=False)
        self.copy_k = nn.Linear(d, c.copy_dim, bias=False)
        self.copy_null_logit = nn.Parameter(torch.tensor(2.0))

        self.suffix_gram_w = nn.Parameter(torch.tensor([1.0, 1.5, 2.0, 2.5]))
        self.suffix_decay = nn.Parameter(torch.tensor(0.35))
        self.suffix_null_logit = nn.Parameter(torch.tensor(2.5))

        # 3-way branch mixer [gen, copy, suffix], initialized favoring generation
        self.branch_gate = nn.Linear(d, 3, bias=True)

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
            nn.init.zeros_(blk.down.weight)
            nn.init.zeros_(blk.attn_gate.weight)
            if blk.ve_proj is not None:
                nn.init.zeros_(blk.ve_proj.weight)
        nn.init.zeros_(self.branch_gate.weight)
        with torch.no_grad():
            self.branch_gate.bias.copy_(torch.tensor([2.5, -0.5, -0.5]))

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

    def _three_branch_log_probs(
        self,
        h_final: torch.Tensor,
        input_ids: torch.Tensor,
        doc_id: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = h_final.shape
        v_size = self.config.vocab_size

        # Branch 1: Generation probabilities (softcapped)
        raw_logits = self.lm_head(h_final).float()
        cap = self.config.logit_softcap
        if cap and cap > 0:
            raw_logits = cap * torch.tanh(raw_logits / cap)
        p_gen = F.softmax(raw_logits, dim=-1)

        if t <= 1:
            return torch.log(p_gen.clamp_min(1e-7))

        # Strictly causal intra-document mask: j < i and doc_id[j] == doc_id[i]
        idx = torch.arange(t, device=input_ids.device)
        strict_causal = idx.unsqueeze(1) > idx.unsqueeze(0)  # [T, T], True iff i > j
        same_doc = doc_id.unsqueeze(2).eq(doc_id.unsqueeze(1))  # [B, T, T]
        valid_pair = same_doc & strict_causal.unsqueeze(0)  # [B, T, T]

        # Continuation token for earlier position j (< i) is input_ids[j + 1] (strictly <= i -> zero future leak!)
        next_ids = torch.cat([input_ids[:, 1:], input_ids[:, -1:]], dim=1)  # [B, T]
        next_ids_exp = next_ids.unsqueeze(1).expand(b, t, t)  # [B, T, T]

        # Branch 2: Causal Pointer Copy (attend to h_j for j < i, copy x_{j+1})
        pq = rms_norm(self.copy_q(h_final)).float()
        pk = rms_norm(self.copy_k(h_final)).float()
        copy_scores = torch.bmm(pq, pk.transpose(1, 2)) * (1.0 / math.sqrt(self.config.copy_dim))
        copy_scores = copy_scores.masked_fill(~valid_pair, -1e4)
        null_c = self.copy_null_logit.float().view(1, 1, 1).expand(b, t, 1)
        copy_probs_all = F.softmax(torch.cat([copy_scores, null_c], dim=-1), dim=-1)
        copy_w = copy_probs_all[..., :-1] * valid_pair.float()  # [B, T, T]
        mass_copy = copy_w.sum(dim=-1, keepdim=True)  # [B, T, 1]

        p_copy = torch.zeros_like(p_gen)
        p_copy.scatter_add_(dim=-1, index=next_ids_exp, src=copy_w)

        # Branch 3: Exact 1..4-gram Causal Suffix Continuation (strictly intra-doc, j < i)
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

        suf_scores = (
            gw[0] * m1.float()
            + gw[1] * m2.float()
            + gw[2] * m3.float()
            + gw[3] * m4.float()
            + recency
        )
        suf_scores = suf_scores.masked_fill(~m1, -1e4)
        null_s = self.suffix_null_logit.float().view(1, 1, 1).expand(b, t, 1)
        suf_probs_all = F.softmax(torch.cat([suf_scores, null_s], dim=-1), dim=-1)
        suf_w = suf_probs_all[..., :-1] * m1.float()  # [B, T, T]
        mass_suf = suf_w.sum(dim=-1, keepdim=True)  # [B, T, 1]

        p_suf = torch.zeros_like(p_gen)
        p_suf.scatter_add_(dim=-1, index=next_ids_exp, src=suf_w)

        # Blend 3 branches cleanly so total vocab probability sums to EXACTLY 1.000000
        gates = F.softmax(self.branch_gate(h_final).float(), dim=-1)  # [B, T, 3]
        g_copy = gates[..., 1:2]
        g_suf = gates[..., 2:3]
        w_gen = (1.0 - g_copy * mass_copy - g_suf * mass_suf).clamp(min=1e-6)

        probs = w_gen * p_gen + g_copy * p_copy + g_suf * p_suf
        return torch.log(probs.clamp_min(1e-7))

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        b, t = input_ids.shape
        device = input_ids.device
        eos_id = self.config.eos_token_id

        doc_id, local_pos = compute_doc_ids_and_pos(input_ids, eos_id)
        x = self.embed_tokens(input_ids)

        # Smear Gate (t-1 -> t) & Lag-2 Smear (t-2 -> t), strictly <eos>-blocked
        if t > 1:
            g1 = torch.sigmoid(self.smear_gate(x[..., : self.config.smear_gate_dim]) + self.smear_scale).to(x.dtype)
            same1 = doc_id[:, 1:].eq(doc_id[:, :-1]).unsqueeze(-1).to(x.dtype)
            x_prev1 = F.pad(x[:, :-1], (0, 0, 1, 0))
            m1 = F.pad(same1, (0, 0, 1, 0))
            x_smeared = x + g1 * m1 * x_prev1
        else:
            x_smeared = x

        if t > 2:
            g2 = torch.sigmoid(self.lag2_gate(x[..., : self.config.smear_gate_dim]) + self.lag2_scale).to(x.dtype)
            same2 = doc_id[:, 2:].eq(doc_id[:, :-2]).unsqueeze(-1).to(x.dtype)
            x_prev2 = F.pad(x[:, :-2], (0, 0, 2, 0))
            m2 = F.pad(same2, (0, 0, 2, 0))
            x_smeared = x_smeared + g2 * m2 * x_prev2
        x = x_smeared

        # Collision-free Dual Coprime BigramHash (65521x32 + 65519x32), strictly <eos>-blocked
        prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=eos_id)
        same_bg = F.pad(doc_id[:, 1:].eq(doc_id[:, :-1]), (1, 0), value=False)
        prev_clean = torch.where(same_bg, prev_ids, torch.full_like(prev_ids, eos_id))
        h1 = (prev_clean * 1315423911 + input_ids * 2654435761).remainder(self.config.bigram_p1)
        h2 = (prev_clean * 2246822519 + input_ids * 3266489917).remainder(self.config.bigram_p2)
        bg = torch.cat([self.bigram_emb1(h1), self.bigram_emb2(h2)], dim=-1)
        bg_g = torch.sigmoid(self.bigram_gate(x[..., : self.bigram_gate.in_features])).to(x.dtype)
        x = x + bg_g * self.bigram_proj(bg)

        x = rms_norm(x)
        x0 = x

        cos, sin = self._get_rope(local_pos, t, device, x.dtype)

        # Intra-document causal attention mask
        causal = torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))
        same_doc = doc_id.unsqueeze(2).eq(doc_id.unsqueeze(1))
        allow = same_doc & causal.unsqueeze(0)
        if attention_mask is not None:
            allow = allow & attention_mask[:, None, :].bool()
        attn_bias = torch.zeros((b, 1, t, t), device=device, dtype=torch.float32)
        attn_bias.masked_fill_(~allow.unsqueeze(1), float("-inf"))

        ve_cache = [tbl(input_ids) for tbl in self.ve_tables]

        enc_states: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        for i, blk in enumerate(self.blocks):
            if i >= self.n_enc:
                mirror = self.config.num_hidden_layers - 1 - i
                x = x + self.skip_weights[mirror].to(x.dtype) * enc_states[mirror]
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            v_emb = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
            x, v0 = blk(x, doc_id, cos, sin, attn_bias, v_emb, v0)
            if i < self.n_enc:
                enc_states.append(x)

        h_final = rms_norm(x)
        log_probs = self._three_branch_log_probs(h_final, input_ids, doc_id)

        loss = None
        if labels is not None:
            loss = F.nll_loss(log_probs[:, :-1].reshape(-1, self.config.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=log_probs)


def count_params(model: nn.Module) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


Stack2Config.register_for_auto_class()
Stack2ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
