"""Stack 1 (modded-nanogpt algorithmic core) for Parámetro golfo.

Combines modded-nanogpt's FLOP-efficient architectural improvements:
  - Intra-document causal attention masking + per-document RoPE reset at <eos> (id=1)
  - Separate Q, K, V projections (for clean spectral orthogonalization in NorMuon)
  - QK-Norm (RMSNorm on Q & K after RoPE) + learnable per-head attention scale
  - Zero-initialized residual output projections (attn.proj & mlp.down)
  - Logit softcapping: c * tanh(logits / c)
  - U-Net macro skip connections (encoder -> mirrored decoder) + x0 residual mixing
  - Low-rank U-Net paired Value Embeddings (O(1) lexical shortcut into Attention V)
  - Smear Gate (gated t-1 -> t token mixing right after embeddings, blocked at <eos>)
  - ReLU^2 MLP + parameter-free RMSNorm
  - Optional Bigram Hash lexical memory table (reset at <eos>, gated injection)
"""
from __future__ import annotations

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
    # x: [B, H, T, Dh], cos/sin: [B, 1, T, Dh]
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
    # Track start position of the current document via cummax over positions where is_start is True
    start_pos = torch.where(is_start, pos_global, torch.zeros_like(pos_global))
    doc_start, _ = start_pos.cummax(dim=-1)
    local_pos = pos_global - doc_start
    return doc_id, local_pos


class Stack1Config(PretrainedConfig):
    model_type = "stack1_nanogpt"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 2880,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        logit_softcap: float = 30.0,
        value_embed_dim: int = 64,
        value_embed_pairs: int = 3,
        smear_gate_dim: int = 16,
        bigram_hash_size: int = 0,
        bigram_embed_dim: int = 64,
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
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.logit_softcap = logit_softcap
        self.value_embed_dim = value_embed_dim
        self.value_embed_pairs = value_embed_pairs
        self.smear_gate_dim = smear_gate_dim
        self.bigram_hash_size = bigram_hash_size
        self.bigram_embed_dim = bigram_embed_dim


class Stack1Block(nn.Module):
    def __init__(self, cfg: Stack1Config, has_ve: bool):
        super().__init__()
        d = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.head_dim = d // self.heads

        # Split Q, K, V so NorMuon orthogonalizes each projection independently
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        # Learnable per-head Q scaling after QK-Norm (initialized slightly > 1 for sharper early attention)
        self.q_gain = nn.Parameter(torch.full((1, self.heads, 1, 1), 1.2))

        # Optional low-rank Value Embedding projection + input-dependent per-head gate
        self.has_ve = has_ve
        if has_ve and cfg.value_embed_dim > 0:
            self.ve_proj = nn.Linear(cfg.value_embed_dim, d, bias=False)
            self.ve_gate = nn.Linear(min(32, d), self.heads, bias=False)
        else:
            self.ve_proj = None
            self.ve_gate = None

        # ReLU^2 MLP (2 matrices, full width)
        self.up = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        v_emb: torch.Tensor | None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = rms_norm(x)

        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)

        if v_emb is not None and self.ve_proj is not None and self.ve_gate is not None:
            ve = self.ve_proj(rms_norm(v_emb)).view(b, t, self.heads, self.head_dim).transpose(1, 2)
            # Gate centered around 0 -> sigmoid(0)*2 = 1 at init, wait: use sigmoid(-1.5) for smooth start
            g = torch.sigmoid(self.ve_gate(h[..., : self.ve_gate.in_features]) - 1.0)  # [B, T, H]
            g = g.transpose(1, 2).unsqueeze(-1).to(v.dtype)
            v = v + g * ve

        # Apply RoPE then QK-Norm (RMSNorm on Q & K)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        q = rms_norm(q) * self.q_gain.to(q.dtype)
        k = rms_norm(k)

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.to(q.dtype), is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, d))
        x = x + self.down(F.relu(self.up(rms_norm(x))).square())
        return x


class Stack1ForCausalLM(PreTrainedModel):
    config_class = Stack1Config
    _tied_weights_keys = ["lm_head.weight"]
    _supports_sdpa = True

    def __init__(self, config: Stack1Config):
        super().__init__(config)
        c = config
        d = c.hidden_size
        n_layers = c.num_hidden_layers
        self.n_enc = n_layers // 2

        self.embed_tokens = nn.Embedding(c.vocab_size, d)

        # Smear Gate (gated t-1 -> t mixing)
        if c.smear_gate_dim > 0:
            self.smear_gate = nn.Linear(c.smear_gate_dim, 1, bias=False)
            self.smear_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.smear_gate = None
            self.smear_scale = None

        # Optional Bigram Hash lexical memory table
        if c.bigram_hash_size > 0 and c.bigram_embed_dim > 0:
            self.bigram_emb = nn.Embedding(c.bigram_hash_size, c.bigram_embed_dim)
            self.bigram_proj = nn.Linear(c.bigram_embed_dim, d, bias=False)
            self.bigram_gate = nn.Linear(min(32, d), 1, bias=False)
        else:
            self.bigram_emb = None
            self.bigram_proj = None
            self.bigram_gate = None

        # Low-rank U-Net paired Value Embeddings (shared between layer i and layer L-1-i)
        n_ve = min(c.value_embed_pairs, self.n_enc) if c.value_embed_dim > 0 else 0
        self.ve_tables = nn.ModuleList(nn.Embedding(c.vocab_size, c.value_embed_dim) for _ in range(n_ve))
        self.ve_layer_map: dict[int, int] = {}
        for i in range(n_ve):
            self.ve_layer_map[i] = i
            self.ve_layer_map[n_layers - 1 - i] = i

        self.blocks = nn.ModuleList(
            Stack1Block(c, has_ve=(i in self.ve_layer_map)) for i in range(n_layers)
        )

        # x0 residual mixing & U-Net macro skip scalars
        self.resid_lambdas = nn.Parameter(torch.ones(n_layers))
        self.x0_lambdas = nn.Parameter(torch.full((n_layers,), 0.1))
        self.skip_weights = nn.Parameter(torch.zeros(self.n_enc))

        self.lm_head = nn.Linear(d, c.vocab_size, bias=False)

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
        # Zero-init residual output projections (modded-nanogpt identity start)
        for blk in self.blocks:
            nn.init.zeros_(blk.o_proj.weight)
            nn.init.zeros_(blk.down.weight)
            if blk.ve_gate is not None:
                nn.init.zeros_(blk.ve_gate.weight)
        if self.smear_gate is not None:
            nn.init.zeros_(self.smear_gate.weight)
        if self.bigram_gate is not None:
            nn.init.zeros_(self.bigram_gate.weight)
        if self.bigram_emb is not None:
            nn.init.normal_(self.bigram_emb.weight, mean=0.0, std=0.02)
        for tbl in self.ve_tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def _get_rope(self, local_pos: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.size(0):
            cos, sin = build_rope_table(
                seq_len,
                self.config.hidden_size // self.config.num_attention_heads,
                local_pos.device,
                self.config.rope_theta,
            )
            self.rope_cos = cos
            self.rope_sin = sin
        cos = self.rope_cos[local_pos].unsqueeze(1)  # [B, 1, T, Dh]
        sin = self.rope_sin[local_pos].unsqueeze(1)
        return cos, sin

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        b, t = input_ids.shape
        eos_id = self.config.eos_token_id

        # 1. Intra-document IDs & per-doc RoPE positions
        doc_id, local_pos = compute_doc_ids_and_pos(input_ids, eos_id)
        cos, sin = self._get_rope(local_pos, t)

        # Build block-diagonal causal attention bias [B, 1, T, T] (float additive mask for fast Cutlass SDPA)
        causal = torch.ones((t, t), device=input_ids.device, dtype=torch.bool).tril()
        same_doc = doc_id[:, :, None].eq(doc_id[:, None, :])
        mask = same_doc & causal.unsqueeze(0)
        if attention_mask is not None:
            valid_kv = attention_mask.bool()[:, None, :]
            mask = mask & valid_kv
            eye = torch.eye(t, device=input_ids.device, dtype=torch.bool).unsqueeze(0)
            mask = mask | eye
        attn_bias = torch.zeros((b, 1, t, t), device=input_ids.device, dtype=torch.float32)
        attn_mask = attn_bias.masked_fill(~mask.unsqueeze(1), float("-inf"))

        # 2. Embeddings + Smear Gate + optional Bigram Hash
        x = rms_norm(self.embed_tokens(input_ids))

        if self.smear_gate is not None and t > 1:
            g_in = x[:, 1:, : self.smear_gate.in_features]
            gate = torch.sigmoid(self.smear_gate(g_in)) * torch.sigmoid(self.smear_scale.to(x.dtype))
            # Block smear across <eos> (where current token is <eos> OR previous token is <eos> starting new doc)
            not_boundary = input_ids[:, 1:].ne(eos_id).unsqueeze(-1)
            prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
            smear_add = torch.zeros_like(x)
            smear_add[:, 1:] = (gate * not_boundary).to(x.dtype) * prev_x[:, 1:]
            x = x + smear_add

        if self.bigram_emb is not None and self.bigram_proj is not None and self.bigram_gate is not None:
            prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=eos_id)
            prev_ids = prev_ids.masked_fill(input_ids.eq(eos_id), eos_id)
            pair_idx = ((prev_ids.long() * 64513) ^ (input_ids.long() * 92821)) % self.config.bigram_hash_size
            b_vec = self.bigram_proj(rms_norm(self.bigram_emb(pair_idx).to(x.dtype)))
            b_gate = torch.sigmoid(self.bigram_gate(x[..., : self.bigram_gate.in_features]) - 1.5).to(x.dtype)
            x = x + b_gate * b_vec

        x0 = rms_norm(x)

        # Precompute low-rank Value Embeddings once per unique table
        ve_cache = [tbl(input_ids).to(x.dtype) for tbl in self.ve_tables]

        # 3. Transformer blocks with U-Net macro skips & x0 mixing
        skips: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            if i >= self.n_enc and skips:
                sw = self.skip_weights[i - self.n_enc].to(x.dtype)
                x = x + sw * skips.pop()
            rl = self.resid_lambdas[i].to(x.dtype)
            xl = self.x0_lambdas[i].to(x.dtype)
            x = rl * x + xl * x0
            ve = ve_cache[self.ve_layer_map[i]] if i in self.ve_layer_map else None
            x = blk(x, cos, sin, attn_mask, ve)
            if i < self.n_enc:
                skips.append(x)

        # 4. Output head + Logit Softcapping
        logits = self.lm_head(rms_norm(x))
        cap = self.config.logit_softcap
        if cap and cap > 0:
            logits = cap * torch.tanh(logits.float() / cap)
        else:
            logits = logits.float()

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)


def count_params(model: nn.Module) -> int:
    """Count unique parameters (handling weight tying automatically via nn.Module.parameters())."""
    return sum(p.numel() for p in model.parameters())


Stack1Config.register_for_auto_class()
Stack1ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
