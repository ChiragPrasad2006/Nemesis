"""Pre-LN causal Transformer over the 63-token boxing vocabulary.

Design notes
------------
* Pre-LN blocks (GPT-2 / LLaMA style) train stably at this depth.
* Rotary position embeddings: the closed-loop adapter replays a *sliding*
  window of turns, so absolute positions must not be baked into the weights.
  RoPE keeps relative offsets correct when the window shifts.
* The RED_ACT target always lives at a fixed offset inside its 9-token turn
  block, so the model only ever has to predict one class of token; the loss is
  computed exclusively on those positions (see :func:`masked_lm_loss`).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def build_rope_cache(
    head_dim: int, max_seq_len: int, theta: float, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)`` tables of shape ``(max_seq_len, head_dim // 2)``."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim // 2)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to ``x`` of shape ``(B, H, T, head_dim)``."""
    t = x.shape[-2]
    cos = cos[:t].view(1, 1, t, -1)
    sin = sin[:t].view(1, 1, t, -1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * x).to(dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.dropout(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.resid_dropout(self.attn(self.attn_norm(x), cos, sin))
        x = x + self.resid_dropout(self.mlp(self.ffn_norm(x)))
        return x


class MiniTransformer(nn.Module):
    """Causal LM over the 63 boxing tokens."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = (
            nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if not cfg.tie_embeddings
            else self.embed_tokens
        )
        self.apply(self._init_weights)
        # RoPE cache is rebuilt per-device/dtype in :meth:`_rope`.
        self._rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._rope_key: Optional[Tuple] = None

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        if self._rope_cache is None or self._rope_key != key:
            self._rope_cache = build_rope_cache(
                self.cfg.head_dim, self.cfg.max_seq_len, self.cfg.rope_theta, device, dtype
            )
            self._rope_key = key
        return self._rope_cache

    def forward(
        self,
        input_ids: torch.Tensor,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """Return logits ``(B, T, vocab_size)``."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        b, t = input_ids.shape
        assert t <= self.cfg.max_seq_len, f"sequence too long: {t} > {self.cfg.max_seq_len}"
        x = self.embed_dropout(self.embed_tokens(input_ids))
        cos, sin = self._rope(x.device, x.dtype)
        if position_offset:
            cos = torch.roll(cos, -position_offset, dims=0)
            sin = torch.roll(sin, -position_offset, dims=0)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.final_norm(x)
        return self.lm_head(x)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only)
        )


def masked_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, int]:
    """Causal-LM loss restricted to the positions flagged in ``loss_mask``.

    Causal shifting: ``logits[:, :-1]`` predicts ``input_ids[:, 1:]``, therefore
    the mask applied to the *labels* must also be shifted by one
    (``loss_mask[:, 1:]``). A mask bit at position ``i`` marks the token that
    must be predicted from the logits at position ``i - 1``.

    Returns ``(summed_loss, n_tokens)`` where the caller divides by ``n_tokens``
    to get a mean, and ``n_tokens == 0`` when nothing is supervised.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].contiguous()

    flat_logits = shift_logits.view(-1, shift_logits.size(-1)).float()
    flat_labels = shift_labels.view(-1).clone()
    flat_labels[~shift_mask.view(-1).bool()] = ignore_index
    token_losses = F.cross_entropy(
        flat_logits, flat_labels, reduction="sum", ignore_index=ignore_index
    )
    n = int(shift_mask.sum().item())
    return token_losses, n


def build_model(cfg: ModelConfig, device: Optional[torch.device] = None) -> MiniTransformer:
    model = MiniTransformer(cfg)
    if device is not None:
        model = model.to(device)
    return model
