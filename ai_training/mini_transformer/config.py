"""Hyper-parameters for the Mini-Transformer baseline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class ModelConfig:
    """Architecture of the causal Transformer.

    Defaults give ~4.56M parameters, inside the 3M-5M budget for Phase 1.
    ``d_ff=640`` is a 2.5x expansion of ``d_model``; the 4x expansion that
    would reach ``d_ff=1024`` pushes the model to 6.3M parameters, which is
    outside the budget.
    """

    vocab_size: int = 63
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 640
    max_seq_len: int = 384
    dropout: float = 0.1
    rope_theta: float = 10_000.0
    tie_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class TrainConfig:
    """Optimisation schedule."""

    epochs: int = 4
    batch_size: int = 128
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 400
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 1234
    max_minutes: float = 18.0
    eval_every: int = 1
    num_workers: int = 2
    ema_decay: float = 0.0
    log_every: int = 200
    device: str = "cuda:0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
