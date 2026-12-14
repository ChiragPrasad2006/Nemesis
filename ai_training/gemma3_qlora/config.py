"""Hyper-parameters and shared constants for the Phase 2 Gemma 3 1B QLoRA run.

Everything that both the trainer (:mod:`ai_training.gemma3_qlora.train_gemma3`)
and the evaluator (:mod:`ai_training.gemma3_qlora.adapter`) need to agree on
lives here, so the two can never drift apart.

Vocabulary
----------
The boxing vocabulary is 63 symbols. In the Gemma 3 tokenizer those symbols
are the *unused* tokens ``<unused0> .. <unused62>``, which occupy the
contiguous Gemma ids 6..68. A boxing token id ``i`` therefore maps to the
Gemma id ``i + GEMMA_UNUSED_BASE``. The 21 RED_ACT candidates are the boxing
ids 0..20 -> Gemma ids 6..26.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from ..paths import resolve_base_model_path

#: Gemma tokenizer id of ``<unused0>``; boxing id ``i`` -> Gemma id ``i + 6``.
GEMMA_UNUSED_BASE = 6

#: Gemma ids of the 63 trainable boxing tokens ``<unused0>..<unused62>``.
GEMMA_UNUSED_TOKEN_IDS: Tuple[int, ...] = tuple(range(GEMMA_UNUSED_BASE, GEMMA_UNUSED_BASE + 63))

#: Gemma ids of the 21 RED_ACT candidates ``<unused0>..<unused20>``.
GEMMA_RED_ACT_TOKEN_IDS: Tuple[int, ...] = tuple(range(GEMMA_UNUSED_BASE, GEMMA_UNUSED_BASE + 21))

#: The model that is fine-tuned. It is a *pretrained* (not instruction-tuned)
#: checkpoint, so no chat template is involved.
MODEL_PATH = resolve_base_model_path()

#: All LoRA target projections (attention + MLP).
LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

#: Name of the input-embedding module inside ``Gemma3ForCausalLM``.
EMBED_MODULE_NAME = "model.embed_tokens"


@dataclass
class ModelConfig:
    """Quantisation + PEFT configuration.

    4-bit NF4 with double quantisation and a bf16 compute dtype keeps the
    1B model (and its 262 144-row embedding table) inside 8 GB of VRAM while
    leaving the compute in bf16.
    """

    model_path: str = MODEL_PATH
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    attn_implementation: str = "eager"

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"

    #: Trainable embedding rows - exactly the 63 boxing tokens.
    trainable_token_indices: Tuple[int, ...] = GEMMA_UNUSED_TOKEN_IDS

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["trainable_token_indices"] = list(self.trainable_token_indices)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in payload.items() if k in known}
        if "trainable_token_indices" in kwargs:
            kwargs["trainable_token_indices"] = tuple(kwargs["trainable_token_indices"])
        return cls(**kwargs)


@dataclass
class TrainConfig:
    """Optimisation schedule for the QLoRA run.

    ``micro_batch_size * grad_accum == effective_batch_size == 32``.
    """

    max_train_samples: int = 80_000
    max_steps: int = 2_500
    full_epoch: bool = False

    micro_batch_size: int = 2
    grad_accum: int = 16
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.95
    max_grad_norm: float = 1.0
    optimizer: str = "paged_adamw_8bit"

    eval_every: int = 500
    eval_samples: int = 2_000
    log_every: int = 10
    save_total_limit: int = 2

    seed: int = 1234
    num_workers: int = 0
    device: str = "cuda:0"

    #: Gradient checkpointing is enabled only when VRAM demands it.
    gradient_checkpointing: bool = False
    #: VRAM ceiling (GB) above which gradient checkpointing is switched on.
    vram_budget_gb: float = 6.5
    #: Wall-clock budget for the run (0 = no limit).
    max_minutes: float = 0.0

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class EvalConfig:
    """Closed-loop evaluation settings (mirrors the Phase 1 evaluator)."""

    bouts: int = 160
    temperature: float = 0.3
    seed: int = 20240
    #: The Phase 1 reference numbers this run is compared against.
    teacher_win_rate: float = 0.731
    mini_transformer_win_rate: float = 0.7375
    mini_transformer_adaptive_early: float = 0.0568
    mini_transformer_adaptive_late: float = 0.2420

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
