"""Phase 2: Gemma 3 1B QLoRA fine-tuning and A/B evaluation.

Modules
-------
``config``     - hyper-parameters shared by the trainer and the evaluator
``dataset``    - window loading, stratification and the masked loss
``train_gemma3`` - the QLoRA training loop
``adapter``    - the closed-loop ``Gemma3RedPolicy`` + adapter (de)serialisation
"""
from __future__ import annotations

from .config import (
    GEMMA_RED_ACT_TOKEN_IDS,
    GEMMA_UNUSED_TOKEN_IDS,
    ModelConfig,
    TrainConfig,
)

__all__ = [
    "GEMMA_RED_ACT_TOKEN_IDS",
    "GEMMA_UNUSED_TOKEN_IDS",
    "ModelConfig",
    "TrainConfig",
]
