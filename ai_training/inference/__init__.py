"""Phase 3 inference package: GGUF engine, IPC protocol, server, benchmarks."""
from .engine import (  # noqa: F401
    Gemma3GGUFEngine,
    StepResult,
    available_models,
    gated_action_ids,
    resolve_model_path,
)
