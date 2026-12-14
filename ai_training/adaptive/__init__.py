"""Phase 5: post-battle adaptive learning pipeline.

Modules
-------
``relabel_bout``     - mistake relabeling + 75/25 experience-replay mixing
``adapt_model``      - fast anti-forgetting QLoRA update + Q4_K_M export
``eval_adaptation``  - controlled exploit-adaptation proof (E2E)

Everything the pipeline writes lives under ``D:\\MLops\\nemesis_exports\\adapted``
so nothing large ever lands on the ``C:`` drive.
"""

from __future__ import annotations

from pathlib import Path

from ..paths import adapted_dir

#: Root of every Phase 5 artefact (adapters, merged BF16, GGUFs, replay mix).
ADAPTED_ROOT = adapted_dir()

#: The mixed replay dataset (75% core + 25% corrected player windows).
REPLAY_MIX_PATH = ADAPTED_ROOT / "replay_mix.jsonl"

#: Summary of the last relabeling run.
RELAYOUT_SUMMARY_PATH = ADAPTED_ROOT / "relabel_summary.json"

#: The active adapter (the base of the next between-match update).
LATEST_ADAPTER_DIR = ADAPTED_ROOT / "latest_adapter"

#: The adapted Q4_K_M GGUF the inference server reloads.
ADAPTED_GGUF_PATH = ADAPTED_ROOT / "nemesis_gemma3_1b_adapted_q4_k_m.gguf"

#: Temporary merged BF16 folder (deleted right after the export).
TEMP_MERGED_DIR = ADAPTED_ROOT / "_merged_bf16_tmp"

#: Temporary F16 GGUF (deleted right after the Q4_K_M export).
TEMP_F16_GGUF = ADAPTED_ROOT / "_nemesis_gemma3_1b_adapted_f16.gguf"

__all__ = [
    "ADAPTED_ROOT",
    "REPLAY_MIX_PATH",
    "RELAYOUT_SUMMARY_PATH",
    "LATEST_ADAPTER_DIR",
    "ADAPTED_GGUF_PATH",
    "TEMP_MERGED_DIR",
    "TEMP_F16_GGUF",
]
