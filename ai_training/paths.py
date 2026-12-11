"""Filesystem layout helpers shared by every Phase 1 script.

The boxing simulator lives in ``<repo>/boxing_sim`` (a *container* directory
whose child ``boxing_sim/`` is the importable package), so that container has
to be on ``sys.path`` -- not the repo root -- for ``import boxing_sim`` to
resolve to the real package instead of a namespace package.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
AI_ROOT = REPO_ROOT / "ai_training"
BOXING_SIM_ROOT = REPO_ROOT / "boxing_sim"
DATA_DIR = BOXING_SIM_ROOT / "data"
RESULTS_DIR = AI_ROOT / "results"
CHECKPOINT_DIR = AI_ROOT / "checkpoints"

MODEL_PATH = Path(r"C:\models\gemma-3-1b-pt")

#: Gemma tokenizer ids for ``<unused0> .. <unused62>`` (verified contiguous).
GEMMA_UNUSED_TOKEN_IDS = tuple(range(6, 69))
#: Gemma tokenizer ids for the 21 RED_ACT candidates ``<unused0> .. <unused20>``.
GEMMA_RED_ACT_TOKEN_IDS = tuple(range(6, 27))

#: The RTX 5060 Ti is the only CUDA device; never fall back to the iGPU.
REQUIRED_GPU_NAME = "NVIDIA GeForce RTX 5060 Ti"


def ensure_boxing_sim_on_path() -> None:
    """Put the boxing_sim *container* dir on ``sys.path`` (idempotent)."""
    p = str(BOXING_SIM_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def cache_dir() -> Path:
    """Directory for the preprocessed uint8 dataset cache.

    Defaults to ``D:/nemesis_cache`` so the (large) cache never competes with
    the 17 GB free on ``C:``; override with ``NEMESIS_CACHE_DIR``.
    """
    env = os.environ.get("NEMESIS_CACHE_DIR")
    root = Path(env) if env else Path("D:/nemesis_cache")
    root.mkdir(parents=True, exist_ok=True)
    return root


def select_training_gpu() -> str:
    """Pin the training run to the RTX 5060 Ti (GPU 0) and verify it.

    Returns the device string to hand to ``torch.device``.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable - the Mini-Transformer must be trained on the "
            f"{REQUIRED_GPU_NAME}. Check that the display cable is on the iGPU "
            "and the dGPU is not disabled in the driver."
        )
    name = torch.cuda.get_device_name(0)
    if REQUIRED_GPU_NAME not in name:
        raise RuntimeError(
            f"Expected {REQUIRED_GPU_NAME} on cuda:0 but found {name!r}. "
            "Refusing to train on a different GPU."
        )
    torch.cuda.set_device(0)
    return "cuda:0"


def merge_results(section: str, payload: Dict[str, Any], path: Path | None = None) -> Path:
    """Merge ``payload`` into ``phase1_metrics.json`` under ``section``."""
    target = Path(path) if path is not None else RESULTS_DIR / "phase1_metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {}
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    data[section] = payload
    target.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return target
