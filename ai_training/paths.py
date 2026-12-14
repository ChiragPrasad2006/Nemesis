"""Filesystem layout and portable runtime helpers for Nemesis.

The boxing simulator lives in ``<repo>/boxing_sim`` (a *container* directory
whose child ``boxing_sim/`` is the importable package), so that container has
to be on ``sys.path`` -- not the repo root -- for ``import boxing_sim`` to
resolve to the real package instead of a namespace package.

All paths resolve portably relative to the repository (or ``%LOCALAPPDATA%\\Nemesis``
when running from a read-only location or frozen launcher) while honouring
``NEMESIS_*`` environment overrides and preserving legacy ``D:\\MLops`` paths if
already populated on a developer machine.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_HF_REPO = "Kami0867/nemesis-gemma3-1b-boxing"
DEFAULT_BASE_MODEL_REPO = "google/gemma-3-1b-pt"
DEFAULT_GITHUB_REPO = "ChiragPrasad2006/Nemesis"
DEFAULT_LLAMA_TAG = "b13075"

LEGACY_EXPORTS_ROOT = Path(r"D:\MLops\nemesis_exports")
LEGACY_BASE_MODEL = Path(r"C:\models\gemma-3-1b-pt")
LEGACY_CACHE_ROOT = Path(r"D:\nemesis_cache")


def _detect_repo_root() -> Path:
    env = os.environ.get("NEMESIS_REPO_ROOT")
    if env:
        return Path(env).resolve()
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for candidate in (exe_dir, Path.cwd()):
            if (candidate / "ai_training").exists() or (candidate / "Assets").exists():
                return candidate
        # Standalone frozen .exe outside a cloned repo -> store app & data under %LOCALAPPDATA%\Nemesis.
        return user_data_root()
    return Path(__file__).resolve().parent.parent


REPO_ROOT = _detect_repo_root()
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", REPO_ROOT))
AI_ROOT = BUNDLE_ROOT / "ai_training" if not (REPO_ROOT / "ai_training").exists() else REPO_ROOT / "ai_training"
BOXING_SIM_ROOT = (
    BUNDLE_ROOT / "boxing_sim"
    if not (REPO_ROOT / "boxing_sim" / "boxing_sim").exists()
    else REPO_ROOT / "boxing_sim"
)
DATA_DIR = BOXING_SIM_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "ai_training" / "results"
CHECKPOINT_DIR = REPO_ROOT / "ai_training" / "checkpoints"

#: Gemma tokenizer ids for ``<unused0> .. <unused62>`` (verified contiguous).
GEMMA_UNUSED_TOKEN_IDS = tuple(range(6, 69))
#: Gemma tokenizer ids for the 21 RED_ACT candidates ``<unused0> .. <unused20>``.
GEMMA_RED_ACT_TOKEN_IDS = tuple(range(6, 27))

#: Optional GPU pin; unset by default so any CUDA device works.
REQUIRED_GPU_NAME = os.environ.get("NEMESIS_REQUIRED_GPU", "")


def user_data_root() -> Path:
    """Writable per-user fallback directory for models, runtime, and logs."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Nemesis"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "nemesis"


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def models_root() -> Path:
    """Directory storing downloaded GGUFs, adapters, and adapted exports."""
    env = os.environ.get("NEMESIS_MODELS_DIR")
    if env:
        return Path(env)
    repo_models = REPO_ROOT / "models"
    if (repo_models / "gguf").exists() or (repo_models / "adapter").exists():
        return repo_models
    if (LEGACY_EXPORTS_ROOT / "gguf").exists() and not repo_models.exists():
        return LEGACY_EXPORTS_ROOT
    if _is_writable_dir(repo_models):
        return repo_models
    return user_data_root() / "models"


def gguf_search_dirs() -> List[Path]:
    """Candidate directories holding ``nemesis_gemma3_1b_*.gguf``."""
    dirs: List[Path] = []
    for key in ("NEMESIS_GGUF_DIR", "NEMESIS_MODELS_DIR"):
        val = os.environ.get(key)
        if val:
            p = Path(val)
            dirs.extend([p / "gguf", p])
    dirs.extend([
        REPO_ROOT / "models" / "gguf",
        REPO_ROOT / "models",
        user_data_root() / "models" / "gguf",
        user_data_root() / "models",
    ])
    if LEGACY_EXPORTS_ROOT.exists():
        dirs.append(LEGACY_EXPORTS_ROOT / "gguf")
    return dirs


def gguf_dir() -> Path:
    """Preferred directory for storing and loading base GGUF files."""
    env = os.environ.get("NEMESIS_GGUF_DIR")
    if env:
        return Path(env)
    return models_root() / "gguf"


def adapted_dir() -> Path:
    """Directory holding Phase 5 adapted GGUFs, adapters, and replay mix."""
    env = os.environ.get("NEMESIS_ADAPTED_DIR")
    if env:
        return Path(env)
    repo_adapted = REPO_ROOT / "models" / "adapted"
    if repo_adapted.exists():
        return repo_adapted
    if (LEGACY_EXPORTS_ROOT / "adapted").exists() and not (REPO_ROOT / "models").exists():
        return LEGACY_EXPORTS_ROOT / "adapted"
    return models_root() / "adapted"


def resolve_adapter_dir() -> Path:
    """Locate the Phase 2 QLoRA adapter (local checkpoint or HF download)."""
    candidates = [
        REPO_ROOT / "ai_training" / "checkpoints" / "gemma3_qlora" / "best",
        REPO_ROOT / "models" / "adapter",
        models_root() / "adapter",
        user_data_root() / "models" / "adapter",
    ]
    for candidate in candidates:
        if (candidate / "adapter_config.json").exists():
            return candidate
    return candidates[0]


def runtime_dir() -> Path:
    """Directory storing downloaded runtime tools (llama.cpp binaries, converter)."""
    env = os.environ.get("NEMESIS_RUNTIME_DIR")
    if env:
        return Path(env)
    repo_rt = REPO_ROOT / "runtime"
    if repo_rt.exists() or _is_writable_dir(repo_rt):
        return repo_rt
    return user_data_root() / "runtime"


def resolve_base_model_path() -> str:
    """Locate local ``gemma-3-1b-pt`` weights or return the HF Hub repo id.

    Returns a string (not a ``Path``) so Hugging Face Hub ids like
    ``"google/gemma-3-1b-pt"`` keep forward slashes on Windows.
    """
    env = os.environ.get("NEMESIS_BASE_MODEL")
    if env:
        return env
    candidates = [
        REPO_ROOT / "models" / "gemma-3-1b-pt",
        models_root() / "gemma-3-1b-pt",
        user_data_root() / "models" / "gemma-3-1b-pt",
        LEGACY_BASE_MODEL,
    ]
    for candidate in candidates:
        if (candidate / "config.json").exists():
            return str(candidate)
    return DEFAULT_BASE_MODEL_REPO


MODEL_PATH = resolve_base_model_path()


def ensure_boxing_sim_on_path() -> None:
    """Put the boxing_sim *container* dir on ``sys.path`` (idempotent)."""
    p = str(BOXING_SIM_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def cache_dir() -> Path:
    """Directory for the preprocessed uint8 dataset cache."""
    env = os.environ.get("NEMESIS_CACHE_DIR")
    if env:
        root = Path(env)
    elif LEGACY_CACHE_ROOT.exists():
        root = LEGACY_CACHE_ROOT
    else:
        candidate = REPO_ROOT / ".nemesis_cache"
        root = candidate if _is_writable_dir(candidate) else user_data_root() / "cache"
    root.mkdir(parents=True, exist_ok=True)
    return root


def select_training_gpu() -> str:
    """Select GPU 0 for CUDA training (and optionally enforce ``NEMESIS_REQUIRED_GPU``)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable - training / Phase 5 QLoRA requires a CUDA-capable GPU."
        )
    name = torch.cuda.get_device_name(0)
    if REQUIRED_GPU_NAME and REQUIRED_GPU_NAME not in name:
        raise RuntimeError(
            f"Expected {REQUIRED_GPU_NAME} on cuda:0 but found {name!r}. "
            "Set or clear NEMESIS_REQUIRED_GPU to override."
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
