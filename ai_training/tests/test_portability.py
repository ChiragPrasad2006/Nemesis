"""Portability tests ensuring Nemesis works on a fresh computer without D:\\MLops."""
from __future__ import annotations

import json
from pathlib import Path

from ai_training import paths
from ai_training.adaptive.relabel_bout import (
    NUM_CELLS,
    generate_core_replay,
    sample_core_replay,
)
from ai_training.export.merge_gemma3 import load_windows
from ai_training.export.patch_converter import MARKER, patch_file
from ai_training.setup_runtime import _venv_has_adapt_packages, detect_hardware


def test_detect_hardware_returns_valid_profile():
    hw = detect_hardware()
    assert hw.cpu_count >= 1
    assert hw.ram_gb > 0
    assert hw.llama_variant in ("cuda-13.5", "cuda-12.4", "vulkan", "cpu")
    assert hw.torch_index_url.startswith("https://download.pytorch.org/whl/")


def test_portable_paths_respect_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMESIS_MODELS_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("NEMESIS_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("NEMESIS_RUNTIME_DIR", str(tmp_path / "r"))
    monkeypatch.setenv("NEMESIS_BASE_MODEL", "google/gemma-3-1b-pt")

    assert paths.models_root() == tmp_path / "m"
    assert paths.gguf_dir() == tmp_path / "m" / "gguf"
    assert paths.cache_dir() == tmp_path / "c"
    assert paths.runtime_dir() == tmp_path / "r"
    assert paths.resolve_base_model_path() == "google/gemma-3-1b-pt"


def test_relabel_synthetic_core_replay_fallback_covers_all_cells(tmp_path):
    cache_path = tmp_path / "core_cache.jsonl"
    windows = generate_core_replay(80, seed=42, cache_path=cache_path, verbose=False)
    assert len(windows) == 80
    assert cache_path.exists()
    cells = {(w["meta"]["blue_archetype"], w["meta"]["red_style"]) for w in windows}
    assert len(cells) == NUM_CELLS
    for row in windows:
        assert len(row["token_ids"]) == 380
        assert len(row["loss_mask"]) == 380

    # Reading back from cache must return the same count quickly.
    cached = generate_core_replay(80, seed=42, cache_path=cache_path, verbose=False)
    assert len(cached) == 80


def test_sample_core_replay_falls_back_when_default_missing(tmp_path, monkeypatch):
    fake_data = tmp_path / "data"
    fake_data.mkdir()
    monkeypatch.setattr("ai_training.adaptive.relabel_bout.DATA_DIR", fake_data)
    monkeypatch.setattr("ai_training.adaptive.relabel_bout.ADAPTED_ROOT", tmp_path / "adapted")
    windows = sample_core_replay(fake_data / "train_gemma.jsonl", 40, seed=7, verbose=False)
    assert len(windows) == 40


def test_merge_load_windows_synthesizes_when_val_missing(tmp_path):
    windows = load_windows(tmp_path / "missing_val_gemma.jsonl", 4)
    assert len(windows) == 4
    for w in windows:
        assert len(w) == 380


def test_patch_converter_is_idempotent(tmp_path):
    sample = tmp_path / "convert_hf_to_gguf.py"
    sample.write_text(
        "class Foo:\n    def f(self):\n"
        "        assert max(tokenizer.vocab.values()) < vocab_size  # ty: ignore[unresolved-attribute]\n",
        encoding="utf-8",
    )
    assert patch_file(sample) is True
    assert MARKER in sample.read_text(encoding="utf-8")
    assert patch_file(sample) is False


def test_csharp_launch_config_wired_for_portable_ports():
    repo = paths.REPO_ROOT
    launch_cfg = (repo / "Assets" / "Scripts" / "Boxing" / "NemesisLaunchConfig.cs").read_text(encoding="utf-8")
    tcp_client = (repo / "Assets" / "Scripts" / "Boxing" / "NemesisTcpClient.cs").read_text(encoding="utf-8")
    main_menu = (repo / "Assets" / "Scripts" / "Boxing" / "MainMenu.cs").read_text(encoding="utf-8")
    display_ctrl = (repo / "Assets" / "Scripts" / "Boxing" / "DisplayModeController.cs").read_text(encoding="utf-8")
    project_settings = (repo / "ProjectSettings" / "ProjectSettings.asset").read_text(encoding="utf-8")
    assert "-nemesisPort" in launch_cfg
    assert "NemesisLaunchConfig.Port" in tcp_client
    assert "NemesisLaunchConfig.Port" in main_menu
    assert "KeyCode.F11" in display_ctrl
    assert "FULLSCREEN" in main_menu
    assert "resizableWindow: 1" in project_settings


def test_venv_has_adapt_packages_handles_missing_and_timeout(tmp_path, monkeypatch):
    import subprocess

    assert _venv_has_adapt_packages(tmp_path / "missing_python.exe") is False

    fake_py = tmp_path / "python.exe"
    fake_py.write_text("", encoding="utf-8")

    def _raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="python", timeout=60)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert _venv_has_adapt_packages(fake_py) is False

