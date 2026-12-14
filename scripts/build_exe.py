"""Build the single-file setup executables and release player archive.

Outputs:
- ``NemesisSetup.exe`` (repo root, ~8-12 MB, suitable for GitHub)
- ``dist/NemesisPlayer-win64.zip`` (~40 MB, Unity Windows player for Releases/HF)
- ``dist/Nemesis-Full-Setup.exe`` (~50 MB, self-contained single-exe with player)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_MODULES = (
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "peft",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "safetensors",
    "tokenizers",
    "gguf",
    "huggingface_hub",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "PIL",
    "cv2",
    "playwright",
    "ultralytics",
    "spacy",
    "thinc",
    "kokoro",
    "lancedb",
    "pyarrow",
    "triton",
    "xformers",
    "unsloth",
    "unsloth_zoo",
    "uvicorn",
    "fastapi",
    "starlette",
    "pydantic",
    "pytest",
    "tkinter",
)


def _stage_clean_sources(stage_dir: Path) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Copy pure Python sources for ai_training (no checkpoints, logs, or caches).
    for src in (REPO_ROOT / "ai_training").rglob("*.py"):
        rel = src.relative_to(REPO_ROOT)
        if any(part in ("__pycache__", "checkpoints", "logs", ".pytest_cache") for part in rel.parts):
            continue
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Copy boxing_sim Python package + vocab_map.json (never multi-GB *.jsonl).
    for src in (REPO_ROOT / "boxing_sim").rglob("*.py"):
        rel = src.relative_to(REPO_ROOT)
        if any(part in ("__pycache__", ".pytest_cache", ".venv") for part in rel.parts):
            continue
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    vocab_src = REPO_ROOT / "boxing_sim" / "data" / "vocab_map.json"
    vocab_dst = stage_dir / "boxing_sim" / "data" / "vocab_map.json"
    vocab_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vocab_src, vocab_dst)

    shutil.copy2(REPO_ROOT / "requirements.txt", stage_dir / "requirements.txt")


def _package_player_zip(out_zip: Path) -> Path:
    player_dir = REPO_ROOT / "Builds" / "Nemesis"
    if not (player_dir / "Nemesis.exe").exists():
        raise FileNotFoundError(
            f"Missing built Unity player at {player_dir / 'Nemesis.exe'}. "
            "Build it first via Nemesis -> Build Standalone Windows."
        )
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file in sorted(player_dir.rglob("*")):
            if not file.is_file():
                continue
            rel = file.relative_to(player_dir)
            if rel.parts and rel.parts[0].lower() == "logs":
                continue
            if any("BackUpThisFolder" in p or "DoNotShip" in p for p in rel.parts):
                continue
            zf.write(file, arcname=str(Path("Nemesis") / rel))
    return out_zip


def _run_pyinstaller(
    name: str,
    stage_dir: Path,
    dist_dir: Path,
    work_dir: Path,
    player_zip: Path | None = None,
) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        name,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(stage_dir),
        "--hidden-import",
        "ai_training.inference.server",
        "--hidden-import",
        "ai_training.inference.engine",
        "--hidden-import",
        "ai_training.inference.llama_ctypes",
        "--hidden-import",
        "ai_training.inference.protocol",
        "--hidden-import",
        "ai_training.setup_runtime",
        "--add-data",
        f"{stage_dir / 'ai_training'};ai_training",
        "--add-data",
        f"{stage_dir / 'boxing_sim'};boxing_sim",
        "--add-data",
        f"{stage_dir / 'requirements.txt'};.",
    ]
    if player_zip is not None:
        cmd.extend(["--add-data", f"{player_zip};player_bundle"])
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(REPO_ROOT / "scripts" / "nemesis_launcher.py"))

    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return dist_dir / f"{name}.exe"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny-only", action="store_true", help="Only build NemesisSetup.exe")
    args = parser.parse_args()

    build_root = REPO_ROOT / "build"
    stage_dir = build_root / "_stage"
    dist_dir = REPO_ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)

    _stage_clean_sources(stage_dir)

    tiny_exe = _run_pyinstaller(
        "NemesisSetup",
        stage_dir=stage_dir,
        dist_dir=REPO_ROOT,
        work_dir=build_root / "tiny",
    )
    print(f"Built tiny setup exe: {tiny_exe} ({tiny_exe.stat().st_size / (1024 * 1024):.2f} MB)")

    if not args.tiny_only:
        player_zip = _package_player_zip(dist_dir / "NemesisPlayer-win64.zip")
        print(f"Built player zip: {player_zip} ({player_zip.stat().st_size / (1024 * 1024):.2f} MB)")

        full_exe = _run_pyinstaller(
            "Nemesis-Full-Setup",
            stage_dir=stage_dir,
            dist_dir=dist_dir,
            work_dir=build_root / "full",
            player_zip=player_zip,
        )
        print(f"Built full setup exe: {full_exe} ({full_exe.stat().st_size / (1024 * 1024):.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
