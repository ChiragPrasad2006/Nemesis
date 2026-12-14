"""Restore the original gemma3 tokenizer files into a merged export.

``tokenizer.save_pretrained()`` under transformers 5.x re-serialises
``tokenizer.json``. llama.cpp recognises a tokenizer by a hash of its
pre-tokenizer configuration, and the re-serialised file no longer matches, so
the converter refuses to pick a BPE pre-tokenizer
(``NotImplementedError: BPE pre-tokenizer was not recognized``). The vocab and
merges are identical, so the original files from the base checkpoint are
restored.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ..paths import models_root, resolve_base_model_path

BASE = resolve_base_model_path()
MERGED = models_root() / "gemma3_1b_merged_bf16"
#: ``tokenizer.model`` matters most: llama.cpp's converter picks the
#: SentencePiece vocab path when that file is present and only falls back to
#: the BPE path (which needs a recognised pre-tokenizer hash) when it is not.
#: transformers 5.x does not write it, so it has to be restored by hand.
FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "added_tokens.json",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=str(BASE), help="the base HF checkpoint path or repo id")
    p.add_argument("--merged", default=str(MERGED), help="the merged export folder")
    return p.parse_args()


def _resolve_base_dir(base_arg: str) -> Path:
    local = Path(base_arg)
    if (local / "tokenizer.json").exists():
        return local
    from huggingface_hub import snapshot_download

    try:
        snap = snapshot_download(
            repo_id=base_arg,
            allow_patterns=list(FILES),
            local_files_only=True,
        )
    except Exception:
        snap = snapshot_download(repo_id=base_arg, allow_patterns=list(FILES))
    return Path(snap)


def restore(base: Path | str, merged: Path) -> None:
    """Restore the tokenizer files, verifying the vocab and merges first."""
    base_dir = _resolve_base_dir(str(base))
    base_tok = json.loads((base_dir / "tokenizer.json").read_text(encoding="utf-8"))
    merged_tok = json.loads((merged / "tokenizer.json").read_text(encoding="utf-8"))
    if base_tok["model"]["vocab"] != merged_tok["model"]["vocab"]:
        raise SystemExit("vocab differs between base and merged tokenizer - abort")
    if base_tok["model"].get("merges") != merged_tok["model"].get("merges"):
        raise SystemExit("merges differ between base and merged tokenizer - abort")

    merged_tok_path = merged / "tokenizer.json"
    backup = merged / "tokenizer.transformers5.json"
    if not backup.exists():
        shutil.copy2(merged_tok_path, backup)
    for name in FILES:
        source = base_dir / name
        if source.exists():
            shutil.copy2(source, merged / name)
            print(f"restored {name}")


def main() -> None:
    args = parse_args()
    restore(args.base, Path(args.merged))
    print("tokenizer files restored (vocab + merges verified identical)")


if __name__ == "__main__":
    main()
