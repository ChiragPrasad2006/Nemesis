"""Restore the original gemma3 tokenizer files into the merged export.

``tokenizer.save_pretrained()`` under transformers 5.x re-serialises
``tokenizer.json``. llama.cpp recognises a tokenizer by a hash of its
pre-tokenizer configuration, and the re-serialised file no longer matches, so
the converter refuses to pick a BPE pre-tokenizer. The vocab and merges are
identical, so the original files from the base checkpoint are restored.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

BASE = Path(r"C:\models\gemma-3-1b-pt")
MERGED = Path(r"D:\MLops\nemesis_exports\gemma3_1b_merged_bf16")
FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def main() -> None:
    base_tok = json.loads((BASE / "tokenizer.json").read_text(encoding="utf-8"))
    merged_tok = json.loads((MERGED / "tokenizer.json").read_text(encoding="utf-8"))
    if base_tok["model"]["vocab"] != merged_tok["model"]["vocab"]:
        raise SystemExit("vocab differs between base and merged tokenizer - abort")
    if base_tok["model"].get("merges") != merged_tok["model"].get("merges"):
        raise SystemExit("merges differ between base and merged tokenizer - abort")

    merged_tok_path = MERGED / "tokenizer.json"
    backup = MERGED / "tokenizer.transformers5.json"
    if not backup.exists():
        shutil.copy2(merged_tok_path, backup)
    for name in FILES:
        source = BASE / name
        if source.exists():
            shutil.copy2(source, MERGED / name)
            print(f"restored {name}")
    print("tokenizer files restored (vocab + merges verified identical)")


if __name__ == "__main__":
    main()
