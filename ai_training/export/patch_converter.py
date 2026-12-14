"""Relax the gemma3 vocab assertion in the pinned llama.cpp converter copy.

The gemma3 tokenizer ships ``<image_soft_token>`` at id ``262144`` which equals
``vocab_size`` for the text-only checkpoint, so the converter's
``assert max(tokenizer.vocab.values()) < vocab_size`` fails. The write loop only
emits ids ``< vocab_size``, so a warning keeps the conversion correct.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..paths import LEGACY_EXPORTS_ROOT, runtime_dir

OLD = "assert max(tokenizer.vocab.values()) < vocab_size  # ty: ignore[unresolved-attribute]"
OLD_ALT = "assert max(tokenizer.vocab.values()) < vocab_size"
MARKER = "# Nemesis patch: the gemma3 tokenizer ships <image_soft_token>"
NEW = """# Nemesis patch: the gemma3 tokenizer ships <image_soft_token> at id ==
        # vocab_size (262144), which the text-only checkpoint cannot embed; the
        # write loop below only emits ids < vocab_size, so warn instead of fail.
        if max(tokenizer.vocab.values()) >= vocab_size:
            logger.warning(
                f"tokenizer ids reach {max(tokenizer.vocab.values())}, "
                f"vocab_size is {vocab_size} - ignoring the extras"
            )"""


def patch_file(path: Path) -> bool:
    """Apply the Gemma 3 vocab-size patch idempotently. Returns True if modified."""
    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        return False
    target = OLD if OLD in source else (OLD_ALT if OLD_ALT in source else "")
    if not target:
        raise RuntimeError(f"expected vocab assert not found in {path}")
    path.write_text(source.replace(target, NEW, 1), encoding="utf-8")
    return True


def _default_path() -> Path:
    portable = runtime_dir() / "llama_cpp_convert" / "convert_hf_to_gguf.py"
    if portable.exists():
        return portable
    legacy = LEGACY_EXPORTS_ROOT / "llama_cpp_convert" / "convert_hf_to_gguf.py"
    if legacy.exists():
        return legacy
    return portable


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", default=str(_default_path()))
    args = p.parse_args()
    changed = patch_file(Path(args.path))
    print("patched 1 occurrence(s)" if changed else "already patched")


if __name__ == "__main__":
    main()
