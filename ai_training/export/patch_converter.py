"""Relax the gemma3 vocab assertion in the pinned llama.cpp converter copy.

The gemma3 tokenizer ships ``<image_soft_token>`` at id ``262144`` which equals
``vocab_size`` for the text-only checkpoint, so the converter's
``assert max(tokenizer.vocab.values()) < vocab_size`` fails. The write loop only
emits ids ``< vocab_size``, so a warning keeps the conversion correct.
"""
from pathlib import Path

PATH = Path(r"D:\MLops\nemesis_exports\llama_cpp_convert\convert_hf_to_gguf.py")

OLD = "assert max(tokenizer.vocab.values()) < vocab_size  # ty: ignore[unresolved-attribute]"
NEW = """# Nemesis patch: the gemma3 tokenizer ships <image_soft_token> at id ==
        # vocab_size (262144), which the text-only checkpoint cannot embed; the
        # write loop below only emits ids < vocab_size, so warn instead of fail.
        if max(tokenizer.vocab.values()) >= vocab_size:
            logger.warning(
                f"tokenizer ids reach {max(tokenizer.vocab.values())}, "
                f"vocab_size is {vocab_size} - ignoring the extras"
            )"""

source = PATH.read_text(encoding="utf-8")
count = source.count(OLD)
if count == 0:
    raise SystemExit("pattern not found - already patched?")
PATH.write_text(source.replace(OLD, NEW), encoding="utf-8")
print(f"patched {count} occurrence(s)")
