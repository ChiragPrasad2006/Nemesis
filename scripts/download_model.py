"""Download the Nemesis boxing GGUF weights and vocab map in one command.

Examples::

    D:\\MLops\\.venv\\Scripts\\python.exe scripts\\download_model.py --quant q4_k_m
    D:\\MLops\\.venv\\Scripts\\python.exe scripts\\download_model.py --quant all
    D:\\MLops\\.venv\\Scripts\\python.exe scripts\\download_model.py --quant q8_0 --adapter

The default output folder is ``D:\\MLops\\nemesis_exports\\gguf``.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_REPO = "Kami0867/nemesis-gemma3-1b-boxing"
DEFAULT_OUT = Path(r"D:\MLops\nemesis_exports\gguf")
QUANTS = {
    "q4_k_m": "gguf/nemesis_gemma3_1b_q4_k_m.gguf",
    "q8_0": "gguf/nemesis_gemma3_1b_q8_0.gguf",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", choices=("q4_k_m", "q8_0", "all"), default="q4_k_m")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output folder for the GGUFs")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face model repo id")
    parser.add_argument("--adapter", action="store_true", help="also download the QLoRA adapter")
    parser.add_argument("--adapter-out", default=None, help="adapter folder (default: <out>/../adapter)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    quants = list(QUANTS) if args.quant == "all" else [args.quant]

    for quant in quants:
        remote = QUANTS[quant]
        target = out / Path(remote).name
        if target.exists():
            print(f"already present: {target}")
            continue
        print(f"downloading {remote} -> {target}")
        cached = Path(hf_hub_download(repo_id=args.repo, filename=remote))
        shutil.copy2(cached, target)
        print(f"  ok {target}")

    vocab = out / "vocab_map.json"
    if not vocab.exists():
        print("downloading vocab_map.json")
        cached = Path(hf_hub_download(repo_id=args.repo, filename="vocab_map.json"))
        shutil.copy2(cached, vocab)

    if args.adapter:
        adapter_out = Path(args.adapter_out) if args.adapter_out else out.parent / "adapter"
        adapter_out.mkdir(parents=True, exist_ok=True)
        print(f"downloading adapter -> {adapter_out}")
        cached_root = Path(snapshot_download(repo_id=args.repo, allow_patterns=["adapter/*"]))
        for src in (cached_root / "adapter").iterdir():
            if src.is_file():
                shutil.copy2(src, adapter_out / src.name)

    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
