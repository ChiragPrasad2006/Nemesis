"""Download the Nemesis Gemma 3 1B weights, vocab map, adapter, and optional llama.cpp runtime.

Examples::

    python scripts/download_model.py --quant q4_k_m
    python scripts/download_model.py --quant all --adapter --llama
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.paths import DEFAULT_HF_REPO, gguf_dir, models_root  # noqa: E402
from ai_training.setup_runtime import ensure_hf_models, ensure_llama_runtime  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", choices=("q4_k_m", "q8_0", "all"), default="q4_k_m")
    parser.add_argument("--out", default=str(gguf_dir()), help="output folder for the GGUFs")
    parser.add_argument("--repo", default=DEFAULT_HF_REPO, help="Hugging Face model repo id")
    parser.add_argument("--adapter", action="store_true", help="also download the QLoRA adapter")
    parser.add_argument("--adapter-out", default=None, help="adapter folder (default: <out>/../adapter)")
    parser.add_argument("--llama", action="store_true", help="also install llama.cpp b13075 runtime DLLs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    adapter_out = Path(args.adapter_out) if args.adapter_out else (out_dir.parent / "adapter" if args.adapter else models_root() / "adapter")
    results = ensure_hf_models(
        repo_id=args.repo,
        quant=args.quant,
        out_gguf_dir=out_dir,
        include_adapter=args.adapter,
        out_adapter_dir=adapter_out,
    )
    if args.llama:
        ensure_llama_runtime(include_converter=True)
    print(f"done: {out_dir} ({list(results)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
