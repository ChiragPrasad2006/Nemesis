"""Diagnostic: did the Phase 5 update move the ``<unusedN>`` embedding rows?

The between-match update must freeze the ``<unused0>..<unused62>`` rows, so
the ``trainable_tokens_delta`` tensor of the new adapter has to be bit-identical
to the one it started from. Only the attention/MLP LoRA projections may move.
"""
from __future__ import annotations

import sys
from pathlib import Path

from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TOKEN_KEY = "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta"


def load(path: Path):
    with safe_open(str(path / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
        return (f.get_tensor(TOKEN_KEY) if TOKEN_KEY in keys else None), keys


def main() -> None:
    from ai_training.paths import adapted_dir, resolve_adapter_dir

    base = Path(sys.argv[1]) if len(sys.argv) > 1 else resolve_adapter_dir()
    new = Path(sys.argv[2]) if len(sys.argv) > 2 else (adapted_dir() / "latest_adapter")

    import torch

    d_base, k_base = load(base)
    d_new, k_new = load(new)
    print(f"base adapter: {base}")
    print(f"new adapter:  {new}")
    print(f"token delta present | base: {d_base is not None} | new: {d_new is not None}")
    if d_base is None or d_new is None:
        return

    delta = (d_base.float() - d_new.float()).norm(dim=1)
    print(f"unused-row drift | max {float(delta.max()):.10f} | mean {float(delta.mean()):.10f}")
    print(f"FROZEN: {bool(float(delta.max()) == 0.0)}")

    lora = sorted(k for k in k_base if "lora_B" in k)
    changed = 0
    max_delta = 0.0
    with safe_open(str(base / "adapter_model.safetensors"), "pt") as f1:
        with safe_open(str(new / "adapter_model.safetensors"), "pt") as f2:
            for key in lora:
                a = f1.get_tensor(key).float()
                b = f2.get_tensor(key).float()
                d = float((a - b).norm())
                max_delta = max(max_delta, d)
                if d > 0:
                    changed += 1
    print(f"lora_B tensors changed: {changed}/{len(lora)} (max L2 {max_delta:.6f})")
    print(f"lora_A tensors: {len([k for k in k_new if 'lora_A' in k])}")


if __name__ == "__main__":
    main()
