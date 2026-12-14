"""Create and upload the Phase 3 boxing model to the Hugging Face Hub.

Run with the project venv::

    D:\\MLops\\.venv\\Scripts\\python.exe scripts/upload_to_hf.py

The script refuses to run when no Hugging Face token is configured. It uploads:

* ``gguf/nemesis_gemma3_1b_q4_k_m.gguf`` and ``gguf/nemesis_gemma3_1b_q8_0.gguf``
* ``adapter/`` (the Phase 2 QLoRA ``best`` checkpoint, for Phase 5 fine-tuning)
* ``vocab_map.json`` (the 63-token map)
* ``benchmarks/phase2_report.md`` and ``benchmarks/phase3_report.md``
* a generated ``README.md`` model card
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_training.paths import models_root  # noqa: E402

DEFAULT_REPO = "nemesis-gemma3-1b-boxing"
EXPORT_DIR = models_root()
GGUF_DIR = EXPORT_DIR / "gguf"
ADAPTER_DIR = REPO_ROOT / "ai_training" / "checkpoints" / "gemma3_qlora" / "best"
VOCAB_MAP = REPO_ROOT / "boxing_sim" / "data" / "vocab_map.json"
BENCH_DIR = REPO_ROOT / "ai_training" / "results"

MODEL_CARD = """---
license: gemma
base_model: google/gemma-3-1b-pt
tags:
  - boxing
  - gemma3
  - gguf
  - qlora
  - reinforcement-learning
library_name: llama.cpp
---

# Nemesis - Gemma 3 1B Boxing Red Policy

A 1B-parameter Gemma 3 model fine-tuned (QLoRA) to play **Red** in the Nemesis
boxing simulator. Red reads 7 observation tokens per tick and picks one of 21
actions. The model never sees Blue's current action, so every decision is a
true prediction.

## Files

| Path | What it is |
|---|---|
| `gguf/nemesis_gemma3_1b_q4_k_m.gguf` | Q4_K_M quant, 769 MB, used by the live game server |
| `gguf/nemesis_gemma3_1b_q8_0.gguf` | Q8_0 quant, 1.0 GB, higher fidelity |
| `adapter/` | Phase 2 QLoRA adapter (`adapter_model.safetensors`) for Phase 5 fine-tuning |
| `vocab_map.json` | 63-token map: symbol -> `<unusedN>` Gemma token -> id |
| `benchmarks/phase2_report.md` | QLoRA training and evaluation report |
| `benchmarks/phase3_report.md` | GGUF latency and closed-loop report |

## Token schema (63 tokens, ids 0..62)

Symbol -> Gemma token is a strict identity: symbol id `n` is `<unused{n}>`.

| Group | Ids | Tokens |
|---|---|---|
| moves | 0-20 | `M_IN M_OUT M_CL M_CR M_DASH M_PIVOT_L M_PIVOT_R M_CUT_IN A_JAB A_CRS A_HKL A_HKR A_UPP A_BDY D_BLK_HI D_BLK_LO D_SLIP_L D_SLIP_R D_DUCK F_FNT N_IDL` |
| dist | 21-24 | `D_CLINCH` (<0.8 m) `D_CLOSE` (0.8-1.5 m) `D_MID` (1.5-2.6 m) `D_FAR` (>2.6 m) |
| ring | 25-30 | `R_CENTER R_RED_ROPE R_RED_CORNER R_BLUE_ROPE R_BLUE_CORNER R_BOTH_ROPE` |
| angle | 31-37 | `ANG_ALIGNED ANG_B_FLANK_L ANG_B_FLANK_R ANG_R_FLANK_L ANG_R_FLANK_R ANG_CUT_L ANG_CUT_R` |
| stamina | 38-40 | `RS_HIGH RS_MID RS_LOW` |
| status | 41-47 | `ST_NEUTRAL ST_RED_CHAIN ST_BLUE_GASSED ST_BLUE_GUARD_LOW ST_BLUE_STAGGER ST_RED_HITSTUN ST_BLUE_WINDUP` |
| hp | 48-52 | `HP_EVEN HP_RED_LEAD HP_BLUE_LEAD HP_RED_CRIT HP_BLUE_CRIT` |
| clock | 53-56 | `CLK_EARLY CLK_MID CLK_LATE CLK_FINAL_LATE` (3 rounds x 90 s) |
| style | 57-60 | `STYLE_ADAPTIVE STYLE_COUNTER STYLE_SWARMER STYLE_OUTBOXER` |
| control | 61-62 | `CTRL_ROUND_START CTRL_KD_RESET` |

Window layout: 2-token header + 42 turns x 9 tokens = 380 tokens. Per turn:
`dist ring angle stamina status hp_diff clock RED_ACT BLUE_ACT`. The loss mask
is 1 only at `RED_ACT`. Eviction is header-preserving, 9 tokens at a time.

## Phase 2 benchmarks (QLoRA)

| Metric | Teacher | Mini-Transformer | QLoRA 80k | QLoRA full epoch |
|---|---|---|---|---|
| Red win rate (160 bouts) | 0.7310 | 0.7375 | 0.6375 | 0.6750 |
| Adaptive counter lift | n/a | 0.1852 | 0.1284 | 0.1864 |
| Val masked CE (21 actions) | n/a | 1.1709 | 1.2084 | 1.1757 |
| Val top-1 accuracy | n/a | 0.5227 | 0.5156 | 0.5215 |
| Val top-3 accuracy | n/a | 0.9492 | 0.9398 | 0.9479 |
| Illegal gated moves committed | 0 | 0 | 0 | 0 |

## Phase 3 benchmarks (GGUF, RTX 5060 Ti, 380-token window)

| Quant | Engine mean ms | Engine p95 ms | TCP mean ms | TCP p95 ms | Red win rate |
|---|---|---|---|---|---|
| Q4_K_M | 7.01 | 7.79 | 6.25 | 6.81 | 0.7125 |
| Q8_0 | 7.16 | 7.91 | 6.63 | 7.21 | 0.7250 |

## Runtime pin: llama.cpp build 13075

`ai_training/inference/llama_ctypes.py` binds `llama.dll` with hand-written
ctypes structs. It is pinned to **llama.cpp build 13075, commit `c0bdc415b`**.
A different build can change the struct layouts and crash the loader.

Setup for a teammate on Windows with an NVIDIA GPU:

1. Download the Windows CUDA build 13075 archive from the llama.cpp releases
   page: https://github.com/ggml-org/llama.cpp/releases/tag/b13075
   (asset name pattern `llama-b13075-bin-win-cuda-x64.zip`).
2. Unpack it to `D:\\llama.cpp` (or set `NEMESIS_LLAMA_DIR` to the folder).
3. Check that `D:\\llama.cpp\\llama.dll` and `D:\\llama.cpp\\ggml.dll` exist.
4. Pull the weights:

   ```bat
   D:\\MLops\\.venv\\Scripts\\python.exe scripts\\download_model.py --quant q4_k_m
   ```

5. Start the server:

   ```bat
   D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.inference.server --model Q4_K_M
   ```
"""


def _require_auth(api):
    try:
        info = api.whoami()
    except Exception as exc:  # noqa: BLE001 - report the exact fix
        print(f"Hugging Face auth check failed: {exc}")
        print("Log in first:")
        print(r"  D:\MLops\.venv\Scripts\hf.exe auth login")
        print("  (or set the HF_TOKEN environment variable)")
        return None
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="repo name under your namespace")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--skip-gguf", action="store_true", help="upload everything except the GGUFs")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    info = _require_auth(api)
    if info is None:
        return 1
    user = info["name"]
    repo_id = f"{user}/{args.repo}"
    print(f"authenticated as {user}; repo {repo_id}")

    api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)

    card = REPO_ROOT / "scripts" / "model_card.md"
    card.write_text(MODEL_CARD, encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo_id,
        commit_message="Add model card",
    )

    if not args.skip_gguf:
        for name in ("nemesis_gemma3_1b_q4_k_m.gguf", "nemesis_gemma3_1b_q8_0.gguf"):
            path = GGUF_DIR / name
            if not path.exists():
                print(f"missing {path}")
                return 1
            print(f"uploading {name} ({path.stat().st_size / 1e6:.0f} MB)")
            api.upload_file(
                path_or_fileobj=str(path), path_in_repo=f"gguf/{name}", repo_id=repo_id,
                commit_message=f"Add {name}",
            )

    if not ADAPTER_DIR.exists():
        print(f"missing adapter dir {ADAPTER_DIR}")
        return 1
    # Skip the local adapter README: it is a training log with YAML metadata
    # (base_model: C:\models\...) that the Hub rejects.
    api.upload_folder(
        folder_path=str(ADAPTER_DIR), path_in_repo="adapter", repo_id=repo_id,
        allow_patterns=["adapter_config.json", "adapter_model.safetensors", "phase2_meta.json"],
        commit_message="Add Phase 2 QLoRA adapter",
    )

    api.upload_file(
        path_or_fileobj=str(VOCAB_MAP), path_in_repo="vocab_map.json", repo_id=repo_id,
        commit_message="Add 63-token vocab map",
    )
    for report in ("phase2_report.md", "phase3_report.md"):
        api.upload_file(
            path_or_fileobj=str(BENCH_DIR / report), path_in_repo=f"benchmarks/{report}",
            repo_id=repo_id, commit_message=f"Add {report}",
        )

    url = f"https://huggingface.co/{repo_id}"
    print(f"done: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
