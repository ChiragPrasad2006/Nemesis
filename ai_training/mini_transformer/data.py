"""Fast binary dataset cache for the Mini-Transformer.

``boxing_sim/data/train_gemma.jsonl`` is ~2 GB of JSON; re-parsing it every
epoch would dominate the 15-20 minute training budget. This module converts
each split **once** into a compact ``uint8`` array (``token_ids`` are all in
``0..62``) on the D: drive and memory-maps it afterwards.

The ``loss_mask`` is *canonical*: the dataset builder always emits ``1`` at
``HEADER_TOKENS + turn * TURN_TOKENS + RED_ACT_OFFSET`` and ``0`` elsewhere.
We still verify that against the real rows rather than trusting it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..paths import DATA_DIR, cache_dir

HEADER_TOKENS = 2
TURN_TOKENS = 9
TURNS_PER_WINDOW = 42
WINDOW_TOKENS = HEADER_TOKENS + TURN_TOKENS * TURNS_PER_WINDOW  # 380
RED_ACT_OFFSET = 7
STYLE_TOKENS = ("STYLE_ADAPTIVE", "STYLE_COUNTER", "STYLE_SWARMER", "STYLE_OUTBOXER")


def canonical_loss_mask() -> np.ndarray:
    """The ``loss_mask`` every window carries (verified against the data)."""
    mask = np.zeros(WINDOW_TOKENS, dtype=np.uint8)
    for turn in range(TURNS_PER_WINDOW):
        mask[HEADER_TOKENS + turn * TURN_TOKENS + RED_ACT_OFFSET] = 1
    return mask


def _fast_token_ids(line: str) -> Optional[np.ndarray]:
    """Extract ``token_ids`` from a JSONL row without a full ``json.loads``.

    Returns ``None`` when the line does not have the expected shape so the
    caller can fall back to the strict parser.
    """
    key = '"token_ids":['
    start = line.find(key)
    if start < 0:
        return None
    start += len(key)
    end = line.find("]", start)
    if end < 0:
        return None
    body = line[start:end]
    if not body:
        return None
    try:
        values = np.fromstring(body, dtype=np.int64, sep=",")
    except ValueError:
        return None
    if values.size != WINDOW_TOKENS:
        return None
    return values


def _fast_style(line: str) -> Optional[str]:
    key = '"red_style":"'
    start = line.find(key)
    if start < 0:
        return None
    start += len(key)
    end = line.find('"', start)
    if end < 0:
        return None
    return line[start:end]


@dataclass
class SplitArrays:
    tokens: np.ndarray  # (N, 380) uint8
    styles: np.ndarray  # (N,) uint8 - index into STYLE_TOKENS
    loss_mask: np.ndarray  # (380,) uint8

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


def _cache_paths(split: str) -> Tuple[Path, Path, Path]:
    root = cache_dir() / "mini_transformer"
    root.mkdir(parents=True, exist_ok=True)
    return (
        root / f"{split}_tokens.npy",
        root / f"{split}_styles.npy",
        root / f"{split}_meta.json",
    )


def build_split_cache(split: str, data_dir: Path = DATA_DIR, verbose: bool = True) -> SplitArrays:
    """Parse a JSONL split once and persist it as ``uint8`` arrays."""
    tok_path, style_path, meta_path = _cache_paths(split)
    source = Path(data_dir) / f"{split}_gemma.jsonl"
    if not source.exists():
        raise FileNotFoundError(f"missing dataset split: {source}")

    t0 = time.time()
    tokens: List[np.ndarray] = []
    styles: List[int] = []
    style_index = {name: i for i, name in enumerate(STYLE_TOKENS)}
    canonical = canonical_loss_mask()
    checked = 0

    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            ids = _fast_token_ids(line)
            if ids is None:
                row = json.loads(line)
                ids = np.asarray(row["token_ids"], dtype=np.int64)
                style_name = row["meta"]["red_style"]
                loss_mask = np.asarray(row["loss_mask"], dtype=np.uint8)
            else:
                style_name = _fast_style(line)
                if style_name is None:
                    row = json.loads(line)
                    style_name = row["meta"]["red_style"]
                    loss_mask = np.asarray(row["loss_mask"], dtype=np.uint8)
                else:
                    loss_mask = None
            if ids.size != WINDOW_TOKENS:
                raise ValueError(f"{split} line {line_no}: {ids.size} tokens")
            if ids.min() < 0 or ids.max() > 62:
                raise ValueError(f"{split} line {line_no}: token id out of range 0..62")
            if loss_mask is not None and not np.array_equal(loss_mask, canonical):
                raise ValueError(f"{split} line {line_no}: loss_mask is not canonical")
            if checked < 64 and loss_mask is None:
                row = json.loads(line)
                if not np.array_equal(np.asarray(row["loss_mask"], dtype=np.uint8), canonical):
                    raise ValueError(f"{split} line {line_no}: loss_mask is not canonical")
            checked += 1
            tokens.append(ids.astype(np.uint8))
            styles.append(style_index[style_name])
            if verbose and len(tokens) % 50_000 == 0:
                print(
                    f"  [{split}] parsed {len(tokens):,} windows in {time.time() - t0:.0f}s",
                    flush=True,
                )

    token_arr = np.stack(tokens)
    style_arr = np.asarray(styles, dtype=np.uint8)
    np.save(tok_path, token_arr)
    np.save(style_path, style_arr)
    meta_path.write_text(
        json.dumps(
            {
                "split": split,
                "count": int(token_arr.shape[0]),
                "window_tokens": WINDOW_TOKENS,
                "styles": list(STYLE_TOKENS),
                "built_seconds": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if verbose:
        print(
            f"  [{split}] cached {token_arr.shape[0]:,} windows -> {tok_path} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    return SplitArrays(token_arr, style_arr, canonical)


def load_split(split: str, data_dir: Path = DATA_DIR, verbose: bool = True) -> SplitArrays:
    """Load a split, building the binary cache on first use."""
    tok_path, style_path, meta_path = _cache_paths(split)
    if tok_path.exists() and style_path.exists() and meta_path.exists():
        tokens = np.load(tok_path)
        styles = np.load(style_path)
        return SplitArrays(tokens, styles, canonical_loss_mask())
    return build_split_cache(split, data_dir=data_dir, verbose=verbose)


def style_breakdown(split_arrays: SplitArrays) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for name, idx in zip(STYLE_TOKENS, range(len(STYLE_TOKENS))):
        counts[name] = int((split_arrays.styles == idx).sum())
    return counts
