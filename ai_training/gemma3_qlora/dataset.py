"""Dataset + collation for the Gemma 3 1B QLoRA run.

The Phase 1 cache (``ai_training/mini_transformer/data.py``) already parses the
2 GB of JSONL into compact ``uint8`` arrays on the D: drive. This module
reuses that cache and adds the two things Phase 2 needs on top of it:

1. **Gemma id mapping.** The cached ids are boxing ids ``0..62``; the Gemma
   tokenizer maps them to ``<unused0>..<unused62>`` -> Gemma ids ``6..68``.
2. **Stratification.** The training budget must be spread evenly over all
   40 ``blue_archetype x red_style`` cells, and the evaluation subset must be
   a *fixed* stratified sample of the validation split.

Causal shift
------------
``logits[:, :-1]`` predicts ``input_ids[:, 1:]``, so the mask that is applied
to the *labels* is ``loss_mask[:, 1:]``. The RED_ACT token of turn ``t`` sits
at window position ``2 + 9*t + 7``, therefore the *logit* that predicts it is
at position ``2 + 9*t + 6``. :func:`supervised_logit_positions` returns
exactly those 42 positions, and :func:`masked_red_act_loss` implements the
verified shift.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..mini_transformer.data import (
    HEADER_TOKENS,
    RED_ACT_OFFSET,
    STYLE_TOKENS,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
    load_split,
)
from ..paths import DATA_DIR, cache_dir
from .config import GEMMA_UNUSED_BASE

#: The 10 Blue archetypes (kept in sync with ``boxing_sim.policies.blue``).
BLUE_ARCHETYPES: Tuple[str, ...] = (
    "jab_spammer",
    "one_two_three_brawler",
    "body_hunter",
    "high_guard_turtle",
    "heavy_headhunter",
    "out_boxer_runner",
    "feint_baiter",
    "corner_panic_dasher",
    "flank_pivoter",
    "mid_round_switcher",
)

#: Number of ``blue_archetype x red_style`` cells.
NUM_CELLS = len(BLUE_ARCHETYPES) * len(STYLE_TOKENS)


@dataclass
class StratifiedSplit:
    """A stratified view over one data split."""

    tokens: np.ndarray  # (N, 380) uint8 - boxing ids 0..62
    styles: np.ndarray  # (N,) uint8 - index into STYLE_TOKENS
    archetypes: np.ndarray  # (N,) uint8 - index into BLUE_ARCHETYPES
    cells: np.ndarray  # (N,) uint16 - archetype * 4 + style

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def cell_counts(self) -> Dict[int, int]:
        counts = np.bincount(self.cells, minlength=NUM_CELLS)
        return {int(i): int(c) for i, c in enumerate(counts)}


def _archetype_cache_path(split: str) -> Path:
    root = cache_dir() / "gemma3_qlora"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{split}_archetypes.npy"


def load_archetypes(split: str, data_dir: Path = DATA_DIR, verbose: bool = True) -> np.ndarray:
    """Read the ``blue_archetype`` of every window of a split.

    The JSONL is 2 GB for the training split, so the archetype column is
    cached as a ``uint8`` array on the D: drive (360 k bytes) and only parsed
    once. The rows are read in order, so the array lines up with the token
    cache built by ``mini_transformer.data``.
    """
    path = _archetype_cache_path(split)
    if path.exists():
        return np.load(path)

    source = Path(data_dir) / f"{split}_gemma.jsonl"
    if not source.exists():
        raise FileNotFoundError(f"missing dataset split: {source}")

    key = '"blue_archetype":"'
    index = {name: i for i, name in enumerate(BLUE_ARCHETYPES)}
    out: List[int] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            start = line.find(key)
            if start < 0:
                row = json.loads(line)
                name = row["meta"]["blue_archetype"]
            else:
                start += len(key)
                end = line.find('"', start)
                name = line[start:end]
            if name not in index:
                raise ValueError(f"{split} line {line_no}: unknown archetype {name!r}")
            out.append(index[name])
            if verbose and len(out) % 100_000 == 0:
                print(f"  [{split}] read {len(out):,} archetypes", flush=True)

    arr = np.asarray(out, dtype=np.uint8)
    np.save(path, arr)
    if verbose:
        print(f"  [{split}] cached {arr.shape[0]:,} archetypes -> {path}", flush=True)
    return arr


def load_stratified_split(split: str, verbose: bool = True) -> StratifiedSplit:
    """Load a split with its cell labels attached."""
    arrays = load_split(split, verbose=verbose)
    archetypes = load_archetypes(split, verbose=verbose)
    if len(archetypes) != len(arrays):
        raise ValueError(
            f"{split}: {len(archetypes)} archetype rows but {len(arrays)} cached windows"
        )
    styles = arrays.styles.astype(np.int64)
    cells = (archetypes.astype(np.int64) * len(STYLE_TOKENS) + styles).astype(np.uint16)
    return StratifiedSplit(arrays.tokens, styles, archetypes, cells)


def stratified_indices(
    cells: np.ndarray,
    count: int,
    seed: int = 1234,
    num_cells: int = NUM_CELLS,
) -> np.ndarray:
    """Pick ``count`` rows spread as evenly as possible over the cells.

    Every cell contributes ``count // num_cells`` rows; the remainder is
    handed out to the first ``count % num_cells`` cells (in cell order) so
    the selection is deterministic and reproducible.
    """
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    per_cell, remainder = divmod(count, num_cells)

    picks: List[np.ndarray] = []
    for cell in range(num_cells):
        members = np.flatnonzero(cells == cell)
        if members.size == 0:
            continue
        take = per_cell + (1 if cell < remainder else 0)
        if take <= 0:
            continue
        take = min(take, members.size)
        chosen = rng.choice(members, size=take, replace=False)
        picks.append(np.sort(chosen))

    if not picks:
        raise ValueError("no rows available for stratification")

    selected = np.concatenate(picks)
    if selected.size > count:
        selected = selected[:count]
    rng.shuffle(selected)
    return selected.astype(np.int64)


# --------------------------------------------------------------------- masks
def supervised_label_positions() -> np.ndarray:
    """Window positions whose *token* is the RED_ACT move."""
    return np.asarray(
        [HEADER_TOKENS + t * TURN_TOKENS + RED_ACT_OFFSET for t in range(TURNS_PER_WINDOW)],
        dtype=np.int64,
    )


def supervised_logit_positions() -> np.ndarray:
    """Window positions of the *logits* that predict the RED_ACT moves.

    ``logits[:, p]`` predicts ``input_ids[:, p + 1]``, so predicting the
    RED_ACT token at position ``q`` needs the logit at ``q - 1``.
    """
    return supervised_label_positions() - 1


def canonical_loss_mask() -> np.ndarray:
    """The ``loss_mask`` every window carries (1 at each RED_ACT slot)."""
    mask = np.zeros(WINDOW_TOKENS, dtype=np.uint8)
    mask[supervised_label_positions()] = 1
    return mask


def to_gemma_ids(tokens: np.ndarray) -> np.ndarray:
    """Boxing ids (``0..62``) -> Gemma ids (``6..68``)."""
    return (tokens.astype(np.int64) + GEMMA_UNUSED_BASE)


def masked_red_act_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    restricted: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Cross-entropy on the RED_ACT positions only.

    Two calling conventions:

    ``restricted=False`` (default) - the **full sequence** form. ``logits`` is
    ``(B, T, V)``, ``labels`` is ``(B, T)`` and ``loss_mask`` is ``(B, T)``.
    The verified causal shift is applied internally: ``logits[:, p]``
    predicts ``labels[:, p + 1]``, so the mask that selects the supervised
    positions is ``loss_mask[:, 1:]``.

    ``restricted=True`` - the **pre-gathered** form. ``logits`` is already
    gathered at the supervised *logit* positions ``(B, P, V)`` and ``labels``
    / ``loss_mask`` are the matching *label* positions ``(B, P)``. No further
    shift is applied; the caller is responsible for the alignment.

    The flag is explicit because the two forms have identical tensor shapes
    and cannot be told apart by inspecting them.
    """
    if restricted:
        shift_logits = logits
        shift_labels = labels
        shift_mask = loss_mask.bool()
        if shift_mask.shape != shift_labels.shape:
            raise ValueError(
                f"mask {tuple(shift_mask.shape)} does not match labels "
                f"{tuple(shift_labels.shape)}"
            )
    else:
        if logits.shape[1] != labels.shape[1]:
            raise ValueError(
                f"full-sequence form needs logits and labels of equal length, got "
                f"{tuple(logits.shape)} and {tuple(labels.shape)}"
            )
        if loss_mask.shape[1] != labels.shape[1]:
            raise ValueError(
                f"mask {tuple(loss_mask.shape)} does not match labels "
                f"{tuple(labels.shape)}"
            )
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        shift_mask = loss_mask[:, 1:].bool()

    flat_idx = shift_mask.reshape(-1).nonzero(as_tuple=True)[0]
    if flat_idx.numel() == 0:
        raise ValueError("no supervised positions in this batch")
    selected_logits = shift_logits.reshape(-1, shift_logits.size(-1)).index_select(0, flat_idx)
    selected_labels = shift_labels.reshape(-1).index_select(0, flat_idx)
    loss = torch.nn.functional.cross_entropy(selected_logits.float(), selected_labels)
    return loss, int(flat_idx.numel())


# ------------------------------------------------------------------ batching
class Gemma3WindowDataset(torch.utils.data.Dataset):
    """A torch dataset over Gemma windows with the canonical loss mask."""

    def __init__(self, split: StratifiedSplit, indices: Optional[Sequence[int]] = None):
        self.split = split
        self.indices = (
            np.asarray(indices, dtype=np.int64)
            if indices is not None
            else np.arange(len(split), dtype=np.int64)
        )
        self.loss_mask = canonical_loss_mask()

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        row = int(self.indices[i])
        ids = torch.from_numpy(to_gemma_ids(self.split.tokens[row]))
        return {
            "input_ids": ids,
            "labels": ids.clone(),
            "loss_mask": torch.from_numpy(self.loss_mask.astype(np.int64)),
            "style": torch.tensor(int(self.split.styles[row]), dtype=torch.long),
            "cell": torch.tensor(int(self.split.cells[row]), dtype=torch.long),
        }


def collate_windows(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack a list of window dicts into batched tensors."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "loss_mask": torch.stack([b["loss_mask"] for b in batch]),
        "style": torch.stack([b["style"] for b in batch]),
        "cell": torch.stack([b["cell"] for b in batch]),
    }


def make_dataloader(
    split: StratifiedSplit,
    indices: Sequence[int],
    batch_size: int,
    shuffle: bool,
    seed: int = 1234,
    num_workers: int = 0,
    drop_last: bool = True,
) -> torch.utils.data.DataLoader:
    dataset = Gemma3WindowDataset(split, indices)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_windows,
        drop_last=drop_last,
        generator=generator,
        pin_memory=False,
    )
