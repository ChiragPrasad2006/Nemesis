"""Dataset construction: 380-token windows, stratified splits, transcripts."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

from .policies.blue import ARCHETYPES
from .policies.red import RED_STYLES
from .sim import Bout, BoutResult
from .vocab import (
    HEADER_TOKENS,
    ID_TO_GEMMA,
    SYMBOL_TO_ID,
    TURNS_PER_WINDOW,
    TURN_TOKENS,
    build_vocab_map,
)

HEADER_ROUND = "CTRL_ROUND_START"
HEADER_CONTINUE = "CTRL_KD_RESET"
SPLITS = ("train", "val", "test")


def bout_identity(index: int) -> Tuple[str, str]:
    """Deterministic archetype/style cell for a bout index."""
    archetype = ARCHETYPES[index % len(ARCHETYPES)]
    style = RED_STYLES[(index // len(ARCHETYPES)) % len(RED_STYLES)]
    return archetype, style


def assign_splits(total: int, seed: int = 1234) -> List[str]:
    """Stratified 90/5/5 split across every archetype x style cell."""
    cells = len(ARCHETYPES) * len(RED_STYLES)
    n_val = int(total * 0.05)
    n_test = int(total * 0.05)

    val_quotas = [0] * cells
    test_quotas = [0] * cells
    for i in range(n_val):
        val_quotas[(i + seed) % cells] += 1
    for i in range(n_test):
        test_quotas[(i + seed + cells // 2) % cells] += 1

    rng = random.Random(seed)
    labels = ["train"] * total
    for cell in range(cells):
        members = list(range(cell, total, cells))
        rng.shuffle(members)
        v = min(val_quotas[cell], len(members))
        t = min(test_quotas[cell], len(members) - v)
        for position, bout in enumerate(members):
            if position < v:
                labels[bout] = "val"
            elif position < v + t:
                labels[bout] = "test"
            else:
                labels[bout] = "train"
    return labels


def build_sample(records: Sequence, style_token: str, header: str, result: BoutResult) -> dict:
    symbols: List[str] = [header, style_token]
    mask: List[int] = [0] * HEADER_TOKENS
    for record in records:
        symbols.extend(record.obs_tokens)
        symbols.append(record.red_action)
        symbols.append(record.blue_action)
        mask.extend([0] * (TURN_TOKENS - 2) + [1, 0])
    ids = [SYMBOL_TO_ID[s] for s in symbols]
    text = "".join(ID_TO_GEMMA[i] for i in ids)
    return {
        "text": text,
        "token_ids": ids,
        "loss_mask": mask,
        "meta": {
            "red_style": result.red_style,
            "blue_archetype": result.blue_archetype,
            "red_win": bool(result.red_win),
        },
    }


def bout_samples(result: BoutResult, max_windows: int = 0) -> Iterator[dict]:
    produced = 0
    for start, end in result.round_slices:
        if end - start < TURNS_PER_WINDOW:
            continue
        cursor = start
        first = True
        while cursor + TURNS_PER_WINDOW <= end:
            records = result.turns[cursor : cursor + TURNS_PER_WINDOW]
            header = HEADER_ROUND if first else HEADER_CONTINUE
            yield build_sample(records, result.red_style, header, result)
            first = False
            cursor += TURNS_PER_WINDOW
            produced += 1
            if max_windows and produced >= max_windows:
                return
        # Include a round-ending tail window when >= half a window of unseen turns remains.
        if end - cursor >= TURNS_PER_WINDOW // 2:
            records = result.turns[end - TURNS_PER_WINDOW : end]
            yield build_sample(records, result.red_style, HEADER_CONTINUE, result)
            produced += 1
            if max_windows and produced >= max_windows:
                return


# --------------------------------------------------------------------- workers
def _run_chunk(job) -> Tuple[int, Dict[str, int]]:
    chunk_id, indices, chunk_splits, seed, out_dir, max_windows = job
    parts_dir = Path(out_dir) / ".parts"
    handles = {
        name: open(parts_dir / f"{chunk_id:05d}.{name}.jsonl", "w", encoding="utf-8")
        for name in SPLITS
    }
    counts = {name: 0 for name in SPLITS}
    try:
        for index in indices:
            archetype, style = bout_identity(index)
            result = Bout(index, archetype, style, seed * 1000003 + index).run()
            split = chunk_splits[index - indices[0]]
            for sample in bout_samples(result, max_windows):
                handles[split].write(json.dumps(sample, separators=(",", ":")) + "\n")
                counts[split] += 1
    finally:
        for handle in handles.values():
            handle.close()
    return chunk_id, counts


def _debug_transcript(result: BoutResult) -> str:
    lines = [
        f"BOUT {result.bout_id:05d} | BLUE={result.blue_archetype} | RED={result.red_style} | "
        f"red_win={result.red_win} ko={result.ko}"
    ]
    for record in result.turns:
        dist, ring, angle, stamina, status, hp, clock = record.obs_tokens
        prediction = record.red_prediction or "-"
        hit = "HIT" if record.prediction_hit else "   "
        lines.append(
            f"  t={record.turn:03d} R{record.round_no} | {dist:<8} {ring:<12} {angle:<13} "
            f"{stamina} {status:<16} {hp:<11} {clock:<14} | "
            f"RED={record.red_action:<9} BLUE={record.blue_action:<9} pred={prediction:<9} {hit}"
        )
    return "\n".join(lines) + "\n"


def _write_debug_samples(out_dir: Path, count: int, seed: int) -> None:
    blocks = []
    for i in range(count):
        archetype, style = bout_identity(i)
        result = Bout(i, archetype, style, seed * 7919 + i).run()
        blocks.append(_debug_transcript(result))
    (out_dir / "debug_samples.txt").write_text("\n".join(blocks), encoding="utf-8")


def generate(
    out_dir: str = "data",
    bouts: int = 30000,
    seed: int = 1234,
    workers: int = 0,
    debug_bouts: int = 20,
    max_windows_per_bout: int = 0,
    chunk_size: int = 100,
    progress: bool = True,
) -> Dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = out / ".parts"
    if parts.exists():
        for stale in parts.glob("*.jsonl"):
            stale.unlink()
    parts.mkdir(exist_ok=True)

    (out / "vocab_map.json").write_text(
        json.dumps(build_vocab_map(), indent=2), encoding="utf-8"
    )

    splits = assign_splits(bouts, seed)
    indices = list(range(bouts))
    chunks = [indices[i : i + chunk_size] for i in range(0, len(indices), chunk_size)]
    jobs = [
        (cid, chunk, [splits[i] for i in chunk], seed, str(out), max_windows_per_bout)
        for cid, chunk in enumerate(chunks)
    ]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    totals = {name: 0 for name in SPLITS}

    if workers <= 1 or len(jobs) == 1:
        for done, job in enumerate(jobs, 1):
            _, counts = _run_chunk(job)
            for name in SPLITS:
                totals[name] += counts[name]
            if progress and done % 10 == 0:
                print(
                    f"  chunks {done}/{len(jobs)} | train={totals['train']} val={totals['val']} test={totals['test']}",
                    flush=True,
                )
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for done, (_, counts) in enumerate(pool.imap_unordered(_run_chunk, jobs), 1):
                for name in SPLITS:
                    totals[name] += counts[name]
                if progress and done % 10 == 0:
                    print(
                        f"  chunks {done}/{len(jobs)} | train={totals['train']} val={totals['val']} test={totals['test']}",
                        flush=True,
                    )

    for name in SPLITS:
        final = out / f"{name}_gemma.jsonl"
        with open(final, "wb") as sink:
            for piece in sorted(parts.glob(f"*.{name}.jsonl")):
                sink.write(piece.read_bytes())
                piece.unlink()
    parts.rmdir()

    _write_debug_samples(out, debug_bouts, seed)
    if progress:
        print(f"wrote {sum(totals.values())} windows -> {out}", flush=True)
    return totals
