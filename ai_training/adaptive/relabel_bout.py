"""Phase 5 - post-battle mistake relabeling + experience-replay mixing.

What it does
------------
1. Parses a recorded Unity bout (``Logs/Bouts/bout_<timestamp>.json``) - or a
   list of recent bouts - into the simulator's 9-token turn layout.
2. For every turn it decides whether Red made a **mistake** and, if so,
   replaces Red's action with the *legal optimal counter* computed by
   :func:`boxing_sim.policies.red.legal_counter_for`.

   The counter oracle only sees what Red could have seen at decision time
   (the 7 observation tokens + the rolling history of **finished** turns), so
   the relabeled targets never leak Blue's unrevealed action.

   The stamina gate is respected strictly: with ``RS_LOW`` the relabeled
   action is never ``M_DASH`` / ``A_HKR`` / ``A_UPP``.
3. Emits corrected 380-token windows (2 header + 42 turns x 9 tokens) in the
   exact ``train_gemma.jsonl`` schema.
4. Blends the corrected player windows with stratified core replay windows
   sampled from ``boxing_sim/data/train_gemma.jsonl`` (all 40
   ``archetype x style`` cells) at a 75/25 ratio and writes
   ``replay_mix.jsonl`` plus a summary JSON.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.adaptive.relabel_bout
    D:\\MLops\\.venv\\Scripts\\python.exe -m ai_training.adaptive.relabel_bout --bout <file.json>
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..paths import DATA_DIR, RESULTS_DIR, ensure_boxing_sim_on_path

ensure_boxing_sim_on_path()

from boxing_sim.actions import STAMINA_GATED, is_legal  # noqa: E402
from boxing_sim.policies.red import legal_counter_for  # noqa: E402
from boxing_sim.vocab import (  # noqa: E402
    HEADER_TOKENS,
    ID_TO_GEMMA,
    MOVE_TOKENS,
    RED_ACT_OFFSET,
    SYMBOL_TO_ID,
    TURN_TOKENS,
    TURNS_PER_WINDOW,
    WINDOW_TOKENS,
)

from . import ADAPTED_ROOT, REPLAY_MIX_PATH, RELAYOUT_SUMMARY_PATH  # noqa: E402

#: The header control token of the first window of a bout.
HEADER_ROUND = "CTRL_ROUND_START"
#: The header control token of every continuation window.
HEADER_CONTINUE = "CTRL_KD_RESET"

#: How many past turns of Blue/Red history the counter oracle may read.
HISTORY_WINDOW = 6

#: Fraction of the mixed dataset that comes from the corrected player windows.
PLAYER_FRACTION = 0.25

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

#: The 4 Red styles.
RED_STYLES: Tuple[str, ...] = (
    "STYLE_ADAPTIVE",
    "STYLE_COUNTER",
    "STYLE_SWARMER",
    "STYLE_OUTBOXER",
)

#: Number of ``blue_archetype x red_style`` cells.
NUM_CELLS = len(BLUE_ARCHETYPES) * len(RED_STYLES)


# --------------------------------------------------------------------- records
@dataclass
class BoutTurn:
    """One recorded turn of a Unity bout."""

    turn_idx: int
    round_idx: int
    obs: Tuple[str, ...]
    red_act: str
    blue_act: str
    red_dmg_taken: float = 0.0
    blue_dmg_taken: float = 0.0
    red_guard_broken: bool = False
    stamina_gated: str = ""

    @property
    def stamina_token(self) -> str:
        """The Red stamina token of this turn (obs slot 3)."""
        return self.obs[3]

    @property
    def was_mistake(self) -> bool:
        """True when Red took clean damage or had its guard broken."""
        return self.red_dmg_taken > 0.0 or self.red_guard_broken

    @property
    def was_success(self) -> bool:
        """True when Red landed clean damage or evaded/blocked successfully."""
        if self.blue_dmg_taken > 0.0:
            return True
        # Red's defence cleanly beat Blue's strike.
        if self.red_act.startswith("D_") and self.blue_act.startswith("A_"):
            from boxing_sim.actions import defense_outcome

            return defense_outcome(self.red_act, self.blue_act) in ("evade", "block")
        return False


@dataclass
class BoutRecord:
    """A parsed Unity bout file."""

    bout_id: str
    timestamp: str
    red_style: str
    winner: str
    rounds_played: int
    turns: List[BoutTurn] = field(default_factory=list)
    source_path: str = ""


def parse_bout(payload: Dict[str, object], source_path: str = "") -> BoutRecord:
    """Parse the JSON object Unity's ``BoutRecorder`` wrote.

    The schema is validated strictly so a malformed log fails loudly instead
    of silently producing garbage training windows.
    """
    for key in ("bout_id", "timestamp", "red_style", "winner", "rounds_played", "turns"):
        if key not in payload:
            raise ValueError(f"bout record is missing {key!r}")

    raw_turns = payload["turns"]
    if not isinstance(raw_turns, list):
        raise ValueError("bout record 'turns' must be a list")

    turns: List[BoutTurn] = []
    for index, raw in enumerate(raw_turns):
        if not isinstance(raw, dict):
            raise ValueError(f"turn {index} is not an object")
        obs = raw.get("obs")
        if not isinstance(obs, list) or len(obs) != 7:
            raise ValueError(f"turn {index} must carry exactly 7 observation tokens")
        for token in obs:
            if token not in SYMBOL_TO_ID:
                raise ValueError(f"turn {index} has an unknown observation token {token!r}")
        red_act = raw.get("red_act")
        blue_act = raw.get("blue_act")
        if red_act not in MOVE_TOKENS:
            raise ValueError(f"turn {index} has an unknown red_act {red_act!r}")
        if blue_act not in MOVE_TOKENS:
            raise ValueError(f"turn {index} has an unknown blue_act {blue_act!r}")
        turns.append(
            BoutTurn(
                turn_idx=int(raw.get("turn_idx", index)),
                round_idx=int(raw.get("round_idx", 1)),
                obs=tuple(obs),
                red_act=red_act,
                blue_act=blue_act,
                red_dmg_taken=float(raw.get("red_dmg_taken", 0.0)),
                blue_dmg_taken=float(raw.get("blue_dmg_taken", 0.0)),
                red_guard_broken=bool(raw.get("red_guard_broken", False)),
                stamina_gated=str(raw.get("stamina_gated", "")),
            )
        )

    return BoutRecord(
        bout_id=str(payload["bout_id"]),
        timestamp=str(payload["timestamp"]),
        red_style=str(payload["red_style"]),
        winner=str(payload["winner"]),
        rounds_played=int(payload["rounds_played"]),
        turns=turns,
        source_path=source_path,
    )


def load_bout(path: Path) -> BoutRecord:
    """Read and parse one bout JSON file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_bout(payload, source_path=str(path))


def find_recent_bouts(Logs_dir: Path, limit: int = 5) -> List[Path]:
    """The ``limit`` most recent ``bout_*.json`` files, newest first."""
    folder = Path(Logs_dir) / "Bouts"
    if not folder.exists():
        return []
    files = sorted(folder.glob("bout_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


# ------------------------------------------------------------------ relabeling
@dataclass
class RelabelStats:
    """Counters of one relabeling run."""

    turns_total: int = 0
    turns_relabeled: int = 0
    turns_retained: int = 0
    illegal_relabels: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "turns_total": self.turns_total,
            "turns_relabeled": self.turns_relabeled,
            "turns_retained": self.turns_retained,
            "illegal_relabels": self.illegal_relabels,
        }


def relabel_turns(turns: Sequence[BoutTurn]) -> Tuple[List[str], RelabelStats]:
    """Return the corrected Red actions of a bout plus the run counters.

    A turn is relabelled only when Red made a mistake (took clean damage or
    had its guard broken) **and** the counter oracle could read a legal
    counter from the leak-free history. Wins are always retained.
    """
    stats = RelabelStats()
    actions: List[str] = []
    blue_history: List[str] = []
    red_history: List[str] = []

    for turn in turns:
        stats.turns_total += 1
        chosen = turn.red_act

        if turn.was_mistake:
            counter = legal_counter_for(
                turn.obs,
                tuple(blue_history[-HISTORY_WINDOW:]),
                tuple(red_history[-HISTORY_WINDOW:]),
                turn.stamina_token,
            )
            if counter is not None:
                # The gate must hold for the *recorded* stamina of the turn.
                from boxing_sim.policies.red import STAMINA_VALUES

                stamina = STAMINA_VALUES[turn.stamina_token]
                if not is_legal(counter, stamina):
                    stats.illegal_relabels += 1
                else:
                    chosen = counter

        if chosen != turn.red_act:
            stats.turns_relabeled += 1
        else:
            stats.turns_retained += 1

        actions.append(chosen)
        # The history only ever holds *finished* turns.
        blue_history.append(turn.blue_act)
        red_history.append(turn.red_act)

    return actions, stats


# --------------------------------------------------------------------- windows
def build_windows(
    bout: BoutRecord,
    red_actions: Sequence[str],
) -> List[Dict[str, object]]:
    """Turn a corrected bout into 380-token windows in the dataset schema.

    The window layout is exactly the simulator's: a 2-token header followed
    by 42 nine-token turn blocks. The header is ``CTRL_ROUND_START`` for the
    first window of a round and ``CTRL_KD_RESET`` for every continuation
    window, and the loss mask is ``1`` **only** at the ``RED_ACT`` slot.
    """
    if len(red_actions) != len(bout.turns):
        raise ValueError("red_actions must have one entry per turn")

    windows: List[Dict[str, object]] = []
    # Group the turns by round so each round contributes its own windows.
    round_slices: List[Tuple[int, int]] = []
    start = 0
    for index in range(1, len(bout.turns) + 1):
        if index == len(bout.turns) or bout.turns[index].round_idx != bout.turns[start].round_idx:
            round_slices.append((start, index))
            start = index

    for round_start, round_end in round_slices:
        cursor = round_start
        first = True
        while cursor + TURNS_PER_WINDOW <= round_end:
            windows.append(
                _make_window(
                    bout,
                    list(range(cursor, cursor + TURNS_PER_WINDOW)),
                    red_actions,
                    HEADER_ROUND if first else HEADER_CONTINUE,
                )
            )
            first = False
            cursor += TURNS_PER_WINDOW
        # A trailing window when at least half a window of unseen turns is left.
        if round_end - cursor >= TURNS_PER_WINDOW // 2:
            windows.append(
                _make_window(
                    bout,
                    list(range(round_end - TURNS_PER_WINDOW, round_end)),
                    red_actions,
                    HEADER_CONTINUE,
                )
            )

    return windows


def _make_window(
    bout: BoutRecord,
    indices: Sequence[int],
    red_actions: Sequence[str],
    header: str,
) -> Dict[str, object]:
    """One window in the exact ``train_gemma.jsonl`` schema."""
    symbols: List[str] = [header, bout.red_style]
    mask: List[int] = [0] * HEADER_TOKENS
    for index in indices:
        turn = bout.turns[index]
        symbols.extend(turn.obs)
        symbols.append(red_actions[index])
        symbols.append(turn.blue_act)
        mask.extend([0] * (TURN_TOKENS - 2) + [1, 0])

    if len(symbols) != WINDOW_TOKENS:
        raise ValueError(f"window holds {len(symbols)} tokens, expected {WINDOW_TOKENS}")

    ids = [SYMBOL_TO_ID[s] for s in symbols]
    text = "".join(ID_TO_GEMMA[i] for i in ids)
    return {
        "text": text,
        "token_ids": ids,
        "loss_mask": mask,
        "meta": {
            "red_style": bout.red_style,
            "blue_archetype": "human_player",
            "red_win": bout.winner == "red",
            "source": "player_adapted",
            "bout_id": bout.bout_id,
        },
    }


# -------------------------------------------------------------- core replay
def _cell_of(meta: Dict[str, object]) -> Optional[int]:
    archetype = meta.get("blue_archetype")
    style = meta.get("red_style")
    if archetype not in BLUE_ARCHETYPES or style not in RED_STYLES:
        return None
    return BLUE_ARCHETYPES.index(archetype) * len(RED_STYLES) + RED_STYLES.index(style)


def generate_core_replay(
    count: int,
    seed: int = 1234,
    cache_path: Optional[Path] = None,
    verbose: bool = True,
) -> List[Dict[str, object]]:
    """Synthesize stratified core replay windows using ``boxing_sim`` directly.

    Used automatically on machines that do not carry the 2 GB ``train_gemma.jsonl``
    training split so Phase 5 post-battle adaptation works out of the box.
    """
    from boxing_sim.dataset import bout_samples
    from boxing_sim.sim import Bout

    cache = cache_path or (ADAPTED_ROOT / f"core_replay_cache_{count}_{seed}.jsonl")
    if cache.exists():
        cached_rows: List[Dict[str, object]] = []
        with cache.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    cached_rows.append(json.loads(line))
        if len(cached_rows) >= count:
            return cached_rows[:count]

    per_cell, remainder = divmod(count, NUM_CELLS)
    quota = [per_cell + (1 if cell < remainder else 0) for cell in range(NUM_CELLS)]
    picked: Dict[int, List[Dict[str, object]]] = {cell: [] for cell in range(NUM_CELLS)}

    t0 = time.time()
    bout_idx = 0
    for cell in range(NUM_CELLS):
        archetype = BLUE_ARCHETYPES[cell // len(RED_STYLES)]
        style = RED_STYLES[cell % len(RED_STYLES)]
        need = quota[cell]
        attempts = 0
        while len(picked[cell]) < need and attempts < 25:
            result = Bout(bout_idx, archetype, style, seed * 1000003 + bout_idx).run()
            bout_idx += 1
            attempts += 1
            for sample in bout_samples(result):
                picked[cell].append(sample)
                if len(picked[cell]) >= need:
                    break

    windows: List[Dict[str, object]] = []
    for cell in range(NUM_CELLS):
        windows.extend(picked[cell])
    rng = random.Random(seed)
    rng.shuffle(windows)

    try:
        write_jsonl(windows, cache)
    except OSError:
        pass
    if verbose:
        print(
            f"  [core replay] synthesized {len(windows):,} windows over "
            f"{sum(1 for c in range(NUM_CELLS) if picked[c])}/{NUM_CELLS} cells "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
    return windows


def sample_core_replay(
    source: Path,
    count: int,
    seed: int = 1234,
    verbose: bool = True,
) -> List[Dict[str, object]]:
    """Stratified core-replay windows covering all 40 archetype x style cells.

    ``train_gemma.jsonl`` is ~2 GB, so it is streamed once and the windows are
    picked per cell with a deterministic RNG. If the default split file is not
    present (e.g. on a player's fresh clone), falls back to synthesizing the
    stratified core windows from ``boxing_sim``.
    """
    source = Path(source)
    if not source.exists():
        if source.resolve() == (DATA_DIR / "train_gemma.jsonl").resolve():
            return generate_core_replay(count, seed=seed, verbose=verbose)
        raise FileNotFoundError(f"missing dataset split: {source}")

    per_cell, remainder = divmod(count, NUM_CELLS)
    quota = [per_cell + (1 if cell < remainder else 0) for cell in range(NUM_CELLS)]
    picked: Dict[int, List[Dict[str, object]]] = {cell: [] for cell in range(NUM_CELLS)}
    filled = [0] * NUM_CELLS

    rng = random.Random(seed)
    t0 = time.time()
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if all(filled[cell] >= quota[cell] for cell in range(NUM_CELLS)):
                break
            # A cheap pre-filter: the meta block is at the end of the row.
            marker = line.rfind('"meta":')
            if marker < 0:
                continue
            meta_start = line.find('"blue_archetype":"', marker)
            if meta_start < 0:
                continue
            archetype = line[meta_start + 18 : line.find('"', meta_start + 18)]
            # "red_style" comes *before* "blue_archetype" in the meta block, so
            # the search has to start at the meta marker, not at meta_start.
            style_marker = line.find('"red_style":"', marker)
            if style_marker < 0:
                continue
            style = line[style_marker + 13 : line.find('"', style_marker + 13)]
            cell = _cell_of({"blue_archetype": archetype, "red_style": style})
            if cell is None or filled[cell] >= quota[cell]:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            picked[cell].append(row)
            filled[cell] += 1
            if verbose and line_no and line_no % 50_000 == 0:
                print(
                    f"  [core replay] scanned {line_no:,} lines | "
                    f"picked {sum(filled):,}/{count:,}",
                    flush=True,
                )

    total = sum(filled)
    if verbose:
        print(
            f"  [core replay] {total:,} windows over "
            f"{sum(1 for c in filled if c > 0)}/{NUM_CELLS} cells "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    windows: List[Dict[str, object]] = []
    for cell in range(NUM_CELLS):
        windows.extend(picked[cell])
    # Deterministic shuffle so the mix is not ordered by cell.
    rng.shuffle(windows)
    return windows


def _upsample(windows: Sequence[Dict[str, object]], target: int) -> List[Dict[str, object]]:
    """Repeat the player windows up to ``target`` entries.

    The copies are marked with ``upsampled`` so the summary can report how
    much repetition the mix carries.
    """
    if not windows:
        return []
    out: List[Dict[str, object]] = []
    index = 0
    while len(out) < target:
        source = windows[index % len(windows)]
        copy = json.loads(json.dumps(source))
        copy["meta"] = dict(copy.get("meta", {}))
        copy["meta"]["upsampled"] = index >= len(windows)
        out.append(copy)
        index += 1
    return out


def build_replay_mix(
    player_windows: Sequence[Dict[str, object]],
    core_windows: Sequence[Dict[str, object]],
    total: int = 400,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Blend the player and core windows at a 75/25 ratio.

    ``total`` is the size of the mixed dataset; 25% of it comes from the
    corrected player windows (upsampled when a single bout only produced a
    handful of them) and 75% from the stratified core replay.
    """
    total = max(4, int(total))
    player_target = max(1, int(round(total * PLAYER_FRACTION)))
    core_target = total - player_target

    player = _upsample(player_windows, player_target) if player_windows else []
    core = list(core_windows)
    if len(core) > core_target:
        core = core[:core_target]
    elif len(core) < core_target:
        core = _upsample(core, core_target) if core else []

    # Tag both halves so the mix is self-describing: the core rows come from
    # ``train_gemma.jsonl`` and carry no ``source`` of their own.
    for window, source in ((player, "player_adapted"), (core, "core")):
        for row in window:
            meta = row.get("meta")
            row["meta"] = dict(meta) if isinstance(meta, dict) else {}
            row["meta"]["source"] = source

    mixed = player + core
    report = {
        "total_windows": len(mixed),
        "player_windows": len(player),
        "core_windows": len(core),
        "player_fraction": len(player) / max(1, len(mixed)),
        "player_source_windows": len(player_windows),
        "player_upsampled": max(0, len(player) - len(player_windows)),
    }
    return mixed, report


def write_jsonl(rows: Iterable[Dict[str, object]], path: Path) -> int:
    """Write the rows as newline-delimited JSON. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            count += 1
    return count


# ----------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bout", action="append", default=[], type=str,
                   help="a recorded bout JSON (repeatable)")
    p.add_argument("--logs-dir", default="Logs", type=str,
                   help="Unity project folder holding Logs/Bouts/")
    p.add_argument("--recent", type=int, default=0,
                   help="use the N most recent recorded bouts")
    p.add_argument("--out", default=str(REPLAY_MIX_PATH),
                   help="the mixed replay dataset")
    p.add_argument("--summary", default=str(RELAYOUT_SUMMARY_PATH),
                   help="the summary JSON")
    p.add_argument("--core-source", default=str(DATA_DIR / "train_gemma.jsonl"),
                   help="the core replay source split")
    p.add_argument("--core-windows", type=int, default=300,
                   help="how many core replay windows to sample")
    p.add_argument("--mix-size", type=int, default=400,
                   help="the size of the mixed replay dataset")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--no-core", action="store_true",
                   help="skip the core replay (player windows only)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    paths: List[Path] = [Path(p) for p in args.bout]
    if args.recent > 0:
        paths.extend(find_recent_bouts(Path(args.logs_dir), args.recent))
    if not paths:
        raise SystemExit(
            "no bout files given - pass --bout <file> or --recent <n> "
            f"(looked in {Path(args.logs_dir) / 'Bouts'})"
        )

    stats = RelabelStats()
    player_windows: List[Dict[str, object]] = []
    per_bout: List[Dict[str, object]] = []
    for path in paths:
        bout = load_bout(path)
        actions, bout_stats = relabel_turns(bout.turns)
        windows = build_windows(bout, actions)
        player_windows.extend(windows)
        stats.turns_total += bout_stats.turns_total
        stats.turns_relabeled += bout_stats.turns_relabeled
        stats.turns_retained += bout_stats.turns_retained
        stats.illegal_relabels += bout_stats.illegal_relabels
        per_bout.append({
            "bout_id": bout.bout_id,
            "path": str(path),
            "winner": bout.winner,
            "rounds_played": bout.rounds_played,
            "turns": len(bout.turns),
            "turns_relabeled": bout_stats.turns_relabeled,
            "turns_retained": bout_stats.turns_retained,
            "windows": len(windows),
        })
        print(
            f"  [relabel] {bout.bout_id}: {len(bout.turns)} turns, "
            f"{bout_stats.turns_relabeled} relabeled, {len(windows)} windows",
            flush=True,
        )

    core_windows: List[Dict[str, object]] = []
    if not args.no_core:
        core_windows = sample_core_replay(
            Path(args.core_source), args.core_windows, seed=args.seed
        )

    mixed, mix_report = build_replay_mix(player_windows, core_windows, args.mix_size)
    out_path = Path(args.out)
    written = write_jsonl(mixed, out_path)

    summary = {
        **stats.as_dict(),
        "bouts": len(paths),
        "bouts_detail": per_bout,
        "player_windows": len(player_windows),
        "core_windows_sampled": len(core_windows),
        "mix": mix_report,
        "output": str(out_path),
        "windows_written": written,
        "wall_seconds": round(time.time() - t0, 1),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"relabel: {stats.turns_relabeled}/{stats.turns_total} turns relabeled, "
        f"{stats.turns_retained} retained, {stats.illegal_relabels} illegal",
        flush=True,
    )
    print(
        f"mix: {mix_report['player_windows']} player + {mix_report['core_windows']} core "
        f"= {written} windows -> {out_path}",
        flush=True,
    )
    print(f"wrote {summary_path}", flush=True)

    if stats.illegal_relabels:
        raise SystemExit(
            f"ILLEGAL RELABEL DETECTED: {stats.illegal_relabels} relabels violated "
            "the stamina gate"
        )


if __name__ == "__main__":
    main()
