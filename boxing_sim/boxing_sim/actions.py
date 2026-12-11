"""Action table, boxing RPS, chain sequences, stamina legality."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .vocab import MOVE_TOKENS

LOW_STAMINA_GATE = 30.0  # < RS_LOW: heavies and dashes become illegal


@dataclass(frozen=True)
class ActionSpec:
    name: str
    kind: str  # move | strike | defend | feint | idle
    height: str = "high"  # high | low
    reach: float = 0.0
    damage: float = 0.0
    guard_damage: float = 0.0
    stamina: float = 0.0
    heavy: bool = False


def _s(name, kind, **kw) -> ActionSpec:
    return ActionSpec(name=name, kind=kind, **kw)


ACTIONS: Dict[str, ActionSpec] = {
    # movement -------------------------------------------------------------
    "M_IN": _s("M_IN", "move", stamina=2.0),
    "M_OUT": _s("M_OUT", "move", stamina=2.0),
    "M_CL": _s("M_CL", "move", stamina=3.0),
    "M_CR": _s("M_CR", "move", stamina=3.0),
    "M_DASH": _s("M_DASH", "move", stamina=9.0),
    "M_PIVOT_L": _s("M_PIVOT_L", "move", stamina=4.0),
    "M_PIVOT_R": _s("M_PIVOT_R", "move", stamina=4.0),
    "M_CUT_IN": _s("M_CUT_IN", "move", stamina=5.0),
    # strikes --------------------------------------------------------------
    # Tuned so a 3 x 90 s bout (600 ticks) is a slow grind: only ~1 in 8 bouts
    # ends early, most are decided on the cards.
    "A_JAB": _s("A_JAB", "strike", reach=1.65, damage=0.19, guard_damage=0.45, stamina=4.0),
    "A_CRS": _s("A_CRS", "strike", reach=1.95, damage=0.34, guard_damage=0.85, stamina=6.5),
    "A_HKL": _s("A_HKL", "strike", reach=1.95, damage=0.47, guard_damage=1.20, stamina=8.0),
    "A_HKR": _s("A_HKR", "strike", reach=2.00, damage=0.68, guard_damage=1.60, stamina=12.0, heavy=True),
    "A_UPP": _s("A_UPP", "strike", height="low", reach=1.25, damage=0.59, guard_damage=0.80, stamina=11.0, heavy=True),
    "A_BDY": _s("A_BDY", "strike", height="low", reach=1.50, damage=0.37, guard_damage=0.80, stamina=7.5),
    # defence --------------------------------------------------------------
    "D_BLK_HI": _s("D_BLK_HI", "defend", stamina=2.0),
    "D_BLK_LO": _s("D_BLK_LO", "defend", stamina=2.0),
    "D_SLIP_L": _s("D_SLIP_L", "defend", stamina=4.0),
    "D_SLIP_R": _s("D_SLIP_R", "defend", stamina=4.0),
    "D_DUCK": _s("D_DUCK", "defend", stamina=4.0),
    # neutral --------------------------------------------------------------
    "F_FNT": _s("F_FNT", "feint", stamina=5.0),
    "N_IDL": _s("N_IDL", "idle", stamina=0.0),
}

for _name in MOVE_TOKENS:
    assert _name in ACTIONS, _name

STRIKE_NAMES: Tuple[str, ...] = tuple(n for n, s in ACTIONS.items() if s.kind == "strike")
DEFENCE_NAMES: Tuple[str, ...] = tuple(n for n, s in ACTIONS.items() if s.kind == "defend")
MOVE_NAMES: Tuple[str, ...] = tuple(n for n, s in ACTIONS.items() if s.kind == "move")
HEAVY_NAMES: Tuple[str, ...] = tuple(n for n, s in ACTIONS.items() if s.heavy)
STAMINA_GATED: Set[str] = {"M_DASH", "A_HKR", "A_UPP"}
PIVOT_NAMES: Set[str] = {"M_PIVOT_L", "M_PIVOT_R"}

# --- Rock / paper / scissors (aligned with actions-boxer.pdf) ---------------
# Which defensive action cleanly beats a given strike.
CLEAN_BEATS: Dict[str, Set[str]] = {
    "A_JAB": {"D_BLK_HI", "D_SLIP_R", "D_SLIP_L"},
    "A_CRS": {"D_BLK_HI", "D_SLIP_L"},
    "A_HKL": {"D_BLK_HI", "D_DUCK"},
    "A_HKR": {"D_BLK_HI", "D_DUCK"},
    "A_UPP": {"D_BLK_HI"},
    "A_BDY": {"D_BLK_LO"},
}
# Actions that only blunt the damage (partial contact).
PARTIAL_BEATS: Dict[str, Set[str]] = {
    "A_JAB": {"D_DUCK"},
    "A_CRS": {"D_DUCK", "D_SLIP_R"},
    "A_HKL": {"D_SLIP_L"},
    "A_HKR": {"D_SLIP_R"},
    "A_UPP": {"D_SLIP_L", "D_SLIP_R"},
    "A_BDY": set(),
}

# --- Chain-cancel / counter damage -----------------------------------------
# pattern (tail of the actor's landed-evasion sequence) -> (dmg mult, guard mult)
CHAIN_PATTERNS: Dict[Tuple[str, ...], Tuple[float, float]] = {
    ("A_JAB", "A_CRS"): (1.30, 1.00),
    ("A_JAB", "A_CRS", "A_HKL"): (1.10, 1.50),
    ("A_JAB", "A_BDY", "A_HKL"): (1.10, 1.50),
    ("D_DUCK", "A_UPP", "A_HKR"): (1.50, 1.00),
    ("D_SLIP_L", "A_HKL"): (1.40, 1.00),
    ("D_SLIP_R", "A_CRS"): (1.40, 1.00),
}
CHAIN_PREFIXES: Set[Tuple[str, ...]] = {
    ("A_JAB",),
    ("A_JAB", "A_CRS"),
    ("A_JAB", "A_BDY"),
    ("D_DUCK",),
    ("D_DUCK", "A_UPP"),
    ("D_SLIP_L",),
    ("D_SLIP_R",),
}
# defensive action -> the follow-up it empowers (avoid double-counting slip chains)
COUNTER_PAIRS: Dict[str, Tuple[str, float]] = {
    "D_DUCK": ("A_UPP", 1.50),
    "D_BLK_HI": ("A_CRS", 1.15),
}


def counter_multiplier(defence: Optional[str], action: str) -> float:
    if not defence:
        return 1.0
    pair = COUNTER_PAIRS.get(defence)
    if pair and pair[0] == action:
        return pair[1]
    return 1.0


def chain_bonus(seq: List[str], action: str) -> Tuple[float, float, Optional[str]]:
    """Damage/guard multipliers when ``action`` completes a chain pattern."""
    tail = tuple(seq[-2:]) + (action,)
    for pattern, (dmg_mult, guard_mult) in CHAIN_PATTERNS.items():
        n = len(pattern)
        if len(tail) >= n and tail[-n:] == pattern:
            return dmg_mult, guard_mult, pattern[-1]
    return 1.0, 1.0, None


def chain_continues(seq: List[str], action: str) -> bool:
    return chain_bonus(seq, action)[2] is not None


def is_chain_prefix(seq: List[str]) -> bool:
    return tuple(seq[-2:]) in CHAIN_PREFIXES or tuple(seq[-1:]) in CHAIN_PREFIXES


def defense_outcome(defence: str, attack: str) -> str:
    """hit | block | partial | evade for a strike against a defence."""
    if defence in CLEAN_BEATS.get(attack, ()):
        if defence.startswith("D_BLK"):
            return "block"
        return "evade"
    if defence in PARTIAL_BEATS.get(attack, ()):
        if defence in {"D_BLK_LO", "D_BLK_HI"}:
            return "block"
        return "partial"
    return "hit"


def counters_for(attack: str) -> Set[str]:
    """Defensive actions that answer ``attack`` (used by the teacher policies)."""
    return set(CLEAN_BEATS.get(attack, ()))


def answers_for(attack: str) -> Tuple[str, ...]:
    """Counter action Red aims for once it has evaded ``attack``."""
    table = {
        "A_JAB": ("A_CRS", "A_HKL"),
        "A_CRS": ("A_HKL", "A_UPP"),
        "A_HKL": ("A_UPP", "A_HKR"),
        "A_HKR": ("A_UPP", "A_CRS"),
        "A_UPP": ("A_CRS", "A_HKR"),
        "A_BDY": ("A_UPP", "A_HKL"),
    }
    return table.get(attack, ())


def legal_actions(stamina: float) -> List[str]:
    if stamina < LOW_STAMINA_GATE:
        return [n for n in MOVE_TOKENS if n not in STAMINA_GATED]
    return list(MOVE_TOKENS)


def is_legal(name: str, stamina: float) -> bool:
    return not (name in STAMINA_GATED and stamina < LOW_STAMINA_GATE)
