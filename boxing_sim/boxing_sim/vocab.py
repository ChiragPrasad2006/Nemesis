"""The exact 63-token boxing vocabulary shared by the simulator and the models.

Symbol -> Gemma 3 unused token (``<unused0>``..``<unused62>``) -> integer id 0..62.
The integer id is the position in ``SYMBOLS``; the Gemma token is always
``<unused{id}>``, so the mapping is a strict 1:1 identity in three views.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# --- Moves (ids 0-20, shared by BLUE_OBS actions and RED_ACT targets) ---------
MOVE_TOKENS: Tuple[str, ...] = (
    "M_IN",
    "M_OUT",
    "M_CL",
    "M_CR",
    "M_DASH",
    "M_PIVOT_L",
    "M_PIVOT_R",
    "M_CUT_IN",
    "A_JAB",
    "A_CRS",
    "A_HKL",
    "A_HKR",
    "A_UPP",
    "A_BDY",
    "D_BLK_HI",
    "D_BLK_LO",
    "D_SLIP_L",
    "D_SLIP_R",
    "D_DUCK",
    "F_FNT",
    "N_IDL",
)
# --- Observation fields -------------------------------------------------------
DIST_TOKENS: Tuple[str, ...] = ("D_CLINCH", "D_CLOSE", "D_MID", "D_FAR")
RING_TOKENS: Tuple[str, ...] = (
    "R_CENTER",
    "R_RED_ROPE",
    "R_RED_CORNER",
    "R_BLUE_ROPE",
    "R_BLUE_CORNER",
    "R_BOTH_ROPE",
)
ANGLE_TOKENS: Tuple[str, ...] = (
    "ANG_ALIGNED",
    "ANG_B_FLANK_L",
    "ANG_B_FLANK_R",
    "ANG_R_FLANK_L",
    "ANG_R_FLANK_R",
    "ANG_CUT_L",
    "ANG_CUT_R",
)
STAMINA_TOKENS: Tuple[str, ...] = ("RS_HIGH", "RS_MID", "RS_LOW")
STATUS_TOKENS: Tuple[str, ...] = (
    "ST_NEUTRAL",
    "ST_RED_CHAIN",
    "ST_BLUE_GASSED",
    "ST_BLUE_GUARD_LOW",
    "ST_BLUE_STAGGER",
    "ST_RED_HITSTUN",
    "ST_BLUE_WINDUP",
)
HP_TOKENS: Tuple[str, ...] = (
    "HP_EVEN",
    "HP_RED_LEAD",
    "HP_BLUE_LEAD",
    "HP_RED_CRIT",
    "HP_BLUE_CRIT",
)
CLOCK_TOKENS: Tuple[str, ...] = ("CLK_EARLY", "CLK_MID", "CLK_LATE", "CLK_FINAL_LATE")
STYLE_TOKENS: Tuple[str, ...] = (
    "STYLE_ADAPTIVE",
    "STYLE_COUNTER",
    "STYLE_SWARMER",
    "STYLE_OUTBOXER",
)
CONTROL_TOKENS: Tuple[str, ...] = ("CTRL_ROUND_START", "CTRL_KD_RESET")

GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("moves", MOVE_TOKENS),
    ("dist", DIST_TOKENS),
    ("ring", RING_TOKENS),
    ("angle", ANGLE_TOKENS),
    ("stamina", STAMINA_TOKENS),
    ("status", STATUS_TOKENS),
    ("hp", HP_TOKENS),
    ("clock", CLOCK_TOKENS),
    ("style", STYLE_TOKENS),
    ("control", CONTROL_TOKENS),
)

SYMBOLS: Tuple[str, ...] = tuple(name for _, group in GROUPS for name in group)
SYMBOL_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(SYMBOLS)}
ID_TO_SYMBOL: Dict[int, str] = {i: name for i, name in enumerate(SYMBOLS)}
SYMBOL_TO_GEMMA: Dict[str, str] = {name: f"<unused{i}>" for i, name in enumerate(SYMBOLS)}
GEMMA_TO_SYMBOL: Dict[str, str] = {tok: name for name, tok in SYMBOL_TO_GEMMA.items()}
ID_TO_GEMMA: Dict[int, str] = {i: f"<unused{i}>" for i in range(len(SYMBOLS))}
GEMMA_TO_ID: Dict[str, int] = {f"<unused{i}>": i for i in range(len(SYMBOLS))}
GROUP_OF: Dict[str, str] = {name: group for group, names in GROUPS for name in names}

FLAT_ID_BY_GROUP: Dict[str, Tuple[int, ...]] = {
    group: tuple(SYMBOL_TO_ID[n] for n in names) for group, names in GROUPS
}

VOCAB_SIZE = len(SYMBOLS)
LEGAL_RED_ACTION_IDS: Tuple[int, ...] = tuple(range(0, 21))
RED_STYLE_IDS: Dict[str, int] = {
    name: SYMBOL_TO_ID[name] for name in STYLE_TOKENS
}
STATUS_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in STATUS_TOKENS}
DIST_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in DIST_TOKENS}
RING_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in RING_TOKENS}
ANGLE_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in ANGLE_TOKENS}
STAM_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in STAMINA_TOKENS}
HP_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in HP_TOKENS}
CLOCK_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in CLOCK_TOKENS}
CONTROL_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in CONTROL_TOKENS}
MOVE_ID: Dict[str, int] = {name: SYMBOL_TO_ID[name] for name in MOVE_TOKENS}

# --- Window layout ------------------------------------------------------------
HEADER_TOKENS = 2
TURN_TOKENS = 9
TURNS_PER_WINDOW = 42
WINDOW_TOKENS = HEADER_TOKENS + TURN_TOKENS * TURNS_PER_WINDOW  # 380
# Per-turn order (index inside the 9-token block):
#   0 DIST  1 RING  2 ANGLE  3 RS  4 STATUS  5 HP_DIFF  6 CLOCK
#   7 RED_ACT (prediction target, emitted before Blue's reveal)
#   8 BLUE_ACT (revealed only after Red committed)
# Red is therefore never conditioned on the current tick's Blue action.
FIELD_ORDER: Tuple[str, ...] = (
    "dist",
    "ring",
    "angle",
    "stamina",
    "status",
    "hp_diff",
    "clock",
    "red_act",
    "blue_act",
)
RED_ACT_OFFSET = 7

assert VOCAB_SIZE == 63, VOCAB_SIZE
for _g, _names in GROUPS:
    assert sorted(FLAT_ID_BY_GROUP["moves"]) == list(range(21))


def token_id(symbol: str) -> int:
    return SYMBOL_TO_ID[symbol]


def gemma_token(symbol: str) -> str:
    return SYMBOL_TO_GEMMA[symbol]


def symbol(token_id_: int) -> str:
    return ID_TO_SYMBOL[token_id_]


def encode(symbols: List[str]) -> List[int]:
    return [SYMBOL_TO_ID[s] for s in symbols]


def decode(ids: List[int]) -> List[str]:
    return [ID_TO_SYMBOL[i] for i in ids]


def build_vocab_map() -> dict:
    """Bidirectional maps + the loss-mask/window layout metadata."""
    tokens = [
        {
            "id": i,
            "symbol": name,
            "gemma_token": SYMBOL_TO_GEMMA[name],
            "group": GROUP_OF[name],
        }
        for i, name in enumerate(SYMBOLS)
    ]
    return {
        "size": VOCAB_SIZE,
        "tokens": tokens,
        "symbol_to_id": dict(SYMBOL_TO_ID),
        "id_to_symbol": {str(k): v for k, v in ID_TO_SYMBOL.items()},
        "symbol_to_gemma": dict(SYMBOL_TO_GEMMA),
        "gemma_to_symbol": dict(GEMMA_TO_SYMBOL),
        "id_to_gemma": {str(k): v for k, v in ID_TO_GEMMA.items()},
        "gemma_to_id": dict(GEMMA_TO_ID),
        "groups": {group: list(names) for group, names in GROUPS},
        "legal_red_action_ids": list(LEGAL_RED_ACTION_IDS),
        "window": {
            "header_tokens": HEADER_TOKENS,
            "turn_tokens": TURN_TOKENS,
            "turns": TURNS_PER_WINDOW,
            "total_tokens": WINDOW_TOKENS,
            "field_order": list(FIELD_ORDER),
            "red_act_offset": RED_ACT_OFFSET,
            "loss_mask": "1 only at each turn's RED_ACT index",
        },
    }
