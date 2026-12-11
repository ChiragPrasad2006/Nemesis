"""The observation snapshot handed to both policies.

It deliberately contains **no** field describing the current tick's opponent
action: ``blue_recent`` / ``red_recent`` only carry actions from finished ticks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Observation:
    turn: int
    round_no: int
    ticks_left_in_round: int
    dist: str
    ring: str
    angle: str
    red_stamina: str
    status: str
    hp_diff: str
    clock: str
    red_style: str
    blue_archetype: str
    dist_m: float
    hp_red: float
    hp_blue: float
    stam_red: float
    stam_blue: float
    guard_blue: float
    guard_red: float
    blue_recent: Tuple[str, ...]
    red_recent: Tuple[str, ...]
    blue_x: float
    blue_z: float
    red_x: float
    red_z: float
    red_counter_ready: bool
    red_chain_ready: bool
    red_windup: bool = False
