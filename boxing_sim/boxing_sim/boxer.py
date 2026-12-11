"""Fighter state for one boxer (Blue or Red)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Boxer:
    tag: str  # "blue" | "red"
    pos: Tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0
    hp: float = 100.0
    stamina: float = 100.0
    guard: float = 100.0
    stagger: int = 0
    hitstun: int = 0
    windup: Optional[str] = None  # heavy strike queued for next tick
    streak: int = 0  # consecutive strikes without recovery
    chain_seq: List[str] = field(default_factory=list)
    counter_kind: Optional[str] = None  # defence that earned a counter window
    exposed: Optional[str] = None  # pending ANG_* flank token
    last_action: str = "N_IDL"
    last_vel: Tuple[float, float] = (0.0, 0.0)
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    landed: int = 0
    evaded: int = 0
    blocked: int = 0

    def reset_position(self) -> None:
        self.pos = (0.0, 0.0)
        self.last_vel = (0.0, 0.0)

    def round_reset(self, offset: float) -> None:
        """Between-round recovery: positions re-centred, stamina partly restored."""
        self.pos = (offset, 0.0)
        self.last_vel = (0.0, 0.0)
        self.stamina = min(100.0, self.stamina + 25.0)
        self.guard = min(100.0, self.guard + 20.0)
        self.stagger = 0
        self.hitstun = 0
        self.windup = None
        self.streak = 0
        self.chain_seq = []
        self.counter_kind = None
        self.exposed = None
        self.last_action = "N_IDL"
