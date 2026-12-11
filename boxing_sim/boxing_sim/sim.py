"""Bout simulator: round clock, token emission, strict two-phase decisions."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from . import geometry
from .actions import ACTIONS, is_chain_prefix
from .boxer import Boxer
from .policies.blue import ARCHETYPES, BluePolicy
from .policies.observation import Observation
from .policies.red import RED_STYLES, RedPolicy
from .resolution import resolve_turn

CADENCE = 0.45  # seconds of fight time per decision tick
ROUND_SECONDS = 90.0
ROUNDS = 3
TICKS_PER_ROUND = int(round(ROUND_SECONDS / CADENCE))  # 200
LATE_SECONDS = 25.0
CLINCH_SEPARATION = 0.55

STATUS_PRIORITY = (
    "ST_BLUE_WINDUP",
    "ST_RED_CHAIN",
    "ST_BLUE_STAGGER",
    "ST_BLUE_GUARD_LOW",
    "ST_BLUE_GASSED",
    "ST_RED_HITSTUN",
)


@dataclass
class TurnRecord:
    obs_tokens: Tuple[str, ...]  # 7 observation tokens
    red_action: str
    blue_action: str
    round_no: int
    turn: int
    red_stamina_before: float
    blue_stamina_before: float
    red_prediction: Optional[str] = None
    prediction_hit: bool = False


@dataclass
class BoutResult:
    bout_id: int
    blue_archetype: str
    red_style: str
    turns: List[TurnRecord]
    red_win: bool
    ko: bool
    blue_hp: float = 100.0
    red_hp: float = 100.0
    round_slices: List[Tuple[int, int]] = field(default_factory=list)

    def slice_tokens(self, record: TurnRecord) -> Tuple[str, ...]:
        return record.obs_tokens + (record.red_action, record.blue_action)


class Bout:
    def __init__(self, bout_id: int, blue_archetype: str, red_style: str, seed: int):
        if blue_archetype not in ARCHETYPES:
            raise ValueError(f"unknown archetype {blue_archetype!r}")
        if red_style not in RED_STYLES:
            raise ValueError(f"unknown red style {red_style!r}")
        self.bout_id = bout_id
        self.blue_archetype = blue_archetype
        self.red_style = red_style
        self.seed = seed
        self.rng = random.Random(seed)
        self.blue = Boxer("blue", pos=(-1.2, 0.0))
        self.red = Boxer("red", pos=(1.2, 0.0))
        self.blue_policy = BluePolicy(blue_archetype, seed * 7919 + 11)
        self.red_policy = RedPolicy(red_style, seed * 104729 + 7)
        self.turns: List[TurnRecord] = []
        self.round_slices: List[Tuple[int, int]] = []
        self.blue_history: List[str] = []
        self.red_history: List[str] = []

    # ------------------------------------------------------------- observation
    def _hp_diff(self) -> str:
        if self.blue.hp <= 30.0:
            return "HP_BLUE_CRIT"
        if self.red.hp <= 30.0:
            return "HP_RED_CRIT"
        diff = self.red.hp - self.blue.hp
        if diff >= 10.0:
            return "HP_RED_LEAD"
        if diff <= -10.0:
            return "HP_BLUE_LEAD"
        return "HP_EVEN"

    def _clock(self, round_no: int, ticks_left: int) -> str:
        remaining = ticks_left * CADENCE
        elapsed_frac = 1.0 - ticks_left / TICKS_PER_ROUND
        if remaining <= LATE_SECONDS:
            return "CLK_FINAL_LATE" if round_no == ROUNDS else "CLK_LATE"
        if elapsed_frac < 0.40:
            return "CLK_EARLY"
        if elapsed_frac < 0.75:
            return "CLK_MID"
        return "CLK_LATE"

    def _angle(self, dist_bucket: str) -> str:
        if self.blue.exposed:
            token = self.blue.exposed
            self.blue.exposed = None
            return token
        if self.red.exposed:
            token = self.red.exposed
            self.red.exposed = None
            return token
        if dist_bucket == "D_FAR":
            vx, vz = self.blue.last_vel
            if (vx * vx + vz * vz) ** 0.5 > 0.12:
                side = geometry.cut_side(self.red.pos, self.blue.pos, self.blue.last_vel)
                return f"ANG_CUT_{side}"
        return "ANG_ALIGNED"

    def _status(self) -> str:
        flags = {
            "ST_BLUE_WINDUP": self.blue.windup is not None,
            "ST_RED_CHAIN": bool(self.red.chain_seq) and is_chain_prefix(self.red.chain_seq),
            "ST_BLUE_STAGGER": self.blue.stagger > 0,
            "ST_BLUE_GUARD_LOW": self.blue.guard < 30.0,
            "ST_BLUE_GASSED": self.blue.stamina < 25.0,
            "ST_RED_HITSTUN": self.red.hitstun > 0,
        }
        for name in STATUS_PRIORITY:
            if flags[name]:
                return name
        return "ST_NEUTRAL"

    def _stamina_token(self) -> str:
        if self.red.stamina >= 60.0:
            return "RS_HIGH"
        if self.red.stamina >= 30.0:
            return "RS_MID"
        return "RS_LOW"

    def observation(self, round_no: int, turn: int, ticks_left: int) -> Observation:
        dist = geometry.distance(self.blue.pos, self.red.pos)
        bucket = geometry.distance_bucket(dist)
        stamina_token = self._stamina_token()
        return Observation(
            turn=turn,
            round_no=round_no,
            ticks_left_in_round=ticks_left,
            dist=bucket,
            ring=geometry.ring_token(self.blue.pos, self.red.pos),
            angle=self._angle(bucket),
            red_stamina=stamina_token,
            status=self._status(),
            hp_diff=self._hp_diff(),
            clock=self._clock(round_no, ticks_left),
            red_style=self.red_style,
            blue_archetype=self.blue_archetype,
            dist_m=dist,
            hp_red=self.red.hp,
            hp_blue=self.blue.hp,
            stam_red=self.red.stamina,
            stam_blue=self.blue.stamina,
            guard_blue=self.blue.guard,
            guard_red=self.red.guard,
            blue_recent=tuple(self.blue_history[-6:]),
            red_recent=tuple(self.red_history[-6:]),
            blue_x=self.blue.pos[0],
            blue_z=self.blue.pos[1],
            red_x=self.red.pos[0],
            red_z=self.red.pos[1],
            red_counter_ready=self.red.counter_kind is not None,
            red_chain_ready=bool(self.red.chain_seq) and is_chain_prefix(self.red.chain_seq),
            red_windup=self.red.windup is not None,
        )

    # --------------------------------------------------------------------- run
    def _face_off(self) -> None:
        self.blue.yaw = geometry.yaw(self.blue.pos, self.red.pos)
        self.red.yaw = geometry.yaw(self.red.pos, self.blue.pos)
        sep = geometry.distance(self.blue.pos, self.red.pos)
        if sep < CLINCH_SEPARATION:
            # Clinch: bodies cannot overlap, ref separates them a fraction.
            mid_x = (self.blue.pos[0] + self.red.pos[0]) / 2.0
            mid_z = (self.blue.pos[1] + self.red.pos[1]) / 2.0
            self.blue.pos = geometry.clamp_point((mid_x - 0.28, mid_z))
            self.red.pos = geometry.clamp_point((mid_x + 0.28, mid_z))

    def run(self) -> BoutResult:
        ko = False
        winner_red = False
        for round_no in range(1, ROUNDS + 1):
            if ko:
                break
            self.blue.round_reset(-0.8)
            self.red.round_reset(0.8)
            start = len(self.turns)
            for tick in range(TICKS_PER_ROUND):
                ticks_left = TICKS_PER_ROUND - tick
                turn = len(self.turns)
                obs = self.observation(round_no, turn, ticks_left)

                # Phase 1: both fighters commit on the *same* frozen state.
                b_was_windup = self.blue.windup is not None
                r_was_windup = self.red.windup is not None
                red_id, prediction = self.red_policy.observe_decision(obs)
                blue_action = self.blue_policy.decide(obs)
                red_action = self.red_policy_action_name(red_id)

                record = TurnRecord(
                    obs_tokens=(
                        obs.dist,
                        obs.ring,
                        obs.angle,
                        obs.red_stamina,
                        obs.status,
                        obs.hp_diff,
                        obs.clock,
                    ),
                    red_action=red_action,
                    blue_action=blue_action,
                    round_no=round_no,
                    turn=turn,
                    red_stamina_before=self.red.stamina,
                    blue_stamina_before=self.blue.stamina,
                    red_prediction=prediction,
                )
                self.turns.append(record)

                # Phase 2: simultaneous resolution. Nothing above saw either action.
                self._face_off()
                events = resolve_turn(self.blue, self.red, blue_action, red_action, self.rng)
                record.blue_action = "N_IDL" if b_was_windup else events.resolved_blue
                record.red_action = "N_IDL" if r_was_windup else events.resolved_red
                record.prediction_hit = bool(
                    prediction is not None and prediction == record.blue_action
                )
                self.blue_history.append(record.blue_action)
                self.red_history.append(record.red_action)

                if self.blue.hp <= 0.0:
                    ko, winner_red = True, True
                    break
                if self.red.hp <= 0.0:
                    ko, winner_red = True, False
                    break
            self.round_slices.append((start, len(self.turns)))

        if not ko:
            winner_red = self.red.hp > self.blue.hp
        return BoutResult(
            bout_id=self.bout_id,
            blue_archetype=self.blue_archetype,
            red_style=self.red_style,
            turns=self.turns,
            red_win=winner_red,
            ko=ko,
            blue_hp=self.blue.hp,
            red_hp=self.red.hp,
            round_slices=self.round_slices,
        )

    @staticmethod
    def red_policy_action_name(action_id: int) -> str:
        from .vocab import ID_TO_SYMBOL

        return ID_TO_SYMBOL[action_id]


def run_bout(bout_id: int, blue_archetype: str, red_style: str, seed: int) -> BoutResult:
    return Bout(bout_id, blue_archetype, red_style, seed).run()
