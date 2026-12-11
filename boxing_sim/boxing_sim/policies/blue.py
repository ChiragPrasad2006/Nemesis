"""Blue = the messy human opponent. Ten archetypes, 10-18% injected noise."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from ..actions import ACTIONS, legal_actions
from ..vocab import MOVE_TOKENS
from .observation import Observation


@dataclass(frozen=True)
class Profile:
    aggression: float
    strikes: Tuple[Tuple[str, float], ...]
    guard: float
    slip: float
    duck: float
    pivot: float
    dash: float
    cut: float
    step_in: float
    step_out: float
    feint: float
    idle: float
    temperature: float = 0.75


PROFILES: Dict[str, Profile] = {
    "jab_spammer": Profile(
        aggression=1.35,
        strikes=(("A_JAB", 3.2), ("A_CRS", 1.5), ("A_HKL", 0.4), ("A_BDY", 0.5), ("A_HKR", 0.2), ("A_UPP", 0.2)),
        guard=0.7, slip=0.5, duck=0.3, pivot=0.3, dash=0.35, cut=0.3,
        step_in=1.6, step_out=0.5, feint=0.8, idle=0.6,
    ),
    "one_two_three_brawler": Profile(
        aggression=1.5,
        strikes=(("A_JAB", 2.2), ("A_CRS", 2.0), ("A_HKL", 1.8), ("A_BDY", 0.9), ("A_HKR", 0.7), ("A_UPP", 0.4)),
        guard=1.0, slip=0.7, duck=0.5, pivot=0.4, dash=0.4, cut=0.5,
        step_in=1.5, step_out=0.6, feint=0.5, idle=0.35,
    ),
    "body_hunter": Profile(
        aggression=1.3,
        strikes=(("A_BDY", 3.0), ("A_HKL", 2.0), ("A_UPP", 1.2), ("A_JAB", 0.9), ("A_CRS", 0.7), ("A_HKR", 0.3)),
        guard=0.8, slip=0.6, duck=1.0, pivot=0.4, dash=0.5, cut=0.7,
        step_in=2.0, step_out=0.4, feint=0.4, idle=0.4,
    ),
    "high_guard_turtle": Profile(
        aggression=0.45,
        strikes=(("A_JAB", 1.4), ("A_CRS", 1.1), ("A_HKL", 0.3), ("A_BDY", 0.2), ("A_HKR", 0.2), ("A_UPP", 0.15)),
        guard=3.0, slip=1.0, duck=0.7, pivot=0.3, dash=0.3, cut=0.2,
        step_in=0.7, step_out=0.8, feint=0.4, idle=1.2,
    ),
    "heavy_headhunter": Profile(
        aggression=1.1,
        strikes=(("A_HKR", 2.6), ("A_UPP", 2.0), ("A_HKL", 1.4), ("A_JAB", 0.9), ("A_CRS", 0.8), ("A_BDY", 0.3)),
        guard=1.1, slip=0.5, duck=0.4, pivot=0.3, dash=0.3, cut=0.6,
        step_in=1.7, step_out=0.5, feint=0.9, idle=0.5, temperature=0.7,
    ),
    "out_boxer_runner": Profile(
        aggression=0.85,
        strikes=(("A_JAB", 2.6), ("A_CRS", 1.7), ("A_HKL", 0.5), ("A_BDY", 0.2), ("A_HKR", 0.3), ("A_UPP", 0.2)),
        guard=1.2, slip=1.1, duck=0.6, pivot=0.8, dash=0.7, cut=0.3,
        step_in=0.7, step_out=2.6, feint=0.6, idle=0.5,
    ),
    "feint_baiter": Profile(
        aggression=0.9,
        strikes=(("A_CRS", 2.0), ("A_HKL", 1.6), ("A_UPP", 1.1), ("A_JAB", 1.2), ("A_BDY", 0.6), ("A_HKR", 0.5)),
        guard=1.3, slip=0.9, duck=0.9, pivot=0.5, dash=0.4, cut=0.4,
        step_in=1.0, step_out=1.1, feint=2.6, idle=0.7,
    ),
    "corner_panic_dasher": Profile(
        aggression=1.0,
        strikes=(("A_JAB", 1.4), ("A_CRS", 1.0), ("A_HKL", 0.8), ("A_HKR", 0.6), ("A_UPP", 0.5), ("A_BDY", 0.5)),
        guard=1.6, slip=0.8, duck=0.9, pivot=0.5, dash=2.4, cut=0.6,
        step_in=0.9, step_out=1.7, feint=0.4, idle=0.6, temperature=0.9,
    ),
    "flank_pivoter": Profile(
        aggression=0.95,
        strikes=(("A_HKL", 1.8), ("A_CRS", 1.4), ("A_JAB", 1.2), ("A_BDY", 0.8), ("A_HKR", 0.5), ("A_UPP", 0.4)),
        guard=1.0, slip=1.0, duck=0.6, pivot=2.6, dash=0.6, cut=0.9,
        step_in=1.1, step_out=1.1, feint=0.5, idle=0.5,
    ),
    "mid_round_switcher": Profile(
        aggression=1.0,
        strikes=(("A_JAB", 1.8), ("A_CRS", 1.4), ("A_HKL", 0.9), ("A_BDY", 0.7), ("A_HKR", 0.5), ("A_UPP", 0.4)),
        guard=1.0, slip=0.8, duck=0.6, pivot=0.5, dash=0.5, cut=0.5,
        step_in=1.0, step_out=1.0, feint=0.6, idle=0.6,
    ),
}

ARCHETYPES: Tuple[str, ...] = tuple(PROFILES)
SWITCH_TARGETS: Tuple[str, ...] = (
    "body_hunter",
    "heavy_headhunter",
    "out_boxer_runner",
    "flank_pivoter",
    "one_two_three_brawler",
)


def _range_fit(dist: float, reach: float) -> float:
    if dist <= reach:
        return 1.0
    return max(0.04, 1.0 - (dist - reach) * 1.1)


def _cornered(obs: Observation) -> bool:
    return obs.ring in ("R_BLUE_CORNER", "R_BLUE_ROPE", "R_BOTH_ROPE")


def _score(profile: Profile, obs: Observation) -> Dict[str, float]:
    dist = obs.dist_m
    scores: Dict[str, float] = {}

    for name, weight in profile.strikes:
        spec = ACTIONS[name]
        fit = _range_fit(dist, spec.reach)
        scores[name] = profile.aggression * weight * fit * (0.4 + 0.6 * fit)

    pressuring = obs.red_recent and ACTIONS[obs.red_recent[-1]].kind == "strike"
    threat = 1.6 if pressuring else 1.0
    scores["D_BLK_HI"] = profile.guard * threat
    scores["D_BLK_LO"] = profile.guard * 0.55 * threat
    scores["D_SLIP_L"] = profile.slip * threat
    scores["D_SLIP_R"] = profile.slip * 0.9 * threat
    scores["D_DUCK"] = profile.duck * threat

    scores["M_IN"] = profile.step_in * (1.4 if dist > 1.8 else 0.6)
    scores["M_OUT"] = profile.step_out * (1.4 if dist < 1.2 else 0.7)
    scores["M_CL"] = 0.5 + (profile.dash * 0.45 if _cornered(obs) else 0.0)
    scores["M_CR"] = 0.5 + (profile.dash * 0.75 if _cornered(obs) else 0.0)
    scores["M_PIVOT_L"] = profile.pivot
    scores["M_PIVOT_R"] = profile.pivot
    scores["M_CUT_IN"] = profile.cut * (1.5 if dist > 2.2 else 0.5)
    scores["M_DASH"] = profile.dash * (1.8 if (threat > 1.0 and dist < 1.5) else 0.45)
    scores["F_FNT"] = profile.feint
    scores["N_IDL"] = profile.idle

    if obs.status == "ST_RED_HITSTUN":
        scores["A_HKR"] = scores.get("A_HKR", 0.0) + 0.6
        scores["N_IDL"] *= 0.6
    if obs.red_style == "STYLE_SWARMER" and dist > 2.0:
        scores["M_CUT_IN"] *= 1.3
    if obs.hp_diff == "HP_BLUE_LEAD":
        # Blue is winning: pour it on.
        for name in ("A_JAB", "A_CRS", "A_HKL", "A_HKR"):
            scores[name] *= 1.35
    if obs.clock in ("CLK_LATE", "CLK_FINAL_LATE") and obs.hp_diff == "HP_BLUE_LEAD":
        for name in ("A_HKR", "A_UPP", "A_HKL"):
            scores[name] *= 1.4
    return scores


def _sample(scores: Dict[str, float], legal: Sequence[str], temperature: float, rng: random.Random) -> str:
    items = [(n, scores.get(n, 0.01)) for n in legal]
    if not items:
        return "N_IDL"
    hi = max(s for _, s in items)
    weights = [math.exp((s - hi) / temperature) for _, s in items]
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for (name, _), w in zip(items, weights):
        acc += w
        if r <= acc:
            return name
    return items[-1][0]


class BluePolicy:
    """Stochastic human-like opponent with injected mistakes."""

    def __init__(self, archetype: str, seed: int):
        if archetype not in PROFILES:
            raise ValueError(f"unknown archetype {archetype!r}")
        self.archetype = archetype
        self.rng = random.Random(seed)
        self.profile = PROFILES[archetype]
        self.noise = self.rng.uniform(0.10, 0.18)
        self.active_name = archetype
        self.switched_window = -1
        self.switch_turn = self.rng.randint(18, 25)
        self.last_action = "N_IDL"

    def _switch_if_needed(self, obs: Observation) -> None:
        if self.archetype != "mid_round_switcher":
            return
        # Switch mid-window around turn 18-25 of each 42-turn window.
        window_idx = obs.turn // 42
        window_pos = obs.turn % 42
        if window_pos == 0 and window_idx > 0:
            self.switch_turn = self.rng.randint(18, 25)
        if window_pos >= self.switch_turn and self.switched_window != window_idx:
            choices = [name for name in SWITCH_TARGETS if name != self.active_name]
            self.active_name = self.rng.choice(choices)
            self.profile = PROFILES[self.active_name]
            self.switched_window = window_idx

    def decide(self, obs: Observation) -> str:
        self._switch_if_needed(obs)
        legal = legal_actions(obs.stam_blue)
        roll = self.rng.random()

        # Injected human mess: 10-18% of decisions are deliberately imperfect.
        if roll < self.noise:
            kind = self.rng.random()
            if kind < 0.45:
                self.last_action = self.rng.choice(list(legal))
                return self.last_action
            if kind < 0.78:
                self.last_action = "N_IDL"  # hesitation / dropped combo
                return self.last_action
            self.last_action = self.last_action if self.last_action in legal else "N_IDL"
            return self.last_action

        if obs.status == "ST_BLUE_STAGGER":
            self.last_action = "N_IDL"
            return self.last_action
        scores = _score(self.profile, obs)
        pick = _sample(scores, legal, self.profile.temperature, self.rng)
        self.last_action = pick
        return pick
