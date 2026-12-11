"""Red = the AI teacher. Four personas, softmax sampling, never argmax."""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, Optional, Sequence, Tuple

from ..actions import (
    ACTIONS,
    COUNTER_PAIRS,
    DEFENCE_NAMES,
    LOW_STAMINA_GATE,
    STRIKE_NAMES,
    counters_for,
    legal_actions,
)
from ..vocab import SYMBOL_TO_ID
from .observation import Observation

RED_STYLES: Tuple[str, ...] = ("STYLE_ADAPTIVE", "STYLE_COUNTER", "STYLE_SWARMER", "STYLE_OUTBOXER")
STYLE_KEY = {
    "STYLE_ADAPTIVE": "adaptive",
    "STYLE_COUNTER": "counter",
    "STYLE_SWARMER": "swarmer",
    "STYLE_OUTBOXER": "outboxer",
}
FUNDAMENTAL_TURNS = 9  # adaptive plays safe fundamentals for turns 0-8


def _range_fit(dist: float, reach: float) -> float:
    if dist <= reach:
        return 1.0
    return max(0.04, 1.0 - (dist - reach) * 1.15)


class RedPolicy:
    """Stochastic multi-style teacher.

    ``decide`` only ever receives an :class:`Observation`; the signature cannot
    express Blue's current action, which is what guarantees the no-leak rule.
    """

    def __init__(self, style: str, seed: int, temperature: Optional[float] = None):
        if style not in STYLE_KEY:
            raise ValueError(f"unknown red style {style!r}")
        self.style = style
        self.key = STYLE_KEY[style]
        self.rng = random.Random(seed)
        self.temperature = temperature if temperature is not None else self.rng.uniform(0.35, 0.65)
        self.explore_rate = self.rng.uniform(0.03, 0.05)
        self.recover = 0
        self.last_prediction: Optional[str] = None

    # ----------------------------------------------------------------- utils
    def _habit(self, obs: Observation) -> Tuple[Optional[str], int]:
        """Rolling action n-gram read: what Blue does *next* after its last action."""
        hist = list(obs.blue_recent[-6:])
        if len(hist) < 3:
            return None, 0
        last = hist[-1]
        followers = [hist[i + 1] for i in range(len(hist) - 1) if hist[i] == last]
        if followers:
            action, count = Counter(followers).most_common(1)[0]
            if count >= 2:
                return action, count
        action, count = Counter(hist).most_common(1)[0]
        return (action, count) if count >= 2 else (None, 0)

    def _base_scores(self, obs: Observation) -> Dict[str, float]:
        dist = obs.dist_m
        s: Dict[str, float] = {
            "M_IN": 1.0 if dist > 1.6 else 0.35,
            "M_OUT": 1.25 if dist < 1.25 else 0.55,
            "M_CL": 0.55,
            "M_CR": 0.55,
            "M_CUT_IN": 0.95 if dist > 1.5 else 0.3,
            "M_DASH": 0.40 if dist < 1.3 else 0.10,
            "M_PIVOT_L": 0.35,
            "M_PIVOT_R": 0.35,
            "N_IDL": 0.30,
            "F_FNT": 0.35,
        }
        for name in STRIKE_NAMES:
            s[name] = 0.55 * _range_fit(dist, ACTIONS[name].reach)
        last_blue = obs.blue_recent[-1] if obs.blue_recent else None
        threat = bool(last_blue and ACTIONS[last_blue].kind == "strike")
        for name in DEFENCE_NAMES:
            s[name] = 0.70 if threat else 0.40
        return s

    # ---------------------------------------------------------------- styles
    def _style_scores(self, obs: Observation, s: Dict[str, float]) -> None:
        dist = obs.dist_m
        if self.key == "counter":
            s["D_SLIP_L"] += 1.35
            s["D_SLIP_R"] += 1.25
            s["D_DUCK"] += 1.45
            s["M_PIVOT_L"] += 1.05
            s["M_PIVOT_R"] += 0.95
            s["A_HKR"] *= 0.85
            if obs.status == "ST_BLUE_WINDUP":
                s["D_DUCK"] += 2.1
                s["D_BLK_HI"] += 1.3
                s["M_OUT"] += 0.8
            if obs.red_counter_ready:
                last_red = obs.red_recent[-1] if obs.red_recent else None
                pair = COUNTER_PAIRS.get(last_red) if last_red else None
                if pair:
                    s[pair[0]] += 2.0
                elif last_red == "D_SLIP_L":
                    s["A_HKL"] += 2.0
                elif last_red == "D_SLIP_R":
                    s["A_CRS"] += 2.0
                else:
                    s["A_UPP"] += 1.2
                    s["A_HKL"] += 1.4
                    s["A_CRS"] += 1.3
            if obs.red_chain_ready:
                s["A_HKL"] += 1.0
                s["A_HKR"] += 0.8
        elif self.key == "swarmer":
            s["M_CUT_IN"] += 1.8 if dist > 1.5 else 0.15
            if obs.angle in ("ANG_CUT_L", "ANG_CUT_R"):
                s["M_CUT_IN"] += 1.4
            s["M_IN"] += 1.2
            s["A_BDY"] += 1.4
            s["A_HKL"] += 1.2
            s["A_JAB"] += 0.6
            s["D_SLIP_L"] *= 0.8
            if obs.ring in ("R_BLUE_ROPE", "R_BLUE_CORNER", "R_BOTH_ROPE"):
                s["A_HKL"] += 1.3
                s["A_BDY"] += 1.2
                s["A_HKR"] += 0.8
                s["M_CUT_IN"] += 0.6
        elif self.key == "outboxer":
            if dist < 1.7:
                s["M_OUT"] += 1.8
                s["M_DASH"] += 0.7 if dist < 1.2 else 0.0
                s["D_BLK_HI"] += 0.7
            if 1.35 <= dist <= 2.75:
                s["A_JAB"] += 1.5
            s["A_CRS"] += 1.0
            s["M_CL"] += 0.5
            s["M_CR"] += 0.5
            s["A_HKR"] *= 0.5
            s["A_UPP"] *= 0.4
            s["D_BLK_LO"] *= 0.7
        else:  # adaptive
            if obs.turn < FUNDAMENTAL_TURNS:
                s["A_JAB"] += 0.8
                s["A_CRS"] += 0.4
                s["D_BLK_HI"] += 0.5
                s["D_SLIP_R"] += 0.3
                s["M_IN"] += 0.4
                s["M_OUT"] += 0.4
                s["M_CUT_IN"] += 0.2
            else:
                habit, count = self._habit(obs)
                if habit and ACTIONS[habit].kind == "strike":
                    for defence in counters_for(habit):
                        s[defence] += 2.4
                    if habit == "A_HKL":
                        s["A_JAB"] += 1.2
                    elif habit == "A_BDY":
                        s["A_UPP"] += 1.0
                    s["M_PIVOT_L"] += 0.7
                    if count >= 3:
                        s["A_HKR"] += 0.5
                elif habit:
                    s["M_CUT_IN"] += 0.8
                    s["A_JAB"] += 0.8

    def _situational(self, obs: Observation, s: Dict[str, float]) -> None:
        if obs.hp_diff == "HP_RED_CRIT":
            for name in DEFENCE_NAMES:
                s[name] *= 1.7
            for name in STRIKE_NAMES:
                s[name] *= 0.65
            s["M_OUT"] *= 1.6
            s["M_DASH"] *= 1.6
            s["N_IDL"] *= 1.3
        if obs.hp_diff == "HP_BLUE_CRIT":
            for name in STRIKE_NAMES:
                s[name] *= 1.6
            s["M_CUT_IN"] *= 1.5
            s["A_HKR"] *= 1.3
            s["A_UPP"] *= 1.2
            for name in DEFENCE_NAMES:
                s[name] *= 0.8
        late = obs.clock in ("CLK_LATE", "CLK_FINAL_LATE")
        if late and obs.hp_diff == "HP_RED_LEAD":
            for name in DEFENCE_NAMES:
                s[name] *= 1.5
            s["M_OUT"] *= 1.7
            s["M_DASH"] *= 1.4
            s["N_IDL"] *= 1.4
            for name in STRIKE_NAMES:
                s[name] *= 0.72
        if late and obs.hp_diff == "HP_BLUE_LEAD":
            for name in STRIKE_NAMES:
                s[name] *= 1.5
            s["M_CUT_IN"] *= 1.6
            s["M_IN"] *= 1.3
        if obs.status == "ST_BLUE_WINDUP" and self.key != "counter":
            s["D_BLK_HI"] += 1.2
            s["D_DUCK"] += 1.0
            s["M_OUT"] += 0.7
        if obs.status == "ST_BLUE_STAGGER":
            for name in ("A_CRS", "A_HKL", "A_HKR", "A_BDY"):
                s[name] += 1.3
        if obs.angle in ("ANG_B_FLANK_L", "ANG_B_FLANK_R"):
            for name in ("A_CRS", "A_HKL", "A_BDY"):
                s[name] += 0.9
        elif obs.angle in ("ANG_R_FLANK_L", "ANG_R_FLANK_R"):
            for name in ("D_BLK_HI", "D_DUCK", "M_OUT", "M_PIVOT_L"):
                s[name] += 0.8
        elif obs.angle in ("ANG_CUT_L", "ANG_CUT_R"):
            s["M_CUT_IN"] += 0.9
        if obs.status == "ST_BLUE_GASSED":
            for name in STRIKE_NAMES:
                s[name] *= 1.25
        if obs.status == "ST_BLUE_GUARD_LOW":
            s["A_BDY"] *= 1.3
            s["A_HKL"] *= 1.3
        if obs.status == "ST_RED_HITSTUN":
            for name in DEFENCE_NAMES:
                s[name] *= 1.3
            s["M_OUT"] *= 1.2
            s["M_DASH"] *= 1.3
        if obs.status == "ST_RED_CHAIN":
            tail = obs.red_recent[-2:]
            if tail == ("D_DUCK", "A_UPP"):
                s["A_HKR"] += 2.2
            elif tail in (("A_JAB", "A_CRS"), ("A_JAB", "A_BDY")):
                s["A_HKL"] += 1.8
            elif obs.red_recent[-1:] == ("A_JAB",):
                s["A_CRS"] += 1.5
                s["A_BDY"] += 1.0
            else:
                for name in ("A_JAB", "A_CRS", "A_HKL", "A_BDY"):
                    s[name] += 0.8
        if self.recover > 0:
            self.recover -= 1
            s["N_IDL"] *= 2.2
            s["D_BLK_HI"] *= 1.6
            s["M_OUT"] *= 1.5
            for name in STRIKE_NAMES:
                s[name] *= 0.5

    # --------------------------------------------------------------- sampling
    def _sample(self, scores: Dict[str, float], legal: Sequence[str]) -> Tuple[str, bool]:
        ranked = sorted(((n, scores.get(n, 0.01)) for n in legal), key=lambda kv: -kv[1])[:3]
        if self.rng.random() < self.explore_rate and len(legal) > 3:
            alternatives = [n for n in legal if n not in {r[0] for r in ranked}]
            if alternatives:
                self.recover = 2
                return self.rng.choice(alternatives), True
        if not ranked:
            return "N_IDL", False
        hi = ranked[0][1]
        weights = [math.exp((score - hi) / self.temperature) for _, score in ranked]
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for (name, _), w in zip(ranked, weights):
            acc += w
            if r <= acc:
                return name, False
        return ranked[-1][0], False

    def observe_decision(self, obs: Observation) -> Tuple[int, Optional[str]]:
        """Return (action_id, predicted Blue action or None)."""
        self.last_prediction = None
        if obs.red_windup:
            return SYMBOL_TO_ID["N_IDL"], None
        legal = [n for n in legal_actions(obs.stam_red)]
        scores = self._base_scores(obs)
        self._style_scores(obs, scores)
        self._situational(obs, scores)
        if self.key == "adaptive" and obs.turn >= FUNDAMENTAL_TURNS:
            habit, _ = self._habit(obs)
            if habit:
                self.last_prediction = habit
        action, _explored = self._sample(scores, legal)
        return SYMBOL_TO_ID[action], self.last_prediction

    def decide(self, obs: Observation) -> int:
        """No-leak entry point: the only argument is the observation snapshot."""
        return self.observe_decision(obs)[0]
