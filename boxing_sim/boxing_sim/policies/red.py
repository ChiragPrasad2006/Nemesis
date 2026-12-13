"""Red = the AI teacher. Four personas, softmax sampling, never argmax."""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, Optional, Sequence, Tuple

from ..actions import (
    ACTIONS,
    CHAIN_PATTERNS,
    COUNTER_PAIRS,
    DEFENCE_NAMES,
    LOW_STAMINA_GATE,
    STRIKE_NAMES,
    answers_for,
    counters_for,
    defense_outcome,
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

#: Representative stamina value per stamina token, used to evaluate the
#: legality gate from a token alone (the recorded bouts only store tokens).
STAMINA_VALUES: Dict[str, float] = {
    "RS_HIGH": 80.0,
    "RS_MID": 45.0,
    "RS_LOW": 10.0,   # below LOW_STAMINA_GATE (30.0) -> the gate is active
}


def _build_counter_answers() -> Dict[str, str]:
    """The punish the simulator rewards after a clean evade.

    ``resolution.py`` opens a one-turn counter window when the defender
    *evades* (a slip or a duck - a block does not evade), and the next strike
    is multiplied by the matching entry of ``COUNTER_PAIRS`` / the chain
    patterns. The answers are therefore read straight off those tables:

    * ``D_DUCK``  -> ``A_UPP`` (``COUNTER_PAIRS``, 1.5x damage)
    * ``D_SLIP_L`` -> ``A_HKL`` (chain ``("D_SLIP_L", "A_HKL")``, 1.4x)
    * ``D_SLIP_R`` -> ``A_CRS`` (chain ``("D_SLIP_R", "A_CRS")``, 1.4x)
    """
    answers: Dict[str, str] = {}
    for defence, (attack, _mult) in COUNTER_PAIRS.items():
        answers.setdefault(defence, attack)
    for pattern, (_dmg, _guard) in CHAIN_PATTERNS.items():
        if len(pattern) == 2 and pattern[0].startswith("D_") and pattern[1].startswith("A_"):
            answers.setdefault(pattern[0], pattern[1])
    return answers


#: The counter-punch each evade-style defence sets up.
COUNTER_ANSWERS: Dict[str, str] = _build_counter_answers()

#: The defences that *evade* (and therefore open a counter window). A block
#: only chips damage, so the simulator's counter style prefers these.
EVADE_DEFENCES: Tuple[str, ...] = ("D_SLIP_L", "D_SLIP_R", "D_DUCK")


def legal_counter_for(
    obs_tokens: Sequence[str],
    blue_recent: Sequence[str],
    red_recent: Sequence[str],
    stamina_token: str,
) -> Optional[str]:
    """The legal optimal counter for Red, or ``None`` when there is no read.

    This is the shared "what *should* Red have played?" oracle used by the
    Phase 5 relabeler. It only ever looks at information Red could have had
    at decision time:

    * ``obs_tokens`` - the 7 observation tokens of the current turn,
    * ``blue_recent`` - Blue's actions from **finished** turns only,
    * ``red_recent``  - Red's own actions from finished turns only.

    The current turn's Blue action is deliberately *not* an input: Red commits
    before Blue is revealed, so a counter derived from it would be a leak.

    The reads are ordered by what the simulator actually rewards:

    1. **Punish an open counter window.** ``resolution.py`` opens a one-turn
       window when Red *evades*; the counter-punch is then worth 1.4x-1.5x
       damage, which beats any defence.
    2. **Read Blue's habit** from the rolling history and answer it with a
       clean defence - preferring the evade-style defences, because they open
       the counter window for the next turn.
    3. **Punish Blue's last unanswered strike.**
    4. **Block a telegraphed heavy punch.**

    The stamina gate is respected strictly: when the stamina token is
    ``RS_LOW`` the three gated moves (``M_DASH``, ``A_HKR``, ``A_UPP``) are
    never returned.

    Returns the action symbol, or ``None`` when no counter can be read.
    """
    if len(obs_tokens) != 7:
        raise ValueError("obs_tokens must hold exactly 7 tokens")

    legal = set(legal_actions(STAMINA_VALUES[stamina_token]))

    # 1. Red's counter window is open: punish it.
    #    ``resolution.py`` opens a one-turn window when the defender *evades*,
    #    and the counter-punch is then worth 1.4x-1.5x damage - more than any
    #    defence. This is the simulator's own counter mechanic, so it outranks
    #    every other read.
    if red_recent and blue_recent:
        last_red = red_recent[-1]
        last_blue = blue_recent[-1]
        if (
            ACTIONS[last_blue].kind == "strike"
            and defense_outcome(last_red, last_blue) == "evade"
        ):
            punish = COUNTER_ANSWERS.get(last_red)
            if punish is not None and punish in legal:
                return punish

    # 2. Read Blue's habit from the rolling history (past turns only).
    habit, count = predict_blue_habit(blue_recent)
    if habit is not None and ACTIONS[habit].kind == "strike":
        # A clean defence that beats the habit strike is the best read. The
        # evade-style defences come first: they open the counter window that
        # the next turn's punish comes from, while a block only chips damage.
        defences = [d for d in counters_for(habit) if d in legal]
        if defences:
            for d in EVADE_DEFENCES + ("D_BLK_HI",):
                if d in defences:
                    return d
            return defences[0]

    # 3. Blue's last action was a strike that Red did not answer: punish it.
    if blue_recent:
        last_blue = blue_recent[-1]
        if ACTIONS[last_blue].kind == "strike":
            answered = bool(
                red_recent
                and red_recent[-1] in counters_for(last_blue)
            )
            if not answered:
                answers = [a for a in answers_for(last_blue) if a in legal]
                if answers:
                    return answers[0]
                for d in ("D_BLK_HI", "D_DUCK"):
                    if d in legal:
                        return d

    # 4. Blue is winding up: block it.
    if obs_tokens[4] == "ST_BLUE_WINDUP" and "D_BLK_HI" in legal:
        return "D_BLK_HI"

    return None


def _range_fit(dist: float, reach: float) -> float:
    if dist <= reach:
        return 1.0
    return max(0.04, 1.0 - (dist - reach) * 1.15)


def predict_blue_habit(blue_recent: Sequence[str]) -> Tuple[Optional[str], int]:
    """Rolling action n-gram read: what Blue does *next* after its last action.

    This is the no-leak counter signal of the Phase 5 relabeler: it only ever
    looks at Blue actions from *finished* turns, never at the action Blue is
    about to take in the turn being relabelled.

    Returns ``(predicted_action, count)``; ``(None, 0)`` when the history is
    too short or too varied to read a habit from.
    """
    hist = list(blue_recent[-6:])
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
