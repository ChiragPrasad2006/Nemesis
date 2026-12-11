"""Simultaneous tick resolution.

Both fighters commit their action before this module is called, so nothing here
can leak the opponent's *current* choice upwards: it only produces effects.
Heavy strikes set a windup on the tick they are thrown and resolve on the next
tick, which gives the defender a legitimate one-tick read.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from . import geometry
from .actions import (
    ACTIONS,
    STAMINA_GATED,
    LOW_STAMINA_GATE,
    chain_bonus,
    counter_multiplier,
    defense_outcome,
    is_chain_prefix,
    is_legal,
)
from .boxer import Boxer

STRIKE_SLACK = 0.10
BLOCK_CHIP = 0.10
PARTIAL_FACTOR = 0.40
GUARD_BREAK_RESET = 45.0
GUARD_CHIP_LOSS = 0.4
STAGGER_DAMAGE = 0.55
HEAVY_STAGGER_DAMAGE = 0.85
FOOTWORK_REACH_PENALTY = 0.28
STAMINA_REGEN = 6.5
IDLE_BONUS_REGEN = 3.0
DOUBLE_COST_STREAK = 4
COUNTER_STAMINA_REFUND = 2.0


@dataclass
class StrikeEffect:
    tag: str  # who threw it
    action: str
    outcome: str  # hit | block | partial | evade | whiff
    hp_loss: float = 0.0
    guard_loss: float = 0.0
    defender_stagger: int = 0
    defender_counter: Optional[str] = None
    attacker_exposed: bool = False
    chain_landed: bool = False


@dataclass
class TurnEvents:
    blue_action: str = "N_IDL"
    red_action: str = "N_IDL"
    resolved_blue: str = "N_IDL"
    resolved_red: str = "N_IDL"
    events: List[str] = field(default_factory=list)
    blue_staggered: bool = False
    red_staggered: bool = False


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _pay_stamina(boxer: Boxer, action: str) -> None:
    spec = ACTIONS[action]
    if not spec.stamina:
        return
    mult = 2.0 if boxer.streak >= DOUBLE_COST_STREAK else 1.0
    boxer.stamina = max(0.0, boxer.stamina - spec.stamina * mult)


def _apply_movement(boxer: Boxer, other: Boxer, action: str) -> None:
    dx = other.pos[0] - boxer.pos[0]
    dz = other.pos[1] - boxer.pos[1]
    dist = math.hypot(dx, dz) or 1e-6
    ux, uz = dx / dist, dz / dist
    px, pz = -uz, ux  # left-hand perpendicular

    vx = vz = 0.0
    if action == "M_IN":
        vx, vz = ux * 0.32, uz * 0.32
    elif action == "M_OUT":
        vx, vz = -ux * 0.32, -uz * 0.32
    elif action == "M_CL":
        vx, vz = px * 0.30, pz * 0.30
    elif action == "M_CR":
        vx, vz = -px * 0.30, -pz * 0.30
    elif action == "M_DASH":
        vx, vz = -ux * 0.85, -uz * 0.85
    elif action == "M_CUT_IN":
        vx, vz = ux * 0.52 + px * 0.14, uz * 0.52 + pz * 0.14
    elif action in ("M_PIVOT_L", "M_PIVOT_R"):
        # A pivot is a lateral step that breaks facing: the pivoter exposes a flank.
        side = 1.0 if action.endswith("_L") else -1.0
        vx, vz = px * 0.22 * side, pz * 0.22 * side
        tag = "B" if boxer.tag == "blue" else "R"
        flank = "L" if side > 0 else "R"
        boxer.exposed = f"ANG_{tag}_FLANK_{flank}"

    new_x = max(-geometry.CLAMP, min(geometry.CLAMP, boxer.pos[0] + vx))
    new_z = max(-geometry.CLAMP, min(geometry.CLAMP, boxer.pos[1] + vz))
    boxer.pos = (new_x, new_z)
    boxer.last_vel = (vx, vz)


def _strike_effect(
    attacker: Boxer,
    defender: Boxer,
    action: str,
    defence: str,
    defender_can_defend: bool,
    attacker_counter: Optional[str],
) -> StrikeEffect:
    tag = attacker.tag
    spec = ACTIONS[action]
    # Footwork beats a punch: a moving defender is a lead target, not a static one.
    effective_reach = spec.reach
    if ACTIONS[defence].kind == "move":
        effective_reach -= FOOTWORK_REACH_PENALTY
    if geometry.distance(attacker.pos, defender.pos) > effective_reach + STRIKE_SLACK:
        return StrikeEffect(tag, action, "whiff", attacker_exposed=spec.heavy)

    outcome = defense_outcome(defence, action) if defender_can_defend else "hit"
    if outcome == "evade":
        return StrikeEffect(tag, action, "evade", defender_counter=defence)

    dmg_mult, guard_mult, chain_hit = chain_bonus(attacker.chain_seq, action)
    dmg = spec.damage * dmg_mult * counter_multiplier(attacker_counter, action)
    gdmg = spec.guard_damage * guard_mult
    if defender.guard <= LOW_STAMINA_GATE:
        dmg *= 1.2

    if outcome == "block":
        return StrikeEffect(
            tag, action, "block", hp_loss=dmg * BLOCK_CHIP, guard_loss=gdmg, chain_landed=chain_hit is not None
        )
    if outcome == "partial":
        return StrikeEffect(
            tag,
            action,
            "partial",
            hp_loss=dmg * PARTIAL_FACTOR,
            guard_loss=gdmg * PARTIAL_FACTOR * 0.6,
            chain_landed=chain_hit is not None,
        )

    stagger = 0
    if dmg >= STAGGER_DAMAGE:
        stagger = 1
    if dmg >= HEAVY_STAGGER_DAMAGE:
        stagger = 2
    if defender.guard - gdmg * 0.5 <= 0.0:
        stagger = max(stagger, 2)
    return StrikeEffect(
        tag, action, "hit", hp_loss=dmg, guard_loss=gdmg * 0.5, defender_stagger=stagger, chain_landed=True
    )


def _trim(seq: List[str]) -> List[str]:
    return seq[-3:]


def resolve_turn(
    blue: Boxer,
    red: Boxer,
    blue_action: str,
    red_action: str,
    rng: random.Random,
) -> TurnEvents:
    ev = TurnEvents(blue_action=blue_action, red_action=red_action)

    # --- windup releases ----------------------------------------------------
    b_release = blue.windup is not None
    r_release = red.windup is not None
    b_act = blue.windup if b_release else blue_action
    r_act = red.windup if r_release else red_action
    if b_release:
        blue.windup = None
    if r_release:
        red.windup = None

    # --- stagger consumes the tick -----------------------------------------
    if blue.stagger > 0:
        blue.stagger -= 1
        b_act = "N_IDL"
        b_release = False
        ev.blue_staggered = True
    if red.stagger > 0:
        red.stagger -= 1
        r_act = "N_IDL"
        r_release = False
        ev.red_staggered = True
    if blue.hitstun > 0:
        blue.hitstun -= 1
    if red.hitstun > 0:
        red.hitstun -= 1

    # --- legality (stamina gate) & counter windows -------------------------
    # Windup releases already paid stamina and passed legality on the windup tick.
    if not b_release and not is_legal(b_act, blue.stamina):
        b_act = "N_IDL"
    if not r_release and not is_legal(r_act, red.stamina):
        r_act = "N_IDL"
    b_counter, blue.counter_kind = blue.counter_kind, None
    r_counter, red.counter_kind = red.counter_kind, None

    b_spec = ACTIONS[b_act]
    r_spec = ACTIONS[r_act]

    # --- movement (simultaneous, therefore positional opponent reading) ----
    if b_spec.kind == "move":
        _apply_movement(blue, red, b_act)
    else:
        blue.last_vel = (0.0, 0.0)
    if r_spec.kind == "move":
        _apply_movement(red, blue, r_act)
    else:
        red.last_vel = (0.0, 0.0)

    # --- stamina cost -------------------------------------------------------
    if not b_release:
        _pay_stamina(blue, b_act)
    if not r_release:
        _pay_stamina(red, r_act)

    # --- heavy windups ------------------------------------------------------
    # A heavy cancels instantly when it is thrown out of a landed chain or a
    # live counter window; otherwise it telegraphs for one tick first.
    b_immediate = b_spec.heavy and (b_counter is not None or is_chain_prefix(blue.chain_seq))
    r_immediate = r_spec.heavy and (r_counter is not None or is_chain_prefix(red.chain_seq))
    b_pending = b_spec.heavy and not b_release and not b_immediate
    r_pending = r_spec.heavy and not r_release and not r_immediate
    if b_pending:
        blue.windup = b_act
        ev.events.append(f"blue_windup:{b_act}")
    if r_pending:
        red.windup = r_act
        ev.events.append(f"red_windup:{r_act}")

    # --- strikes (computed on the pre-damage snapshot) ----------------------
    effects: List[StrikeEffect] = []
    b_striking = b_spec.kind == "strike" and not b_pending
    r_striking = r_spec.kind == "strike" and not r_pending
    if b_striking:
        effects.append(_strike_effect(blue, red, b_act, r_act, red.stagger == 0 and not r_pending, b_counter))
    if r_striking:
        effects.append(_strike_effect(red, blue, r_act, b_act, blue.stagger == 0 and not b_pending, r_counter))

    # Simultaneous strike priority (actions-boxer.pdf): A_JAB interrupts A_HKL; A_UPP crushes A_BDY.
    if len(effects) == 2:
        e_b, e_r = effects[0], effects[1]
        if e_b.action == "A_JAB" and e_r.action == "A_HKL" and e_b.outcome == "hit":
            effects[1] = StrikeEffect(e_r.tag, e_r.action, "whiff")
        elif e_r.action == "A_JAB" and e_b.action == "A_HKL" and e_r.outcome == "hit":
            effects[0] = StrikeEffect(e_b.tag, e_b.action, "whiff")
        elif e_b.action == "A_UPP" and e_r.action == "A_BDY" and e_b.outcome == "hit":
            effects[1] = StrikeEffect(e_r.tag, e_r.action, "whiff")
        elif e_r.action == "A_UPP" and e_b.action == "A_BDY" and e_r.outcome == "hit":
            effects[0] = StrikeEffect(e_b.tag, e_b.action, "whiff")

    # --- apply --------------------------------------------------------------
    evaded_this_turn = {"blue": False, "red": False}
    for eff in effects:
        attacker, defender = (blue, red) if eff.tag == "blue" else (red, blue)
        ev.events.append(f"{eff.tag}:{eff.outcome}:{eff.action}")
        if eff.outcome == "whiff":
            attacker.chain_seq = []
            if eff.attacker_exposed:
                tag = "B" if attacker.tag == "blue" else "R"
                side = geometry.flank_side(attacker.pos, defender.pos, attacker.yaw)
                attacker.exposed = f"ANG_{tag}_FLANK_{side}"
            continue
        if eff.outcome == "evade":
            defender.evaded += 1
            evaded_this_turn[defender.tag] = True
            defender.chain_seq = [eff.defender_counter] if eff.defender_counter else []
            defender.counter_kind = eff.defender_counter
            defender.stamina = min(100.0, defender.stamina + COUNTER_STAMINA_REFUND)
            attacker.chain_seq = []
            if ACTIONS[eff.action].heavy:
                tag = "B" if attacker.tag == "blue" else "R"
                side = geometry.flank_side(attacker.pos, defender.pos, attacker.yaw)
                attacker.exposed = f"ANG_{tag}_FLANK_{side}"
            continue

        defender.hp = max(0.0, defender.hp - eff.hp_loss)
        defender.guard = max(0.0, defender.guard - eff.guard_loss)
        defender.damage_taken += eff.hp_loss
        attacker.damage_dealt += eff.hp_loss
        if eff.action == "A_BDY":
            drain = 6.0 if eff.outcome == "hit" else (3.0 if eff.outcome == "partial" else 0.0)
            if drain:
                defender.stamina = max(0.0, defender.stamina - drain)
        if eff.outcome == "hit":
            defender.hitstun = 1
            attacker.landed += 1
            if eff.defender_stagger:
                defender.stagger = max(defender.stagger, eff.defender_stagger)
        elif eff.outcome == "block":
            defender.blocked += 1
            defender.stamina = max(0.0, defender.stamina - 3.0)
            defender.guard = max(0.0, defender.guard - GUARD_CHIP_LOSS)
        attacker.chain_seq = _trim(attacker.chain_seq + [eff.action])
        if defender.guard <= 0.0:
            defender.guard = GUARD_BREAK_RESET
            defender.stagger = max(defender.stagger, 2)
            defender.hp = max(0.0, defender.hp - 1.2)
            ev.events.append(f"guard_break:{defender.tag}")

    # --- feint bait interaction (actions-boxer.pdf) -------------------------
    if b_act == "F_FNT" and r_act in ("D_SLIP_L", "D_SLIP_R", "D_DUCK") and geometry.distance(blue.pos, red.pos) <= 2.2:
        red.stamina = max(0.0, red.stamina - 3.0)
        red.hitstun = 1
    if r_act == "F_FNT" and b_act in ("D_SLIP_L", "D_SLIP_R", "D_DUCK") and geometry.distance(blue.pos, red.pos) <= 2.2:
        blue.stamina = max(0.0, blue.stamina - 3.0)
        blue.hitstun = 1

    # --- recovery / streak reset -------------------------------------------
    for boxer, action in ((blue, b_act), (red, r_act)):
        spec = ACTIONS[action]
        if spec.kind == "strike":
            boxer.streak += 1
            if boxer.streak >= DOUBLE_COST_STREAK:
                ev.events.append(f"{boxer.tag}_streak:{boxer.streak}")
        else:
            boxer.streak = 0
            regen = STAMINA_REGEN + (IDLE_BONUS_REGEN if spec.kind == "idle" else 0.0)
            boxer.stamina = min(100.0, boxer.stamina + regen)
            if spec.kind != "defend" or not evaded_this_turn[boxer.tag]:
                boxer.chain_seq = []
        boxer.last_action = action

    blue.hp = _clamp(blue.hp)
    red.hp = _clamp(red.hp)
    blue.guard = _clamp(blue.guard)
    red.guard = _clamp(red.guard)
    blue.stamina = _clamp(blue.stamina)
    red.stamina = _clamp(red.stamina)

    ev.resolved_blue = b_act
    ev.resolved_red = r_act
    return ev
