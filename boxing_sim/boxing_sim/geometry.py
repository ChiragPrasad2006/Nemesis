"""Ring geometry, egocentric distance/ring/angle tokenisation."""
from __future__ import annotations

import math
from typing import Tuple

RING_HALF = 4.0
CLINCH_RANGE = 0.8
CLOSE_RANGE = 1.5
MID_RANGE = 2.6
ROPE_BAND = 1.0
CORNER_BAND = 1.2
CLAMP = RING_HALF - 0.15  # bodies stay a hand's width inside the ropes

Point = Tuple[float, float]


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clamp_point(p: Point) -> Point:
    return (
        max(-CLAMP, min(CLAMP, p[0])),
        max(-CLAMP, min(CLAMP, p[1])),
    )


def wall_gaps(p: Point) -> Tuple[float, float, float, float]:
    """Distance to the -x, +x, -z and +z walls."""
    return (p[0] + RING_HALF, RING_HALF - p[0], p[1] + RING_HALF, RING_HALF - p[1])


def _near_rope(p: Point) -> bool:
    return any(g <= ROPE_BAND for g in wall_gaps(p))


def _near_corner(p: Point) -> bool:
    return sum(1 for g in wall_gaps(p) if g <= CORNER_BAND) >= 2


def distance_bucket(d: float) -> str:
    if d < CLINCH_RANGE:
        return "D_CLINCH"
    if d <= CLOSE_RANGE:
        return "D_CLOSE"
    if d <= MID_RANGE:
        return "D_MID"
    return "D_FAR"


def ring_token(blue: Point, red: Point) -> str:
    if _near_corner(red):
        return "R_RED_CORNER"
    if _near_corner(blue):
        return "R_BLUE_CORNER"
    if _near_rope(red) and _near_rope(blue):
        return "R_BOTH_ROPE"
    if _near_rope(red):
        return "R_RED_ROPE"
    if _near_rope(blue):
        return "R_BLUE_ROPE"
    return "R_CENTER"


def yaw(origin: Point, target: Point) -> float:
    return math.atan2(target[1] - origin[1], target[0] - origin[0])


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def angle_gap(a: float, b: float) -> float:
    return abs(wrap_angle(a - b))


def flank_side(attacker: Point, defender: Point, attacker_yaw: float) -> str:
    """'L' if the defender sits to the attacker's left, else 'R'."""
    to_def = wrap_angle(yaw(attacker, defender) - attacker_yaw)
    return "L" if to_def >= 0.0 else "R"


def cut_side(red: Point, blue: Point, blue_velocity: Point) -> str:
    """Which way Red should cut the ring to intercept Blue's lateral drift."""
    dx, dz = blue[0] - red[0], blue[1] - red[1]
    norm = math.hypot(dx, dz) or 1e-6
    nx, nz = dx / norm, dz / norm
    cross = nx * blue_velocity[1] - nz * blue_velocity[0]
    return "L" if cross >= 0.0 else "R"
