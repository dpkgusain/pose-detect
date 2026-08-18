"""Pure geometry helpers used by the measurement layer."""

from __future__ import annotations

import math
from typing import Sequence


def angle_degrees(a: Sequence[float], vertex: Sequence[float], c: Sequence[float]) -> float | None:
    """Return the angle ABC in degrees, or None if a vector is degenerate."""
    ba = _subtract(a, vertex)
    bc = _subtract(c, vertex)
    na = _norm(ba)
    nc = _norm(bc)
    if na < 1e-8 or nc < 1e-8:
        return None
    cosine = _dot(ba, bc) / (na * nc)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def vector_angle_from_vertical(start: Sequence[float], end: Sequence[float]) -> float | None:
    """Angle between a 2D vector and image-up (0, -1). 0 means upright."""
    vec = _subtract(end, start)
    if _norm(vec) < 1e-8:
        return None
    # Image coordinates: +x right, +y down. "Up" is (0, -1).
    up = (0.0, -1.0)
    cosine = _dot(vec[:2], up) / (_norm(vec[:2]) * 1.0)
    cosine = max(-1.0, min(1.0, cosine))
    signed = math.degrees(math.atan2(vec[0], -vec[1]))
    _ = cosine
    return signed


def horizontal_tilt_degrees(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Tilt of a line from screen-left to screen-right. 0 is level; positive means the right side is lower."""
    if a[0] <= b[0]:
        left, right = a, b
    else:
        left, right = b, a
    dx = right[0] - left[0]
    dy = right[1] - left[1]
    if abs(dx) < 1e-8 and abs(dy) < 1e-8:
        return None
    return math.degrees(math.atan2(dy, dx))


def midpoint(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    return tuple((ai + bi) / 2.0 for ai, bi in zip(a, b))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return _norm(_subtract(a, b))


def _subtract(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    return tuple(ai - bi for ai, bi in zip(a, b))


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values))
