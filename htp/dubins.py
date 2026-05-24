"""
dubins.py - Dubins path planner (forward-only).

Implements all 6 word types: LSL, RSR, LSR, RSL, RLR, LRL.
Formulas follow Shkel & Lumelsky 2001 + Andrew Walker's reference implementation.

All internal angles are in radians, normalised to [0, 2*pi).
Returned path is a list of PathPoint at sample_step spacing.
"""

from __future__ import annotations
import math
from typing import List, Optional, Tuple

from .geometry import PathPoint, mod2pi, sample_arc

_INF = float('inf')
_STEP = 0.05   # default arc-length sample step (m)


# ---------------------------------------------------------------------------
# Low-level: (alpha, beta, d) -> (t, p, q) per word type
# ---------------------------------------------------------------------------

def _LSL(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    tmp = 2 + d*d - 2*math.cos(alpha - beta) + 2*d*(sa - sb)
    if tmp < 0:
        return None
    p = math.sqrt(tmp)
    theta = math.atan2(cb - ca, d + sa - sb)
    t = mod2pi(-alpha + theta)
    q = mod2pi(beta - theta)
    return t, p, q


def _RSR(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    tmp = 2 + d*d - 2*math.cos(alpha - beta) + 2*d*(sb - sa)
    if tmp < 0:
        return None
    p = math.sqrt(tmp)
    theta = math.atan2(ca - cb, d - sa + sb)
    t = mod2pi(alpha - theta)
    q = mod2pi(-beta + theta)
    return t, p, q


def _LSR(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    tmp = -2 + d*d + 2*math.cos(alpha - beta) + 2*d*(sa + sb)
    if tmp < 0:
        return None
    p = math.sqrt(tmp)
    theta = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
    t = mod2pi(-alpha + theta)
    q = mod2pi(-mod2pi(beta) + theta)
    return t, p, q


def _RSL(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    tmp = d*d - 2 + 2*math.cos(alpha - beta) - 2*d*(sa + sb)
    if tmp < 0:
        return None
    p = math.sqrt(tmp)
    theta = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
    t = mod2pi(alpha - theta)
    q = mod2pi(beta - theta)
    return t, p, q


def _RLR(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    tmp = (6 - d*d + 2*math.cos(alpha - beta) + 2*d*(sa - sb)) / 8
    if abs(tmp) > 1:
        return None
    p = mod2pi(2 * math.pi - math.acos(tmp))
    theta = math.atan2(ca - cb, d - sa + sb)
    t = mod2pi(alpha - theta + mod2pi(p / 2))
    q = mod2pi(alpha - beta - t + mod2pi(p))
    return t, p, q


def _LRL(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    tmp = (6 - d*d + 2*math.cos(alpha - beta) + 2*d*(-sa + sb)) / 8
    if abs(tmp) > 1:
        return None
    p = mod2pi(2 * math.pi - math.acos(tmp))
    theta = math.atan2(-ca + cb, d + sa - sb)
    t = mod2pi(-alpha + theta + mod2pi(p / 2))
    q = mod2pi(mod2pi(beta) - alpha + mod2pi(p) - t)
    return t, p, q


_WORD_FUNCS = [
    ('LSL', _LSL), ('RSR', _RSR), ('LSR', _LSR),
    ('RSL', _RSL), ('RLR', _RLR), ('LRL', _LRL),
]


# ---------------------------------------------------------------------------
# Dubins planner
# ---------------------------------------------------------------------------

def _normalise(x0: float, y0: float, t0: float,
               x1: float, y1: float, t1: float,
               R: float) -> Tuple[float, float, float, float]:
    """Return normalised (alpha, beta, d, theta_conn)."""
    dx = (x1 - x0) / R
    dy = (y1 - y0) / R
    d = math.hypot(dx, dy)
    theta_conn = math.atan2(dy, dx)
    alpha = mod2pi(t0 - theta_conn)
    beta  = mod2pi(t1 - theta_conn)
    return alpha, beta, d, theta_conn


def _word_to_length(word_result: Optional[Tuple[float, float, float]]) -> float:
    if word_result is None:
        return _INF
    t, p, q = word_result
    return t + p + q


def _best_dubins(alpha: float, beta: float, d: float
                 ) -> Tuple[str, Optional[Tuple[float, float, float]]]:
    best_name = ''
    best_res = None
    best_len = _INF
    for name, fn in _WORD_FUNCS:
        res = fn(alpha, beta, d)
        L = _word_to_length(res)
        if L < best_len:
            best_len = L
            best_name = name
            best_res = res
    return best_name, best_res


def _arc_points(x: float, y: float, theta: float,
                R: float, turn_dir: str, angle: float,
                step: float) -> List[Tuple[float, float, float]]:
    """
    Generate points along a circular arc starting at (x,y,theta).
    turn_dir: 'L' (CCW) or 'R' (CW). angle: normalised sweep [0, 2pi).
    """
    if angle < 1e-9:
        return [(x, y, theta)]
    n = max(1, int(round(angle * R / step)))
    if turn_dir == 'L':
        # centre to the left
        cx = x - R * math.sin(theta)
        cy = y + R * math.cos(theta)
        phi_start = math.atan2(y - cy, x - cx)
        dphi = angle
    else:
        cx = x + R * math.sin(theta)
        cy = y - R * math.cos(theta)
        phi_start = math.atan2(y - cy, x - cx)
        dphi = -angle
    return sample_arc(cx, cy, R, phi_start, dphi, n)


def _straight_points(x: float, y: float, theta: float,
                     R: float, dist: float, step: float
                     ) -> List[Tuple[float, float, float]]:
    if dist < 1e-9:
        return [(x, y, theta)]
    n = max(1, int(round(dist * R / step)))
    pts = []
    for i in range(n + 1):
        s = dist * R * i / n
        pts.append((x + s * math.cos(theta), y + s * math.sin(theta), theta))
    return pts


def _build_path(x0: float, y0: float, t0: float,
                R: float, word: str,
                tpq: Tuple[float, float, float],
                step: float, v: float = 1.0) -> List[PathPoint]:
    """Assemble full Dubins path from a word + (t,p,q) normalised params."""
    t, p, q = tpq
    segs = list(zip(word, [t, p, q]))

    pts: List[Tuple[float, float, float]] = []
    cx, cy, ctheta = x0, y0, t0

    for seg_char, angle_or_len in segs:
        if seg_char in ('L', 'R'):
            seg_pts = _arc_points(cx, cy, ctheta, R, seg_char, angle_or_len, step)
        else:  # 'S'
            seg_pts = _straight_points(cx, cy, ctheta, R, angle_or_len, step)

        if pts:
            seg_pts = seg_pts[1:]  # avoid duplicate junction point
        pts.extend(seg_pts)

        if seg_pts:
            cx, cy, ctheta = seg_pts[-1]

    # convert to PathPoints with arc length
    result: List[PathPoint] = []
    s = 0.0
    for i, (px, py, ph) in enumerate(pts):
        if i > 0:
            prev = pts[i - 1]
            s += math.hypot(px - prev[0], py - prev[1])
        result.append(PathPoint(px, py, ph, s, v))
    return result


def plan_dubins(x0: float, y0: float, t0: float,
                x1: float, y1: float, t1: float,
                R: float,
                step: float = _STEP) -> Optional[List[PathPoint]]:
    """
    Plan shortest Dubins path. Returns None if no valid path found
    (distance too small or path length is infinite).
    """
    alpha, beta, d, theta_conn = _normalise(x0, y0, t0, x1, y1, t1, R)
    name, res = _best_dubins(alpha, beta, d)
    if res is None or _word_to_length(res) == _INF:
        return None

    t, p, q = res
    # Denormalise t,p,q back to actual arc angles/lengths
    # For CCS words: t,q are arc angles (radians) in normalised R=1 space
    # Actual angles = same (they're dimensionless after /R normalisation per Dubins)
    # Actual straight length = p * R
    # Reconstruct using theta_conn to rotate back
    x0r, y0r, t0r = x0, y0, t0  # use original poses directly

    # Re-solve from original poses
    segs = []
    for char, val in zip(name, [t, p, q]):
        if char == 'S':
            segs.append((char, val * R))   # straight: R * normalised length
        else:
            segs.append((char, val))       # arc: angle unchanged

    pts: List[Tuple[float, float, float]] = []
    cx, cy, ctheta = x0r, y0r, t0r
    for seg_char, val in segs:
        if seg_char in ('L', 'R'):
            sp = _arc_points(cx, cy, ctheta, R, seg_char, val, step)
        else:
            sp = _straight_points(cx, cy, ctheta, R, val, step)
        if pts:
            sp = sp[1:]
        pts.extend(sp)
        if sp:
            cx, cy, ctheta = sp[-1]

    if not pts:
        return None

    result: List[PathPoint] = []
    s = 0.0
    for i, (px, py, ph) in enumerate(pts):
        if i > 0:
            prev = pts[i - 1]
            s += math.hypot(px - prev[0], py - prev[1])
        result.append(PathPoint(px, py, ph, s, 1.0))
    return result
