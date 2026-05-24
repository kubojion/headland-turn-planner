"""
reeds_shepp.py - Reeds-Shepp path planner (forward + reverse).

Formulas from Reeds & Shepp 1990 + Laumond 1998 summary.
Convention: t, u, v >= 0 for valid path (M wraps to [-pi, pi]).
"""

from __future__ import annotations
import math
from typing import List, Optional, Tuple

from .geometry import PathPoint

_STEP = 0.05
Seg = Tuple[str, float, int]   # (turn_dir, length, gear)


def _M(a: float) -> float:
    """Wrap to [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def _polar(x: float, y: float) -> Tuple[float, float]:
    return math.hypot(x, y), math.atan2(y, x)


def _len(segs: Optional[List[Seg]]) -> float:
    if segs is None:
        return float('inf')
    return sum(abs(l) for _, l, _ in segs)


def _tf(segs: Optional[List[Seg]]) -> Optional[List[Seg]]:
    return None if segs is None else [(d, l, -g) for d, l, g in segs]


def _rf(segs: Optional[List[Seg]]) -> Optional[List[Seg]]:
    if segs is None:
        return None
    m = {'L': 'R', 'R': 'L', 'S': 'S'}
    return [(m[d], l, g) for d, l, g in segs]


# ---------------------------------------------------------------------------
# Base formula functions (R=1, start at origin, heading east = 0)
# t, u, v are arc/straight lengths (all >= 0 for valid path).
# ---------------------------------------------------------------------------

def _LpSpLp(x, y, phi):
    """8.1: L+S+L+"""
    xi = x - math.sin(phi)
    eta = y - 1 + math.cos(phi)
    u, theta = _polar(xi, eta)
    t = _M(theta)
    v = _M(phi - t)
    if t < 0 or v < 0:
        return None
    return [('L', t, 1), ('S', u, 1), ('L', v, 1)]


def _RpSpRp(x, y, phi):
    """8.2: R+S+R+"""
    xi = x + math.sin(phi)
    eta = y - 1 - math.cos(phi)
    u, theta = _polar(xi, eta)
    t = _M(-theta)
    v = _M(-phi + t)
    if t < 0 or v < 0:
        return None
    return [('R', t, 1), ('S', u, 1), ('R', v, 1)]


def _LpSpRp(x, y, phi):
    """8.3: L+S+R+"""
    xi = x + math.sin(phi)
    eta = y - 1 - math.cos(phi)
    rho, theta = _polar(xi, eta)
    if rho < 2:
        return None
    u = math.sqrt(rho * rho - 4)
    t = _M(theta + math.atan2(-2, u) + math.pi / 2)
    v = _M(t - phi)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('L', t, 1), ('S', u, 1), ('R', v, 1)]


def _RpSpLp(x, y, phi):
    """8.3: R+S+L+"""
    xi = x - math.sin(phi)
    eta = y - 1 + math.cos(phi)
    rho, theta = _polar(xi, eta)
    if rho < 2:
        return None
    u = math.sqrt(rho * rho - 4)
    t = _M(theta - math.atan2(-2, u) - math.pi / 2)
    v = _M(phi - t)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('R', t, 1), ('S', u, 1), ('L', v, 1)]


def _RpSmRp(x, y, phi):
    """8.4: R+S-R+ (3-point turn: forward arc, REVERSE straight, forward arc)"""
    xi = -x - math.sin(phi)
    eta = y + 1 - math.cos(phi)
    u, theta = _polar(xi, eta)
    t = theta
    v = _M(-t - phi)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('R', t, 1), ('S', u, -1), ('R', v, 1)]


def _LpRmLp(x, y, phi):
    """8.7: L+R-L+"""
    xi = x - math.sin(phi)
    eta = y - 1 + math.cos(phi)
    rho_sq = xi * xi + eta * eta
    if rho_sq >= 4:
        return None
    u = math.acos(1 - rho_sq / 2)
    theta = math.atan2(eta, xi)
    t = _M(theta + u / 2 + math.pi / 2)
    v = _M(t - phi)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('L', t, 1), ('R', u, -1), ('L', v, 1)]


def _RpLmRp(x, y, phi):
    """8.7: R+L-R+"""
    xi = x + math.sin(phi)
    eta = y - 1 - math.cos(phi)
    rho_sq = xi * xi + eta * eta
    if rho_sq >= 4:
        return None
    u = math.acos(1 - rho_sq / 2)
    theta = math.atan2(eta, xi)
    t = _M(-theta + u / 2 + math.pi / 2)
    v = _M(-t + phi)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('R', t, 1), ('L', u, -1), ('R', v, 1)]


def _LpRpLm(x, y, phi):
    """8.8: L+R+L- (or |L-R-L+| equivalently)"""
    xi = x - math.sin(phi)
    eta = y - 1 + math.cos(phi)
    rho_sq = xi * xi + eta * eta
    if rho_sq < 1e-9:
        return None
    # Avoid acos domain error
    arg = (rho_sq + 2) / 4
    if arg < -1 or arg > 1:
        return None
    u = math.acos(arg)
    theta = math.atan2(eta, xi)
    B = math.sqrt(max(0.0, 4 - rho_sq))
    t = _M(theta + math.atan2(B, math.sqrt(rho_sq)) + math.pi / 2)
    v = _M(t + u - phi)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('L', t, 1), ('R', u, 1), ('L', v, -1)]


def _RpLpRm(x, y, phi):
    """8.8: R+L+R-"""
    xi = x + math.sin(phi)
    eta = y - 1 - math.cos(phi)
    rho_sq = xi * xi + eta * eta
    if rho_sq < 1e-9:
        return None
    arg = (rho_sq + 2) / 4
    if arg < -1 or arg > 1:
        return None
    u = math.acos(arg)
    theta = math.atan2(eta, xi)
    B = math.sqrt(max(0.0, 4 - rho_sq))
    t = _M(-theta + math.atan2(B, math.sqrt(rho_sq)) + math.pi / 2)
    v = _M(-t + u + phi)
    if t < 0 or u < 0 or v < 0:
        return None
    return [('R', t, 1), ('L', u, 1), ('R', v, -1)]


# 4-segment paths (selected ones for completeness)
def _LpRmSmLm(x, y, phi):
    """8.9: L+R-S-L-"""
    xi = x - math.sin(phi)
    eta = y - 1 + math.cos(phi)
    rho, theta = _polar(xi, eta)
    if rho < 2:
        return None
    s = math.sqrt(rho * rho - 4) - 2
    if s < 0:
        return None
    t = _M(theta + math.atan2(2, math.sqrt(rho * rho - 4)) + math.pi / 2)
    v = _M(t - math.pi / 2 - phi)
    if t < 0 or s < 0 or v < 0:
        return None
    return [('L', t, 1), ('R', math.pi / 2, -1), ('S', s, -1), ('L', v, -1)]


def _LmSmRmLp(x, y, phi):
    """8.9 reflected: L-S-R-L+"""
    xi = x + math.sin(phi)
    eta = y - 1 - math.cos(phi)
    rho, theta = _polar(xi, eta)
    if rho < 2:
        return None
    s = math.sqrt(rho * rho - 4) - 2
    if s < 0:
        return None
    t = _M(-theta + math.atan2(2, math.sqrt(rho * rho - 4)) + math.pi / 2)
    v = _M(-t + math.pi / 2 + phi)
    if t < 0 or s < 0 or v < 0:
        return None
    return [('L', t, -1), ('S', s, -1), ('R', math.pi / 2, -1), ('L', v, 1)]


_FORMULAS = [
    _LpSpLp, _RpSpRp, _LpSpRp, _RpSpLp,
    _RpSmRp,
    _LpRmLp, _RpLmRp, _LpRpLm, _RpLpRm,
    _LpRmSmLm, _LmSmRmLp,
]


def _all_paths(x: float, y: float, phi: float) -> List[Tuple[float, List[Seg]]]:
    results: List[Tuple[float, List[Seg]]] = []

    def _add(segs):
        if segs is not None:
            L = _len(segs)
            if 0 < L < float('inf'):
                results.append((L, segs))

    for fn in _FORMULAS:
        _add(fn(x, y, phi))
        _add(_tf(fn(-x, y, -phi)))
        _add(_rf(fn(x, -y, -phi)))
        _add(_rf(_tf(fn(-x, -y, phi))))

    return results


# ---------------------------------------------------------------------------
# Path builder
# ---------------------------------------------------------------------------

def _arc_pts(x: float, y: float, theta: float,
             R: float, turn_dir: str, angle: float, gear: int,
             step: float) -> List[Tuple[float, float, float]]:
    if abs(angle) < 1e-9:
        return [(x, y, theta)]
    sin_t, cos_t = math.sin(theta), math.cos(theta)
    if turn_dir == 'L':
        cx = x - R * sin_t
        cy = y + R * cos_t
        dphi_sign = 1 if gear > 0 else -1
    else:
        cx = x + R * sin_t
        cy = y - R * cos_t
        dphi_sign = -1 if gear > 0 else 1
    phi0 = math.atan2(y - cy, x - cx)
    n = max(1, int(round(angle * R / step)))
    pts = []
    for i in range(n + 1):
        frac = i / n
        phi = phi0 + dphi_sign * angle * frac
        px = cx + R * math.cos(phi)
        py = cy + R * math.sin(phi)
        heading = phi + math.pi / 2 if dphi_sign > 0 else phi - math.pi / 2
        pts.append((px, py, heading))
    return pts


def _straight_pts(x: float, y: float, theta: float,
                  dist: float, gear: int, step: float
                  ) -> List[Tuple[float, float, float]]:
    if dist < 1e-9:
        return [(x, y, theta)]
    sign = 1 if gear > 0 else -1
    n = max(1, int(round(dist / step)))
    return [(x + sign * dist * i / n * math.cos(theta),
             y + sign * dist * i / n * math.sin(theta),
             theta) for i in range(n + 1)]


def _build_path(x0: float, y0: float, t0: float,
                R: float, segs: List[Seg], step: float) -> List[PathPoint]:
    raw: List[Tuple[float, float, float, int]] = []
    cx, cy, ctheta = x0, y0, t0
    for turn_dir, length_n, gear in segs:
        if turn_dir in ('L', 'R'):
            sp = _arc_pts(cx, cy, ctheta, R, turn_dir, length_n, gear, step)
        else:
            sp = _straight_pts(cx, cy, ctheta, length_n * R, gear, step)
        with_gear = [(p[0], p[1], p[2], gear) for p in sp]
        if raw:
            with_gear = with_gear[1:]
        raw.extend(with_gear)
        if sp:
            cx, cy, ctheta = sp[-1]
    if not raw:
        return []
    result: List[PathPoint] = []
    s = 0.0
    for i, (px, py, ph, g) in enumerate(raw):
        if i > 0:
            prev = raw[i - 1]
            s += math.hypot(px - prev[0], py - prev[1])
        result.append(PathPoint(px, py, ph, s, float(g)))
    return result


def _trace_norm(segs, step=0.005):
    """Trace segments in normalised space (R=1), return final (x, y, theta)."""
    x, y, theta = 0.0, 0.0, 0.0
    for td, ln, g in segs:
        if td in ('L', 'R'):
            pts = _arc_pts(x, y, theta, 1.0, td, ln, g, step)
        else:
            pts = _straight_pts(x, y, theta, ln, g, step)
        if pts:
            x, y, theta = pts[-1]
    return x, y, theta


def plan_reeds_shepp(x0: float, y0: float, t0: float,
                     x1: float, y1: float, t1: float,
                     R: float,
                     step: float = _STEP) -> Optional[List[PathPoint]]:
    """Plan shortest Reeds-Shepp path. Returns None if no valid path found."""
    cos_t0 = math.cos(t0)
    sin_t0 = math.sin(t0)
    dx, dy = x1 - x0, y1 - y0
    xr =  cos_t0 * dx + sin_t0 * dy
    yr = -sin_t0 * dx + cos_t0 * dy
    phi = t1 - t0
    xn, yn = xr / R, yr / R
    candidates = _all_paths(xn, yn, phi)
    if not candidates:
        return None
    # Validate each candidate by tracing in normalised space; pick shortest valid one.
    POS_TOL = 0.05   # normalised (= 5% of R)
    ANG_TOL = 0.1    # radians (~6 deg)
    for L, segs in sorted(candidates, key=lambda c: c[0]):
        ex, ey, et = _trace_norm(segs)
        perr = math.hypot(ex - xn, ey - yn)
        aerr = abs(_M(et - phi))
        if perr < POS_TOL and aerr < ANG_TOL:
            return _build_path(x0, y0, t0, R, segs, step)
    return None
