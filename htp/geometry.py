"""
geometry.py - Shared dataclasses and geometry helpers.

Coordinate system / field model:
  x = cross-row direction.
  y = along-row direction (+ = into headland, - = into crop zone).
  headland zone (free):    0 <= y <= H
  crop zone (constrained): y < 0

  Wheel lanes (furrows) are at x = i * d_r for i in 0 .. n_rows-1.
  A wheel may drive in the crop zone (y < 0) only if its x is within
  furrow_half_width_m of a furrow centre.
  Crops grow on the ridges BETWEEN furrows (at x = (i + 0.5) * d_r).

  exit_row, entry_row in MissionParams refer to the furrow occupied by
  the LEFT wheel (smaller x) before / after the headland turn.
  The vehicle's rear-axle x is then exit_row*d_r + T/2 (LEFT wheel in
  furrow exit_row, RIGHT wheel in furrow exit_row + T/d_r).

  For the geometry to be valid, T must equal (2k+1) * d_r for some
  integer k >= 0 so the wheels actually land on furrow centres.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class VehicleParams:
    wheelbase_m: float       # L
    track_width_m: float     # T
    max_steer_deg: float
    max_speed_ms: float
    max_reverse_speed_ms: float

    @property
    def max_steer_rad(self) -> float:
        return math.radians(self.max_steer_deg)

    @property
    def R_min(self) -> float:
        return self.wheelbase_m / math.tan(self.max_steer_rad)


@dataclass
class FieldParams:
    headland_depth_m: float     # H
    row_spacing_m: float        # d_r
    furrow_half_width_m: float  # wheels must satisfy |x_w - row_x| <= this
    n_rows: int


@dataclass
class MissionParams:
    exit_row: int
    entry_row: int


@dataclass
class Pose:
    x: float
    y: float
    theta: float  # radians


@dataclass
class PathPoint:
    x: float
    y: float
    theta: float
    s: float      # arc length from start
    v: float      # signed velocity (+forward, -reverse)


# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------

def load_vehicle(path: str) -> VehicleParams:
    with open(path) as f:
        d = yaml.safe_load(f)
    return VehicleParams(**d)


def load_field(path: str) -> FieldParams:
    with open(path) as f:
        d = yaml.safe_load(f)
    return FieldParams(**d)


def load_mission(path: str) -> MissionParams:
    with open(path) as f:
        d = yaml.safe_load(f)
    return MissionParams(**d)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def mod2pi(a: float) -> float:
    """Normalise angle to [0, 2*pi)."""
    return a % (2 * math.pi)


def angle_diff(a: float, b: float) -> float:
    """Signed shortest angular difference a - b in [-pi, pi]."""
    d = (a - b) % (2 * math.pi)
    if d > math.pi:
        d -= 2 * math.pi
    return d


def wheel_positions(x: float, y: float, theta: float,
                    L: float, T: float) -> Tuple[Tuple[float,float], ...]:
    """
    Return (RL, RR, FL, FR) world coordinates for a bicycle model pose.
    (x, y, theta) is the rear-axle centre.
    """
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    # fwd = (cos_t, sin_t)
    # left = (-sin_t, cos_t)
    rl = (x - T / 2 * sin_t,  y + T / 2 * cos_t)
    rr = (x + T / 2 * sin_t,  y - T / 2 * cos_t)
    fl = (x + L * cos_t - T / 2 * sin_t,  y + L * sin_t + T / 2 * cos_t)
    fr = (x + L * cos_t + T / 2 * sin_t,  y + L * sin_t - T / 2 * cos_t)
    return rl, rr, fl, fr


def sample_arc(cx: float, cy: float, R: float,
               phi_start: float, dphi: float, n: int) -> List[Tuple[float, float, float]]:
    """
    Sample n+1 points along a circular arc.
    phi_start: angle from centre to the starting point.
    dphi: total signed angular sweep (positive = CCW).
    Returns list of (x, y, heading) where heading is tangent direction.
    """
    pts = []
    for i in range(n + 1):
        phi = phi_start + dphi * i / n
        px = cx + R * math.cos(phi)
        py = cy + R * math.sin(phi)
        # tangent: perpendicular to radius, sign depends on direction
        if dphi >= 0:
            heading = phi + math.pi / 2
        else:
            heading = phi - math.pi / 2
        pts.append((px, py, heading))
    return pts


def entry_exit_poses(fp: FieldParams, mp: MissionParams,
                     track_width: float = 0.0) -> Tuple[Pose, Pose]:
    """
    Compute start and goal Pose from mission params.
    exit_row / entry_row are the furrow index of the LEFT wheel.
    Rear-axle x is then exit_row * d_r + T/2 so wheels sit on furrows
    exit_row and exit_row + T/d_r.
    Rear axle is at y=0 (the headland / crop boundary).
    """
    x_start = mp.exit_row * fp.row_spacing_m + track_width / 2.0
    x_goal  = mp.entry_row * fp.row_spacing_m + track_width / 2.0
    start = Pose(x_start, 0.0, math.pi / 2)    # heading into headland (out of crop)
    goal  = Pose(x_goal,  0.0, -math.pi / 2)   # heading into crop zone
    return start, goal


# ---------------------------------------------------------------------------
# Furrow / wheel-lane helpers
# ---------------------------------------------------------------------------

def furrow_centres(fp: FieldParams) -> List[float]:
    """x-coordinates of every furrow (wheel lane)."""
    return [i * fp.row_spacing_m for i in range(fp.n_rows)]


def crop_ridge_centres(fp: FieldParams) -> List[float]:
    """x-coordinates of every crop ridge (forbidden ground between furrows)."""
    return [(i + 0.5) * fp.row_spacing_m for i in range(fp.n_rows - 1)]


def wheel_in_furrow(wx: float, fp: FieldParams) -> bool:
    """True if wheel x-coord lies within any furrow lane."""
    d_r = fp.row_spacing_m
    hw = fp.furrow_half_width_m
    # Nearest furrow index
    i = round(wx / d_r)
    if i < 0 or i >= fp.n_rows:
        return False
    return abs(wx - i * d_r) <= hw


def geometry_compatible(fp: FieldParams, vp: VehicleParams,
                        tol: float = 1e-6) -> Tuple[bool, str]:
    """
    Check that T = (2k+1) * d_r so both wheels can sit on furrow centres
    when the rear axle is offset by T/2 from a furrow.
    """
    ratio = vp.track_width_m / fp.row_spacing_m
    k_float = (ratio - 1.0) / 2.0
    k_int = round(k_float)
    if abs(k_float - k_int) > tol:
        return False, (f"T/d_r = {ratio:.3f} is not of the form (2k+1); "
                       f"wheels cannot align with furrows.")
    if k_int < 0:
        return False, f"T < d_r (k = {k_int})"
    return True, f"OK (k = {k_int}, wheels span {2*k_int+1} furrows)"
