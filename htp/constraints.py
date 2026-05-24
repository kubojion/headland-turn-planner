"""
constraints.py - Per-wheel headland and furrow constraint checking.

Failure classes used everywhere:
    'ok'        : no violation
    'headland'  : a wheel is above headland_depth_m (outside the field)
    'furrow'    : a wheel is in the crop zone but not inside any furrow
    'both'      : both failures occur at the same path sample
"""

from __future__ import annotations
from typing import List, Tuple, Dict

from .geometry import (
    PathPoint, VehicleParams, FieldParams,
    wheel_positions, wheel_in_furrow,
)


def point_violations(pt: PathPoint, vp: VehicleParams,
                     fp: FieldParams) -> Tuple[bool, bool]:
    """Return (headland_violation, furrow_violation) for one path sample."""
    L = vp.wheelbase_m
    T = vp.track_width_m
    H = fp.headland_depth_m
    headland_violation = False
    furrow_violation = False
    wheels = wheel_positions(pt.x, pt.y, pt.theta, L, T)
    for (wx, wy) in wheels:
        if wy > H:
            headland_violation = True
        if wy <= 0.0 and not wheel_in_furrow(wx, fp):
            furrow_violation = True
    return headland_violation, furrow_violation


def classify_point(pt: PathPoint, vp: VehicleParams, fp: FieldParams) -> str:
    """Return the dominant failure class for a single path point, or 'ok'."""
    headland_violation, furrow_violation = point_violations(pt, vp, fp)
    if headland_violation and furrow_violation:
        return 'both'
    if headland_violation:
        return 'headland'
    if furrow_violation:
        return 'furrow'
    return 'ok'


def check_path(path: List[PathPoint],
               vp: VehicleParams,
               fp: FieldParams) -> Dict[str, List[int]]:
    """
    Run per-wheel check on every path point.

    Returns dict: {'headland': [idx, ...], 'furrow': [idx, ...]}.
    A sample may appear in both lists if both failures occur there.
    """
    out = {'headland': [], 'furrow': []}
    for i, pt in enumerate(path):
        headland_violation, furrow_violation = point_violations(pt, vp, fp)
        if headland_violation:
            out['headland'].append(i)
        if furrow_violation:
            out['furrow'].append(i)
    return out


def check_all(path: List[PathPoint],
              vp: VehicleParams,
              fp: FieldParams) -> Tuple[bool, List[int], List[int]]:
    """Compatibility wrapper: (ok, headland_violations, furrow_violations)."""
    d = check_path(path, vp, fp)
    ok = (not d['headland']) and (not d['furrow'])
    return ok, d['headland'], d['furrow']
