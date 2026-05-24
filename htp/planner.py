"""
planner.py - Top-level planner: Dubins -> Reeds-Shepp with lift optimisation.

For each lift distance in lift_values:
  1. Try Dubins (forward only).
  2. Try Reeds-Shepp (forward + reverse).
  3. For every candidate, build the full path (exit straight + turn + entry
     straight) and run the FULL per-wheel constraint check.
  4. Accept a candidate only if check_path reports zero headland and furrow
     violations.

If any Dubins candidate is feasible, return the lowest-cost Dubins path.
Otherwise, return the lowest-cost Reeds-Shepp path. This makes the planner
prefer a forward-only manoeuvre when the headland is large enough, and use
reverse only as the tight-headland fallback.

Within each method, prefer the candidate with the smallest cost:
  cost = 10 * max_wheel_y + 1 * path_length + 3 * gear_changes

This ensures the planner chooses the manoeuvre that requires the least
headland depth within the selected method, not just the shortest arc-length.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import math

from .geometry import (PathPoint, VehicleParams, FieldParams, MissionParams,
                       entry_exit_poses, Pose, wheel_positions)
from .dubins import plan_dubins
from .reeds_shepp import plan_reeds_shepp
from .constraints import check_path


@dataclass
class PlanResult:
    path: List[PathPoint]
    method: str                  # 'dubins', 'reeds_shepp', or 'none'
    feasible: bool
    headland_violations: List[int]
    furrow_violations: List[int]
    start: Pose
    goal: Pose


def _straight_segment(x0: float, y0: float, theta: float, length: float,
                      gear: int, step: float, s_offset: float) -> List[PathPoint]:
    """Build a straight in-row segment. gear +1 = forward, -1 = reverse."""
    n = max(1, int(round(length / step)))
    pts: List[PathPoint] = []
    for i in range(n + 1):
        d = length * i / n
        px = x0 + gear * d * math.cos(theta)
        py = y0 + gear * d * math.sin(theta)
        pts.append(PathPoint(px, py, theta, s_offset + d, float(gear)))
    return pts


def _build_full_path(real_start: Pose, real_goal: Pose, turn_path: List[PathPoint],
                     lift: float, step: float) -> List[PathPoint]:
    """Combine exit straight + turn + entry straight into one arc-length sequence."""
    exit_seg = _straight_segment(real_start.x, real_start.y, real_start.theta,
                                 lift, gear=+1, step=step, s_offset=0.0)
    s0 = exit_seg[-1].s
    # Turn (skip duplicate boundary point at i=0)
    turn_off = [PathPoint(p.x, p.y, p.theta, s0 + p.s, p.v)
                for i, p in enumerate(turn_path) if i > 0]
    s1 = turn_off[-1].s if turn_off else s0
    # Entry straight: from (goal.x, lift) down to (goal.x, 0) heading -pi/2
    entry_seg = _straight_segment(real_goal.x, real_goal.y + lift,
                                  real_goal.theta, lift, gear=+1, step=step,
                                  s_offset=s1)[1:]
    return exit_seg + turn_off + entry_seg


def _score_path(path: List[PathPoint], vp: VehicleParams) -> float:
    """Lower is better. Weights: min headland usage > path length > gear changes."""
    max_wy = 0.0
    gear_changes = 0
    for i, pt in enumerate(path):
        for _, wy in wheel_positions(pt.x, pt.y, pt.theta,
                                     vp.wheelbase_m, vp.track_width_m):
            if wy > max_wy:
                max_wy = wy
        if i > 0 and (path[i].v >= 0) != (path[i-1].v >= 0):
            gear_changes += 1
    total_len = path[-1].s if path else 0.0
    return 10.0 * max_wy + 1.0 * total_len + 3.0 * gear_changes


# Lift distances to try (m). Smaller values can yield more compact manoeuvres.
_LIFT_VALUES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]


def plan(vp: VehicleParams, fp: FieldParams, mp: MissionParams,
         step: float = 0.05) -> PlanResult:
    """
    Plan a headland turn from exit_row to entry_row.

    Tries multiple lift distances and both Dubins (preferred) and Reeds-Shepp
    path types. Validates each candidate with a FULL per-wheel constraint check.
    Returns the best feasible Dubins path when one exists; otherwise returns
    the best feasible Reeds-Shepp path (see _score_path).
    """
    real_start, real_goal = entry_exit_poses(fp, mp, track_width=vp.track_width_m)
    R = vp.R_min

    best_by_method = {'dubins': None, 'reeds_shepp': None}
    best_score = {'dubins': float('inf'), 'reeds_shepp': float('inf')}
    last_failed: Optional[PlanResult] = None  # diagnostics when nothing feasible
    last_failed_count = float('inf')

    for lift in _LIFT_VALUES:
        lift_start = Pose(real_start.x, real_start.y + lift, real_start.theta)
        lift_goal  = Pose(real_goal.x,  real_goal.y  + lift, real_goal.theta)

        dubins_path = plan_dubins(
            lift_start.x, lift_start.y, lift_start.theta,
            lift_goal.x,  lift_goal.y,  lift_goal.theta, R, step)
        rs_path = plan_reeds_shepp(
            lift_start.x, lift_start.y, lift_start.theta,
            lift_goal.x,  lift_goal.y,  lift_goal.theta, R, step)

        for method_name, turn_path in (
            ('dubins', dubins_path), ('reeds_shepp', rs_path)
        ):
            if turn_path is None:
                continue
            path = _build_full_path(real_start, real_goal, turn_path, lift, step)
            v    = check_path(path, vp, fp)
            ok   = (not v['headland']) and (not v['furrow'])

            if ok:
                sc = _score_path(path, vp)
                if sc < best_score[method_name]:
                    best_score[method_name] = sc
                    best_by_method[method_name] = PlanResult(
                        path, method_name, True, [], [], real_start, real_goal)
            else:
                failed_count = len(v['headland']) + len(v['furrow'])
                if failed_count < last_failed_count:
                    last_failed_count = failed_count
                    last_failed = PlanResult(path, method_name, False,
                                             v['headland'], v['furrow'],
                                             real_start, real_goal)

    if best_by_method['dubins'] is not None:
        return best_by_method['dubins']
    if best_by_method['reeds_shepp'] is not None:
        return best_by_method['reeds_shepp']
    if last_failed is not None:
        return last_failed
    return PlanResult([], 'none', False, [], [], real_start, real_goal)


# ---------------------------------------------------------------------------
# Class codes for the feasibility map
# ---------------------------------------------------------------------------
CLASS_OK       = 0
CLASS_HEADLAND = 1
CLASS_FURROW   = 2
CLASS_BOTH     = 3
CLASS_NO_PATH  = 4
CLASS_LABELS = {
    CLASS_OK:       'feasible',
    CLASS_HEADLAND: 'headland violation',
    CLASS_FURROW:   'furrow violation',
    CLASS_BOTH:     'both violations',
    CLASS_NO_PATH:  'no path found',
}


def feasibility_map(vp: VehicleParams, fp_base: FieldParams,
                    h_values: List[float], dr_values: List[float],
                    step: float = 0.1
                    ) -> Tuple[List[float], List[float], List[List[int]]]:
    """
    Grid search: for each (headland_depth, row_spacing) pair, classify the
    result. Mission is a one-furrow lateral shift in every cell.
    """
    import copy
    grid = []
    mp = MissionParams(exit_row=0, entry_row=1)
    for h in h_values:
        row = []
        for dr in dr_values:
            fp = copy.copy(fp_base)
            fp.headland_depth_m = h
            fp.row_spacing_m = dr
            result = plan(vp, fp, mp, step)
            if not result.path:
                row.append(CLASS_NO_PATH)
                continue
            h_viol = bool(result.headland_violations)
            f_viol = bool(result.furrow_violations)
            if h_viol and f_viol:
                row.append(CLASS_BOTH)
            elif h_viol:
                row.append(CLASS_HEADLAND)
            elif f_viol:
                row.append(CLASS_FURROW)
            else:
                row.append(CLASS_OK)
        grid.append(row)
    return h_values, dr_values, grid
