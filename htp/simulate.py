"""simulate.py - bicycle sim with Stanley and Pure Pursuit controllers.

Handles multi-segment Reeds-Shepp paths by simulating each gear segment
separately. Termination requires BOTH position and yaw to match the goal.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Tuple
from .geometry import PathPoint, VehicleParams


def _angle_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _split_segments(path):
    if not path:
        return []
    segs = []
    cur = [path[0]]
    for p in path[1:]:
        if (p.v >= 0) != (cur[-1].v >= 0):
            segs.append(cur)
            cur = [p]
        else:
            cur.append(p)
    segs.append(cur)
    return segs


def _nearest_in_segment(rx, ry, seg, start_idx=0, window=120):
    end_idx = min(start_idx + window, len(seg))
    best_idx = start_idx
    best_d = float("inf")
    for i in range(start_idx, end_idx):
        d = math.hypot(rx - seg[i].x, ry - seg[i].y)
        if d < best_d:
            best_d = d
            best_idx = i
    return best_idx


def _ramped_speed(s_in_seg, seg_len, v_max, accel_dist):
    ramp = min(s_in_seg/(accel_dist+1e-6), (seg_len-s_in_seg)/(accel_dist+1e-6), 1.0)
    return max(0.1, ramp * v_max)


class StanleyController:
    def __init__(self, k=2.0, eps=1e-3):
        self.k = k
        self.eps = eps
        self._prev_delta = 0.0

    def reset(self):
        self._prev_delta = 0.0

    def compute(self, x, y, theta, v, seg, vp, hint_idx=0):
        if abs(v) < self.eps:
            return self._prev_delta
        L = vp.wheelbase_m
        max_delta = vp.max_steer_rad
        forward = v > 0
        if forward:
            ref_x = x + L*math.cos(theta)
            ref_y = y + L*math.sin(theta)
        else:
            ref_x = x
            ref_y = y
        ref_idx = _nearest_in_segment(ref_x, ref_y, seg, hint_idx, 120)
        pt = seg[ref_idx]
        if forward:
            theta_e = _angle_wrap(pt.theta - theta)
        else:
            theta_e = _angle_wrap(pt.theta - theta - math.pi)
        dx = ref_x - pt.x
        dy = ref_y - pt.y
        # signed CTE: positive when vehicle is to the right of path
        e = dx*math.sin(pt.theta) - dy*math.cos(pt.theta)
        delta = theta_e + math.atan2(self.k*e, abs(v)+self.eps)
        if not forward:
            delta = -delta
        delta = max(-max_delta, min(max_delta, delta))
        self._prev_delta = delta
        return delta


class PurePursuitController:
    def __init__(self, L_d=2.0):
        self.L_d = L_d

    def reset(self):
        pass

    def compute(self, x, y, theta, v, seg, vp, hint_idx=0):
        L = vp.wheelbase_m
        max_delta = vp.max_steer_rad
        idx = _nearest_in_segment(x, y, seg, hint_idx, 120)
        s0 = seg[idx].s
        lookahead_pt = seg[-1]
        for i in range(idx, len(seg)):
            if seg[i].s - s0 >= self.L_d:
                lookahead_pt = seg[i]
                break
        dx = lookahead_pt.x - x
        dy = lookahead_pt.y - y
        if v >= 0:
            alpha = _angle_wrap(math.atan2(dy, dx) - theta)
        else:
            alpha = _angle_wrap(math.atan2(dy, dx) - theta - math.pi)
        delta = math.atan2(2*L*math.sin(alpha), self.L_d)
        if v < 0:
            delta = -delta
        return max(-max_delta, min(max_delta, delta))


@dataclass
class SimState:
    x: float
    y: float
    theta: float
    v: float


@dataclass
class SimLog:
    t: List[float] = field(default_factory=list)
    x: List[float] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    theta: List[float] = field(default_factory=list)
    v: List[float] = field(default_factory=list)
    delta: List[float] = field(default_factory=list)
    cte: List[float] = field(default_factory=list)
    heading_err: List[float] = field(default_factory=list)
    terminated_ok: bool = False


def _cte_in_seg(x, y, theta, seg, idx):
    pt = seg[idx]
    dx = x - pt.x
    dy = y - pt.y
    cte = -dx*math.sin(pt.theta) + dy*math.cos(pt.theta)
    herr = _angle_wrap(theta - pt.theta)
    return cte, herr


def run_simulation(path, vp, controller, dt=0.05,
                   max_dist_from_path=3.0, pos_tol=0.3, yaw_tol_deg=5.0):
    if not path:
        return SimLog()
    segments = _split_segments(path)
    yaw_tol = math.radians(yaw_tol_deg)
    state = SimState(path[0].x, path[0].y, path[0].theta, 0.0)
    log = SimLog()
    t = 0.0
    for s_idx, seg in enumerate(segments):
        is_last = (s_idx == len(segments) - 1)
        forward = seg[0].v >= 0
        v_max = vp.max_speed_ms if forward else vp.max_reverse_speed_ms
        seg_len = seg[-1].s - seg[0].s
        accel_dist = max(seg_len * 0.2, 0.4)
        controller.reset()
        path_idx = 0
        seg_end = seg[-1]
        max_steps = int(seg_len / 0.05 * 4 / dt) + 500
        for step in range(max_steps):
            idx = _nearest_in_segment(state.x, state.y, seg, path_idx, 120)
            path_idx = max(path_idx, idx)
            s_in_seg = seg[path_idx].s - seg[0].s
            v_mag = _ramped_speed(s_in_seg, seg_len, v_max, accel_dist)
            state.v = v_mag if forward else -v_mag
            pre_step_dist_to_end = math.hypot(state.x - seg_end.x,
                                              state.y - seg_end.y)
            if pre_step_dist_to_end < 1.0:
                state.v = math.copysign(
                    max(0.15, pre_step_dist_to_end * v_max * 0.8), state.v)
            delta = controller.compute(state.x, state.y, state.theta, state.v,
                                       seg, vp, hint_idx=path_idx)
            state.x += dt*state.v*math.cos(state.theta)
            state.y += dt*state.v*math.sin(state.theta)
            state.theta += dt*state.v*math.tan(delta)/vp.wheelbase_m
            state.theta = _angle_wrap(state.theta)
            cte, herr = _cte_in_seg(state.x, state.y, state.theta, seg, path_idx)
            log.t.append(t); log.x.append(state.x); log.y.append(state.y)
            log.theta.append(state.theta); log.v.append(state.v); log.delta.append(delta)
            log.cte.append(cte); log.heading_err.append(herr)
            t += dt
            dist_to_end = math.hypot(state.x - seg_end.x, state.y - seg_end.y)
            yaw_err = abs(_angle_wrap(state.theta - seg_end.theta))
            if is_last:
                if dist_to_end < pos_tol and yaw_err < yaw_tol and step > 10:
                    log.terminated_ok = True
                    return log
            else:
                if dist_to_end < 0.3 and step > 10:
                    break
                if path_idx >= len(seg) - 3 and dist_to_end < 1.0:
                    break
            if abs(cte) > max_dist_from_path:
                return log
    return log
