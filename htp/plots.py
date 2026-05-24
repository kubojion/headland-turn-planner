"""
plots.py - All 10 required plots.

Field drawing convention (used by every spatial plot):
  - Headland: light green band, 0 <= y <= H
  - Crop zone: light brown band, y < 0
  - Furrow lanes: vertical light-blue stripes at x = i * d_r
                  with width = 2 * furrow_half_width_m, extended for y < 0
  - Crop ridges: brown vertical lines at x = (i + 0.5) * d_r for y < 0
  - End-of-crop line: solid black at y = 0
  - Headland boundary: dashed green at y = H

Plots:
  01 field_overview          - planned path + vehicle snapshots
  02 wheel_tracks            - 4 wheel trajectories + violations
  03 footprint_panels        - 6 vehicle footprints along path
  04 steering                - geometric steering delta = atan(L * kappa)
  05 yaw                     - heading vs arc length
  06 gear_and_velocity       - separated gear plot + velocity plot
  07 feasibility_map         - MULTI-CLASS map (per-failure-reason colors)
  08 tracking_overlay        - planned vs Stanley vs pure-pursuit XY
  09 tracking_errors         - CTE and heading error over time
  10 simulated_animation.gif - Stanley sim with visible wheels
  10b planned_animation.gif  - ideal planned movement with visible wheels
"""

from __future__ import annotations
import math
import os
from typing import List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch
from matplotlib.animation import FuncAnimation, PillowWriter

from .geometry import (
    PathPoint, VehicleParams, FieldParams,
    wheel_positions, furrow_centres, crop_ridge_centres,
)
from .planner import (
    PlanResult,
    CLASS_OK, CLASS_HEADLAND, CLASS_FURROW, CLASS_BOTH, CLASS_NO_PATH,
    CLASS_LABELS,
)
from .simulate import SimLog


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _angle_wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _geometric_deltas(path: List[PathPoint], L: float) -> List[float]:
    """Geometric steering angle delta = atan(L * kappa) for each path point."""
    n = len(path)
    deltas = [0.0] * n
    for i in range(1, n - 1):
        dtheta = _angle_wrap(path[i + 1].theta - path[i - 1].theta)
        ds = path[i + 1].s - path[i - 1].s
        kappa = dtheta / ds if ds > 1e-6 else 0.0
        d = math.atan(L * kappa)
        deltas[i] = -d if path[i].v < 0 else d
    return deltas


def draw_field_background(ax, fp: FieldParams,
                          x_pad: float = 1.0, y_below: float = 4.0,
                          show_labels: bool = True):
    """
    Draw furrows, crop ridges, end-of-crop line and headland zone.
    Adds labels only once (first call per figure) when show_labels=True.
    """
    x_min = -x_pad
    x_max = (fp.n_rows - 1) * fp.row_spacing_m + x_pad

    # Crop zone (below y=0): brown
    ax.add_patch(Rectangle((x_min, -y_below), x_max - x_min, y_below,
                            facecolor='#d9b380', alpha=0.35, zorder=0))
    # Headland zone (0..H): light green
    ax.add_patch(Rectangle((x_min, 0), x_max - x_min, fp.headland_depth_m,
                            facecolor='#dfeede', alpha=0.6, zorder=0))

    # Crop ridges (forbidden ground between furrows) - drawn ONLY in crop zone
    for cx in crop_ridge_centres(fp):
        ax.add_patch(Rectangle((cx - 0.05, -y_below), 0.10, y_below,
                                facecolor='#2d6a2d', alpha=0.65, zorder=1))
    # Furrows (wheel lanes) - light blue stripes, ONLY in crop zone
    hw = fp.furrow_half_width_m
    first = True
    for fx in furrow_centres(fp):
        lbl = 'Furrow lane' if (first and show_labels) else None
        ax.add_patch(Rectangle((fx - hw, -y_below), 2 * hw, y_below,
                                facecolor='#aacde6', alpha=0.75,
                                edgecolor='#3b6f9c', linewidth=0.6,
                                zorder=2, label=lbl))
        first = False
    # End of crop rows: bold black line at y=0
    ax.axhline(0, color='black', linewidth=2.0, zorder=4,
               label=('End of crop rows (y=0)' if show_labels else None))
    # Headland top
    ax.axhline(fp.headland_depth_m, color='#2e7d32', linewidth=1.5,
               linestyle='--', zorder=4,
               label=('Headland top (y=H)' if show_labels else None))


def vehicle_artists(ax, x: float, y: float, theta: float, delta: float,
                    vp: VehicleParams,
                    body_color: str = 'lightblue',
                    body_edge: str = 'navy',
                    wheel_color: str = 'black',
                    wheel_w: float = 0.20,
                    wheel_l: float = 0.50,
                    alpha: float = 0.9):
    """
    Add vehicle body + 4 wheel rectangles to ax. Front wheels are rotated
    by steering angle delta. Returns the list of created Patch artists.
    """
    L = vp.wheelbase_m
    T = vp.track_width_m
    artists = []

    # Body polygon (rear-axle, front-axle corners)
    rl, rr, fl, fr = wheel_positions(x, y, theta, L, T)
    body = Polygon(np.array([rl, rr, fr, fl]), closed=True,
                   facecolor=body_color, edgecolor=body_edge,
                   linewidth=1.5, alpha=alpha, zorder=6)
    ax.add_patch(body)
    artists.append(body)

    # Wheels: rectangles centered on each wheel hub.
    # Rear wheels aligned with body, front wheels rotated by delta.
    for (wx, wy), heading in [
        (rl, theta), (rr, theta),
        (fl, theta + delta), (fr, theta + delta),
    ]:
        cx = math.cos(heading)
        sx = math.sin(heading)
        # corners (clockwise) in wheel frame: [-l/2,+w/2], [+l/2,+w/2],
        #                                     [+l/2,-w/2], [-l/2,-w/2]
        hl = wheel_l / 2
        hw = wheel_w / 2
        local = np.array([[-hl,  hw], [hl,  hw], [hl, -hw], [-hl, -hw]])
        rot = np.array([[cx, -sx], [sx, cx]])
        world = local @ rot.T + np.array([wx, wy])
        wheel = Polygon(world, closed=True, facecolor=wheel_color,
                        edgecolor='black', linewidth=0.5, zorder=7)
        ax.add_patch(wheel)
        artists.append(wheel)

    return artists


# ---------------------------------------------------------------------------
# Plot 1: Field overview
# ---------------------------------------------------------------------------

def plot_field_overview(result: PlanResult, vp: VehicleParams, fp: FieldParams,
                        out_dir: str):
    fig, ax = plt.subplots(figsize=(11, 8))
    draw_field_background(ax, fp, y_below=vp.wheelbase_m + 1.0)

    path = result.path
    if path:
        xs = [p.x for p in path]
        ys = [p.y for p in path]
        ax.plot(xs, ys, '-', color='#1565c0', linewidth=2.0,
                label=f'Planned path ({result.method})', zorder=5)
        deltas = _geometric_deltas(path, vp.wheelbase_m)
        # Vehicle snapshots every ~3 m of arc length
        snap_step = max(1, int(3.0 / 0.05))
        for i in range(0, len(path), snap_step):
            vehicle_artists(ax, path[i].x, path[i].y, path[i].theta,
                            deltas[i], vp, body_color='none', body_edge='navy',
                            wheel_color='#444', alpha=0.5)
        ax.plot(path[0].x, path[0].y, 'go', markersize=12,
                label='Start', zorder=10)
        ax.plot(path[-1].x, path[-1].y, 'rs', markersize=12,
                label='Goal', zorder=10)

    ax.set_xlabel('x (m) - cross-row')
    ax.set_ylabel('y (m) - along-row')
    ax.set_title(f'Field overview - {result.method} - feasible={result.feasible}')
    ax.set_aspect('equal')
    ax.set_xlim(-1, (fp.n_rows - 1) * fp.row_spacing_m + 1)
    ax.set_ylim(-(vp.wheelbase_m + 1.0), fp.headland_depth_m + 1)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    _ensure_dir(out_dir)
    fig.savefig(os.path.join(out_dir, '01_field_overview.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 1: field overview")


# ---------------------------------------------------------------------------
# Plot 2: Wheel track sweep
# ---------------------------------------------------------------------------

def plot_wheel_tracks(result: PlanResult, vp: VehicleParams, fp: FieldParams,
                      out_dir: str):
    fig, ax = plt.subplots(figsize=(11, 8))
    draw_field_background(ax, fp, y_below=vp.wheelbase_m + 1.0)

    path = result.path
    L, T = vp.wheelbase_m, vp.track_width_m
    if path:
        tracks = {k: ([], []) for k in ('RL', 'RR', 'FL', 'FR')}
        viol_xs, viol_ys = [], []
        viol_set = set(result.headland_violations) | set(result.furrow_violations)
        for i, pt in enumerate(path):
            rl, rr, fl, fr = wheel_positions(pt.x, pt.y, pt.theta, L, T)
            for name, w in zip(('RL', 'RR', 'FL', 'FR'), (rl, rr, fl, fr)):
                tracks[name][0].append(w[0])
                tracks[name][1].append(w[1])
            if i in viol_set:
                viol_xs.append(pt.x); viol_ys.append(pt.y)
        colors = {'RL': '#0d47a1', 'RR': '#1976d2',
                  'FL': '#6a1b9a', 'FR': '#ad1457'}
        for name, (xs, ys) in tracks.items():
            ax.plot(xs, ys, '-', color=colors[name], linewidth=1.2,
                    alpha=0.9, label=f'{name} wheel')
        if viol_xs:
            ax.scatter(viol_xs, viol_ys, c='red', s=45, zorder=10,
                       label=f'Violations ({len(viol_set)})')

    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Wheel track sweep - all 4 wheels - violations marked')
    ax.set_aspect('equal')
    ax.set_xlim(-1, (fp.n_rows - 1) * fp.row_spacing_m + 1)
    ax.set_ylim(-(vp.wheelbase_m + 1.0), fp.headland_depth_m + 1)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.savefig(os.path.join(out_dir, '02_wheel_tracks.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 2: wheel tracks")


# ---------------------------------------------------------------------------
# Plot 3: Vehicle footprint panels
# ---------------------------------------------------------------------------

def plot_footprint_panels(result: PlanResult, vp: VehicleParams,
                           fp: FieldParams, out_dir: str):
    path = result.path
    if not path:
        return
    n_panels = 6
    idxs = [int(i * (len(path) - 1) / (n_panels - 1)) for i in range(n_panels)]
    deltas = _geometric_deltas(path, vp.wheelbase_m)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for k, idx in enumerate(idxs):
        ax = axes[k]
        draw_field_background(ax, fp, y_below=vp.wheelbase_m + 1.0,
                              show_labels=False)
        ax.plot([p.x for p in path], [p.y for p in path],
                '-', color='#1565c0', linewidth=1.0, alpha=0.5)
        pt = path[idx]
        vehicle_artists(ax, pt.x, pt.y, pt.theta, deltas[idx], vp,
                        body_color='lightblue', body_edge='navy',
                        wheel_color='black', alpha=0.85)
        ax.plot(pt.x, pt.y, 'r+', markersize=14, markeredgewidth=2,
                zorder=11)
        gear = 'FWD' if pt.v >= 0 else 'REV'
        ax.set_title(f's={pt.s:.1f}m  {gear}  yaw={math.degrees(pt.theta):.0f}°',
                     fontsize=10)
        ax.set_aspect('equal')
        ax.set_xlim(pt.x - 5, pt.x + 5)
        ax.set_ylim(min(-vp.wheelbase_m - 1, pt.y - 5),
                    max(pt.y + 5, fp.headland_depth_m + 0.5))
        ax.grid(True, alpha=0.3)
    fig.suptitle('Vehicle footprint panels (6 path positions)', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '03_footprint_panels.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 3: footprint panels")


# ---------------------------------------------------------------------------
# Plot 4: Steering = atan(L * kappa)
# ---------------------------------------------------------------------------

def plot_steering(result: PlanResult, vp: VehicleParams, out_dir: str):
    path = result.path
    if not path or len(path) < 3:
        return
    s_vals = [p.s for p in path]
    delta_vals = _geometric_deltas(path, vp.wheelbase_m)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(s_vals, np.degrees(delta_vals), '-', color='#1565c0', linewidth=1.5,
            label='delta = atan(L * kappa)')
    ax.axhline(vp.max_steer_deg, color='red', linestyle='--', alpha=0.7,
               label=f'±{vp.max_steer_deg:.0f}° steer limit')
    ax.axhline(-vp.max_steer_deg, color='red', linestyle='--', alpha=0.7)
    ax.axhline(0, color='k', linewidth=0.5)
    ax.set_xlabel('Arc length s (m)')
    ax.set_ylabel('Geometric steering delta (deg)')
    ax.set_title('Geometric steering angle vs arc length')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '04_steering.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 4: steering")


# ---------------------------------------------------------------------------
# Plot 5: Yaw vs arc length
# ---------------------------------------------------------------------------

def plot_yaw(result: PlanResult, out_dir: str):
    path = result.path
    if not path:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot([p.s for p in path], [math.degrees(p.theta) for p in path],
            '-', color='#c62828', linewidth=1.5)
    ax.set_xlabel('Arc length s (m)')
    ax.set_ylabel('Heading theta (deg)')
    ax.set_title('Yaw vs arc length')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '05_yaw.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 5: yaw")


# ---------------------------------------------------------------------------
# Plot 6: Gear + |velocity| as two separate subplots
# ---------------------------------------------------------------------------

def plot_gear_and_velocity(result: PlanResult, vp: VehicleParams,
                            stanley_log: Optional[SimLog],
                            out_dir: str):
    path = result.path
    if not path:
        return

    s_vals = [p.s for p in path]
    gears = [1 if p.v >= 0 else -1 for p in path]
    speeds = [abs(p.v) for p in path]  # nominal (gear flag), not commanded

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.step(s_vals, gears, where='post', color='#37474f', linewidth=1.5)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_yticks([-1, 1])
    ax1.set_yticklabels(['REV', 'FWD'])
    ax1.set_ylabel('Gear')
    ax1.set_title('Gear (top) and |commanded velocity| (bottom) vs arc length')
    ax1.grid(True, alpha=0.3)

    # Commanded velocity from simulator profile if available
    if stanley_log and stanley_log.v:
        # Map sim timestamps to arc length via cumulative distance
        sx, sy = stanley_log.x, stanley_log.y
        s_sim = [0.0]
        for i in range(1, len(sx)):
            s_sim.append(s_sim[-1] + math.hypot(sx[i] - sx[i-1], sy[i] - sy[i-1]))
        ax2.plot(s_sim, [abs(v) for v in stanley_log.v], '-',
                 color='#0288d1', linewidth=1.2, label='Stanley |v_cmd|')
    # Show planner nominal |v| as dashed reference
    v_max_fwd = vp.max_speed_ms
    v_max_rev = vp.max_reverse_speed_ms
    ref = [v_max_fwd if g == 1 else v_max_rev for g in gears]
    ax2.plot(s_vals, ref, '--', color='#888', linewidth=1.0,
             label='Nominal |v_max| per gear')
    ax2.set_xlabel('Arc length s (m)')
    ax2.set_ylabel('|v| (m/s)')
    ax2.set_ylim(0, max(v_max_fwd, v_max_rev) * 1.1)
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '06_gear_and_velocity.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 6: gear + velocity (separated)")


# ---------------------------------------------------------------------------
# Plot 7: Multi-class feasibility map
# ---------------------------------------------------------------------------

def plot_feasibility_map(h_values: List[float], dr_values: List[float],
                          grid: List[List[int]], out_dir: str):
    arr = np.array(grid, dtype=int)

    class_colors = {
        CLASS_OK:        '#2ca02c',   # green
        CLASS_HEADLAND:  '#ff7f0e',   # orange
        CLASS_FURROW:    '#d62728',   # red
        CLASS_BOTH:      '#7f1f1f',   # dark red
        CLASS_NO_PATH:   '#444444',   # grey
    }
    values_present = sorted(set(arr.flatten().tolist()))
    cmap = ListedColormap([class_colors[v] for v in values_present])
    # Map raw values to indices [0..N-1]
    val_to_idx = {v: i for i, v in enumerate(values_present)}
    idx_arr = np.vectorize(val_to_idx.get)(arr)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(idx_arr, origin='lower', aspect='auto',
              extent=[dr_values[0], dr_values[-1],
                      h_values[0], h_values[-1]],
              cmap=cmap, interpolation='nearest')
    ax.set_xlabel('Row spacing d_r (m)')
    ax.set_ylabel('Headland depth H (m)')
    ax.set_title('Feasibility map - per-failure-reason classification')
    handles = [mpatches.Patch(color=class_colors[v], label=CLASS_LABELS[v])
               for v in values_present]
    ax.legend(handles=handles, loc='lower right', fontsize=9,
              framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '07_feasibility_map.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 7: multi-class feasibility map")


# ---------------------------------------------------------------------------
# Plot 8: Tracking overlay
# ---------------------------------------------------------------------------

def plot_tracking_overlay(result: PlanResult, stanley_log: SimLog,
                           pp_log: Optional[SimLog],
                           vp: VehicleParams, fp: FieldParams,
                           out_dir: str):
    fig, ax = plt.subplots(figsize=(11, 8))
    draw_field_background(ax, fp, y_below=vp.wheelbase_m + 1.0)
    path = result.path
    if path:
        ax.plot([p.x for p in path], [p.y for p in path],
                'k-', linewidth=2.5, label='Planned', zorder=5)
    if stanley_log and stanley_log.x:
        ax.plot(stanley_log.x, stanley_log.y, '--',
                color='#1565c0', linewidth=1.6,
                label=f'Stanley (term_ok={stanley_log.terminated_ok})', zorder=6)
    if pp_log and pp_log.x:
        ax.plot(pp_log.x, pp_log.y, ':', color='#c62828', linewidth=1.6,
                label=f'Pure pursuit (term_ok={pp_log.terminated_ok})', zorder=6)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Tracking overlay: planned vs simulated')
    ax.set_aspect('equal')
    ax.set_xlim(-1, (fp.n_rows - 1) * fp.row_spacing_m + 1)
    ax.set_ylim(-(vp.wheelbase_m + 1.0), fp.headland_depth_m + 1)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '08_tracking_overlay.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 8: tracking overlay")


# ---------------------------------------------------------------------------
# Plot 9: Tracking errors (CTE + heading error)
# ---------------------------------------------------------------------------

def plot_tracking_errors(stanley_log: SimLog, pp_log: Optional[SimLog],
                          out_dir: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    if stanley_log and stanley_log.t:
        ax1.plot(stanley_log.t, stanley_log.cte, '-', color='#1565c0',
                 linewidth=1.4, label='Stanley')
        ax2.plot(stanley_log.t,
                 [math.degrees(h) for h in stanley_log.heading_err],
                 '-', color='#1565c0', linewidth=1.4, label='Stanley')
    if pp_log and pp_log.t:
        ax1.plot(pp_log.t, pp_log.cte, '--', color='#c62828',
                 linewidth=1.4, label='Pure pursuit')
        ax2.plot(pp_log.t,
                 [math.degrees(h) for h in pp_log.heading_err],
                 '--', color='#c62828', linewidth=1.4, label='Pure pursuit')
    ax1.axhline(0, color='k', linewidth=0.5)
    ax1.set_ylabel('Cross-track error (m)')
    ax1.set_title('Tracking errors: CTE (top) and heading error (bottom)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.axhline(0, color='k', linewidth=0.5)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Heading error (deg)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '09_tracking_errors.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved plot 9: tracking errors")


# ---------------------------------------------------------------------------
# Plot 10a: Simulated animation (Stanley)
# Plot 10b: Planned ideal animation
# ---------------------------------------------------------------------------

def _animate(fig, ax, frames_states, vp: VehicleParams,
              info_fn, out_path: str, fps: int = 20):
    """
    Generic animation builder. frames_states is a list of dicts with keys
    x, y, theta, delta (rad), t (s), v (m/s), label (str optional).
    info_fn(state) -> text shown top-left.
    Rebuilds the vehicle artists each frame for simplicity (steering rotates).
    """
    trail_line, = ax.plot([], [], '-', color='#c62828', linewidth=1.5,
                          label='Trail', zorder=5)
    text_artist = ax.text(0.02, 0.97, '', transform=ax.transAxes,
                          fontsize=10, va='top', ha='left',
                          bbox=dict(boxstyle='round', facecolor='white',
                                     edgecolor='gray', alpha=0.9))
    xs_trail, ys_trail = [], []
    current_artists = {'list': []}

    def init():
        trail_line.set_data([], [])
        text_artist.set_text('')
        return [trail_line, text_artist]

    def step(frame):
        # Remove previous vehicle artists
        for a in current_artists['list']:
            a.remove()
        current_artists['list'].clear()
        s = frames_states[frame]
        artists = vehicle_artists(ax, s['x'], s['y'], s['theta'], s['delta'],
                                  vp, body_color='lightblue',
                                  body_edge='navy', wheel_color='black',
                                  alpha=0.9)
        current_artists['list'].extend(artists)
        xs_trail.append(s['x']); ys_trail.append(s['y'])
        trail_line.set_data(xs_trail, ys_trail)
        text_artist.set_text(info_fn(s))
        return [trail_line, text_artist] + artists

    ani = FuncAnimation(fig, step, frames=len(frames_states),
                        init_func=init, blit=False, interval=1000 // fps)
    writer = PillowWriter(fps=fps)
    ani.save(out_path, writer=writer)
    plt.close(fig)


def plot_simulated_animation(result: PlanResult, stanley_log: SimLog,
                              vp: VehicleParams, fp: FieldParams,
                              out_dir: str, target_frames: int = 120):
    if not stanley_log or not stanley_log.x:
        print("Skipped plot 10a: empty Stanley log")
        return
    fig, ax = plt.subplots(figsize=(11, 8))
    draw_field_background(ax, fp, y_below=vp.wheelbase_m + 1.0)
    if result.path:
        ax.plot([p.x for p in result.path], [p.y for p in result.path],
                'k-', linewidth=1.5, alpha=0.5, label='Planned', zorder=4)
    ax.set_xlim(-1, (fp.n_rows - 1) * fp.row_spacing_m + 1)
    ax.set_ylim(-(vp.wheelbase_m + 1.0), fp.headland_depth_m + 1)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title('Simulated trajectory (Stanley) - wheels visible')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    n = len(stanley_log.x)
    stride = max(1, n // target_frames)
    frames = []
    for i in range(0, n, stride):
        frames.append({
            'x': stanley_log.x[i], 'y': stanley_log.y[i],
            'theta': stanley_log.theta[i], 'delta': stanley_log.delta[i],
            't': stanley_log.t[i], 'v': stanley_log.v[i],
        })

    def info(s):
        gear = 'FWD' if s['v'] >= 0 else 'REV'
        return (f"t = {s['t']:.2f} s\n"
                f"{gear}  |v| = {abs(s['v']):.2f} m/s\n"
                f"delta = {math.degrees(s['delta']):+.1f} deg\n"
                f"yaw = {math.degrees(s['theta']):+.1f} deg")

    out_path = os.path.join(out_dir, '10a_simulated_animation.gif')
    _animate(fig, ax, frames, vp, info, out_path, fps=20)
    print("Saved plot 10a: simulated animation")


def plot_planned_animation(result: PlanResult, vp: VehicleParams,
                            fp: FieldParams, out_dir: str,
                            target_frames: int = 120):
    if not result.path:
        print("Skipped plot 10b: empty plan")
        return
    fig, ax = plt.subplots(figsize=(11, 8))
    draw_field_background(ax, fp, y_below=vp.wheelbase_m + 1.0)
    ax.plot([p.x for p in result.path], [p.y for p in result.path],
            'k-', linewidth=1.5, alpha=0.5, label='Planned', zorder=4)
    ax.set_xlim(-1, (fp.n_rows - 1) * fp.row_spacing_m + 1)
    ax.set_ylim(-(vp.wheelbase_m + 1.0), fp.headland_depth_m + 1)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title('Ideal planned movement - wheels visible')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    path = result.path
    L = vp.wheelbase_m
    n = len(path)
    stride = max(1, n // target_frames)

    # Geometric steering at each point
    deltas = _geometric_deltas(path, L)
    frames = []
    for i in range(0, n, stride):
        frames.append({
            'x': path[i].x, 'y': path[i].y, 'theta': path[i].theta,
            'delta': deltas[i], 't': path[i].s, 'v': path[i].v,
        })

    def info(s):
        gear = 'FWD' if s['v'] >= 0 else 'REV'
        return (f"s = {s['t']:.2f} m\n"
                f"{gear}\n"
                f"delta = {math.degrees(s['delta']):+.1f} deg\n"
                f"yaw = {math.degrees(s['theta']):+.1f} deg")

    out_path = os.path.join(out_dir, '10b_planned_animation.gif')
    _animate(fig, ax, frames, vp, info, out_path, fps=20)
    print("Saved plot 10b: planned animation")


# ---------------------------------------------------------------------------
# Convenience: save all plots
# ---------------------------------------------------------------------------

def save_all(result: PlanResult, stanley_log: SimLog, pp_log: Optional[SimLog],
             vp: VehicleParams, fp: FieldParams,
             h_values: List[float], dr_values: List[float],
             grid: List[List[int]],
             out_dir: str = 'output'):
    _ensure_dir(out_dir)
    plot_field_overview(result, vp, fp, out_dir)
    plot_wheel_tracks(result, vp, fp, out_dir)
    plot_footprint_panels(result, vp, fp, out_dir)
    plot_steering(result, vp, out_dir)
    plot_yaw(result, out_dir)
    plot_gear_and_velocity(result, vp, stanley_log, out_dir)
    plot_feasibility_map(h_values, dr_values, grid, out_dir)
    plot_tracking_overlay(result, stanley_log, pp_log, vp, fp, out_dir)
    plot_tracking_errors(stanley_log, pp_log, out_dir)
    # Use PP log for animation when available (PP tracks better than Stanley
    # on mixed forward/reverse Reeds-Shepp paths).
    anim_log = pp_log if (pp_log and pp_log.x) else stanley_log
    plot_simulated_animation(result, anim_log, vp, fp, out_dir)
    plot_planned_animation(result, vp, fp, out_dir)
