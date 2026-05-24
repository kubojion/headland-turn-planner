"""
run.py - Entry point. Loads config, plans, simulates, saves all plots.
"""

import os
import sys
import math

# Allow running from project root
sys.path.insert(0, os.path.dirname(__file__))

from htp.geometry import (
    load_vehicle, load_field, load_mission,
    angle_diff, geometry_compatible, wheel_positions,
)
from htp.planner import plan, feasibility_map
from htp.simulate import StanleyController, PurePursuitController, run_simulation
from htp.plots import save_all

import numpy as np


def _max_wheel_y(path, vp):
    if not path:
        return 0.0
    return max(
        wy
        for p in path
        for _, wy in wheel_positions(
            p.x, p.y, p.theta, vp.wheelbase_m, vp.track_width_m)
    )


def _print_sim_summary(label, log, goal):
    if not log.cte:
        print(f"  {label}: no trajectory samples")
        return
    final_dist = math.hypot(log.x[-1] - goal.x, log.y[-1] - goal.y)
    final_yaw_err = abs(math.degrees(angle_diff(log.theta[-1], goal.theta)))
    print(f"  {label}: final CTE={log.cte[-1]:.3f}m  "
          f"max CTE={max(abs(c) for c in log.cte):.3f}m  "
          f"final dist={final_dist:.3f}m  "
          f"final yaw err={final_yaw_err:.2f}deg  "
          f"terminated_ok={log.terminated_ok}")


def main():
    cfg_dir = os.path.join(os.path.dirname(__file__), 'config')
    out_dir = os.path.join(os.path.dirname(__file__), 'output')

    vp = load_vehicle(os.path.join(cfg_dir, 'vehicle.yaml'))
    fp = load_field(os.path.join(cfg_dir, 'field.yaml'))
    mp = load_mission(os.path.join(cfg_dir, 'mission.yaml'))

    print(f"Vehicle: L={vp.wheelbase_m}m  T={vp.track_width_m}m  "
          f"delta_max={vp.max_steer_deg} deg  R_min={vp.R_min:.2f}m")
    print(f"Field: H={fp.headland_depth_m}m  d_r={fp.row_spacing_m}m  "
          f"furrow_hw={fp.furrow_half_width_m}m")
    print(f"Mission: row {mp.exit_row} -> row {mp.entry_row}")
    ok_geom, geom_msg = geometry_compatible(fp, vp)
    print(f"Geometry compatibility: {geom_msg}")
    if not ok_geom:
        print("WARNING: strict per-wheel furrow validation will reject "
              "crop-zone samples where wheels do not line up with furrows.")

    # Plan
    result = plan(vp, fp, mp, step=0.05)
    print(f"\nPlanner: method={result.method}  feasible={result.feasible}")
    if result.path:
        print(f"  Path: {len(result.path)} points  "
              f"total_len={result.path[-1].s:.2f}m  "
              f"max_wheel_y={_max_wheel_y(result.path, vp):.2f}m")
    print(f"  Headland violations: {len(result.headland_violations)} points")
    print(f"  Furrow violations: {len(result.furrow_violations)} points")

    if not result.path:
        print("ERROR: No path generated. Check config.")
        return

    # Simulate - Pure Pursuit (primary controller)
    # PP is used for animation; Stanley kept as comparison.
    print("\nRunning Pure Pursuit simulation (primary)...")
    pp = PurePursuitController(L_d=0.8)
    pp_log = run_simulation(result.path, vp, pp, dt=0.05)
    _print_sim_summary("Pure Pursuit", pp_log, result.goal)

    # Simulate - Stanley (comparison)
    print("Running Stanley simulation (comparison)...")
    stanley = StanleyController(k=0.6)
    stanley_log = run_simulation(result.path, vp, stanley, dt=0.05)
    _print_sim_summary("Stanley", stanley_log, result.goal)

    # Feasibility map
    print("\nComputing feasibility map (this may take 30-60 s)...")
    h_vals = list(np.linspace(3.0, 10.0, 15))
    dr_vals = list(np.linspace(0.5, 2.0, 15))
    _, _, grid = feasibility_map(vp, fp, h_vals, dr_vals, step=0.1)

    # Save all plots
    print(f"\nSaving plots to {out_dir}/")
    save_all(result, stanley_log, pp_log, vp, fp, h_vals, dr_vals, grid, out_dir)
    print("\nDone.")


if __name__ == '__main__':
    main()
