# Headland Turn Planner

Kinematic path planner for agricultural headland turns.
Plans and simulates the manoeuvre a tractor/rover makes when it reaches
the end of a crop row and needs to enter the next row.

---

## What it does

1. Reads vehicle, field and mission config.
2. Plans the shortest feasible headland turn (Dubins or Reeds-Shepp).
3. Checks that no wheel exceeds the headland boundary or drives over a crop
   ridge.
4. Simulates the path with a Pure Pursuit controller (and Stanley for
   comparison).
5. Saves 10+ plots and two animations.

---

## Quick start

```bash
python3 run.py
```

Outputs go to `output/`.

---

## Config files

### `config/vehicle.yaml`

| Parameter | Meaning | Typical value |
|---|---|---|
| `wheelbase_m` | Distance between front and rear axle | `3.0` |
| `track_width_m` | Distance between left and right wheel | `2.0` |
| `max_steer_deg` | Maximum front wheel steering angle | `35.0` |
| `max_speed_ms` | Max forward speed | `0.5` |
| `max_reverse_speed_ms` | Max reverse speed | `0.5` |

**Constraint:** `track_width_m` must equal `(2k+1) * row_spacing_m` for some
integer `k >= 0`. This means the wheels must line up with furrows.
For example, `track_width=2.0` and `row_spacing=2.0` gives `k=0` (each
wheel sits in one furrow, one row apart).

---

### `config/field.yaml`

| Parameter | Meaning | Typical value |
|---|---|---|
| `headland_depth_m` | Height of the free area at the end of the rows | `10.0` |
| `row_spacing_m` | Distance between two adjacent wheel furrows | `2.0` |
| `furrow_half_width_m` | Half-width of the allowed wheel strip in a furrow | `0.30` |
| `n_rows` | Total number of furrows in the field | `8` |

The crop zone is at `y < 0`. The headland is at `0 <= y <= headland_depth_m`.
Wheels may be in the crop zone only while they are inside a furrow
(within `furrow_half_width_m` of a furrow centre).

---

### `config/mission.yaml`

| Parameter | Meaning |
|---|---|
| `exit_row` | Furrow index of the LEFT wheel on the outgoing row |
| `entry_row` | Furrow index of the LEFT wheel on the incoming row |

A one-row shift means `entry_row = exit_row + 1`.
Row indices start from 0.

---

## Output files

| File | What it shows |
|---|---|
| `01_field_overview.png` | Planned path + vehicle snapshots with steering angles |
| `02_wheel_tracks.png` | All 4 wheel trajectories, violations marked red |
| `03_footprint_panels.png` | 6 vehicle snapshots with correct steering along the path |
| `04_steering.png` | Geometric steering angle `delta = atan(L * kappa)` vs distance |
| `05_yaw.png` | Vehicle heading vs distance |
| `06_gear_and_velocity.png` | Gear (FWD/REV) and speed profile |
| `07_feasibility_map.png` | Grid showing which headland depths and row spacings work |
| `08_tracking_overlay.png` | Planned vs Pure Pursuit vs Stanley paths |
| `09_tracking_errors.png` | Cross-track error and heading error over time |
| `10a_simulated_animation.gif` | Pure Pursuit simulation with steering-animated wheels |
| `10b_planned_animation.gif` | Ideal geometric movement with steering-animated wheels |

---

## How the planner works

The planner tries multiple lift distances (1.0 m to 5.0 m) and two path
types (Dubins and Reeds-Shepp). For every candidate:

1. Build the full path: exit straight into headland + turn + entry straight
   back to the crop.
2. Run the full per-wheel constraint check.
3. Accept only if no wheel violates the headland boundary or a crop ridge.

If any Dubins candidate is feasible, the planner selects the lowest-cost
Dubins path. If no Dubins candidate satisfies the wheel constraints, it falls
back to the lowest-cost Reeds-Shepp path.

Within each method, candidates are ranked by:

```
cost = 10 * max_wheel_y + path_length + 3 * gear_changes
```

This prefers manoeuvres that use less headland depth over shorter paths.

**Dubins** is forward-only. It works when the headland is large enough.
**Reeds-Shepp** allows reverse motion. It is used when Dubins requires too
much headland.

---

## Why Pure Pursuit is the primary controller

Pure Pursuit is a simple geometric controller that looks ahead by a fixed
distance (`L_d = 0.8 m`) and steers toward that point. It handles the
forward/reverse gear transitions in Reeds-Shepp paths reliably.

Stanley was tested as a comparison. It gave higher cross-track error on
mixed forward/reverse paths. The report discusses this difference.

---

## Minimum required headland

For the default config (`L=3.0`, `T=2.0`, `delta_max=35 deg`, 1-row shift):

- Minimum turning radius: `R_min = L / tan(delta_max) = 4.28 m`
- Clean demo (`H=10.0 m`): Reeds-Shepp is feasible, path length is about
  `26.03 m`, and max wheel-y is about `9.08 m`.
- Tight case (`H=8.5 m`): the strict per-wheel check rejects the path because
  several crop-zone wheel samples are outside a furrow.
- Forward-only comparison (`H=16.0 m`): Dubins becomes feasible and is selected.

The feasibility map (plot 07) shows the exact boundary.
