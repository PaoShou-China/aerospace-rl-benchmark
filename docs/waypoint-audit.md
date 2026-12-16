# Traversal and visibility evaluation

The QuadX, fixed-wing and quadplane training entries explicitly select
`waypoint_sampling="separated"`. Direct environment construction defaults to
`"legacy"` for the historical angular sampling law. Save the selection in
the evaluation configuration. Compare the two distributions in separate
tables. Legacy sampling restores the original draws, while the new collision
precedence applies to both modes.

In separated mode the sampler draws up to 32 independent four-point courses
in a single batch per replica. It selects the first course with each adjacent
centre distance greater than or equal to twice the capture radius. Exhausting
the batch invalidates the run. The polar draw retains its altitude floor and
nonuniform angular density. Separation alone cannot certify flight feasibility.
Report results by inter-waypoint length and minimum leg, and use an independent
flight-envelope check before labeling a course feasible. Collision or boundary
violation overrides simultaneous capture. Success certifies traversal only.

Per-replica diagnostics include distance flown at control-tick resolution,
elapsed episode time (including failed runs), final speed, minimum leg length,
sum of three inter-waypoint lengths, and an indicator for any adjacent
capture-region overlap. The last two geometry indicators exclude the spawn
to first-target segment. Use only complete first episodes in evaluation.

Quadplane ablations use `propulsion_ablation="none"` (default),
`"no_pusher"` (zero pusher command), or `"rotor_only_commands"` (zero pusher
and neutral surface commands). Keep all other settings and sampled courses
paired. Passive aerodynamics remain active in all arms. The forward-speed
fraction measures body-x ground velocity at or above 12 m/s. The mean
pusher command is dimensionless. Neither diagnostic demonstrates aerodynamic
lift sharing, energy use, completed mode changes or vertical landing.

QuadX-Track preserves the 85% visibility criterion with no crash.
`max_dropout_s` optionally adds an inclusive maximum consecutive outage,
rounded down to whole policy ticks. Predeclare this bound and keep runs
with distinct values separate. Report full-episode horizontal reference RMSE
(`full_track_rmse_m`, includes invisible and terminal samples) alongside
mean visible-only distance (`track_error`, zero sentinel when
`no_visible_samples` is true). Divide total `recovered_dropout_seconds`
by total `recoveries` only when at least one outage ends in visibility.
Initial invisible intervals count. An outage still open at episode end
is recorded separately as `unrecovered_dropout`. Truth-based metrics never
enter the actor observations or reward.

## G1 and G2 reference parameters and limits

The optional `waypoint_preset="pyflyt_v3"` selects the constructor geometry,
rate and duration of the documented PyFlyt v3 tasks. Set
`waypoint_sampling="legacy"` with this preset. The combination with
`"separated"` raises an error. The default preset is `"benchmark"`.

| Task and preset | Draw radius (m) | Floor (m) | Capture (m) | Agent Hz | Duration (s) | Dome (m) |
|---|---:|---:|---:|---:|---:|---:|
| QuadX benchmark | 1.5–4.8 | 0.4 | 0.2 | 40 | 20 | 5 |
| QuadX pyflyt_v3 | 1–4.5 | 0.1 | 0.2 | 30 | 10 | 5 |
| Fixedwing benchmark | 20–65 | 20 | 10 | 30 | 120 | 100 |
| Fixedwing pyflyt_v3 | 1–90 | 0.5 | 2 | 30 | 120 | 100 |
| Quadplane benchmark | 40–75 | 25 | 15 | 40 | 30 | 120 |

Each course has four ordered points. The altitude floor applies after
the radial draw. Sources for the reference rows are the PyFlyt
[QuadX](https://taijunjet.com/PyFlyt/documentation/gym_envs/quadx_waypoints_env.html)
and [fixed-wing](https://taijunjet.com/PyFlyt/documentation/gym_envs/fixedwing_waypoints_env.html)
APIs, the vendored [QuadX constructor](../environments/common/original_pyflyt/gym_envs/quadx_envs/quadx_waypoints_env.py),
[fixed-wing constructor](../environments/common/original_pyflyt/gym_envs/fixedwing_envs/fixedwing_waypoints_env.py)
and [sampling source](../environments/common/original_pyflyt/gym_envs/utils/waypoint_handler.py).
The reference preset retains the local plant, reset state, random streams,
observations, reward, and event timing. For a calm comparison also set
`domain_randomize=False`, `dryden=0.0`, `steady_wind=None` and record the
aero selection. Compare methods within each preset. Changing the QuadX
policy frequency changes the duration of a held command.

The quadplane is a custom task. Following the distinction in the
[PX4 Standard VTOL guide](https://docs.px4.io/v1.16/en/config_vtol/vtol_without_airspeed_sensor),
report mean air-relative speed separately from forward groundspeed.
`mean_airspeed_mps` averages the Euclidean norm of world velocity minus
world wind at active control ticks. A 12 m/s body-forward groundspeed
is a local diagnostic threshold. It carries no airworthiness or transition
guarantee. `maximum_course_turn_deg` measures the largest 3D heading change
between consecutive nonzero legs (zero for a straight line or no valid pair).
It does not certify that the turn fits within a vehicle's dynamic limits.

[Wang et al., Visibility-aware Trajectory Optimization with Application to Aerial Tracking](https://arxiv.org/abs/2103.06742)
motivate separate range, angle and occlusion measurements. QuadX-Track
reports `mean_target_range_m` and `mean_off_nadir_deg` over all observed
policy ticks including lost targets, alongside mutually exclusive loss counts
in FOV, range, then occlusion priority. The world-nadir camera, 30° half-cone,
1.5–12 m slant range, cylinder layout and 85% cutoff are benchmark choices.
There is no paper-equivalent camera, perception network or VTOL preset.

Run `python -m pytest -q tests/test_waypoint_audit.py` on CPU. These checks
cover parameter resolution, random draw order, geometric separation,
capture precedence, visibility boundaries, wind subtraction and metric
accounting. They do not validate rigid-body dynamics against flight data.
