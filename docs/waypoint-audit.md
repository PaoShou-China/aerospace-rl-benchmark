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
