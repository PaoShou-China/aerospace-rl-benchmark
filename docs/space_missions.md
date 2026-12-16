# Spacecraft terminal events and validation

All windows use post-control-step samples. A duration of T seconds requires
1 + ceil(T / control period) consecutive samples. An interruption clears the
streak immediately. A violation overrides capture. Sampled dwell cannot establish
continuous-time compliance between observations. The effective window is
recorded in the environment benchmark metadata.

| Task | Scope | Default criterion |
| --- | --- | --- |
| satellite | CMG attitude acquisition and hold | Error below 0.05 rad and rate below 0.02 rad/s for 41 samples at 40 Hz |
| docking | Three-axis translational terminal approach | Range below 1 m and relative speed below 0.1 m/s with no hull, fuel or range violation |
| rendezvous | Entry into a standoff shell | Range in [5, 10) m and relative speed below 0.5 m/s with no violation |

The CMG window of one second is a benchmark choice. Set `hold_seconds=0` to
compare first acquisition, and report separate cohorts for 0, 0.5, 1 and 2 s.
Earlier results predate the dwell constraint and numerical change to gimbal
angle wrapping. Retrain before making claims under this protocol. A later
departure after successful completion is outside this evaluation window.

Both CWH tasks use `hold_seconds=0` by default. Use a positive window for a
separate maintenance experiment. The port axis points toward the initial
chaser position. Terminal axial components are signed along that axis and
lateral components are magnitudes. Neither task simulates relative attitude
alignment, mechanical capture, or continuous swept-volume collision checks.
The dynamics use a fixed spacecraft mass. Delta-v sums the applied thrust
norm times step duration divided by that mass.

Episode metrics include failures. Interpret duration alongside success rate.
CMG first entry is censored at episode end for a trajectory that never enters.
Read the censored time alongside the ever-entered fraction. Minimum CMG
manipulability and the fraction of steps with any saturated gimbal use
post-step data. Minimum CWH range includes the initial position. The shell
and terminal-approach tasks share CWH dynamics and should be grouped by
dynamics family for aggregate comparisons.

Run `python -m pytest -q tests/test_space_missions.py` for dwell interruption,
partial resets, fuel and geometry precedence, tensor broadcasting, CMG angular
momentum magnitude conservation and CWH cross-track step refinement.
