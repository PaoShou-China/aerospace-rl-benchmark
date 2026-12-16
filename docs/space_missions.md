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

## Independent propagation checks (G1)

Run `python -m pytest -qs tests/test_space_missions.py tests/test_space_references.py`
with SciPy and CPU PyTorch. The plant integrators operate on the environment
state without terminal resets for these numerical tests. None of the values
below are closed-loop success rates.

CWH v2 defaults to `integrator="rk4"`. Use `integrator="euler"` only for
the legacy propagation comparison. The controllers retain their Euler design
approximation. The FP64 reference uses a matrix exponential with a held
acceleration state, independent of the environment's acceleration function.
Three replicas at seed 7 include coast and two alternating three-axis commands
reversing every ten seconds. Errors are maxima over all samples in the 500 s
and 1000 s open-loop runs, including states beyond task boundaries.

| Local plant | Euler position (m) | RK4 position (m) | RK4 velocity (m/s) |
|---|---:|---:|---:|
| Docking | 0.20473 | 0.000086 | 1.70e-7 |
| Rendezvous | 4.69403 | 0.004571 | 7.89e-6 |

The RK4 regression bounds are 0.01 m and 0.00002 m/s for both profiles.
The deliberately separate Euler regression envelope only checks historical
behavior. Re-evaluate old checkpoints under versioned conditions before
comparison. A frozen code revision is required to reproduce other historical
settings.

For CMGs, the independent DOP853 solve integrates the quaternion and derives
body rates from conservation of the inertial angular momentum vector. Rotor
motion is obtained directly by axis-angle rotation at constant rates. Across
the 2 s test of each four- and six-CMG benchmark and the four-CMG paper
profile, peak orientation and angular-rate differences were 8.10e-6 rad
and 1.33e-5 rad/s or less. Test limits are 1e-4 rad and 1e-4 rad/s. The
checks cover specific input histories only. They do not establish physical
fidelity outside the reduced-order models.

## Frozen literature parameter subsets (G2)

Pass the following as environment keyword arguments with
`domain_randomize=False`. The profiles reject physical overrides. They
retain the local task, observations, reward, capture conditions and horizon.

- `plant_profile="aerospace_2026_phase1"` selects the four-CMG flight-design
  parameters in [Aerospace 13(7), 582](https://www.mdpi.com/2226-4310/13/7/582),
  §2.1.1, Figure 2, Eq. (4) and the steering Jacobian. The principal
  inertias are (0.034, 0.034, 0.0067) kg m² and each wheel carries 0.00141
  N m s. The 54.73° gimbal axes and zero-angle wheel axes follow the paper.
  The test checks all four columns of the zero-angle Jacobian. This covers
  fixed phase-1 momentum only. The 3 rad/s benchmark limit and the numerical
  steering normalization remain local choices. Neither the two-level
  controller nor the laboratory wheel is simulated.
- `plant_profile="ucin_table_4_1"` selects mass 12 kg, per-axis limit
  1 N and mean motion 0.001027 rad/s from
  [University of Cincinnati, Table 4.1](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=ucin1649768916078616&disposition=inline#page=46).
  These are shared plant parameters only. Use this profile for open-loop
  validation or explicitly labelled model mismatch. The environment publishes
  the correct nominal rate in `controller_design["n"]`, but existing baseline
  implementations still hard-code the benchmark orbit. The SpaceGym-inspired
  task is a project adaptation. The original SpaceGym parameter table was
  unavailable for independent confirmation.
