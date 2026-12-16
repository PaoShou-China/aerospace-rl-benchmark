# Rocket landing · full-scale v1

The only active `rocket` task is `RocketLanding-FullScale-v1`. Training,
standalone evaluation, the registry and the diagnostic use realistic aero
and the same 60 s horizon. The reference configuration uses calm air and
disables per-episode physical parameter randomization. Initial states and
fuel loads are sampled. Sensor errors still apply. This is an engineering
simulation based on public information, without flight-data validation.

| Quantity | Definition |
|---|---|
| Policy frequency | 40 Hz by default, 60 Hz available |
| Horizon | 2400 policy steps at 40 Hz or 3600 at 60 Hz |
| Sampled stability | Pad contact, no failure, speed < 0.1 m/s, spin < 0.02 rad/s and tilt < 5° |
| Hold | 81 consecutive samples at 40 Hz or 121 at 60 Hz |
| Primary endpoint | `ever_stable_2s` over a complete first episode |
| Companion endpoints | `terminal_stable_2s` and `stable_then_failure` |

One gap clears the streak. First attainment does not end the episode.
A subsequent failure remains visible in the companion metrics. Never use
the first-contact velocity as a proxy for the post-contact stability window.
Touch speed, tilt, spin and horizontal error are conditional means over
episodes with pad contact, with null for no contacts. Fuel use is measured
relative to each replica's own initial load.

## Verification

```sh
python scripts/preflight.py rocket
python -m pytest -q tests/test_landing_validation.py tests/test_rocket_benchmark.py
ROCKET_INTEGRATION=1 python -m pytest -q tests/test_rocket_integration.py
python scripts/rocket_benchmark_eval.py --out results/landing_v1_reference
```

Standalone training and policy evaluation share `results/rocket_v1_ppo`.
For a matched baseline run use `python scripts/baseline_eval.py rocket --domain-randomize config`
after training. The formal experiment runner supplies isolated output paths.
The four-cohort evaluator records the source revision, initial scenario hashes,
raw episode rows and confidence interval. Cohort size does not imply that a
run qualifies for the five-seed comparison.

The retired scaled task, its initial-state fixtures and its controller tuning
grid are outside this protocol. Archived 512/512 evidence cannot establish
a full-scale success rate. Use the original revision for historical replay.
Do not relabel a checkpoint. Loading or resuming requires an explicit v1
and realistic-aero record in the saved environment settings.

## Full-scale v1 landing metric evidence

This audit covers `RocketLanding-FullScale-v1` only. The checks below use synthetic observations and require no simulator run.

## G1 — offline verification

Run `python -m pytest -q tests/test_landing_validation.py tests/test_rocket_benchmark.py`.

The independent reference in `FullScaleMetricOracleTests` uses exact rational timestamps. It tracks elapsed time since the first valid observation rather than reproducing the counter implementation. At both 40 and 60 Hz the first eligible observation is at elapsed time zero. Exactly two seconds later, the 81st or 121st sample qualifies. A gap at two seconds postpones the earliest possible success to four seconds plus one sample interval.

| Quantity | Existing v1 interpretation | Offline check |
|---|---|---|
| Speed | Euclidean norm, m/s, strictly below 0.1 | Equality fails. Two 0.08 m/s components together fail. |
| Spin | Euclidean norm, rad/s, strictly below 0.02 | Equality fails. Two 0.015 rad/s components together fail. |
| Tilt | Norm of roll and pitch in radians, strictly below 5° | Equality at π/36 rad fails. The report mean converts back to degrees. |
| First contact | Speed and spin before the contact control interval, tilt and horizontal distance after that interval | Aggregation uses only touched episodes. The zero-contact mean is undefined. |
| Episode result | Ever stable, stable at end, stable then failed | A late failure preserves historical attainment and invalidates the final sample. Masked reset clears only selected slots. |
| Fuel diagnostic | Difference of each replica's initial and terminal observed fractions times capacity in kg | Synthetic staggered resets distinguish terminal values from the next episode's observations. |

The tests verify metric arithmetic and report aggregation. They do not validate the fidelity of the contact solver, sensor errors, mass properties or gravity model. Measured stability holds at sampled policy instants. Gaps between samples can escape detection. The roll/pitch norm is an angle proxy. A tilt value alone supplies no position information.

## G2 — provenance and external validity

| Primary source | Supported claim | Limit of applicability |
|---|---|---|
| SpaceX, [Falcon User's Guide, May 2025, recovery diagram, PDF p. 95](https://www.spacex.com/assets/media/falcon-users-guide-2025-05-09.pdf#page=95) | A reusable first stage may complete a vertical landing on a drone ship. | The diagram gives no v1 post-contact dwell or acceptance tolerances. |
| FAA, [SpaceX Falcon SLC-40 Environmental Assessment, proposed action](https://www.faa.gov/space/stakeholder_engagement/SpaceX_Falcon_SLC_40_EA) | A terrestrial first-stage landing zone is a documented civil launch scenario. | The environmental review describes an operating site. It does not certify the simulation or its endpoint. |
| NASA, [Apollo Experience Report — Lunar Module Landing Gear Subsystem, 1972, printed p. 16, Apollo 11 flight-test results](https://ntrs.nasa.gov/api/citations/19720018253/downloads/19720018253.pdf#page=23) | Touchdown velocity components and angular-rate transients describe distinct features of a landing. | The lunar vehicle, gravity, landing gear and surface differ. No Apollo threshold or velocity is transferred to v1. |

The numerical thresholds, hold duration and sampling frequencies are benchmark choices. Their implementation is traceable to [LandingMetrics](../environments/common/rocket_benchmark.py) and [the v1 environment](../environments/rocket/env.py). The consulted civil sources support the scenario and measurement categories. They do not establish these values as manufacturer acceptance criteria or demonstrate a vehicle success probability. External calibration of these thresholds remains open.

## Report reconciliation

For an evaluated cohort, record the revision, dirty flag, backend, policy frequency, collision asset hash, scenario hash, effective variation and randomization, with the explicit full-scale ID. Inspect each seed's original JSON before pooling. The aggregate alone omits episode rows. The expected identities are

- `episodes_expected == episodes_finished == len(episodes)`, with one completed row per unique replica.
- `successes == sum(row.success) == metric_counts.ever_stable_2s`.
- `metric_counts.terminal_stable_2s + metric_counts.stable_then_failure <= successes`. Stability can be lost without a formal failure.
- `metric_counts.pad_touch_rate` is a count. Divide conditional touch sums by that count and event counts by completed first episodes. Aggregate sums and denominators before division.
- A clean source revision and archived settings are needed to reproduce a reported score. Initial observation hashes provide a consistency check but cannot reconstruct hidden states or post-contact time histories.

The standard row format preserves outcomes, returns, step counts and episode measurements. It cannot independently reconstruct a two-second window from raw contact samples. A time-series replay would require synchronized contact, speed, angular velocity, tilt and terminal flags. No flight record or current v1 success rate is inferred from this audit.
