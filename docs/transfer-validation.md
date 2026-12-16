# Transfer v2 | Scoring and numerical validation

The default mission lasts 166 commands at 300 seconds per command. Each of
three inertial thrust axes can provide ±10 mN. Success at the final state
requires all three conditions and no physical violation.

| Constructor key inside `transfer_criteria` | Default | Meaning |
| --- | ---: | --- |
| `min_perigee_raise_m` | 10000 | Final minus initial perigee radius, at least 10 km |
| `max_apogee_drift_m` | 4000 | Absolute apogee radius change, at most 4 km |
| `max_propellant_kg` | 0.012 | Total mass loss, at most 12 g |

All limits are inclusive. The minimum allowed perigee target is 1 m,
well above the measured nominal coast error. Record the full resolved
criteria from `env.cfg["benchmark"]`. Keep custom criteria in separate
comparisons. These thresholds are research settings based on the reachable
nominal trajectory below. They imply no external flight requirement or
claim of optimality.

The terminal objective remains available as `terminal_reward`. The auxiliary
`positive_reward_rate` measures the old scoring rule on the new numerical
plant. Historical FP32 scores require new evaluation before comparison.
The PPO entry uses gamma 1.0 with no horizon bootstrap. The shaping increments
telescope to the objective in exact arithmetic. Policy observations and step
rewards remain float32. The orbit, mass, potential and cumulative return
use float64 throughout propagation and scoring. In particular, a 10 s
single-axis burn consumes 2.5493 mg, below half an FP32 ULP at 100 kg.

## Reproduce the independent reference

```sh
python environments/satellite/orbit_transfer/validate_transfer.py
python -m pytest -q tests/test_transfer_validation.py
```

The standalone NumPy implementation uses 128 equally spaced initial mean
anomalies and nominal parameters. At each decision it applies a 10 mN force
parallel to the current velocity above a radius of 10,000 km and coasts
elsewhere. It reconstructs apsides from orbital energy and angular momentum.
The PyTorch plant instead uses the eccentricity vector.

| Measurement | Perigee | Apogee | Propellant |
| --- | ---: | ---: | ---: |
| Maximum absolute zero-thrust change | 0.000052 m | 0.000319 m | 0 g |
| Reference range across phases | 12.073–12.237 km | 3.383–3.600 km | 10.631–10.875 g |
| Maximum absolute change when refining 10 s to 5 s | 0.000043 m | 0.000298 m | < 1e-8 g |

The CPU regression compares the actual 10 s plant against the 5 s reference
on eight phases to within 2 mm in both apsides and 1 microgram of fuel.
It checks coast, four analytical constant-thrust mass histories, score
boundaries, randomized mass flow and undiscounted return consistency.
The reference uses the same physical model and integration family.
A separate solver and hardware comparisons remain useful for certification.

## Controller comparison

The three registered controllers share the mission limits. Their reference
raise includes one discrete apogee burn of headroom. The linearized Gauss
increment is `4 a² (1−e) Δv / h`, or 163.408 m at nominal mass. Each limits
the next burn using observed mass loss, a float32 rounding allowance, and
the nominal mass-flow model. Under parameter uncertainty this forecast can
differ from the physical mass loss. Evaluation always uses actual mass loss.
Pass `legacy=True` to `build_baseline("transfer", env, variant, legacy=True)`
to request the historical target and disable the shared fuel cap.
This switch does not restore FP32 dynamics or the historical score.

For a reproducible smoke test, run the following from the repository root.
The output includes source checksums and the resolved controller settings.

```sh
OMP_NUM_THREADS=1 python environments/satellite/orbit_transfer/validate_transfer.py --cohort
```

PyTorch 2.11 CPU, seed 7, nominal, 512 first episodes per controller, with
no search over seeds or gains. The table gives mean physical quantities.
These are single-seed development checks. Use the formal multi-seed
protocol before reporting comparative performance.

| Controller | Missions passed | Positive R | Gain (km) | Absolute drift (km) | Fuel (g) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coast | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Gauss | 512 | 512 | 10.215 | 0.279 | 10.380 |
| Q-law | 254 | 512 | 9.899 | 0.167 | 11.991 |
| Edelbaum | 0 | 512 | 7.853 | 1.223 | 6.328 |

The Edelbaum arm retains its circular-speed approximation for its own
delta-v schedule. That schedule can end burns before the required gain
even with unused propellant. The Q-law arm operates close to the propellant
limit. Positive terminal reward alone would hide both effects.
