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
The engineering reward version is `mission-sign-v1`. The PPO entry uses gamma
1.0 with no horizon bootstrap. Both successful and failed completed missions
are true terminals so the BC critic retains their targets. An interrupted
collection before the horizon remains a rollout cut.

Let S denote the terminal indicator of satisfying all three constraints
without a physical violation. The potential is half the hyperbolic tangent
of the running Casas objective and equals zero at both episode boundaries.
At each transition the agent receives the change of potential plus a
terminal-only payoff of 2S − 1. All potential differences telescope.
Consequently the undiscounted return is +1 on every success and −1 on
every failure, and the expected return equals 2 P(success) − 1. This
identity concerns the return, with no guarantee of policy convergence.
The legacy continuous objective remains a separate diagnostic.

Retrain critics and regenerate BC datasets after the reward change. Existing
engineering actors can be re-evaluated on identical observation layouts,
but their training objective differs. Never reuse normalization statistics
or checkpoints between the engineering and literature profiles.

Policy observations and step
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
The NumPy reference uses the same model and integration family. The separate
DOP853 check below measures sensitivity to the integration method.

## Literature training profile

Select `transfer_profile="casas_2022_train", domain_randomize=False`
through the environment constructor or saved `env_kwargs`. The source is
[Casas, Carro and Sánchez-Esguevillas, Sec. II.A, Table I and Eq. (1)](https://arxiv.org/pdf/2211.08272#page=5).
This profile reproduces their nominal training scenario with the following
explicit choices.

| Setting | Engineering | Casas training |
| --- | --- | --- |
| Initial perigee and apogee radii | 8500, 11500 km | 9000, 11000 km |
| Mean anomaly | Uniform on [−π,π) | Uniform on [0,2π) |
| Physics | Two-body, optional parameter perturbations | Nominal two-body only |
| Observations | Raw elapsed time, Cartesian position, velocity, mass | Same eight values divided by duration, initial apogee radius, perigee speed and initial mass, respectively |
| Scalar return | Signed mission outcome | Sparse objective at command 166 |
| Principal statistic | Mission success rate | Mean terminal objective |

Both use inclination 60°, node 120°, argument of perigee 240°, initial
mass 100 kg, specific impulse 4000 s and three independent inertial axes
rated at 10 mN each. Each of 166 commands holds for 300 s. The starting
epoch 2022-06-16 UTC has no influence in autonomous two-body dynamics.
The literature table's weight labels appear swapped for mass and
perigee. Consistent with the printed units and Eq. (1), each kilometre
of perigee gain adds 0.1, absolute apogee drift costs 0.1/km and mass
loss costs 20/kg. The article specifies characteristic normalization
without exact numerical denominators. We use the four explicit scales
above and preserve the sign of each component.

The paper reports an adaptive Orekit solver. Our online plant uses RK4.
The paper's separate evaluation dynamics include degree/order 16 gravity,
Sun and Moon, radiation pressure and random thrust errors. This profile
implements only the training scenario. Its engineering success counter
is supplementary and has no counterpart in the paper. Compare continuous
scores within profile and keep the training algorithms separately named.

## Independent DOP853 replay

```sh
OMP_NUM_THREADS=1 python environments/satellite/orbit_transfer/validate_transfer.py --dop853
```

At each of 166 command boundaries compare the tensor plant against SciPy
DOP853 with relative tolerance 2e−13 and position, velocity and mass
absolute tolerances 1e−7 m, 1e−10 m/s and 1e−13 kg. Both solvers receive
the same initial Cartesian states and actions for coast, sustained
single-axis thrust and time-varying three-axis thrust. The DOP853 solver
restarts at command discontinuities. Peak CPU deviations over all three
histories at seed 1843 are shown below.

| Profile | Position norm (m) | Velocity norm (m/s) | Mass (kg) |
| --- | ---: | ---: | ---: |
| Engineering | 0.02811 | 1.273e−5 | 2.231e−11 |
| Casas training | 0.02216 | 1.132e−5 | 2.213e−11 |
| Regression limits | 0.1 | 1e−4 | 1e−9 |

These limits are numerical regression tolerances. They establish neither
physical model fidelity nor CPU/GPU agreement.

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

| Controller | Missions passed | Positive legacy objective | Gain (km) | Absolute drift (km) | Fuel (g) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coast | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Gauss | 512 | 512 | 10.215 | 0.279 | 10.380 |
| Q-law | 254 | 512 | 9.899 | 0.167 | 11.991 |
| Edelbaum | 0 | 512 | 7.853 | 1.223 | 6.328 |

The Edelbaum arm retains its circular-speed approximation for its own
delta-v schedule. That schedule can end burns before the required gain
even with unused propellant. The Q-law arm operates close to the propellant
limit. The sign of the legacy objective alone would hide both effects.
