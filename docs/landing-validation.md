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
