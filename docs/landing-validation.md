# Reusable booster landing validation

The registry key remains `rocket`. Select the physical task by
`benchmark_version` and retain `benchmark.task_id` in every comparison.

| Benchmark identity | Version | Training defaults | Horizon | Speed | Tilt |
|---|---|---|---|---|---|
| RocketLanding-Scaled-v2 | v2 | legacy, calm, DR off | 30 s | < 0.02 m/s | < 0.1 rad |
| RocketLanding-FullScale-v1 | v1 | realistic, calm, DR off | 60 s | < 0.1 m/s | < 5° |

Both require pad contact and spin below 0.02 rad/s for 81 consecutive
observations at 40 Hz. A gap resets the streak. `ever_stable_2s` remains
true after first success. Always report `terminal_stable_2s` and
`stable_then_failure` alongside it. The latter counts a subsequent
termination. Collision and boundary event rates can overlap with previous
stability. First touch and the reward event are separate diagnostics.
The horizontal position error is measured from the pad origin at the
first contact control sample. Diagnostic touch distributions condition on
actual pad touches. For raw metric sums divide touch values by
`metric_counts.pad_touch_rate`, the number of touches, and leave the mean
undefined if that count is zero.

## Paired nominal check

Run from the repository root using an unused baseline output directory.
A pre-existing config in the output directory may change the baseline task.

```bash
python scripts/baseline_eval.py rocket --seed 7 --num-envs 1024 --domain-randomize off --out results/landing_reference
python environments/rocket/rocket_pdg_test.py
```

Compare the baseline against `A_random` in
`results/rocket/pdg_test_report.json`. Check revision, effective contract,
initial observations, replica count, first-episode success flags and
`metric_counts.ever_stable_2s`. The diagnostic script itself contains the
configuration, so its config hash identifies that script. Scenarios B–E
are separate scripted checks. Keep the archived 512/512 cohorts labelled
as historical until their exact source and settings can be recovered.

The default training entry uses v2. For a separate full-scale study call
`environments.rocket.train_rocket.main(benchmark_version="v1")` with a
dedicated output directory. Evaluate its saved config with matched baseline
settings. Never pool the two scales or silently reuse an older checkpoint.
Direct simulator construction should always set `domain_randomize`
explicitly because the low-level default may enable a perturbation preset.
