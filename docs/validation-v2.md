# Benchmark validation protocol · 2026-12-16

The revision supersedes earlier performance claims for new campaigns.
Retain historical artifacts with their generating source revision, backend,
resolved environment settings and scoring rule. Mark unknown provenance as
unknown. Do not pool earlier and current scores. An older checkpoint evaluated
on these tasks is a transfer experiment.

## Task contracts

| Environment | Evaluation scope | Additional checks |
|---|---|---|
| QuadX, fixed wing, quadplane | Four-point traversal with violation precedence | [Geometry, diagnostics and command ablations](waypoint-audit.md) |
| QuadX-Track | Visibility-constrained tracking with geometric observations | [Outages, recovery and full-episode RMSE](waypoint-audit.md) |
| Reusable booster | Scaled v2 and full-scale v1 are separate physical plants | [Landing events and first-episode accounting](landing-validation.md) |
| Satellite | CMG attitude acquisition with one second of sampled dwell | [Hold and actuator metrics](space_missions.md) |
| Transfer | FP64 terminal geometry and propellant constraints | [Tolerances, reference solution and CPU results](transfer-validation.md) |
| Docking, rendezvous | Translational terminal approach and standoff entry | [CWH geometry and resource metrics](space_missions.md) |

The shared reporting and runner checks apply to all ten registry entries.
Task-specific changes here cover the nine civilian settings above. In those
nine constructors an omitted domain_randomize disables randomization. Explicit
True, None or "default" request the built-in ranges for compatibility. Training
entries enable randomization explicitly except for nominal landing. The frozen
configuration records the resolved ranges. An independent baseline invocation
without --domain-randomize config disables parameter variation but can still
inherit wind, aero and task settings from its output folder.

## Reproduction and rejection rules

Run from a clean checkout with the repository dependencies. Archive a previous
campaign before using its output directory for another revision.

```sh
python scripts/preflight.py
python -m pytest -q tests/test_protocol_matrix.py tests/test_validation_entrypoints.py
python environments/satellite/orbit_transfer/validate_transfer.py --cohort
python scripts/run_experiment.py --tasks docking --methods ppo_scratch bc_ppo residual_ppo
python scripts/aggregate_5seed.py --tasks docking
```

Preflight intercepts training before simulator creation, checks the registered
class and argument signatures and verifies BC and residual hooks for each arm.
The integration tests train tiny CPU models and reload them. The formal runner
requires GPU, five training seeds and five disjoint evaluation seeds for a
publishable table. Each task freezes evaluation_config.json after the training
configs agree. The baseline stage requires this file. Only complete, matching
results can be reused. A run failure stops the stage. Aggregation validates
the requested matrix before publishing a table. A validation_errors.json file
invalidates any previous summary remaining in that destination. Intentional
task/method subsets write to separate folders. Seed subsets are development runs.

For each evaluation seed, compare one complete first episode per replica.
Initial hashes include policy observations and available reference arrays.
They detect mismatches in sampled inputs but cannot certify identical hidden
physical parameters, sensor noise or subsequent disturbances. Distinguish
first-episode task_metrics from all_episode_metrics and controller diagnostics
that span the collection window. Command statistics concern clipped normalized
commands at the policy interface. They exclude the first increment and do not
estimate actuator work. return_lower_cvar_05 averages the worst 5% of episode
returns with fractional weight at the cutoff. Compare returns only within a
fixed reward definition. Use the training seed as the independent unit for RL.

## Paired sensitivity studies

Use the same checkpoint folder, seed and replica count in both calls.
The profile prefix keeps the output outside the formal matched table.

```sh
run=results/5seed/docking/ppo_scratch/seed_11
python scripts/eval.py docking --out "$run" --seed 1011 --profile E1
python scripts/baseline_eval.py docking --out "$run" --seed 1011 --profile E1 --domain-randomize config
```

| Profile | Dynamics when selectable | Parameter factors | Wind when supported |
|---|---|---|---|
| matched | Frozen training | Frozen training | Frozen training |
| E0 | Legacy | Off | Calm |
| E1 | Enhanced | Off | Calm |
| E2 | Enhanced | Explicit training ranges | Calm |
| E3 | Enhanced | Off | Dryden 0.3 |
| E4 | Enhanced | Explicit training ranges | Dryden 0.3 |
| E5 | Enhanced | Predeclared disjoint shifts | Dryden 0.3 |

E0 changes the physical model only. It does not recover historical scoring or
sampling. Tasks without a wind selector support E1, E2 and E5. E2/E4/E5
require an explicitly randomized training configuration. For E5 pass the same
--ood-ranges JSON file to both commands. Each supplied factor must be positive,
known and outside its training interval. Unspecified factors retain training
ranges. Keep the resolved JSON with the reports. Reject changes to observation
layout, normalization, task version or command semantics between compared arms.

## Evidence still required before publication

1. Run the Genesis contact and flight checks, independent flight-envelope
   feasibility review, and step-refinement tests on the target hardware.
2. Archive scenario inputs and matched checkpoint/config hashes. Check
   observer permissions, action mappings, actuator limits, tuning data and
   BC interaction cost for each controller before claims of equal information.
3. Report constraint violations and continuous costs alongside binary success.
   Evaluate hold-duration sensitivity and platform agreement using paired
   seeds. An independent test set must stay outside parameter selection.
4. Retain the historical landing 512/512 as unreproduced under this revision
   until a full matched replay is available. Never infer a new score from an
   archived report or a short training smoke test.
