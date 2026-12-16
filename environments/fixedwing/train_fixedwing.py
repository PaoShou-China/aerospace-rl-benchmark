"""RSL-RL PPO training entry for the Fixedwing-Waypoints task
(FixedwingWaypointsEnv).

2.35 kg fixed-wing UAV with blade-element aerodynamics on the Genesis
rigid-body engine: capture 4/4 waypoints (< 10 m, see fixedwing/env.py)
within 3600 policy steps (120 s); ground contact / out-of-bounds terminates
the episode, timeout at 3600 steps.

Self-contained entry: every run parameter is hard-coded below, no CLI
arguments. Edit the constants and run `python train_fixedwing.py`.
Hyperparameters are identical across all per-task entries for fair
comparison, with two documented deviations (same precedent as train_quadx.py
and train_docking.py):

1. The KL-adaptive learning rate is replaced by a fixed 1e-3. Justification
   (2026-10-20 A/B, 150 updates x 64 envs, post physics fix): both schedules
   learn, but fixed 1e-3 reaches all-4-waypoint success (Episode/success_rate
   up to 0.33) with longer episodes by update ~137 while adaptive stalls at
   success 0 with shorter episodes; the adaptive schedule also reproduced the
   project-wide pathology of thrashing across 1e-5..1e-3.

2. num_steps_per_env 32 -> 64 (2026-10-20, user-directed follow-up, verified
   with a 1000-update rerun): at ~700+ step episodes only ~3 episodes complete
   per 32-step rollout, so per-iteration success statistics and advantages are
   noisy. Verified outcome: final-window (it 900-1000) success_rate 0.416 ->
   0.514, waypoints/episode 2.51 -> 2.78, overall run.json success 0.295 ->
   0.304 (6912 episodes, 2x the baseline count), late-training success still
   rising where the baseline plateaued; cost is +48% wall time (3803 s) and
   2x transitions. Kept. Baseline (nsp=32): results/fixedwing_baseline_nsp32.

WIND configures the wind disturbance passed to the env ctor (steady_wind,
dryden, severity); None = calm air (bit-for-bit benchmark behavior).

Geometry and diagnostics (2026-10-21): the waypoint shell is now 20-65 m
with a 20 m altitude floor (was 1-90 m and 0.5 m). The old shell sampled
targets inside one minimum turn radius of the 100 m OOB sphere and required
ground-skimming captures at z ~ 0.5 m. Termination reasons are now logged
(Episode/crash_rate, out_of_bounds_rate, timeout_rate) and aggregated in
run.json, so the remaining 4th-waypoint gap can be attributed instead of
guessed.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]  # repo root
sys.path.insert(0, str(_ROOT))  # exposes environments.* and algorithms.*

from algorithms.train_utils import run_training  # noqa: E402
from environments.fixedwing import FixedwingWaypointsEnv  # noqa: E402

TASK = "fixedwing"
NUM_ENVS = 1024
UPDATES = 1000
SEED = 7
BACKEND = "gpu"  # 'gpu' | 'cpu'
RESUME = False  # resume from the newest model_*.pt / checkpoint.pt
CLEAN = True  # wipe stale results/<task> artifacts before a fresh run
ALGORITHM = "ppo"
# Web-alignment (2026-10-21): PPO hyperparameters follow "Adversarial RL for
# Robust Control of Fixed-Wing Aircraft" (arXiv:2510.16650): lr 3e-4, 10 epochs,
# entropy 0, gamma 0.99, lam 0.95, clip 0.2, vf_coef 0.5, 2048 steps/env.
# num_steps_per_env stays 64 (verified local improvement, see docstring above);
# 2048 would multiply wall time ~32x at 1024 envs. 1024 envs kept.
LR_SCHEDULE = "fixed"
LEARNING_RATE = 3e-4
NUM_STEPS_PER_ENV = 64
NUM_LEARNING_EPOCHS = 10
ENTROPY_COEF = 0.0
VALUE_LOSS_COEF = 0.5
# Wind disturbance (environments/common/disturbances.py): pure Dryden gusts
# (zero-mean, 30% of the moderate preset). None = calm air (benchmark).
# aero="realistic" adds ISA density, Oswald induced drag, compressibility and
# fuselage parasite drag; pass aero="legacy" for the published benchmark.
WIND = dict(steady_wind=None, dryden=0.3, severity="moderate", aero="realistic")

# BC warm start (algorithms/warmstart/bc_warmstart.py): pretrain the actor/critic on the
# conventional controller (driven directly by the BC collector) before PPO. None = off.
# steps=None records one full episode (env.max_steps = 3600): the expert flies
# the complete waypoint route, so the shared 512-step default would capture
# only the first 14% of the trajectory.
BC_WARMSTART = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)


def main(**overrides):
    """Run one training. Keyword overrides (seed / out_dir / bc_warmstart /
    env_wrapper / ...) let the 5-seed orchestrator drive the same constants."""
    kwargs = dict(
        num_envs=NUM_ENVS,
        updates=UPDATES,
        seed=SEED,
        backend=BACKEND,
        resume=RESUME,
        clean=CLEAN,
        algo=ALGORITHM,
        lr_schedule=LR_SCHEDULE,
        learning_rate=LEARNING_RATE,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        num_learning_epochs=NUM_LEARNING_EPOCHS,
        entropy_coef=ENTROPY_COEF,
        value_loss_coef=VALUE_LOSS_COEF,
        env_kwargs=dict(WIND, domain_randomize=True, waypoint_sampling="separated"),
        bc_warmstart=BC_WARMSTART,
    )
    kwargs.update(overrides)
    run_training(TASK, FixedwingWaypointsEnv, **kwargs)


if __name__ == "__main__":
    main()
