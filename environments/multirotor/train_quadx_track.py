"""RSL-RL PPO training entry for QuadX-Track (QuadXTrackEnv).

Persistent observation of a cooperative ground moving target with the standard
cf2x quadrotor plant, inner rate PID, 4-D rate+collective action interface and
40 Hz policy used by the QuadX task.

Self-contained entry: every run parameter is hard-coded below, no CLI
arguments.  Edit the constants and run ``python train_quadx_track.py``.

Fair-comparison protocol
    PPO consumes the SAME environment-interaction budget (TRAIN_ENV_STEPS
    vectorized policy steps x NUM_ENVS replicas), the same seed, the same
    reward, action interface and evaluation scenarios as every other task
    entry.  The raw implementation is used unchanged: no recurrent layer,
    filter, predictor, safety layer, reward shaping or observation
    augmentation is added by this entry.  Model/optimiser hyperparameters
    follow the shared per-task defaults in algorithms/train_utils.py,
    identical to every other task entry.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]  # repo root
sys.path.insert(0, str(_ROOT))  # exposes environments.* and algorithms.*

from algorithms.train_utils import run_training  # noqa: E402
from environments.multirotor import QuadXTrackEnv  # noqa: E402

TASK = "quadx_track"
ALGORITHM = "ppo"
NUM_ENVS = 1024
# Shared vectorized-step budget: 500 updates x 100 steps x 1024 envs
# (51.2M transitions) per the 2026-11-03 5-seed protocol.
TRAIN_ENV_STEPS = 100_000
SEED = 7
BACKEND = "gpu"  # 'gpu' | 'cpu'
RESUME = False
CLEAN = True  # wipe stale artifacts inside this algorithm's out_dir

# shared PPO/model hyperparameters (identical to the other task entries)
LR_SCHEDULE = "fixed"
LEARNING_RATE = 3e-4
ENTROPY_COEF = 0.01
INIT_STD = 1.0
NUM_STEPS_PER_ENV = 100
NUM_LEARNING_EPOCHS = 5

# no wind, no hand-coded controller in the loop; BC warm start on.
WIND = None
# steps=None records one full 1200-step (30 s) episode: this task's success
# criterion is evaluated over the whole episode, so the shared 512-step
# default would only cover 43% of the expert trajectory.
BC_WARMSTART = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)

# PPO performs NUM_STEPS_PER_ENV vectorized steps per update.
UPDATES = TRAIN_ENV_STEPS // NUM_STEPS_PER_ENV
OUT_DIR = _ROOT / "results" / TASK / ALGORITHM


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
        out_dir=OUT_DIR,
        algo=ALGORITHM,
        env_kwargs=dict(WIND or {}, domain_randomize=True),
        bc_warmstart=BC_WARMSTART,
        lr_schedule=LR_SCHEDULE,
        learning_rate=LEARNING_RATE,
        entropy_coef=ENTROPY_COEF,
        init_std=INIT_STD,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        num_learning_epochs=NUM_LEARNING_EPOCHS,
    )
    kwargs.update(overrides)
    run_training(TASK, QuadXTrackEnv, **kwargs)


if __name__ == "__main__":
    main()
