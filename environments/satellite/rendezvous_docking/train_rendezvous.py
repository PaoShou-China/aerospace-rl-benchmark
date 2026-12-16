"""RSL-RL PPO training entry for the CWH rendezvous task
(SpaceRendezvousEnv).

Clohessy-Wiltshire-Hill relative motion in the LVLH frame of a 400 km circular
orbit (pure-tensor symplectic Euler, dt = 1 s): medium-range approach from
1000-1500 m to range < 10 m with speed < 0.5 m/s within 1000 steps, while
avoiding the 5 m keep-out sphere around the target and the 2000 m failure
bound.

Self-contained entry: every run parameter is hard-coded below, no CLI
arguments. Edit the constants and run `python train_rendezvous.py`.
Shared PPO machinery lives in algorithms/train_utils.py.

The benchmark uses the same 1000–1500 m shell for training and evaluation.
Pass env_kwargs with init_range only for a separately labelled ablation.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]  # repo root
sys.path.insert(0, str(_ROOT))  # exposes environments.* and algorithms.*

from algorithms.train_utils import run_training  # noqa: E402
from environments.satellite.rendezvous_docking import SpaceRendezvousEnv  # noqa: E402

TASK = "rendezvous"
NUM_ENVS = 1024
UPDATES = 2000
SEED = 7
BACKEND = "gpu"  # 'gpu' | 'cpu'
RESUME = False  # resume from the newest model_*.pt / checkpoint.pt
CLEAN = True  # wipe stale results/<task> artifacts before a fresh run
ALGORITHM = "ppo"
PPO_OVERRIDES = dict(
    num_steps_per_env=250,
    gamma=0.999,
    lam=0.98,
    num_mini_batches=8,
    entropy_coef=0.0,
    lr_cosine=True,
    learning_rate_end=3e-5,
)

# steps=None records one full episode (env.max_steps = 1000): the expert
# closes the rendezvous in 581-649 steps on average, so the shared 512-step
# default would truncate before the terminal approach.
BC_WARMSTART = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)


def main(**overrides):
    """Run one training. Keyword overrides (seed / out_dir / bc_warmstart /
    env_wrapper / env_cls / ...) let the 5-seed orchestrator drive the same
    constants. Formal runs use the benchmark-spawn SpaceRendezvousEnv."""
    kwargs = dict(
        env_kwargs={"domain_randomize": True},
        num_envs=NUM_ENVS,
        updates=UPDATES,
        seed=SEED,
        backend=BACKEND,
        resume=RESUME,
        clean=CLEAN,
        algo=ALGORITHM,
        bc_warmstart=BC_WARMSTART,
        **PPO_OVERRIDES,
    )
    kwargs.update(overrides)
    run_training(TASK, SpaceRendezvousEnv, **kwargs)


if __name__ == "__main__":
    main()
