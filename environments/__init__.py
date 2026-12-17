"""Batched aerospace RL environments: five vehicle categories (multirotor,
fixedwing, rocket, satellite, missile) + shared machinery.

Unified entry point
-------------------
All tasks implement the :class:`~environments.common.base_env.BaseEnv`
contract (``step`` / ``reset`` / ``get_observations`` / ``close`` plus the
``action_space`` / ``observation_space`` descriptors) and can be constructed
through a single registry::

    from environments import make
    env = make('rocket', num_envs=1024, backend='gpu', seed=7)

The task ids below match the names used by the training / eval scripts.
Direct class imports (e.g. ``from environments.rocket import RocketLandingEnv``)
continue to work unchanged.
"""

from .common.base_env import BaseEnv
from .common.spaces import Box

from .multirotor import QuadXWaypointsEnv, QuadXTrackEnv
from .fixedwing import FixedwingWaypointsEnv
from .rocket import RocketLandingEnv
from .missile import MissileInterceptEnv
from .vtol import QuadplaneWaypointsEnv
from .satellite import (
    SatelliteAttitudeEnv,
    LowThrustTransferEnv,
    SpaceDockingEnv,
    SpaceRendezvousEnv,
)

# Registry: task id -> (env_cls, default_kwargs).  ``make`` forwards
# ``num_envs``, ``backend`` and ``seed`` positionally (the shared prefix of
# every constructor) and merges any task-specific kwargs on top of the
# registered defaults.
ENV_REGISTRY = {
    "quadx": (QuadXWaypointsEnv, {}),
    "quadx_track": (QuadXTrackEnv, {}),
    "fixedwing": (FixedwingWaypointsEnv, {}),
    "rocket": (RocketLandingEnv, {}),
    "missile": (MissileInterceptEnv, {}),
    "quadplane": (QuadplaneWaypointsEnv, {}),
    "satellite": (SatelliteAttitudeEnv, {}),
    "transfer": (LowThrustTransferEnv, {}),
    "docking": (SpaceDockingEnv, {}),
    "rendezvous": (SpaceRendezvousEnv, {}),
}

__all__ = [
    "BaseEnv",
    "Box",
    "make",
    "list_tasks",
    "register_gym_envs",
    "ENV_REGISTRY",
    "QuadXWaypointsEnv",
    "QuadXTrackEnv",
    "FixedwingWaypointsEnv",
    "RocketLandingEnv",
    "MissileInterceptEnv",
    "QuadplaneWaypointsEnv",
    "SatelliteAttitudeEnv",
    "LowThrustTransferEnv",
    "SpaceDockingEnv",
    "SpaceRendezvousEnv",
]

_TIER_ALIASES = {
    "T0": "T0_nominal",
    "T1": "T1_realistic_dr",
    "T2": "T2_ood_mismatch",
}


def list_tasks() -> list[str]:
    """Return sorted list of all registered AerospaceRL task IDs."""
    return sorted(ENV_REGISTRY)


def make(
    task,
    num_envs=64,
    backend="cpu",
    seed=7,
    *,
    tier=None,
    residual_wrapper=False,
    residual_rho=0.05,
    baseline_variant=None,
    as_gym=False,
    **kwargs,
):
    """Construct a registered AerospaceRL task environment.

    Parameters
    ----------
    task : str
        One of the keys in :data:`ENV_REGISTRY`.
    num_envs, backend, seed
        Shared constructor prefix accepted by every environment.
    tier : str | None
        Optional difficulty tier preset: ``'T0'``/``'T0_nominal'``,
        ``'T1'``/``'T1_realistic_dr'``, or ``'T2'``/``'T2_ood_mismatch'``.
        Explicit ``**kwargs`` always override tier defaults.
    residual_wrapper : bool
        When True, wraps the environment in :class:`ResidualVecEnv` around the
        task's observation-isolated classical GNC baseline.
    residual_rho : float
        Normalized residual authority when ``residual_wrapper=True``.
    baseline_variant : str | None
        Optional GNC variant name when ``residual_wrapper=True``.
    as_gym : bool
        When True, wraps the environment in :class:`GymVectorAdapter` for
        direct Gymnasium / SB3 / CleanRL / TorchRL compatibility.
    **kwargs
        Task-specific constructor arguments (e.g. ``benchmark_version`` for
        ``rocket``, ``num_cmgs`` for ``satellite``).
    """
    if task not in ENV_REGISTRY:
        known = sorted(ENV_REGISTRY)
        raise KeyError(f"unknown task {task!r}; known: {known}")
    env_cls, defaults = ENV_REGISTRY[task]
    merged = dict(defaults)
    if tier is not None:
        from .common.tiers import tier_env_kwargs

        resolved_tier = _TIER_ALIASES.get(tier, tier)
        merged.update(tier_env_kwargs(task, resolved_tier, env_cls=env_cls))
    merged.update(kwargs)
    env = env_cls(num_envs=num_envs, backend=backend, seed=seed, **merged)

    if residual_wrapper:
        from algorithms.baselines.baselines import build_baseline
        from algorithms.residual.residual_env import ResidualVecEnv

        ctrl = build_baseline(task, env, baseline_variant, design=getattr(env, "controller_design", None))
        env = ResidualVecEnv(env, ctrl, residual_rho=residual_rho, task=task)

    if as_gym:
        from algorithms.adapters.gym_adapter import GymVectorAdapter

        env = GymVectorAdapter(env)
    return env


def register_gym_envs(prefix: str = "AerospaceRL") -> list[str]:
    """Register all 10 tasks with ``gymnasium`` (when installed) under ``<prefix>/<task>-v0``."""
    import gymnasium as gym

    registered = []
    for task_id in sorted(ENV_REGISTRY):
        gym_id = f"{prefix}/{task_id}-v0"
        if gym_id not in gym.envs.registry:
            gym.register(
                id=gym_id,
                entry_point="environments:make",
                kwargs={"task": task_id, "as_gym": True},
            )
        registered.append(gym_id)
    return registered
