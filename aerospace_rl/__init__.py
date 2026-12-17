"""AerospaceRL: GPU-native vectorized aerospace control benchmark (RSL-RL interface).

Top-level public namespace unifying environment construction, task metadata,
policy loading, and reproducibility helpers::

    import aerospace_rl

    print(aerospace_rl.list_tasks())
    env = aerospace_rl.make("rocket", num_envs=1024, backend="gpu", tier="T1", as_rsl=True)
"""
from __future__ import annotations

from configs.tasks import TASK_SPECS, TaskSpec, get_task_spec

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "TASK_SPECS",
    "TaskSpec",
    "get_task_spec",
    "list_tasks",
    "make",
    "load_policy",
    "collect_repro_metadata",
    "MetricLogger",
]


def list_tasks() -> list[str]:
    """Return sorted list of all 10 AerospaceRL benchmark task IDs."""
    return sorted(TASK_SPECS)


def make(
    task: str,
    num_envs: int = 1024,
    backend: str = "gpu",
    seed: int = 7,
    *,
    tier: str | None = None,
    residual_wrapper: bool = False,
    residual_rho: float = 0.05,
    baseline_variant: str | None = None,
    as_rsl: bool = False,
    **kwargs,
):
    """Construct a GPU-native AerospaceRL environment (optionally RSL-RL or Residual wrapped)."""
    from environments import make as _make

    return _make(
        task,
        num_envs=num_envs,
        backend=backend,
        seed=seed,
        tier=tier,
        residual_wrapper=residual_wrapper,
        residual_rho=residual_rho,
        baseline_variant=baseline_variant,
        as_rsl=as_rsl,
        **kwargs,
    )


def load_policy(*args, **kwargs):
    """Load any trained AerospaceRL checkpoint into a deterministic callable."""
    from algorithms.common.policy_io import load_policy as _load

    return _load(*args, **kwargs)


def collect_repro_metadata(*args, **kwargs):
    """Collect git/torch/cuda/genesis provenance for reproducible run reports."""
    from algorithms.common.logging_utils import collect_repro_metadata as _collect

    return _collect(*args, **kwargs)


def MetricLogger(*args, **kwargs):
    """Construct an append-only structured ``metrics.jsonl`` logger."""
    from algorithms.common.logging_utils import MetricLogger as _Logger

    return _Logger(*args, **kwargs)
