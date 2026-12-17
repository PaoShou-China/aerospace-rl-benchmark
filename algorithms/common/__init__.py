"""Shared algorithm-agnostic helpers (observation extraction, true-done, init hooks)."""
from .rollout_utils import (
    compute_true_done,
    extract_policy_obs,
    zero_init_actor_critic_output,
)

__all__ = [
    "compute_true_done",
    "extract_policy_obs",
    "zero_init_actor_critic_output",
]
