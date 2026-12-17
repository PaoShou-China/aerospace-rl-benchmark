"""Shared waypoint accounting and geometry helpers for QuadX, Fixedwing, and Quadplane.

Unifies per-replica 1-D ``completed_metrics`` across all waypoint tasks so
``FirstEpisodes`` and ``scripts/eval.py`` record identical per-replica metrics
across all 10 benchmark environments (replacing legacy 0-D scalar counters).
"""
from __future__ import annotations

import torch

from .base_env import BaseEnv
from .dynamics import COMPUTE_DTYPE

WAYPOINT_METRIC_KEYS = ("waypoints_reached", "crashes", "out_of_bounds", "timeouts")


def init_waypoint_metrics(env) -> dict[str, torch.Tensor]:
    """Allocate per-replica 1-D ``completed_metrics`` matching all other benchmark envs."""
    return {k: torch.zeros_like(env.returns) for k in WAYPOINT_METRIC_KEYS}


def waypoint_stats(env, done: torch.Tensor):
    """Update per-replica cumulative waypoint metrics and return logger means."""
    reached_vec = torch.where(done, env.target_index, 0).to(COMPUTE_DTYPE)
    crashes_vec = (done & env.collision).to(COMPUTE_DTYPE)
    oob_vec = (done & env.out_of_bounds).to(COMPUTE_DTYPE)
    timeouts_vec = (done & env.truncated & ~env.complete & ~env.terminated).to(COMPUTE_DTYPE)

    env.completed_metrics["waypoints_reached"].add_(reached_vec)
    env.completed_metrics["crashes"].add_(crashes_vec)
    env.completed_metrics["out_of_bounds"].add_(oob_vec)
    env.completed_metrics["timeouts"].add_(timeouts_vec)

    n = done.sum().clamp_min(1)
    return (
        (done & env.complete).to(COMPUTE_DTYPE).sum() / n,
        reached_vec.sum() / n,
        crashes_vec.sum() / n,
        oob_vec.sum() / n,
        timeouts_vec.sum() / n,
    )


class WaypointEnv(BaseEnv):
    """Common base for 4-waypoint aerospace navigation tasks."""

    def _episode_stats(self, done):
        return waypoint_stats(self, done)
