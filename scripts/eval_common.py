"""Unified task registry and 4-axis deterministic evaluation loop for all scripts.

Single source of truth for:
  * ``ENVS``: derived directly from ``environments.ENV_REGISTRY`` (eliminates
    duplicated task->class dictionaries across eval.py and baseline_eval.py).
  * ``run_deterministic_eval``: shared unbiased first-episode evaluation loop
    recording safety, physical task metrics, actuator saturation fraction,
    action smoothness ||Delta u||_2, and per-step wall-clock latency (ms/step)
    identically for Classical GNC, PPO, FlashSAC, BC, and Residual RL.
"""
from __future__ import annotations

import time
from typing import Callable

import torch

from algorithms.common.logging_utils import collect_repro_metadata
from environments import ENV_REGISTRY
from scripts.first_episode import FirstEpisodes

ENVS = {name: cls for name, (cls, _meta) in ENV_REGISTRY.items()}


def run_deterministic_eval(
    env,
    policy_fn: Callable,
    *,
    max_steps: int = 20000,
    on_done: Callable[[torch.Tensor], None] | None = None,
    sat_threshold: float = 0.95,
) -> dict:
    """Run unbiased first-episode deterministic evaluation with 4-axis physical metrics."""
    cohort = FirstEpisodes(env)
    obs = env.get_observations()
    sat_sum = torch.zeros((), device=env.device, dtype=torch.float64)
    smooth_sum = torch.zeros((), device=env.device, dtype=torch.float64)
    prev_act = None
    steps = 0

    start = time.perf_counter()
    with torch.no_grad():
        while steps < max_steps:
            actions = policy_fn(obs)
            act_f = actions.to(torch.float32)
            sat_sum += (act_f.abs() > sat_threshold).to(torch.float64).mean()
            if prev_act is not None:
                smooth_sum += (act_f - prev_act).norm(dim=-1).to(torch.float64).mean()
            prev_act = act_f.clone()
            obs, _, term, trunc, _ = env.step(actions)
            if on_done is not None:
                on_done(term | trunc)
            steps += 1
            cohort.update(env)
            if steps % 32 == 0 and cohort.finished():
                break
    wall = time.perf_counter() - start

    out = cohort.report()
    n = max(out["episodes_finished"], 1)
    task_metrics = {k: v / n for k, v in out["metric_counts"].items()}
    m = max(out["episodes_completed_total"], 1)
    task_metrics.update({k: v / m for k, v in out["global_metric_counts"].items()})

    out.update(
        {
            "env_steps": steps,
            "eval_wall_seconds": wall,
            "eval_step_ms": round(1000.0 * wall / max(steps, 1), 4),
            "actuator_saturation_frac": round(float(sat_sum.item()) / max(steps, 1), 5),
            "action_smoothness": round(float(smooth_sum.item()) / max(steps - 1, 1), 5),
            "task_metrics": task_metrics,
            "repro": collect_repro_metadata(),
        }
    )
    return out
