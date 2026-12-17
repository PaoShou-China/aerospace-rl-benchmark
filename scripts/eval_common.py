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
    """Run unbiased first-episode deterministic evaluation with 4-axis physical metrics.

    Saturation and action smoothness are measured strictly on the first active
    episode of each replica (no cross-reset jumps, no short-episode bias) and
    on the actual applied actuator command (``env.last_applied`` for
    ``ResidualVecEnv``, otherwise the policy output).
    """
    cohort = FirstEpisodes(env)
    obs = env.get_observations()
    n_envs = int(env.num_envs)
    dev = torch.device(env.device)
    alive = torch.ones(n_envs, dtype=torch.bool, device=dev)
    sat_sum = torch.zeros((), device=dev, dtype=torch.float64)
    sat_count = torch.zeros((), device=dev, dtype=torch.float64)
    smooth_sum = torch.zeros((), device=dev, dtype=torch.float64)
    smooth_count = torch.zeros((), device=dev, dtype=torch.float64)
    prev_act = None
    steps = 0

    start = time.perf_counter()
    with torch.no_grad():
        while steps < max_steps:
            actions = policy_fn(obs)
            obs, _, term, trunc, _ = env.step(actions)
            applied = getattr(env, "last_applied", actions).to(torch.float32)
            alive_f = alive.to(torch.float64)
            n_alive = alive_f.sum()
            if n_alive > 0:
                sat_per_env = (applied.abs() > sat_threshold).to(torch.float64).mean(dim=-1)
                sat_sum += (sat_per_env * alive_f).sum()
                sat_count += n_alive
                if prev_act is not None:
                    diff = (applied - prev_act).norm(dim=-1).to(torch.float64)
                    smooth_sum += (diff * alive_f).sum()
                    smooth_count += n_alive
            prev_act = applied.clone()
            done = term | trunc
            alive = alive & ~done
            if on_done is not None:
                on_done(done)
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
            "actuator_saturation_frac": round(
                float(sat_sum.item()) / max(float(sat_count.item()), 1.0), 5
            ),
            "action_smoothness": round(
                float(smooth_sum.item()) / max(float(smooth_count.item()), 1.0), 5
            ),
            "task_metrics": task_metrics,
            "repro": collect_repro_metadata(),
        }
    )
    return out
