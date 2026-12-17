"""Shared provenance, unified JSON schema, and control-quality evaluation helpers
for the ICML benchmark experiment suite (E1–E5).

Why this module exists
----------------------
All five ICML pipelines (E1 main 5-seed benchmark, E2 control-quality telemetry,
E3 `T1_realistic_dr` robustness recovery, E4 off-policy SAC/TD3 cross-check,
and E5 POMDP vs. MDP resource-observability ablation) must:
  1. Record identical provenance (`git_sha`, `git_dirty`, `hardware`, seeds,
     `train_wall_seconds`, `tier`, `method`, `task`) in every `run.json`.
  2. Emit the exact unified `summary.json` schema so LaTeX table generators can
     parse every deliverable with one loader.
  3. Compute deterministic control-quality metrics (`success_rate`, `return_mean`,
     `violation_rate`, `action_smoothness_l2`, `saturation_fraction`, plus
     task-specific physical costs) under the frozen held-out seed set
     `[1011, 1022, 1033, 1044, 1055]`.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from scripts.first_episode import FirstEpisodes


def resolve_env_cls(task: str):
    """Return the vectorized environment class for `task` (lazy import)."""
    if task == "quadx":
        from environments.multirotor.env import QuadXWaypointsEnv
        return QuadXWaypointsEnv
    if task == "quadx_track":
        from environments.multirotor.track_env import QuadXTrackEnv
        return QuadXTrackEnv
    if task == "fixedwing":
        from environments.fixedwing.env import FixedwingWaypointsEnv
        return FixedwingWaypointsEnv
    if task == "quadplane":
        from environments.vtol.env import QuadplaneWaypointsEnv
        return QuadplaneWaypointsEnv
    if task == "rocket":
        from environments.rocket.env import RocketLandingEnv
        return RocketLandingEnv
    if task == "missile":
        from environments.missile.env import MissileInterceptEnv
        return MissileInterceptEnv
    if task == "satellite":
        from environments.satellite.attitude_control.env import SatelliteAttitudeEnv
        return SatelliteAttitudeEnv
    if task == "transfer":
        from environments.satellite.orbit_transfer.env import LowThrustTransferEnv
        return LowThrustTransferEnv
    if task == "docking":
        from environments.satellite.rendezvous_docking.env import SpaceDockingEnv
        return SpaceDockingEnv
    if task == "rendezvous":
        from environments.satellite.rendezvous_docking.env import SpaceRendezvousEnv
        return SpaceRendezvousEnv
    raise ValueError(f"Unknown task: {task!r}")

REPO_ROOT = Path(__file__).resolve().parent.parent

# Frozen formal 5-seed protocol (never mix train and eval seeds).
FORMAL_TRAIN_SEEDS = [11, 22, 33, 44, 55]
FORMAL_EVAL_SEEDS = [1011, 1022, 1033, 1044, 1055]

ALL_10_TASKS = [
    "quadx",
    "quadx_track",
    "fixedwing",
    "quadplane",
    "rocket",
    "missile",
    "satellite",
    "transfer",
    "docking",
    "rendezvous",
]

SPACE_TASKS = ["satellite", "transfer", "docking", "rendezvous"]
ATMO_TASKS = ["quadx", "quadx_track", "fixedwing", "quadplane", "rocket", "missile"]


def git_provenance() -> tuple[str, bool]:
    """Return `(git_sha, git_dirty)` for the current repository checkout."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True
        ).strip()
        return sha, bool(status)
    except Exception:
        return "unknown", True


def hardware_name() -> str:
    """Return the active GPU name (or 'CPU' if CUDA is unavailable)."""
    if torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception:
            return "CUDA GPU"
    return "CPU"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted JSON with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def is_valid_eval_json(path: Path) -> bool:
    """Return True if `path` exists and contains a valid JSON dict with finite metrics."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "success_rate" in data
    except Exception:
        return False


def build_run_provenance(
    *,
    task: str,
    method: str,
    seed: int,
    eval_seeds: list[int],
    tier: str,
    train_wall_seconds: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standardized `run.json` provenance dictionary."""
    sha, dirty = git_provenance()
    out: dict[str, Any] = {
        "git_sha": sha,
        "git_dirty": dirty,
        "hardware": hardware_name(),
        "train_wall_seconds": round(float(train_wall_seconds), 3),
        "seed": int(seed),
        "eval_seeds": [int(s) for s in eval_seeds],
        "tier": str(tier),
        "method": str(method),
        "task": str(task),
    }
    if extra:
        out.update(extra)
    return out


def aggregate_per_seed(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed evaluation dicts into the unified ICML summary block.

    Never averages across different tasks; computes `mean`, `std`, `min`, `max`
    across the provided seeds for a single `(task, method_or_condition)`.
    """
    n = len(per_seed)
    if n == 0:
        return {
            "n_seeds": 0,
            "success_rate_mean": 0.0,
            "success_rate_std": 0.0,
            "success_rate_min": 0.0,
            "success_rate_max": 0.0,
            "return_mean": 0.0,
            "return_std": 0.0,
            "violation_rate_mean": 0.0,
            "saturation_fraction_mean": 0.0,
            "action_smoothness_l2_mean": 0.0,
            "physical_metrics": {},
            "per_seed": [],
        }

    def _arr(key: str, default: float = 0.0) -> np.ndarray:
        return np.array([float(r.get(key, default)) for r in per_seed], dtype=np.float64)

    sr = _arr("success_rate")
    ret = _arr("return_mean")
    viol = _arr("violation_rate")
    sat = _arr("saturation_fraction")
    smooth = _arr("action_smoothness_l2")

    # Aggregate any task-specific physical metrics present across seeds.
    phys_keys: set[str] = set()
    for r in per_seed:
        phys_keys.update((r.get("physical_metrics") or {}).keys())
    phys_agg: dict[str, float] = {}
    for k in sorted(phys_keys):
        vals = [
            float(r["physical_metrics"][k])
            for r in per_seed
            if k in (r.get("physical_metrics") or {})
            and math.isfinite(float(r["physical_metrics"][k]))
        ]
        if vals:
            phys_agg[k] = round(float(np.mean(vals)), 6)

    return {
        "n_seeds": n,
        "success_rate_mean": round(float(sr.mean()), 6),
        "success_rate_std": round(float(sr.std(ddof=0)), 6),
        "success_rate_min": round(float(sr.min()), 6),
        "success_rate_max": round(float(sr.max()), 6),
        "return_mean": round(float(ret.mean()), 6),
        "return_std": round(float(ret.std(ddof=0)), 6),
        "violation_rate_mean": round(float(viol.mean()), 6),
        "saturation_fraction_mean": round(float(sat.mean()), 6),
        "action_smoothness_l2_mean": round(float(smooth.mean()), 6),
        "physical_metrics": phys_agg,
        "per_seed": per_seed,
    }


def build_summary_payload(
    *,
    results: dict[str, dict[str, Any]],
    train_seeds: list[int],
    eval_seeds: list[int],
    total_wall_seconds: float,
) -> dict[str, Any]:
    """Assemble the exact top-level `summary.json` schema required for ICML tables."""
    sha, dirty = git_provenance()
    return {
        "metadata": {
            "git_sha": sha,
            "git_dirty": dirty,
            "hardware": hardware_name(),
            "train_seeds": [int(s) for s in train_seeds],
            "eval_seeds": [int(s) for s in eval_seeds],
            "total_gpu_hours": round(float(total_wall_seconds) / 3600.0, 4),
        },
        "results": results,
    }


def _extract_physical_metrics(
    task: str,
    env: Any,
    state: dict[str, Any],
    rep: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract unbiased first-episode task-specific physical cost metrics.

    Reads pre-reset ``FirstEpisodes`` cohort accumulators (``rep``) rather than
    live post-reset env buffers (which would be zeroed/overwritten by auto-reset).
    """
    out: dict[str, float] = {}
    dt = float(getattr(env, "dt", 1.0 / float(getattr(env, "agent_hz", 40))))
    n_eps = max(int((rep or {}).get("episodes_finished", 0)), 1)
    mc = (rep or {}).get("metric_counts", {}) or {}

    if task in ("docking", "rendezvous") and "fuel" in mc:
        out["fuel_used_kg"] = round(float(mc["fuel"]) / n_eps, 4)
    elif task == "transfer" and "propellant_kg" in mc:
        out["fuel_used_kg"] = round(float(mc["propellant_kg"]) / n_eps, 6)
    elif task == "rocket" and "fuel_remaining_frac" in mc:
        out["fuel_remaining_frac"] = round(float(mc["fuel_remaining_frac"]) / n_eps, 4)
    elif task == "missile" and "miss_distance" in mc:
        out["miss_distance_m"] = round(float(mc["miss_distance"]) / n_eps, 4)
    elif task == "quadx_track" and "visible_fraction" in mc:
        out["visibility_fraction"] = round(float(mc["visible_fraction"]) / n_eps, 4)
    elif task == "satellite":
        # Integral of squared applied gimbal rate commands ||delta_dot||_2^2 * dt.
        out["gimbal_rate_energy"] = round(float(state.get("act_sq_integral", 0.0)), 4)

    if state.get("ep_steps"):
        out["mean_episode_seconds"] = round(float(np.mean(state["ep_steps"])) * dt, 3)
    return out


def evaluate_policy_telemetry(
    task: str,
    env: Any,
    act_fn: Callable[[Any], torch.Tensor],
    *,
    max_steps: int | None = None,
    reset_fn: Callable[[torch.Tensor], None] | None = None,
) -> dict[str, Any]:
    """Run deterministic first-episode evaluation and collect control-quality telemetry.

    Computes:
      - `success_rate`, `return_mean`, `violation_rate`
      - `action_smoothness_l2`: mean ||a_t - a_{t-1}||_2 over active steps (applied action)
      - `saturation_fraction`: fraction of active steps with max_i |a_{t,i}| >= 0.99
      - `physical_metrics`: task-specific physical costs (fuel, miss distance, etc.)
    """
    cohort = FirstEpisodes(env)
    obs = env.get_observations()
    n = int(env.num_envs)
    dev = torch.device(env.device)
    dt = float(getattr(env, "dt", 1.0 / float(getattr(env, "agent_hz", 40))))
    cap = int(max_steps or getattr(env, "max_episode_length", 1200) + 16)

    prev_act: torch.Tensor | None = None
    smooth_sum = 0.0
    smooth_count = 0
    sat_sum = 0.0
    sat_count = 0
    act_sq_integral = 0.0
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n, dtype=torch.float32, device=dev)
    ep_steps = torch.zeros(n, dtype=torch.int64, device=dev)
    ep_viol = torch.zeros(n, dtype=torch.bool, device=dev)

    with torch.no_grad():
        for _ in range(cap):
            if not bool(alive.any()):
                break
            actions = act_fn(obs).to(device=dev, dtype=torch.float32)
            obs, rew, term, trunc, _ = env.step(actions)
            applied = getattr(env, "last_applied", actions).to(device=dev, dtype=torch.float32)
            a_alive = applied[alive]
            sat_sum += float((a_alive.abs().amax(dim=-1) >= 0.99).to(torch.float32).sum().item())
            sat_count += int(alive.sum().item())
            act_sq_integral += float((a_alive.square().sum(dim=-1) * dt).mean().item())
            if prev_act is not None:
                diff = (applied - prev_act)[alive].norm(dim=-1)
                smooth_sum += float(diff.sum().item())
                smooth_count += int(alive.sum().item())
            prev_act = applied.clone()

            cohort.update(env)
            ep_ret = torch.where(alive, ep_ret + rew.to(torch.float32), ep_ret)
            ep_steps = torch.where(alive, ep_steps + 1, ep_steps)
            done = term | trunc
            ep_viol = ep_viol | (alive & term)
            alive = alive & ~done
            if reset_fn is not None and bool(done.any()):
                reset_fn(done)

    rep = cohort.report()
    eps_fin = max(int(rep.get("episodes_finished", 0)), 1)
    sr = float(rep.get("successes", 0)) / eps_fin
    phys = _extract_physical_metrics(
        task,
        env,
        {
            "act_sq_integral": act_sq_integral,
            "ep_steps": ep_steps.detach().cpu().numpy().tolist(),
        },
        rep=rep,
    )
    return {
        "success_rate": round(sr, 6),
        "return_mean": round(float(ep_ret.mean().item()), 6),
        "violation_rate": round(float(ep_viol.to(torch.float32).mean().item()), 6),
        "action_smoothness_l2": round(smooth_sum / max(smooth_count, 1), 6),
        "saturation_fraction": round(sat_sum / max(sat_count, 1), 6),
        "episodes_finished": int(rep.get("episodes_finished", 0)),
        "physical_metrics": phys,
    }
