"""Unified policy loader and algorithm registry for deterministic evaluation & audits.

Eliminates scattered ``if algo == ...`` branching across ``scripts/eval.py`` and
audit tools: given any trained run directory (PPO, BC->PPO, BC-Stable, Residual
PPO, FlashSAC, Residual FlashSAC, Gain-Scheduling), ``load_policy()`` reconstructs
the matching runner/actor and returns a uniform ``policy(obs) -> action`` callable.
"""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Callable

import torch


def _restore_init_std(cfg: dict) -> dict:
    init_std = cfg.get("actor", {}).get("distribution_cfg", {}).get("init_std")
    if isinstance(init_std, list):
        cfg["actor"]["distribution_cfg"]["init_std"] = torch.tensor(init_std)
    return cfg


def load_policy(
    task: str,
    run_dir: str | Path,
    env,
    *,
    checkpoint: str | Path | None = None,
    device: str | torch.device | None = None,
    performance: bool = False,
) -> tuple[Callable, list[str], dict]:
    """Load any trained AerospaceRL checkpoint into a deterministic callable.

    Returns
    -------
    (policy_fn, performance_paths, cfg)
    """
    out = Path(run_dir)
    ckpt = Path(checkpoint) if checkpoint is not None else (out / "checkpoint.pt")
    if not ckpt.exists():
        raise FileNotFoundError(f"missing checkpoint: {ckpt}")
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    _restore_init_std(cfg)

    dev = str(device or env.device)
    algo = str(cfg.get("algo", "ppo")).lower()
    performance_paths: list[str] = []

    if algo in ("flash_sac", "flashsac"):
        from algorithms.flash_sac import FlashSACRunner
        from algorithms.train_utils import RslVecEnv

        _tb_dir = tempfile.TemporaryDirectory(prefix="eval_tb_")
        runner = FlashSACRunner(RslVecEnv(env), copy.deepcopy(cfg), log_dir=_tb_dir.name, device=dev)
        runner.load(str(ckpt), map_location=dev)
        policy = runner.get_inference_policy(device=dev)
        performance_paths.append("flash_sac_eval")
        return policy, performance_paths, cfg

    # Default: RSL-RL PPO / KLAnchorPPO
    from algorithms.train_utils import RslVecEnv
    from rsl_rl.runners import OnPolicyRunner

    _tb_dir = tempfile.TemporaryDirectory(prefix="eval_tb_")
    runner = OnPolicyRunner(RslVecEnv(env), copy.deepcopy(cfg), log_dir=_tb_dir.name, device=dev)
    runner.load(str(ckpt))
    actor = runner.alg.actor.eval()
    policy = actor
    if performance:
        from algorithms.inference import InferencePolicy
        from algorithms.performance import enable_environment
        from environments import ENV_REGISTRY

        policy = InferencePolicy(actor)
        performance_paths.append(policy.backend + "_inference")
        if torch.device(dev).type == "cuda" and type(env) in {c for c, _ in ENV_REGISTRY.values()}:
            performance_paths += enable_environment(env, compile_step=False, compile_aerodynamics=False)
    return policy, performance_paths, cfg
