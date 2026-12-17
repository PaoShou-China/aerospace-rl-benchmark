"""Export observation-isolated classical GNC expert datasets for Offline RL / IL.

Generates standardized, self-describing ``.npz`` trajectory datasets (plus a
companion ``.meta.json``) directly from any of the 10 AerospaceRL environments
and 30 classical GNC controllers — turning the suite into a ready-to-use
Offline RL / Imitation Learning benchmark (IQL, CQL, Diffusion Policy, BC).

Handles vector-env auto-reset cleanly using ``extras["terminal_observations"]``
so ``next_obs`` never aliases the post-reset state of the next episode.

Usage:
    python scripts/export_expert_dataset.py docking --episodes 64 --out datasets/docking_gnc.npz
    python scripts/export_expert_dataset.py satellite --tier T1_realistic_dr --episodes 128 --backend gpu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from algorithms.baselines.baselines import build_baseline  # noqa: E402
from algorithms.common.logging_utils import collect_repro_metadata  # noqa: E402
from algorithms.common.rollout_utils import extract_policy_obs  # noqa: E402
from environments import ENV_REGISTRY, make  # noqa: E402
from environments.common.tiers import VALID_TIERS, tier_env_kwargs  # noqa: E402


def export_expert_dataset(
    task: str,
    out_path: str | Path,
    *,
    num_episodes: int = 64,
    num_envs: int = 32,
    backend: str = "gpu",
    seed: int = 7,
    tier: str = "T0_nominal",
    baseline_variant: str | None = None,
    only_successful: bool = False,
) -> dict:
    """Roll out a classical GNC controller and save transitions to ``out_path`` (.npz)."""
    env_cls = ENV_REGISTRY[task][0]
    env_kw = tier_env_kwargs(task, tier, env_cls)
    env = make(task, num_envs=num_envs, backend=backend, seed=seed, as_rsl=False, **env_kw)
    ctrl = build_baseline(task, env, baseline_variant)

    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    rew_chunks: list[np.ndarray] = []
    next_obs_chunks: list[np.ndarray] = []
    term_chunks: list[np.ndarray] = []
    trunc_chunks: list[np.ndarray] = []
    ep_id_chunks: list[np.ndarray] = []

    ep_ids = np.arange(num_envs, dtype=np.int64)
    next_ep_id = num_envs
    finished_episodes = 0
    finished_successes = 0
    ep_success_map: dict[int, bool] = {}

    max_steps = int(getattr(env, "max_episode_length", 1200)) * max(2, (num_episodes // num_envs) + 3)

    try:
        obs_td = env.get_observations()
        with torch.no_grad():
            for _ in range(max_steps):
                if finished_episodes >= num_episodes:
                    break
                obs_cur = extract_policy_obs(obs_td, clone=True)
                act = ctrl.actions(obs_td).to(device=env.device, dtype=torch.float32)
                next_obs_td, rew, term, trunc, extras = env.step(act)
                done = term | trunc

                next_obs = extract_policy_obs(next_obs_td, clone=True)
                t_obs = (extras or {}).get("terminal_observations")
                if t_obs is not None and bool(done.any()):
                    t_tensor = extract_policy_obs(t_obs, clone=False).to(next_obs.device)
                    next_obs = torch.where(done[:, None], t_tensor, next_obs)

                obs_chunks.append(obs_cur.cpu().numpy())
                act_chunks.append(act.cpu().numpy())
                rew_chunks.append(rew.to(torch.float32).cpu().numpy())
                next_obs_chunks.append(next_obs.cpu().numpy())
                term_chunks.append(term.cpu().numpy())
                trunc_chunks.append(trunc.cpu().numpy())
                ep_id_chunks.append(ep_ids.copy())

                if bool(done.any()):
                    done_np = done.cpu().numpy()
                    # Check per-replica completion flag if exposed by env.
                    comp = getattr(env, "complete", None)
                    # Note: env.step() auto-resets done replicas, so read completed_successes delta
                    # via episode-level success flags when available; fallback to ~term.
                    term_np = term.cpu().numpy()
                    for idx in np.flatnonzero(done_np):
                        eid = int(ep_ids[idx])
                        ep_success_map[eid] = bool(not term_np[idx])
                        finished_episodes += 1
                        if ep_success_map[eid]:
                            finished_successes += 1
                        ep_ids[idx] = next_ep_id
                        next_ep_id += 1
                    ctrl.reset_idx(done)
                obs_td = next_obs_td
    finally:
        env.close()

    obs_arr = np.concatenate(obs_chunks, axis=0)
    act_arr = np.concatenate(act_chunks, axis=0)
    rew_arr = np.concatenate(rew_chunks, axis=0)
    next_obs_arr = np.concatenate(next_obs_chunks, axis=0)
    term_arr = np.concatenate(term_chunks, axis=0)
    trunc_arr = np.concatenate(trunc_chunks, axis=0)
    ep_id_arr = np.concatenate(ep_id_chunks, axis=0)

    # Keep only transitions belonging to completed episodes (and optionally successful ones).
    valid_eids = {
        eid for eid, ok in ep_success_map.items() if (ok or not only_successful)
    }
    keep = np.isin(ep_id_arr, list(valid_eids))
    obs_arr = obs_arr[keep]
    act_arr = act_arr[keep]
    rew_arr = rew_arr[keep]
    next_obs_arr = next_obs_arr[keep]
    term_arr = term_arr[keep]
    trunc_arr = trunc_arr[keep]
    ep_id_arr = ep_id_arr[keep]

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        obs=obs_arr,
        actions=act_arr,
        rewards=rew_arr,
        next_obs=next_obs_arr,
        terminated=term_arr,
        truncated=trunc_arr,
        episode_id=ep_id_arr,
    )
    meta = {
        "task": task,
        "tier": tier,
        "baseline": baseline_variant or getattr(ctrl, "name", type(ctrl).__name__),
        "seed": int(seed),
        "only_successful": bool(only_successful),
        "episodes_collected": int(finished_episodes),
        "episodes_kept": int(len(valid_eids)),
        "success_rate": round(finished_successes / max(finished_episodes, 1), 6),
        "num_transitions": int(obs_arr.shape[0]),
        "obs_dim": int(obs_arr.shape[-1]),
        "act_dim": int(act_arr.shape[-1]),
        "repro": collect_repro_metadata(),
    }
    meta_path = out_p.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Export classical GNC expert datasets (.npz) for Offline RL / IL.")
    ap.add_argument("task", choices=sorted(ENV_REGISTRY.keys()))
    ap.add_argument("--out", type=Path, required=True, help="Output .npz path.")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tier", default="T0_nominal", choices=VALID_TIERS)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--only-successful", action="store_true")
    args = ap.parse_args()

    meta = export_expert_dataset(
        args.task,
        args.out,
        num_episodes=args.episodes,
        num_envs=args.num_envs,
        backend=args.backend,
        seed=args.seed,
        tier=args.tier,
        baseline_variant=args.baseline,
        only_successful=args.only_successful,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
