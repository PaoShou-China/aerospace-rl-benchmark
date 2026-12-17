"""Deterministic cross-commit environment regression probe.

Runs fixed-seed deterministic trajectories across selected tasks, recording
observations, rewards, terminated/truncated/time_outs flags, and completed
counters. When ``--reference <dir>`` is provided, asserts exact bitwise /
numerical consistency against a reference snapshot.

Usage:
    python -m scripts.check_environments results/checks/ref --tasks satellite transfer docking rendezvous
    python -m scripts.check_environments results/checks/new --reference results/checks/ref --tasks satellite transfer docking rendezvous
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

from environments import ENV_REGISTRY, make  # noqa: E402

SPACECRAFT_TASKS = ("satellite", "transfer", "docking", "rendezvous")


def probe_task(task: str, *, num_envs: int, steps: int, backend: str, seed: int) -> dict[str, np.ndarray]:
    """Run a fixed-seed deterministic rollout and return numpy trajectory arrays."""
    torch.manual_seed(seed)
    env = make(task, num_envs=num_envs, backend=backend, seed=seed)
    dev = torch.device(env.device)
    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    obs0 = env.get_observations()["policy"].detach().cpu().numpy().copy()
    obs_list, rew_list, term_list, trunc_list, to_list = [obs0], [], [], [], []

    with torch.no_grad():
        for _ in range(steps):
            act = 2.0 * torch.rand((num_envs, env.num_actions), generator=gen, device=dev) - 1.0
            obs, rew, term, trunc, extras = env.step(act)
            obs_list.append(obs["policy"].detach().cpu().numpy().copy())
            rew_list.append(rew.detach().cpu().numpy().copy())
            term_list.append(term.bool().detach().cpu().numpy().copy())
            trunc_list.append(trunc.bool().detach().cpu().numpy().copy())
            t_out = extras.get("time_outs")
            if t_out is None:
                t_out = torch.zeros_like(trunc, dtype=torch.bool)
            to_list.append(t_out.bool().detach().cpu().numpy().copy())

    env.close()
    return {
        "obs": np.stack(obs_list, axis=0),
        "rew": np.stack(rew_list, axis=0),
        "term": np.stack(term_list, axis=0),
        "trunc": np.stack(trunc_list, axis=0),
        "time_outs": np.stack(to_list, axis=0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic cross-commit environment regression probe.")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--tasks", nargs="*", default=list(SPACECRAFT_TASKS), choices=sorted(ENV_REGISTRY))
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--seed", type=int, default=733)
    ap.add_argument("--atol", type=float, default=1e-6)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    failed = []
    for task in args.tasks:
        data = probe_task(task, num_envs=args.num_envs, steps=args.steps, backend=args.backend, seed=args.seed)
        np.savez_compressed(args.out_dir / f"{task}.npz", **data)
        rec = {
            "obs_shape": list(data["obs"].shape),
            "obs_finite": bool(np.isfinite(data["obs"]).all()),
            "rew_finite": bool(np.isfinite(data["rew"]).all()),
        }
        if not rec["obs_finite"] or not rec["rew_finite"]:
            failed.append(f"{task}: non-finite obs/rew")
        if args.reference is not None:
            ref_path = args.reference / f"{task}.npz"
            if not ref_path.exists():
                failed.append(f"{task}: missing reference {ref_path}")
            else:
                ref = np.load(ref_path)
                diffs = {}
                for k in ("obs", "rew"):
                    d = float(np.max(np.abs(data[k] - ref[k])))
                    diffs[k] = d
                    if d > args.atol:
                        failed.append(f"{task}.{k}: max_abs_diff={d} > {args.atol}")
                for k in ("term", "trunc", "time_outs"):
                    mism = int(np.sum(data[k] != ref[k]))
                    diffs[k] = mism
                    if mism > 0:
                        failed.append(f"{task}.{k}: {mism} flag mismatches")
                rec["diffs"] = diffs
        summary[task] = rec
        print(f"[CHECK] {task:12s} | {json.dumps(rec)}", flush=True)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failed:
        print("REGRESSION FAILURES:", *failed, sep="\n  - ", file=sys.stderr)
        sys.exit(1)
    print("ALL ENVIRONMENT CHECKS PASSED.")


if __name__ == "__main__":
    main()
