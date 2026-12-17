"""E4: Off-Policy FlashSAC Cross-Check under the `rsl-rl` Runner Framework.

What this script does
---------------------
Trains and evaluates `FlashSAC` (`algorithms/flash_sac/runner.py`, wired into
`algorithms/train_utils.py` via `algo="flash_sac"` and `RslVecEnv`) on 4
representative tasks:
    `docking`, `rendezvous`, `quadx`, `fixedwing`.

Because FlashSAC uses the exact same `RslVecEnv` / `run_training()` /
`checkpoint.pt` / `config.json` / `run.json` pipeline as PPO, checkpoints can
also be evaluated directly with `scripts/eval.py` and `scripts/eval_control_quality.py`.

Output: `results/offpolicy_crosscheck/summary.json` (unified benchmark schema).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from algorithms.train_utils import run_training
from environments.common.tiers import tier_env_kwargs
from scripts._benchmark_common import (
    FORMAL_EVAL_SEEDS,
    FORMAL_TRAIN_SEEDS,
    aggregate_per_seed,
    build_run_provenance,
    build_summary_payload,
    is_valid_eval_json,
    resolve_env_cls as _resolve_env_cls,
    write_json,
)
from scripts.eval_control_quality import _eval_one_checkpoint

E4_TASKS = ["docking", "rendezvous", "quadx", "fixedwing"]
E4_METHODS = ["flash_sac"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E4: Off-policy FlashSAC cross-check under the rsl-rl runner framework."
    )
    parser.add_argument("--tasks", nargs="*", default=E4_TASKS, choices=E4_TASKS)
    parser.add_argument("--methods", nargs="*", default=E4_METHODS, choices=E4_METHODS)
    parser.add_argument("--tier", default="T0_nominal")
    parser.add_argument("--seeds", nargs="*", type=int, default=FORMAL_TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=FORMAL_EVAL_SEEDS)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument(
        "--updates",
        type=int,
        default=None,
        help="Override per-task calibrated FlashSAC updates (defaults to configs/tasks.py).",
    )
    parser.add_argument("--num-steps-per-env", type=int, default=32)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--out-root", type=Path, default=_ROOT / "results" / "offpolicy_crosscheck"
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.tasks = ["docking"]
        args.methods = ["flash_sac"]
        args.seeds = [11]
        args.eval_seeds = [1011]
        args.num_envs = 32
        args.eval_envs = 16
        args.updates = 2
        args.num_steps_per_env = 8
        args.backend = "gpu" if torch.cuda.is_available() else "cpu"

    total_wall = 0.0
    results: dict[str, dict] = {}

    for task in args.tasks:
        results[task] = {}
        env_cls = _resolve_env_cls(task)
        env_kw = tier_env_kwargs(task, args.tier, env_cls)

        for method in args.methods:
            per_seed = []
            for seed in args.seeds:
                run_dir = args.out_root / task / method / f"seed_{seed}"
                eval_p = run_dir / "eval.json"
                if args.resume and is_valid_eval_json(eval_p):
                    per_seed.append(json.loads(eval_p.read_text(encoding="utf-8")))
                    continue

                from configs.tasks import get_task_spec

                spec = get_task_spec(task)
                task_updates = (
                    int(args.updates)
                    if args.updates is not None
                    else max(1, int(spec.flashsac_transitions // (args.num_envs * args.num_steps_per_env)))
                )
                t0 = time.perf_counter()
                run_training(
                    task,
                    env_cls,
                    num_envs=args.num_envs,
                    updates=task_updates,
                    seed=seed,
                    backend=args.backend,
                    out_dir=run_dir,
                    resume=False,
                    clean=True,
                    algo="flash_sac",
                    env_kwargs=env_kw,
                    num_steps_per_env=args.num_steps_per_env,
                    **({"batch_size": 256} if args.smoke_test else {}),
                )
                train_dt = time.perf_counter() - t0
                total_wall += train_dt

                cfg_p = run_dir / "config.json"
                cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
                rec = _eval_one_checkpoint(
                    task,
                    run_dir / "checkpoint.pt",
                    cfg,
                    args.eval_seeds,
                    args.eval_envs,
                    args.backend,
                    args.tier,
                )
                rec["seed"] = int(seed)
                write_json(eval_p, rec)
                write_json(
                    run_dir / "run.json",
                    build_run_provenance(
                        task=task,
                        method=method,
                        seed=seed,
                        eval_seeds=args.eval_seeds,
                        tier=args.tier,
                        train_wall_seconds=train_dt,
                    ),
                )
                per_seed.append(rec)

            results[task][method] = aggregate_per_seed(per_seed)

    summary = build_summary_payload(
        results=results,
        train_seeds=args.seeds,
        eval_seeds=args.eval_seeds,
        total_wall_seconds=total_wall,
    )
    write_json(args.out_root / "summary.json", summary)
    print(f"[E4 FlashSAC rsl-rl] Wrote {args.out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
