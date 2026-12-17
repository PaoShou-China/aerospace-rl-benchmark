"""E3: `T1_realistic_dr` Robustness Recovery across 5 Atmospheric Tasks.

What this script does
---------------------
Evaluates classical GNC degradation under `T1_realistic_dr` (realistic
aerodynamics + domain randomization via `environments/common/tiers.py`) and
measures robustness recovery for `ppo_scratch` and `residual_ppo` (rho=0.05)
on the 5 atmospheric tasks:
    `rocket`, `missile`, `quadx`, `quadplane`, `quadx_track`.

Key properties
--------------
- Strictly resumable (`--resume`, default True): skips any `(task, method, seed)`
  that already has a valid `eval.json`.
- Records `run.json` provenance (`git_sha`, `git_dirty`, `train_wall_seconds`,
  `tier="T1_realistic_dr"`, `seed`, `eval_seeds`).
- Supports `--smoke-test` (1 task, 1 seed, 2 updates, 32 envs) for < 2 min
  end-to-end verification.
- Outputs the unified benchmark schema to `results/tier_robustness/summary.json`.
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

from algorithms.baselines.baselines import build_baseline
from algorithms.train_utils import run_training
from environments.common.tiers import tier_env_kwargs
from scripts._benchmark_common import (
    FORMAL_EVAL_SEEDS,
    FORMAL_TRAIN_SEEDS,
    aggregate_per_seed,
    build_run_provenance,
    build_summary_payload,
    evaluate_policy_telemetry,
    is_valid_eval_json,
    resolve_env_cls as _resolve_env_cls,
    write_json,
)
from scripts.eval_control_quality import _eval_one_checkpoint

E3_TASKS = ["rocket", "missile", "quadx", "quadplane", "quadx_track"]
E3_METHODS = ["gnc_default", "ppo_scratch", "residual_ppo"]


def _eval_gnc_default(
    task: str,
    tier: str,
    eval_seeds: list[int],
    num_envs: int,
    backend: str,
) -> dict:
    """Evaluate the default classical GNC baseline deterministically under `tier`."""
    env_cls = _resolve_env_cls(task)
    env_kw = tier_env_kwargs(task, tier, env_cls)
    per_eval = []
    for es in eval_seeds:
        torch.manual_seed(es)
        env = env_cls(num_envs=num_envs, backend=backend, seed=es, **env_kw)
        try:
            ctl = build_baseline(task, env)
            m = evaluate_policy_telemetry(task, env, ctl.actions, reset_fn=ctl.reset_idx)
            m["eval_seed"] = int(es)
            per_eval.append(m)
        finally:
            env.close()
    agg = aggregate_per_seed(per_eval)
    return {
        "seed": 0,
        "success_rate": agg["success_rate_mean"],
        "return_mean": agg["return_mean"],
        "violation_rate": agg["violation_rate_mean"],
        "action_smoothness_l2": agg["action_smoothness_l2_mean"],
        "saturation_fraction": agg["saturation_fraction_mean"],
        "physical_metrics": agg["physical_metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: T1_realistic_dr robustness recovery.")
    parser.add_argument("--tasks", nargs="*", default=E3_TASKS, choices=E3_TASKS)
    parser.add_argument("--methods", nargs="*", default=E3_METHODS, choices=E3_METHODS)
    parser.add_argument("--tier", default="T1_realistic_dr")
    parser.add_argument("--seeds", nargs="*", type=int, default=FORMAL_TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=FORMAL_EVAL_SEEDS)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--out-root", type=Path, default=_ROOT / "results" / "tier_robustness")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.tasks = ["quadx"]
        args.methods = ["gnc_default", "ppo_scratch", "residual_ppo"]
        args.seeds = [11]
        args.eval_seeds = [1011]
        args.num_envs = 32
        args.eval_envs = 16
        args.updates = 2
        args.backend = "gpu" if torch.cuda.is_available() else "cpu"

    total_wall = 0.0
    results: dict[str, dict] = {}

    for task in args.tasks:
        results[task] = {}
        env_cls = _resolve_env_cls(task)
        env_kw = tier_env_kwargs(task, args.tier, env_cls)

        for method in args.methods:
            if method == "gnc_default":
                run_dir = args.out_root / task / method / "seed_0"
                eval_p = run_dir / "eval.json"
                if args.resume and is_valid_eval_json(eval_p):
                    rec = json.loads(eval_p.read_text(encoding="utf-8"))
                else:
                    t0 = time.perf_counter()
                    rec = _eval_gnc_default(
                        task, args.tier, args.eval_seeds, args.eval_envs, args.backend
                    )
                    dt = time.perf_counter() - t0
                    total_wall += dt
                    write_json(eval_p, rec)
                    write_json(
                        run_dir / "run.json",
                        build_run_provenance(
                            task=task,
                            method=method,
                            seed=0,
                            eval_seeds=args.eval_seeds,
                            tier=args.tier,
                            train_wall_seconds=dt,
                        ),
                    )
                results[task][method] = aggregate_per_seed([rec])
                continue

            per_seed = []
            for seed in args.seeds:
                run_dir = args.out_root / task / method / f"seed_{seed}"
                eval_p = run_dir / "eval.json"
                if args.resume and is_valid_eval_json(eval_p):
                    rec = json.loads(eval_p.read_text(encoding="utf-8"))
                    per_seed.append(rec)
                    continue

                if method == "residual_ppo":
                    from algorithms.residual.residual_env import ResidualVecEnv

                    def _wrap(e, _t=task):
                        return ResidualVecEnv(
                            e, build_baseline(_t, e), residual_rho=0.05, task=_t
                        )

                    extra_cfg = {
                        "residual": {
                            "enabled": True,
                            "residual_rho": 0.05,
                            "residual_squash": "tanh",
                        }
                    }
                else:
                    _wrap = None
                    extra_cfg = None
                t0 = time.perf_counter()
                run_training(
                    task,
                    env_cls,
                    num_envs=args.num_envs,
                    updates=args.updates,
                    seed=seed,
                    backend=args.backend,
                    out_dir=run_dir,
                    resume=False,
                    clean=True,
                    env_wrapper=_wrap,
                    extra_config=extra_cfg,
                    env_kwargs=env_kw,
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
    print(f"[E3] Wrote {args.out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
