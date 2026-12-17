"""E5: POMDP vs. MDP Resource-Observability Ablation (`docking` & `rendezvous`).

What this script does
---------------------
Tests whether exposing remaining fuel & time fractions (`expose_resources=True`,
8-D MDP) improves PPO and Residual-PPO performance over the default 6-D POMDP
(`expose_resources=False`) on `docking` and `rendezvous`.

Conditions per task:
  - `pomdp_6d__ppo_scratch`    (`expose_resources=False`, pure PPO)
  - `mdp_8d__ppo_scratch`      (`expose_resources=True`,  pure PPO)
  - `pomdp_6d__residual_ppo`   (`expose_resources=False`, Residual-PPO rho=0.05)
  - `mdp_8d__residual_ppo`     (`expose_resources=True`,  Residual-PPO rho=0.05)

Output: `results/pomdp_ablation.json` (unified benchmark schema).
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

E5_TASKS = ["docking", "rendezvous"]
E5_METHODS = ["ppo_scratch", "residual_ppo"]


def main() -> None:
    parser = argparse.ArgumentParser(description="E5: POMDP (6-D) vs MDP (8-D) ablation.")
    parser.add_argument("--tasks", nargs="*", default=E5_TASKS, choices=E5_TASKS)
    parser.add_argument("--methods", nargs="*", default=E5_METHODS, choices=E5_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=FORMAL_TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=FORMAL_EVAL_SEEDS)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--out-root", type=Path, default=_ROOT / "results" / "pomdp_ablation")
    parser.add_argument("--out", type=Path, default=_ROOT / "results" / "pomdp_ablation.json")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.tasks = ["docking"]
        args.methods = ["ppo_scratch", "residual_ppo"]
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

        for expose in (False, True):
            obs_tag = "mdp_8d" if expose else "pomdp_6d"
            for method in args.methods:
                cond = f"{obs_tag}__{method}"
                per_seed = []
                for seed in args.seeds:
                    run_dir = args.out_root / task / cond / f"seed_{seed}"
                    eval_p = run_dir / "eval.json"
                    if args.resume and is_valid_eval_json(eval_p):
                        per_seed.append(json.loads(eval_p.read_text(encoding="utf-8")))
                        continue

                    env_kw = {"domain_randomize": False, "expose_resources": expose}
                    if method == "residual_ppo":
                        from algorithms.baselines.baselines import build_baseline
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

                    # Evaluate with the matching expose_resources toggle.
                    cfg_p = run_dir / "config.json"
                    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
                    per_eval = []
                    for es in args.eval_seeds:
                        torch.manual_seed(es)
                        env = env_cls(
                            num_envs=args.eval_envs, backend=args.backend, seed=es, **env_kw
                        )
                        tb_dir = None
                        try:
                            from scripts.eval_control_quality import _load_checkpoint_policy
                            from scripts._benchmark_common import evaluate_policy_telemetry
                            from algorithms.residual.residual_env import ResidualVecEnv

                            env, policy, tb_dir = _load_checkpoint_policy(
                                task, env, run_dir / "checkpoint.pt", cfg
                            )
                            reset_fn = (
                                getattr(env, "reset_idx", None)
                                if isinstance(env, ResidualVecEnv)
                                else None
                            )
                            m = evaluate_policy_telemetry(task, env, policy, reset_fn=reset_fn)
                            m["eval_seed"] = int(es)
                            per_eval.append(m)
                        finally:
                            env.close()
                            if tb_dir is not None:
                                tb_dir.cleanup()

                    agg_e = aggregate_per_seed(per_eval)
                    rec = {
                        "seed": int(seed),
                        "expose_resources": expose,
                        "success_rate": agg_e["success_rate_mean"],
                        "return_mean": agg_e["return_mean"],
                        "violation_rate": agg_e["violation_rate_mean"],
                        "action_smoothness_l2": agg_e["action_smoothness_l2_mean"],
                        "saturation_fraction": agg_e["saturation_fraction_mean"],
                        "physical_metrics": agg_e["physical_metrics"],
                    }
                    write_json(eval_p, rec)
                    write_json(
                        run_dir / "run.json",
                        build_run_provenance(
                            task=task,
                            method=cond,
                            seed=seed,
                            eval_seeds=args.eval_seeds,
                            tier="T0_nominal",
                            train_wall_seconds=train_dt,
                            extra={"expose_resources": expose},
                        ),
                    )
                    per_seed.append(rec)

                results[task][cond] = aggregate_per_seed(per_seed)

    summary = build_summary_payload(
        results=results,
        train_seeds=args.seeds,
        eval_seeds=args.eval_seeds,
        total_wall_seconds=total_wall,
    )
    write_json(args.out, summary)
    print(f"[E5] Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
