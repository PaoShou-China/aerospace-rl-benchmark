"""Evaluation of the classical (non-learned) baselines on the batched GPU envs.

Usage: python baseline_eval.py <task>
Tasks: quadx | quadx_track | fixedwing | quadplane | rocket | missile |
       satellite | transfer | docking | rendezvous
Defaults mirror eval.py: 1024 envs, seed 7, same env construction (if
results/<task>/config.json exists, its env_kwargs are restored),
same success accounting from the env's completed-episode counters.  Each
baseline reads only the 'policy' observation group.

Unbiased episode accounting: the loop runs until EVERY replica has completed
at least one full episode (safety-capped by --max-steps), so no in-flight
episode is dropped (fixed-wing episodes last up to 3600 steps).
"""

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(_ROOT))  # exposes environments.* and algorithms.*

import torch  # noqa: E402
from scripts.eval_common import ENVS, run_deterministic_eval  # noqa: E402
from algorithms.baselines.baselines import BASELINE_VARIANTS, build_baseline  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vehicle", choices=list(ENVS))
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20000,
        help="safety cap on env steps while every replica finishes one episode",
    )
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out", type=Path, default=None, help="results directory (default results/<vehicle>)"
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="controller variant from BASELINE_VARIANTS (default: the task's registered baseline)",
    )
    parser.add_argument(
        "--domain-randomize",
        choices=["off", "on", "default"],
        default="off",
        help="domain randomization for the evaluation plant: 'off' = nominal "
        "plant (frozen benchmark contract, default), 'on'/'default' = the "
        "env's built-in per-episode randomization (matched-condition runs)",
    )
    parser.add_argument(
        "--num-cmgs",
        type=int,
        choices=(4, 6),
        default=None,
        help="satellite only: override num_cmgs for this evaluation",
    )
    args = parser.parse_args()
    if args.baseline is not None and args.baseline not in BASELINE_VARIANTS.get(args.vehicle, {}):
        parser.error(
            f"unknown baseline {args.baseline!r} for {args.vehicle}; "
            f"known: {sorted(BASELINE_VARIANTS.get(args.vehicle, {}))}"
        )

    out = args.out or Path(__file__).resolve().parent.parent / "results" / args.vehicle
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    # match eval.py's env construction when a training config is available
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    env_kwargs = dict(cfg.get("env_kwargs") or {})
    # Frozen benchmark contract: the published classical-baseline reference is
    # the NOMINAL plant (no per-episode parameter randomization).  Matched-
    # condition experiments (5-seed policy-vs-baseline) opt back in with
    # ``--domain-randomize on``.
    if args.domain_randomize == "off":
        env_kwargs["domain_randomize"] = False
    else:
        env_kwargs.pop("domain_randomize", None)
    if args.num_cmgs is not None:
        if args.vehicle != "satellite":
            parser.error("--num-cmgs is only valid for the satellite task")
        env_kwargs["num_cmgs"] = args.num_cmgs
    env = ENVS[args.vehicle](
        num_envs=args.num_envs, backend=args.backend, seed=args.seed, **env_kwargs
    )
    controller = build_baseline(
        args.vehicle, env, args.baseline, design=getattr(env, "controller_design", None)
    )

    eval_res = run_deterministic_eval(
        env,
        controller.actions,
        max_steps=args.max_steps,
        on_done=controller.reset_idx,
    )

    report = {
        "task": args.vehicle,
        "baseline": controller.name,
        "controller_info": "classical, policy-observation-only",
        "num_envs": args.num_envs,
        "env_kwargs": env_kwargs,
        "seed": args.seed,
    }
    report.update(eval_res)
    report["benchmark"] = env.cfg.get("benchmark")
    if hasattr(controller, "config"):
        report["controller_config"] = controller.config()
    if hasattr(controller, "metrics"):
        metrics = {}
        for k, v in controller.metrics.items():
            try:
                metrics[k] = float(v.detach().cpu())
            except (AttributeError, TypeError):
                metrics[k] = v
        steps_m = max(metrics.get("steps", 0.0), 1.0)
        envsteps = steps_m * max(env.num_envs, 1)  # sums accumulate over the batch
        metrics["rate_sat_envstep_fraction"] = metrics.get("clamp_envsteps", 0.0) / envsteps
        metrics["gimbal_sat_fraction"] = metrics.get("sat_gimbal_envsteps", 0.0) / (
            envsteps * max(env.num_gimbals, 1)
        )
        metrics["mean_tau_err_norm"] = metrics.get("tau_err_norm_sum", 0.0) / envsteps
        metrics["mean_tau_err_rel"] = metrics.get("tau_err_rel_sum", 0.0) / envsteps
        metrics["mean_rate_request_norm"] = metrics.get("rate_request_norm_sum", 0.0) / envsteps
        metrics["mean_m_norm"] = metrics.get("m_norm_sum", 0.0) / envsteps
        metrics["mean_sigma_min_ratio"] = metrics.get("sigma_min_ratio_sum", 0.0) / envsteps
        report["controller_metrics"] = metrics
    print(json.dumps(report, indent=2), flush=True)
    fname = "baseline.json" if args.baseline is None else f"baseline_{controller.name}.json"
    (out / fname).write_text(json.dumps(report, indent=2))
    env.close()
    if not report["complete"]:
        raise RuntimeError("Incomplete first-episode cohort; partial report saved")


if __name__ == "__main__":
    main()
