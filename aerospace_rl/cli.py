"""Unified command-line interface for AerospaceRL (``aerospacerl``).

Usage:
    aerospacerl list
    aerospacerl train --task quadx --algo ppo --tier T1 --seed 11 --updates 450
    aerospacerl eval --task quadx --out results/5seed/quadx/ppo_scratch/seed_11 --seed 1011
    aerospacerl baseline --task quadx --seed 1011
    aerospacerl check --tasks satellite transfer docking rendezvous --backend gpu
    aerospacerl aggregate --root results/5seed --latex
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from configs.tasks import TASK_SPECS, get_task_spec

_ROOT = Path(__file__).resolve().parents[1]


def _cmd_list(_args) -> None:
    hdr = f"{'Task':12s} | {'Domain':11s} | {'Rate':10s} | {'Horizon':>7s} | {'Obs/Act':>7s} | {'PPO upd':>7s} | {'SAC steps':>9s} | Default GNC"
    print(hdr)
    print("-" * len(hdr))
    for spec in TASK_SPECS.values():
        print(
            f"{spec.task_id:12s} | {spec.domain:11s} | {spec.control_rate:10s} | "
            f"{spec.horizon:7d} | {spec.obs_dim:3d}/{spec.act_dim:<3d} | "
            f"{spec.ppo_updates:7d} | {spec.flashsac_transitions / 1e6:8.1f}M | {spec.default_gnc}"
        )


def _cmd_train(args) -> None:
    spec = get_task_spec(args.task)
    mod = importlib.import_module(spec.train_module)
    overrides: dict = {
        "seed": args.seed,
        "backend": args.backend,
        "algo": args.algo,
        "performance": not args.no_performance,
    }
    if args.num_envs is not None:
        overrides["num_envs"] = args.num_envs
    if args.updates is not None:
        overrides["updates"] = args.updates
    if args.out is not None:
        overrides["out_dir"] = str(args.out)
    if args.no_bc:
        overrides["bc_warmstart"] = None
    if args.tier is not None:
        from environments import ENV_REGISTRY
        from environments.common.tiers import tier_env_kwargs

        aliases = {"T0": "T0_nominal", "T1": "T1_realistic_dr", "T2": "T2_ood_mismatch"}
        env_cls = ENV_REGISTRY[args.task][0]
        overrides["env_kwargs"] = tier_env_kwargs(args.task, aliases.get(args.tier, args.tier), env_cls=env_cls)
    mod.main(**overrides)


def _run_script(script_name: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(_ROOT / "scripts" / script_name), *extra_args]
    raise SystemExit(subprocess.call(cmd, cwd=_ROOT))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aerospacerl", description="AerospaceRL GPU-native benchmark CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all 10 tasks and calibrated budgets.")

    p_tr = sub.add_parser("train", help="Train a single task on GPU with unified CLI flags.")
    p_tr.add_argument("--task", required=True, choices=sorted(TASK_SPECS))
    p_tr.add_argument("--algo", default="ppo", choices=("ppo", "flash_sac"))
    p_tr.add_argument("--tier", default=None, choices=("T0", "T1", "T2", "T0_nominal", "T1_realistic_dr", "T2_ood_mismatch"))
    p_tr.add_argument("--seed", type=int, default=11)
    p_tr.add_argument("--num-envs", type=int, default=None)
    p_tr.add_argument("--updates", type=int, default=None)
    p_tr.add_argument("--backend", default="gpu", choices=("gpu", "cpu"))
    p_tr.add_argument("--out", type=Path, default=None)
    p_tr.add_argument("--no-bc", action="store_true", help="Disable BC warm-start (train from scratch).")
    p_tr.add_argument("--no-performance", action="store_true")

    p_ev = sub.add_parser("eval", help="Evaluate a trained checkpoint (forwards extra args to scripts/eval.py).")
    p_ev.add_argument("--task", required=True, choices=sorted(TASK_SPECS))

    p_bl = sub.add_parser("baseline", help="Evaluate a classical GNC baseline (forwards extra args to scripts/baseline_eval.py).")
    p_bl.add_argument("--task", required=True, choices=sorted(TASK_SPECS))

    sub.add_parser("check", help="Run deterministic environment regression probe (forwards args to scripts/check_environments.py).")
    sub.add_parser("aggregate", help="Aggregate multi-seed IQM + 95%% CI reports (forwards args to scripts/aggregate_report.py).")
    sub.add_parser("verify", help="Run standalone physics invariant verification (forwards args to scripts/verify_physics.py).")
    sub.add_parser("export", help="Export trained policy to TorchScript/ONNX + CPU latency audit (forwards args to scripts/export_policy.py).")
    sub.add_parser("export-data", help="Export classical GNC expert dataset (.npz) for Offline RL / IL (forwards args to scripts/export_expert_dataset.py).")

    args, rest = parser.parse_known_args(argv)
    if args.command == "list":
        _cmd_list(args)
    elif args.command == "train":
        _cmd_train(args)
    elif args.command == "eval":
        _run_script("eval.py", [args.task, *rest])
    elif args.command == "baseline":
        _run_script("baseline_eval.py", [args.task, *rest])
    elif args.command == "check":
        _run_script("check_environments.py", rest)
    elif args.command == "aggregate":
        _run_script("aggregate_report.py", rest)
    elif args.command == "verify":
        _run_script("verify_physics.py", rest)
    elif args.command == "export":
        _run_script("export_policy.py", rest)
    elif args.command == "export-data":
        _run_script("export_expert_dataset.py", rest)


if __name__ == "__main__":
    main()
