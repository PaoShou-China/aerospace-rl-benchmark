"""One-command paper reproduction driver for AerospaceRL.

Orchestrates the full benchmark workflow from a single entry point:
  1. ``check``     : deterministic environment regression check
  2. ``baselines`` : 30 observation-isolated classical GNC baselines
  3. ``train``     : multi-seed RL training (PPO / BC->PPO / Residual / FlashSAC)
  4. ``eval``      : held-out deterministic 4-axis physical evaluation
  5. ``aggregate`` : pure-NumPy rliable IQM + 95% bootstrap CI + LaTeX tables

Usage:
    python scripts/reproduce_paper.py --dry-run
    python scripts/reproduce_paper.py --stage baselines --tasks quadx satellite docking
    python scripts/reproduce_paper.py --stage all --seeds 11 22 33 44 55 --workers 2
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
ALL_TASKS = [
    "quadx", "quadx_track", "fixedwing", "quadplane", "rocket",
    "missile", "satellite", "transfer", "docking", "rendezvous",
]


def _run(cmd: list[str], dry_run: bool) -> None:
    print("$", " ".join(cmd), flush=True)
    if not dry_run:
        rc = subprocess.call(cmd, cwd=_ROOT)
        if rc != 0:
            raise SystemExit(rc)


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command AerospaceRL paper reproduction pipeline.")
    ap.add_argument("--stage", default="all", choices=("check", "baselines", "train", "eval", "aggregate", "all"))
    ap.add_argument("--tasks", nargs="*", default=ALL_TASKS, choices=ALL_TASKS)
    ap.add_argument(
        "--methods",
        nargs="*",
        default=[
            "ppo_scratch",
            "flashsac_scratch",
            "bc_ppo",
            "bc_ppo_stable",
            "bc_flashsac",
            "residual_ppo",
            "residual_flashsac",
        ],
    )
    ap.add_argument("--tier", default="T0", choices=("T0", "T1", "T2", "T0_nominal", "T1_realistic_dr", "T2_ood_mismatch"))
    ap.add_argument("--seeds", nargs="*", type=int, default=[11, 22, 33, 44, 55])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--latex", action="store_true", help="Emit LaTeX rows during aggregate stage.")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = ap.parse_args()

    py = sys.executable
    seed_strs = [str(s) for s in args.seeds]
    tier_map = {
        "T0": "T0_nominal", "T1": "T1_realistic_dr", "T2": "T2_ood_mismatch",
        "T0_nominal": "T0_nominal", "T1_realistic_dr": "T1_realistic_dr", "T2_ood_mismatch": "T2_ood_mismatch",
    }
    tier_name = tier_map[args.tier]
    results_root = args.results_root or (Path("results/5seed") / tier_name)

    if args.stage in ("check", "all"):
        _run(
            [py, "-m", "scripts.check_environments", "results/checks/repro_check",
             "--tasks", "satellite", "transfer", "docking", "rendezvous", "--backend", "gpu"],
            args.dry_run,
        )
    if args.stage in ("baselines", "all"):
        _run(
            [py, "scripts/run_experiment.py", "--phase", "baselines", "--tier", tier_name,
             "--tasks", *args.tasks, "--workers", str(args.workers)],
            args.dry_run,
        )
    if args.stage in ("train", "all"):
        _run(
            [py, "scripts/run_experiment.py", "--phase", "train", "--tier", tier_name,
             "--tasks", *args.tasks, "--methods", *args.methods,
             "--seeds", *seed_strs, "--workers", str(args.workers)],
            args.dry_run,
        )
    if args.stage in ("eval", "all"):
        _run(
            [py, "scripts/run_experiment.py", "--phase", "eval", "--tier", tier_name,
             "--tasks", *args.tasks, "--methods", *args.methods,
             "--seeds", *seed_strs, "--workers", str(args.workers)],
            args.dry_run,
        )
    if args.stage in ("aggregate", "all"):
        agg_cmd = [py, "scripts/aggregate_report.py", "--root", str(results_root),
                   "--out", str(results_root / "iqm_summary.json")]
        if args.latex:
            agg_cmd.append("--latex")
        _run(agg_cmd, args.dry_run)


if __name__ == "__main__":
    main()
