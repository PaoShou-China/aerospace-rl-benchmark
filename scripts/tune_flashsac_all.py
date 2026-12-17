"""Per-task FlashSAC hyperparameter search across all 10 AerospaceRL tasks.

What this script does
---------------------
For each of the 10 tasks, runs a 4-arm GPU hyperparameter sweep under
`FlashSACRunner` in isolated subprocesses (preventing Genesis CUDA context
corruption across sequential scene builds) and supports `--resume`:
  - `balanced` : lr=3e-4, utd=2, tau=0.005, init_alpha=0.10, ent_scale=1.00
  - `fast_lr`  : lr=5e-4, utd=2, tau=0.010, init_alpha=0.10, ent_scale=1.00
  - `low_ent`  : lr=3e-4, utd=2, tau=0.005, init_alpha=0.05, ent_scale=0.75
  - `high_utd` : lr=3e-4, utd=4, tau=0.010, init_alpha=0.10, ent_scale=1.00

Each arm is evaluated deterministically on held-out seed 1011. Results and
per-task winning presets are written incrementally to
`results/flashsac_sweep/summary.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from algorithms.flash_sac import FLASHSAC_TASK_DEFAULTS, FlashSACRunner, get_flashsac_task_cfg
from algorithms.train_utils import RslVecEnv
from scripts._benchmark_common import (
    ALL_10_TASKS,
    SPACE_TASKS,
    evaluate_policy_telemetry,
    resolve_env_cls,
    write_json,
)

SWEEP_ARMS: dict[str, dict] = {
    "balanced": dict(learning_rate=3e-4, utd=2, tau=0.005, init_alpha=0.10, target_entropy_scale=1.00),
    "fast_lr": dict(learning_rate=5e-4, utd=2, tau=0.010, init_alpha=0.10, target_entropy_scale=1.00),
    "low_ent": dict(learning_rate=3e-4, utd=2, tau=0.005, init_alpha=0.05, target_entropy_scale=0.75),
    "high_utd": dict(learning_rate=3e-4, utd=4, tau=0.010, init_alpha=0.10, target_entropy_scale=1.00),
}

# Run fast orbital tasks first, then Genesis atmospheric tasks.
DEFAULT_ORDER = [
    "docking", "rendezvous", "satellite", "transfer",
    "quadx", "quadx_track", "fixedwing", "quadplane", "rocket", "missile",
]


def _run_worker(task: str, arm_name: str, n_envs: int, n_upd: int, eval_envs: int, seed: int, eval_seed: int, out_json: Path) -> None:
    """Execute one (task, arm) in a clean process and write its result JSON."""
    overrides = SWEEP_ARMS[arm_name]
    torch.manual_seed(seed)
    cfg = get_flashsac_task_cfg(task, overrides=overrides)
    env_cls = resolve_env_cls(task)
    env = env_cls(num_envs=n_envs, backend="gpu", seed=seed, domain_randomize=False)
    t0 = time.perf_counter()
    try:
        runner = FlashSACRunner(RslVecEnv(env), cfg, log_dir=None, device="cuda")
        runner.learn(n_upd)
    finally:
        env.close()
    wall = time.perf_counter() - t0

    eval_env = env_cls(num_envs=eval_envs, backend="gpu", seed=eval_seed, domain_randomize=False)
    try:
        policy = runner.get_inference_policy(device="cuda")
        m = evaluate_policy_telemetry(task, eval_env, policy)
    finally:
        eval_env.close()

    row = {
        "arm": arm_name,
        "overrides": overrides,
        "success_rate": m["success_rate"],
        "return_mean": m["return_mean"],
        "violation_rate": m["violation_rate"],
        "saturation_fraction": m["saturation_fraction"],
        "wall_seconds": round(wall, 1),
    }
    write_json(out_json, row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-task FlashSAC hyperparameter search.")
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_ORDER, choices=ALL_10_TASKS)
    parser.add_argument("--updates-space", type=int, default=30)
    parser.add_argument("--updates-atmo", type=int, default=15)
    parser.add_argument("--envs-space", type=int, default=256)
    parser.add_argument("--envs-atmo", type=int, default=128)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--eval-seed", type=int, default=1011)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, default=_ROOT / "results" / "flashsac_sweep" / "summary.json")
    # Internal single-arm worker flags (used for subprocess isolation)
    parser.add_argument("--worker-task", default=None)
    parser.add_argument("--worker-arm", default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_task and args.worker_arm and args.worker_out:
        is_space = args.worker_task in SPACE_TASKS
        _run_worker(
            args.worker_task,
            args.worker_arm,
            args.envs_space if is_space else args.envs_atmo,
            args.updates_space if is_space else args.updates_atmo,
            args.eval_envs,
            args.seed,
            args.eval_seed,
            args.worker_out,
        )
        return

    all_results: dict[str, dict] = {}
    winners: dict[str, dict] = {}
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        all_results = dict(prev.get("tasks") or {})
        winners = dict(prev.get("winners") or {})

    tmp_dir = args.out.parent / "_arms"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        if args.resume and task in all_results and len(all_results[task].get("arms", [])) == len(SWEEP_ARMS):
            print(f"[SKIP] {task} already completed -> winner={all_results[task]['best_arm']}", flush=True)
            continue

        is_space = task in SPACE_TASKS
        n_envs = args.envs_space if is_space else args.envs_atmo
        n_upd = args.updates_space if is_space else args.updates_atmo
        print(f"\n=== [{task}] envs={n_envs}, updates={n_upd} ===", flush=True)
        task_rows = []

        for arm_name in SWEEP_ARMS:
            arm_json = tmp_dir / f"{task}_{arm_name}.json"
            if not (args.resume and arm_json.exists()):
                cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()),
                    "--worker-task", task,
                    "--worker-arm", arm_name,
                    "--worker-out", str(arm_json),
                    "--updates-space", str(args.updates_space),
                    "--updates-atmo", str(args.updates_atmo),
                    "--envs-space", str(args.envs_space),
                    "--envs-atmo", str(args.envs_atmo),
                    "--eval-envs", str(args.eval_envs),
                    "--seed", str(args.seed),
                    "--eval-seed", str(args.eval_seed),
                ]
                p = subprocess.run(cmd, cwd=str(_ROOT), capture_output=True, text=True, timeout=600)
                if p.returncode != 0:
                    tail = (p.stderr or p.stdout).strip().splitlines()[-4:]
                    print(f"  FAIL {arm_name}: {' | '.join(tail)}", flush=True)
                    continue
            row = json.loads(arm_json.read_text(encoding="utf-8"))
            task_rows.append(row)
            print(
                f"  {arm_name:10s} | SR={row['success_rate']*100:5.1f}% | "
                f"ret={row['return_mean']:8.2f} | viol={row['violation_rate']*100:5.1f}% | {row['wall_seconds']:5.1f}s",
                flush=True,
            )

        if task_rows:
            best = max(
                task_rows,
                key=lambda r: (r["success_rate"], r["return_mean"], -r["violation_rate"]),
            )
            all_results[task] = {"best_arm": best["arm"], "arms": task_rows}
            winners[task] = {**FLASHSAC_TASK_DEFAULTS[task], **best["overrides"]}
            print(f"  -> WINNER [{task}]: {best['arm']} (SR={best['success_rate']*100:.1f}%, ret={best['return_mean']:.2f})", flush=True)
            write_json(args.out, {"winners": winners, "tasks": all_results})

    print(f"\n[DONE] Saved 10-task FlashSAC sweep -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
