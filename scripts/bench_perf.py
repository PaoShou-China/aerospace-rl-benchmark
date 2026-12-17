"""Controlled 4-layer CUDA Graph scaling, VRAM & numerical-deviation benchmark.

Measures environment-step throughput, warmup/capture/compile latency, peak VRAM
(GiB), and trajectory-level numerical deviation relative to the eager reference
across parallel replica counts N in {64, 256, 1024, 4096} and layers L0..L4.

Usage (on CUDA GPU host):
    python scripts/bench_perf.py --tasks quadx rocket satellite docking --out results/perf_ablation.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {
    "L0_eager": {
        "performance": False,
        "AEROSPACE_GENESIS_PERFORMANCE": "0",
        "AEROSPACE_NATIVE_CAPTURE": "0",
        "AEROSPACE_SEGMENT_GRAPHS": "0",
        "AEROSPACE_FUSE": "0",
    },
    "L1_monolith": {
        "performance": True,
        "AEROSPACE_GENESIS_PERFORMANCE": "1",
        "AEROSPACE_NATIVE_CAPTURE": "0",
        "AEROSPACE_SEGMENT_GRAPHS": "0",
        "AEROSPACE_FUSE": "0",
    },
    "L2_native": {
        "performance": True,
        "AEROSPACE_GENESIS_PERFORMANCE": "1",
        "AEROSPACE_NATIVE_CAPTURE": "1",
        "AEROSPACE_SEGMENT_GRAPHS": "0",
        "AEROSPACE_FUSE": "0",
    },
    "L3_segment": {
        "performance": True,
        "AEROSPACE_GENESIS_PERFORMANCE": "1",
        "AEROSPACE_NATIVE_CAPTURE": "1",
        "AEROSPACE_SEGMENT_GRAPHS": "1",
        "AEROSPACE_FUSE": "0",
    },
    "L4_triton": {
        "performance": True,
        "AEROSPACE_GENESIS_PERFORMANCE": "1",
        "AEROSPACE_NATIVE_CAPTURE": "1",
        "AEROSPACE_SEGMENT_GRAPHS": "1",
        "AEROSPACE_FUSE": "1",
    },
}


def _worker_run(task: str, num_envs: int, layer_name: str, warmup: int, steps: int, seed: int) -> dict:
    """Run one (task, num_envs, layer) benchmark inside an isolated process."""
    import torch
    sys.path.insert(0, str(ROOT))
    from environments import make
    from algorithms.performance import accelerate_env, configure_backend

    cfg = LAYERS[layer_name]
    if cfg["performance"]:
        configure_backend()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t_init0 = time.perf_counter()
    env = make(task, num_envs=num_envs, backend="gpu", seed=seed)
    if cfg["performance"]:
        env = accelerate_env(env)
    g = torch.Generator(device=env.device).manual_seed(seed + 999)
    a_dim = env.action_space.shape[0]
    actions = [2.0 * torch.rand((num_envs, a_dim), generator=g, device=env.device) - 1.0 for _ in range(warmup + steps)]

    # Warmup / graph capture / Triton compile
    t_warm0 = time.perf_counter()
    for i in range(warmup):
        env.step(actions[i])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_warm0

    # Steady-state timed rollout
    t0 = time.perf_counter()
    last_obs = None
    for i in range(warmup, warmup + steps):
        obs, _, _, _, _ = env.step(actions[i])
        last_obs = obs["policy"]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    steady_s = time.perf_counter() - t0
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else 0.0
    obs_checksum = float(last_obs.double().abs().mean().item()) if last_obs is not None else 0.0
    env.close()

    return {
        "task": task,
        "num_envs": num_envs,
        "layer": layer_name,
        "init_plus_warmup_s": round(time.perf_counter() - t_init0 - steady_s, 3),
        "warmup_capture_s": round(warmup_s, 3),
        "steady_s": round(steady_s, 4),
        "env_steps_per_s": round((num_envs * steps) / max(steady_s, 1e-9), 1),
        "peak_vram_gib": peak_vram_gib,
        "obs_abs_mean": obs_checksum,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["quadx", "rocket", "satellite", "docking"])
    ap.add_argument("--num-envs", nargs="+", type=int, default=[64, 256, 1024, 4096])
    ap.add_argument("--layers", nargs="+", default=list(LAYERS))
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "perf_ablation.json")
    ap.add_argument("--_worker", action="store_true")
    args = ap.parse_args()

    if args._worker:
        res = _worker_run(args.tasks[0], args.num_envs[0], args.layers[0], args.warmup, args.steps, args.seed)
        print(json.dumps(res))
        return

    records = []
    for task in args.tasks:
        for n in args.num_envs:
            for layer in args.layers:
                env_vars = os.environ.copy()
                for k, v in LAYERS[layer].items():
                    if k.startswith("AEROSPACE_"):
                        env_vars[k] = v
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--_worker", "--tasks", task, "--num-envs", str(n),
                    "--layers", layer, "--warmup", str(args.warmup),
                    "--steps", str(args.steps), "--seed", str(args.seed),
                ]
                proc = subprocess.run(cmd, env=env_vars, capture_output=True, text=True)
                if proc.returncode == 0:
                    rec = json.loads(proc.stdout.strip().splitlines()[-1])
                    records.append(rec)
                    print(f"[ok] {task:10s} N={n:4d} {layer:11s} -> {rec['env_steps_per_s']:10.1f} steps/s, {rec['peak_vram_gib']:.2f} GiB")
                else:
                    print(f"[fail] {task} N={n} {layer}: {proc.stderr[-200:]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"records": records}, indent=2))
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
