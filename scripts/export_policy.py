"""Export trained AerospaceRL policies (obs_normalizer + actor) to TorchScript / ONNX.

Packages a trained PPO or FlashSAC checkpoint together with its observation
normalizer into a single self-contained forward module, verifies numerical
parity against the original PyTorch policy, and benchmarks single-thread CPU
inference latency (for onboard flight-computer real-time auditing).

Usage:
    python scripts/export_policy.py docking --run-dir results/5seed/T0_nominal/docking/ppo_scratch/seed_11
    python scripts/export_policy.py docking --run-dir <dir> --format onnx --bench-steps 1000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from algorithms.common.logging_utils import collect_repro_metadata  # noqa: E402
from algorithms.common.policy_io import load_policy  # noqa: E402
from environments import ENV_REGISTRY, make  # noqa: E402


class StandalonePolicy(nn.Module):
    """Self-contained deterministic inference wrapper (obs -> action)."""

    def __init__(self, policy_callable, obs_dim: int):
        super().__init__()
        self.obs_dim = int(obs_dim)
        # Inspect whether policy_callable is an rsl-rl MLPModel (nn.Module) or a FlashSAC closure.
        if isinstance(policy_callable, nn.Module):
            self.mode = "rsl_module"
            self.model = policy_callable.eval().cpu()
        else:
            self.mode = "flashsac"
            # Extract FlashSACRunner's actor & obs_norm from the closure if present.
            cells = getattr(policy_callable, "__closure__", None) or ()
            runner_obj = None
            for cell in cells:
                val = cell.cell_contents
                if hasattr(val, "actor") and hasattr(val, "obs_norm"):
                    runner_obj = val
                    break
            if runner_obj is None:
                raise RuntimeError("Could not extract FlashSAC actor/obs_norm from policy callable.")
            self.actor = runner_obj.actor.eval().cpu()
            self.obs_norm = runner_obj.obs_norm.eval().cpu() if runner_obj.obs_norm is not None else None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.mode == "rsl_module":
            # rsl-rl MLPModel expects a mapping/TensorDict or normalized tensor.
            if hasattr(self.model, "obs_normalizer") and self.model.obs_normalizer is not None:
                obs = self.model.obs_normalizer(obs)
            out = self.model.mlp(obs)
            if hasattr(self.model, "distribution") and hasattr(self.model.distribution, "mean"):
                # BetaDistribution outputs (alpha, beta) parameters; use deterministic mean in [-1, 1].
                if out.ndim == 3 and out.shape[-2] == 2:
                    a = torch.nn.functional.softplus(out[:, 0]) + 1.0
                    b = torch.nn.functional.softplus(out[:, 1]) + 1.0
                    return 2.0 * (a / (a + b)) - 1.0
            return out
        if self.obs_norm is not None:
            obs = self.obs_norm(obs)
        mean, _ = self.actor(obs)
        return torch.tanh(mean)


def export_policy(
    task: str,
    run_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    fmt: str = "torchscript",
    out_path: str | Path | None = None,
    bench_steps: int = 1000,
) -> dict:
    """Export checkpoint from ``run_dir`` and return parity + CPU latency report."""
    run_p = Path(run_dir)
    ckpt_p = Path(checkpoint) if checkpoint is not None else (run_p / "checkpoint.pt")
    env = make(task, num_envs=1, backend="cpu", seed=7, domain_randomize=False, as_rsl=False)
    try:
        obs_td = env.get_observations()
        obs_dim = int(obs_td["policy"].shape[-1])
        policy, _, cfg = load_policy(task, run_p, env, checkpoint=ckpt_p, device="cpu", performance=False)
        standalone = StandalonePolicy(policy, obs_dim).eval().cpu()

        sample_obs = torch.randn(1, obs_dim, dtype=torch.float32)
        with torch.no_grad():
            ref_out = policy({"policy": sample_obs})
            if hasattr(ref_out, "detach"):
                ref_out = ref_out.detach().cpu()
            wrap_out = standalone(sample_obs).detach().cpu()

        suffix = ".onnx" if fmt == "onnx" else ".ts.pt"
        dest = Path(out_path) if out_path is not None else (run_p / f"policy_exported{suffix}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "torchscript":
            traced = torch.jit.trace(standalone, sample_obs)
            traced.save(str(dest))
            reloaded = torch.jit.load(str(dest), map_location="cpu").eval()
            with torch.no_grad():
                exp_out = reloaded(sample_obs)
            max_abs_diff = float((exp_out - wrap_out).abs().max().item())
            # Single-thread CPU latency benchmark
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            latencies_ms = []
            try:
                with torch.no_grad():
                    for _ in range(50):
                        reloaded(sample_obs)
                    for _ in range(bench_steps):
                        t0 = time.perf_counter()
                        reloaded(sample_obs)
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            finally:
                torch.set_num_threads(prev_threads)
        elif fmt == "onnx":
            torch.onnx.export(
                standalone,
                sample_obs,
                str(dest),
                input_names=["obs"],
                output_names=["action"],
                dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
                opset_version=17,
            )
            max_abs_diff = float((wrap_out - ref_out).abs().max().item())
            latencies_ms = []
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with torch.no_grad():
                    for _ in range(bench_steps):
                        t0 = time.perf_counter()
                        standalone(sample_obs)
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            finally:
                torch.set_num_threads(prev_threads)
        else:
            raise ValueError(f"Unsupported format {fmt!r}; expected 'torchscript' or 'onnx'.")

        arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        p99_ms = float(np.quantile(arr, 0.99))
        report = {
            "task": task,
            "checkpoint": str(ckpt_p),
            "exported_path": str(dest),
            "format": fmt,
            "obs_dim": obs_dim,
            "act_dim": int(wrap_out.shape[-1]),
            "max_abs_diff_vs_wrapper": max_abs_diff,
            "cpu_1thread_mean_ms": round(mean_ms, 4),
            "cpu_1thread_p99_ms": round(p99_ms, 4),
            "cpu_1thread_hz": round(1000.0 / max(mean_ms, 1e-6), 1),
            "repro": collect_repro_metadata(),
        }
        dest.with_suffix(".export.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Export AerospaceRL policy to TorchScript/ONNX + CPU latency audit.")
    ap.add_argument("task", choices=sorted(ENV_REGISTRY.keys()))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--format", choices=("torchscript", "onnx"), default="torchscript")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bench-steps", type=int, default=1000)
    args = ap.parse_args()

    rep = export_policy(
        args.task,
        args.run_dir,
        checkpoint=args.checkpoint,
        fmt=args.format,
        out_path=args.out,
        bench_steps=args.bench_steps,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
