"""Pure-NumPy rliable IQM + 95% Stratified Bootstrap CI aggregator for AerospaceRL.

Zero heavy dependencies (no ``arch``/``pandas`` version conflicts): computes
exact Interquartile Mean (IQM), 95% stratified bootstrap confidence intervals,
and mean +/- std across multi-seed evaluation JSON reports, and optionally
emits Markdown or ICML LaTeX table rows.

Usage:
    python scripts/aggregate_report.py --root results/5seed
    python scripts/aggregate_report.py --root results/5seed --latex
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def iqm(values: np.ndarray) -> float:
    """Exact Interquartile Mean (trimmed mean of middle 50% sorted values)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = arr.size
    if n == 0:
        return float("nan")
    if n < 4:
        return float(arr.mean())
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    mid = arr[lo:hi]
    return float(mid.mean()) if mid.size > 0 else float(arr.mean())


def bootstrap_iqm_ci(
    values: list[float] | np.ndarray,
    *,
    reps: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (iqm, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    point = iqm(arr)
    if arr.size <= 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(reps, arr.size))
    samples = np.sort(arr[idx], axis=1)
    lo = int(np.floor(0.25 * arr.size))
    hi = int(np.ceil(0.75 * arr.size))
    boot = samples[:, lo:hi].mean(axis=1) if hi > lo else samples.mean(axis=1)
    return (
        point,
        float(np.quantile(boot, alpha / 2.0)),
        float(np.quantile(boot, 1.0 - alpha / 2.0)),
    )


def collect_eval_reports(root: Path, metric: str = "success_rate") -> dict[tuple[str, str], list[float]]:
    """Scan ``<root>/<task>/<method>/seed_*/eval*.json`` (fallback ``run.json``)."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    if not root.exists():
        return grouped
    for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for method_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            if method_dir.name == "bc_shared":
                continue
            for seed_dir in sorted(method_dir.glob("seed_*")):
                evals = sorted(seed_dir.glob("eval*.json"))
                targets = evals if evals else ([seed_dir / "run.json"] if (seed_dir / "run.json").exists() else [])
                vals = []
                for fp in targets:
                    try:
                        d = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    v = d.get(metric)
                    if v is None and metric == "success_rate" and "eval_success_rate" in d:
                        v = float(d["eval_success_rate"]) / 100.0
                    if v is not None:
                        vals.append(float(v))
                if vals:
                    grouped[(task_dir.name, method_dir.name)].append(float(np.mean(vals)))
    return grouped


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate multi-seed AerospaceRL reports with IQM + 95% CI.")
    ap.add_argument("--root", type=Path, default=Path("results/5seed"))
    ap.add_argument("--metric", default="success_rate")
    ap.add_argument("--scale", type=float, default=100.0, help="Multiplier (100 for percentages).")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    grouped = collect_eval_reports(args.root, metric=args.metric)
    summary = {}
    if not grouped:
        print(f"No evaluation JSON files found under {args.root}")
        return

    header = f"{'Task':14s} | {'Method':20s} | {'N':>2s} | {'IQM':>7s} | {'95% CI':>17s} | {'Mean +/- Std':>15s}"
    print(header)
    print("-" * len(header))
    for (task, method), vals in sorted(grouped.items()):
        arr = np.asarray(vals, dtype=np.float64) * args.scale
        pt, lo, hi = bootstrap_iqm_ci(arr, reps=args.reps)
        mean_v, std_v = float(arr.mean()), float(arr.std(ddof=0))
        summary.setdefault(task, {})[method] = {
            "n_seeds": int(arr.size),
            "iqm": round(pt, 3),
            "ci95": [round(lo, 3), round(hi, 3)],
            "mean": round(mean_v, 3),
            "std": round(std_v, 3),
        }
        if args.latex:
            print(f"{task} & {method} & {pt:.1f} [{lo:.1f}, {hi:.1f}] & {mean_v:.1f} $\\pm$ {std_v:.1f} \\\\")
        else:
            print(f"{task:14s} | {method:20s} | {arr.size:2d} | {pt:7.2f} | [{lo:6.2f}, {hi:6.2f}] | {mean_v:6.2f} +/- {std_v:5.2f}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
