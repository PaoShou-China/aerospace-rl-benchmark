"""Aggregate the 5-seed benchmark protocol results into a report.

Reads results/5seed/:
    <task>/<method>/seed_<s>/eval_seed_<es>.json   learned-policy evals
    <task>/<method>/seed_<s>/run.json              training cost records
    <task>/baselines/<variant>/seed_<es>/baseline.json  classical baselines

Statistics (protocol: fixed budget, no checkpoint selection):
    - per (task, method): success rate mean / std / min across the 5 training
      seeds, each seed's value = mean over the 5 evaluation seeds.
    - cost, dual caliber: mean interactions (transitions from run.json) and
      mean train wall-clock seconds.
    - optional sample-efficiency curves from the tensorboard event files
      (first update reaching 90% of the run's own final rolling success).

Writes results/5seed/summary.json and results/5seed/report.md.
Usage: python scripts/aggregate_5seed.py
"""

import argparse
import json
import math

if __package__:
    from . import run_experiment as protocol
else:
    import run_experiment as protocol

OUT_ROOT = protocol.OUT_ROOT
TASKS, METHODS = protocol.TASKS, protocol.METHODS
TRAIN_SEEDS, EVAL_SEEDS = protocol.TRAIN_SEEDS, protocol.EVAL_SEEDS


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _success_tag(events_dir):
    """Find the rolling-success scalar tag in a run's tensorboard events."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        return None, None
    acc = EventAccumulator(str(events_dir), size_guidance={"scalars": 0})
    acc.Reload()
    tags = [t for t in acc.Tags().get("scalars", []) if "success" in t.lower()]
    if not tags:
        return None, None
    tag = sorted(tags)[0]
    steps = [e.step for e in acc.Scalars(tag)]
    vals = [e.value for e in acc.Scalars(tag)]
    return steps, vals


def _steps_to_threshold(steps, vals, frac=0.9):
    """First step index reaching frac * final rolling value (sample efficiency)."""
    if not vals:
        return None
    window = max(1, len(vals) // 20)
    final = _mean(vals[-window:])
    if final <= 0:
        return None
    thr = frac * final
    for s, v in zip(steps, vals):
        if v >= thr:
            return s
    return None


def _metrics(reports):
    """Pool counts over first episodes; compute return tails separately per cohort."""
    counts = reports[0]["metric_counts"]
    if any(rep["metric_counts"].keys() != counts.keys() for rep in reports):
        raise ValueError("Inconsistent task metrics across cohorts")
    totals = {k: sum(rep["metric_counts"][k] for rep in reports) for k in counts}
    n = sum(rep["episodes_finished"] for rep in reports)
    means = {}
    for k, value in totals.items():
        denom = totals["pad_touch_rate"] if k in protocol.CONTACT_METRICS else n
        means[k] = value / denom if denom else None
    tails = {}
    for key in counts:
        group = [rep["metric_tails"][key] for rep in reports if rep["metric_tails"][key]["n"]]
        tails[key] = dict(nonempty_cohorts=len(group), **{
            side: _mean([item[side] for item in group]) if group else None
            for side in ("lower_mean_05", "upper_mean_05")})
    return dict(task_metrics=means, metric_tail_cohort_means=tails, episodes=n,
                return_lower_cvar_05_mean=_mean([rep["return_lower_cvar_05"] for rep in reports]))


def _paired(tsum, methods):
    reference = tsum["baselines"]["default"]["success_per_seed"]
    for name in methods:
        arm = tsum["methods"][name]
        # One paired contrast per evaluation seed, averaging training replicates first.
        arm["paired_delta_vs_default_by_eval_seed"] = [
            _mean(column) - ref for column, ref in zip(zip(*arm["success_matrix"]), reference)]
        if "ppo_scratch" in methods and name != "ppo_scratch":
            delta = [a - b for a, b in zip(arm["success_per_seed"],
                                          tsum["methods"]["ppo_scratch"]["success_per_seed"])]
            arm["paired_delta_vs_scratch_by_train_seed"] = delta
            arm["paired_delta_vs_scratch_std"] = _std(delta)


def aggregate(*, tasks=None, methods=None, holdout=None):
    """Validate every requested cell before publishing any rates."""
    base, eval_seeds = OUT_ROOT, EVAL_SEEDS
    if holdout is not None:
        base, eval_seeds, lock_digest = holdout
        if len(set(eval_seeds)) != 5 or set(eval_seeds).intersection(TRAIN_SEEDS + EVAL_SEEDS):
            raise ValueError("Expected five disjoint holdout seeds")
    tasks = TASKS if tasks is None else tasks
    methods = METHODS if methods is None else methods
    for selection, allowed in ((tasks, TASKS), (methods, METHODS)):
        if not selection or len(selection) != len(set(selection)) or not set(selection) <= set(allowed):
            raise ValueError("Select a nonempty, unique subset of registered tasks/methods")
    full = set(tasks) == set(TASKS) and set(methods) == set(METHODS)
    destination = base if full or holdout is not None else base / "subsets" / ("-".join(tasks) + "__" + "-".join(methods))
    destination.mkdir(parents=True, exist_ok=True)
    summary = {"git_commit": protocol._commit(), "methods": methods,
               "train_seeds": TRAIN_SEEDS, "eval_seeds": eval_seeds, "tasks": {}}
    if holdout is not None:
        summary["holdout_lock_sha256"] = lock_digest
    errors = []

    def checked(path, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, OSError, AttributeError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
            return None

    for task in tasks:
        root = base / task
        config = checked(root, protocol.frozen_config, root, task)
        if config is None:
            continue
        env = config["env_kwargs"]
        tsum = {"methods": {}, "baselines": {}, "evaluation_config": config}
        scenarios = {}
        tsum["paired_scenarios"] = scenarios

        def collect_rate(path, es, report, rates):
            if report is None:
                return
            identity = {key: report[key] for key in ("scenario_hash", "runtime_contract", "backend")}
            if scenarios.setdefault(es, identity) != identity:
                errors.append(f"{path}: unpaired initial states or runtime contract")
            reports.append(report)
            rates.append(report["success_rate"])

        for method in methods:
            reports, matrix = [], []
            per_seed, costs, sample_eff = [], [], []
            for seed in TRAIN_SEEDS:
                folder = root / method / f"seed_{seed}"
                train = checked(folder, protocol.validate_train, folder, task, method, seed)
                if train is not None:
                    run, settings = train
                    if settings != env:
                        errors.append(f"{folder}: mismatched training environment")
                    costs.append(run)
                rates = []
                for es in eval_seeds:
                    path = folder / f"eval_seed_{es}.json"
                    rep = checked(path, protocol.validate_eval, path, task, es, env, policy=True)
                    collect_rate(path, es, rep, rates)
                if len(rates) == len(eval_seeds):
                    matrix.append(rates)
                    per_seed.append(_mean(rates))
                    steps, vals = _success_tag(folder)
                    if vals:
                        sample_eff.append(_steps_to_threshold(steps, vals))
            if len(per_seed) == len(TRAIN_SEEDS):
                tsum["methods"][method] = {
                    **_metrics(reports), "success_matrix": matrix,
                    "success_per_seed": per_seed, "success_mean": _mean(per_seed),
                    "success_std": _std(per_seed), "success_min": min(per_seed),
                    "n_seeds": len(per_seed),
                    "mean_ppo_transitions": _mean([c["transitions"] for c in costs]),
                    "mean_expert_transitions": _mean([c.get("expert_transitions", 0) for c in costs]),
                    "mean_transitions": _mean([c.get("total_transitions", c["transitions"]) for c in costs]),
                    "mean_ppo_wall_seconds": _mean([c["train_wall_seconds"] for c in costs]),
                    "mean_train_wall_seconds": _mean([c.get("total_learning_seconds", c["train_wall_seconds"]) for c in costs]),
                    "steps_to_90pct_final": _mean(sample_eff) if len(sample_eff) == len(TRAIN_SEEDS) else None,
                }
        for variant in config["variants"]:
            reports = []
            name = variant or "default"
            rates = []
            for es in eval_seeds:
                folder = root / "baselines" / name / f"seed_{es}"
                path = folder / (f"baseline_{variant}.json" if variant else "baseline.json")
                rep = checked(path, protocol.validate_eval, path, task, es, env, variant)
                collect_rate(path, es, rep, rates)
            if len(rates) == len(eval_seeds):
                tsum["baselines"][name] = {
                    **_metrics(reports),
                    "success_per_seed": rates, "success_mean": _mean(rates),
                    "success_std": _std(rates), "success_min": min(rates), "n_eval_seeds": len(rates),
                }
        if not errors:
            _paired(tsum, methods)
        summary["tasks"][task] = tsum

    failure = destination / "validation_errors.json"
    if errors:
        failure.write_text(json.dumps(errors, indent=2))
        raise ValueError(f"Invalid experiment matrix ({len(errors)} errors); see {failure}: {errors[0]}")
    payload = json.dumps(summary, indent=2, allow_nan=False)
    _write_report(summary, destination)
    (destination / "summary.json").write_text(payload)
    failure.unlink(missing_ok=True)
    print(f"wrote {destination / 'summary.json'} and {destination / 'report.md'}")
    return summary


def _write_report(summary, destination):
    methods = summary["methods"]
    lines = [
        "# 5-Seed Benchmark Protocol -- Results",
        "",
        f"Commit `{summary['git_commit']}`",
        "",
        f"Training seeds {summary['train_seeds']}. Evaluation seeds {summary['eval_seeds']}.",
        f"Holdout lock `{summary['holdout_lock_sha256']}`" if "holdout_lock_sha256" in summary
        else "Public evaluation matrix.",
        "Each training seed's success rate is the mean over the 5 evaluation seeds.",
        "RL variability is across training seeds. Baseline variability is across evaluation seeds.",
        "Transitions and training time include online expert collection and BC fitting when used.",
        "",
    ]
    for task, tsum in summary["tasks"].items():
        lines += [f"## {task}", "", "| method | success rate (mean±std) | min seed | transitions | train wall |", "|---|---|---|---|---|"]
        rows = [(f"baseline: {n}", tsum["baselines"][n]) for n in tsum["baselines"]]
        rows += [(m, tsum["methods"].get(m) or {}) for m in methods]
        for name, d in rows:
            if not d or d.get("success_mean") is None:
                continue
            sr = d["success_mean"]
            std = d.get("success_std")
            mn = d.get("success_min")
            tr = d.get("mean_transitions")
            wall = d.get("mean_train_wall_seconds")
            lines.append(
                "| {} | {:.3f} ± {:.3f} | {:.3f} | {} | {} |".format(
                    name,
                    sr,
                    std if std is not None else float("nan"),
                    mn if mn is not None else float("nan"),
                    f"{tr / 1e6:.1f}M" if tr else "--",
                    f"{wall / 3600:.2f} h" if wall else "--",
                )
            )
        lines += ["", "First-episode metrics and mean worst-5% return within each cohort", "",
                  "| metric | " + " | ".join(name for name, _ in rows) + " |",
                  "|---|" + "---|" * len(rows)]
        metrics = sorted({key for _, d in rows for key in d["task_metrics"]})
        for key in ["return_lower_cvar_05_mean", *metrics]:
            values = [d.get(key, d["task_metrics"].get(key)) for _, d in rows]
            lines.append(f"| {key} | " + " | ".join("--" if x is None else f"{x:.5g}" for x in values) + " |")
        lines += ["", "Success differences against the default baseline, in evaluation seed order", ""]
        for m in methods:
            delta = tsum["methods"][m]["paired_delta_vs_default_by_eval_seed"]
            lines.append(f"- {m} " + ", ".join(f"{x:+.4f}" for x in delta))
        se = {m: tsum["methods"][m].get("steps_to_90pct_final") for m in methods if tsum["methods"].get(m)}
        if any(v is not None for v in se.values()):
            lines += ["", "Sample efficiency (updates to 90% of the run's own final rolling success):"]
            lines += [f"- {m}: {v:.0f}" for m, v in se.items() if v is not None]
        lines.append("")
    (destination / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Require all train/eval seeds and baseline variants")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    args = parser.parse_args()
    aggregate(tasks=args.tasks, methods=args.methods)
