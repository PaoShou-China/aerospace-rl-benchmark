"""Custodian-run seed commitment, model lock and isolated evaluation. See docs/holdout.md."""
import argparse
import json
import os
import secrets
import shutil
from pathlib import Path

if __package__:
    from . import aggregate_5seed as stats
else:
    import aggregate_5seed as stats

from algorithms.provenance import digest, revision

p = stats.protocol
require = p._require


def _save(path, obj):
    # Exclusive creation avoids silently replacing a commitment or consumed marker.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(obj, f, sort_keys=True, indent=2)


def _selection(tasks, methods):
    for names, allowed in ((tasks, p.TASKS), (methods, p.METHODS)):
        require(names and len(names) == len(set(names)) and set(names) <= set(allowed),
                "invalid task/method selection")


def seal(secret, public, tasks, methods, exclude):
    _selection(tasks, methods)
    require(not secret.resolve().is_relative_to(p._ROOT), "store the secret outside the repository")
    blocked = sorted(set(p.TRAIN_SEEDS + p.EVAL_SEEDS + [7, 13, 21, 101] + exclude))
    seeds = []
    while len(seeds) < 5:
        seed = secrets.randbelow(2**31 - 1)
        if seed not in blocked and seed not in seeds:
            seeds.append(seed)
    _save(secret, dict(nonce=secrets.token_hex(32), seeds=seeds))
    _save(public, dict(version=1, tasks=tasks, methods=methods, excluded=blocked,
                       train_seeds=p.TRAIN_SEEDS, episodes=p.EVAL_ENVS, commitment=digest(secret)))


def snapshot(root, public):
    """Validate the declared arms and hash every file needed in the isolated run."""
    contract = p._read(public)
    tasks, methods = contract["tasks"], contract["methods"]
    _selection(tasks, methods)
    require(contract["version"] == 1 and contract["episodes"] == p.EVAL_ENVS
            and contract["train_seeds"] == p.TRAIN_SEEDS, "different protocol")
    source = revision()
    require(source["git_commit"] and source["git_dirty"] is False, "clean checkout required")
    files = {}
    for task in tasks:
        task_dir = root / task
        frozen = p.frozen_config(task_dir, task)
        require(frozen["variants"] == p._baseline_variants(task), "unexpected baseline selection")
        paths = [task_dir / "evaluation_config.json"]
        for method in methods:
            for seed in p.TRAIN_SEEDS:
                directory = task_dir / method / f"seed_{seed}"
                _, env = p.validate_train(directory, task, method, seed)
                require(env == frozen["env_kwargs"], "training config differs from frozen config")
                paths.extend(directory / name for name in ("run.json", "config.json", "checkpoint.pt"))
        for path in paths:
            files[path.relative_to(root).as_posix()] = digest(path)
    return dict(source=source, public_sha256=digest(public), files=files)


def evaluate(root, public, lock, pinned, secret, output):
    require(digest(lock) == pinned, "wrong externally recorded lock hash")
    frozen = p._read(lock)
    require(snapshot(root, public) == frozen, "changed model, config, code or commitment")
    contract = p._read(public)
    require(digest(secret) == contract["commitment"], "wrong reveal")
    seeds = p._read(secret)["seeds"]
    require(len(seeds) == len(set(seeds)) == 5 and all(type(x) is int and 0 <= x < 2**31 for x in seeds)
            and not set(seeds).intersection(contract["excluded"] + p.TRAIN_SEEDS + p.EVAL_SEEDS),
            "invalid or overlapping seed set")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, checksum in frozen["files"].items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, dest)
        require(digest(dest) == checksum, f"copy mismatch {name}")
    _save(secret.with_name(secret.name + ".consumed"), dict(lock_sha256=pinned))
    for task in contract["tasks"]:
        for es in seeds:
            for variant in p.frozen_config(output / task, task)["variants"]:
                p._baseline_one((task, variant, es), output=output)
            for method in contract["methods"]:
                for seed in p.TRAIN_SEEDS:
                    p._eval_one((task, method, seed, es), output=output)
    require(snapshot(output, public) == frozen, "inputs changed during evaluation")
    return stats.aggregate(tasks=contract["tasks"], methods=contract["methods"],
                           holdout=(output, seeds, pinned))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("seal", "lock", "evaluate"):
        cmd = commands.add_parser(phase)
        cmd.add_argument("--public", type=Path, required=True)
        if phase != "lock":
            cmd.add_argument("--secret", type=Path, required=True)
        if phase == "seal":
            cmd.add_argument("--tasks", nargs="+", choices=p.TASKS, required=True)
            cmd.add_argument("--methods", nargs="+", choices=p.METHODS, default=p.METHODS)
            cmd.add_argument("--exclude", nargs="+", type=int, default=[])
        else:
            cmd.add_argument("--root", type=Path, default=p.OUT_ROOT)
            cmd.add_argument("--lock", type=Path, required=True)
        if phase == "evaluate":
            cmd.add_argument("--pinned", required=True)
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "seal":
        seal(args.secret, args.public, args.tasks, args.methods, args.exclude)
        print("Public protocol SHA-256", digest(args.public))
    elif args.phase == "lock":
        _save(args.lock, snapshot(args.root, args.public))
        print("Lock SHA-256", digest(args.lock))
    else:
        evaluate(args.root, args.public, args.lock, args.pinned, args.secret, args.output)


if __name__ == "__main__":
    main()
