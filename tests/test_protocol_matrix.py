"""CPU-only end-to-end checks of the formal aggregation and resume gates."""
import json

import pytest

from scripts import aggregate_5seed as a
from scripts import run_experiment as r


def dump(path, **obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(r, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(r, "LOG_FILE", tmp_path / "test.log")
    monkeypatch.setattr(r, "_commit", lambda: "abc")
    monkeypatch.setattr(r, "EVAL_ENVS", 2)
    monkeypatch.setattr(r, "_baseline_variants", lambda task: [None, "one", "two"])
    monkeypatch.setattr(a, "_success_tag", lambda p: (None, None))
    root = tmp_path / "transfer"
    common = dict(git_commit="abc", git_dirty=False, backend="gpu")
    env = {"domain_randomize": {"mass": [0.8, 1.2]}}
    cohort = dict(task="transfer", scenario_hash="0" * 64, env_kwargs=env, complete=True, num_envs=2,
                  protocol="first_episode_per_replica", episodes_finished=2,
                  episodes_expected=2, successes=1, success_rate=0.5,
                  metric_counts={"fuel": 6.0}, return_lower_cvar_05=0,
                  metric_tails={"fuel": dict(n=2, lower_mean_05=0, upper_mean_05=6.0 * 0.1 / 0.1)},
                  episodes=[dict(metrics={"fuel": 6*i}, replica=i, complete=True, success=bool(i), episode_return=i)
                            for i in range(2)])
    for seed in a.TRAIN_SEEDS:
        folder = root / "ppo_scratch" / f"seed_{seed}"
        dump(folder / "config.json", env_kwargs=env, experiment_meta={"method": "ppo_scratch"})
        (folder / "checkpoint.pt").write_bytes(b"model")
        identity = dict(**common, config_hash=r._sha(folder / "config.json"),
                        checkpoint_hash=r._sha(folder / "checkpoint.pt"))
        dump(folder / "run.json", **identity, task_id="transfer", seed=seed, algo="ppo",
             updates=1, transitions=100, train_wall_seconds=1.2)
        for es in a.EVAL_SEEDS:
            dump(folder / f"eval_seed_{es}.json", **identity, **cohort, runtime_contract=dict(task="transfer", seed=es), quick=False, seed=es)
    r._freeze("transfer", ["ppo_scratch"], a.TRAIN_SEEDS)
    for variant in r._baseline_variants("transfer"):
        for es in a.EVAL_SEEDS:
            name = variant or "default"
            folder = root / "baselines" / name / f"seed_{es}"
            dump(folder / "config.json", **r.frozen_config(root, "transfer"))
            path = folder / (f"baseline_{variant}.json" if variant else "baseline.json")
            dump(path, **common, **cohort, runtime_contract=dict(task="transfer", seed=es), seed=es, baseline_variant=name,
                 config_hash=r._sha(folder / "config.json"))
    return root


def subset():
    return a.aggregate(tasks=["transfer"], methods=["ppo_scratch"])


def test_valid_subset_isolated(matrix):
    values = subset()["tasks"]["transfer"]
    assert values["methods"]["ppo_scratch"]["success_per_seed"] == [0.5] * 5
    assert len(values["baselines"]) == 3
    assert not (matrix.parent / "summary.json").exists()
    with pytest.raises(ValueError, match="Invalid experiment matrix"):
        a.aggregate()


@pytest.mark.parametrize("patch", [
    {"episodes_finished": 1, "complete": False, "success_rate": 1.0},
    {"backend": "cpu"}, {"git_dirty": True}, {"seed": 1}, {"success_rate": float("nan")},
    {"success_rate": 1}, {"successes": 0}, {"env_kwargs": {}},
    {"checkpoint_hash": "fake"}, {"episodes": []}, {"git_commit": "other"},
])
def test_reject_invalid_report_and_cache(matrix, patch):
    path = matrix / "ppo_scratch/seed_11/eval_seed_1011.json"
    data = r._read(path)
    env = data["env_kwargs"]
    dump(path, **{**data, **patch})
    assert not r._cached(path, r.validate_eval, path, "transfer", 1011, env, policy=True)
    with pytest.raises(ValueError, match="Invalid experiment matrix"):
        subset()


@pytest.mark.parametrize("file", ["ppo_scratch/seed_22/checkpoint.pt",
                                  "baselines/two/seed_1022/baseline_two.json",
                                  "ppo_scratch/seed_55/eval_seed_1011.json"])
def test_missing_cell(matrix, file):
    (matrix / file).unlink()
    with pytest.raises(ValueError, match="Invalid experiment matrix"):
        subset()


def test_runner_identity():
    assert len(r.METHODS) == 3
    script = r._runner_template("transfer", "residual_ppo", 11, "out", "None")
    compile(script, "<test>", "exec")
    assert "ResidualVecEnv(env" in script and "runner_init_hook" in script
    assert "'method': 'residual_ppo'" in script

def test_reject_unpaired_scenario(matrix):
    path = matrix / "baselines/one/seed_1011/baseline_one.json"
    dump(path, **{**r._read(path), "scenario_hash": "a" * 64})
    with pytest.raises(ValueError, match="unpaired"):
        subset()


def test_task_metrics_and_paired_gaps(matrix):
    values = subset()["tasks"]["transfer"]["methods"]["ppo_scratch"]
    assert values["task_metrics"]["fuel"] == 3
    assert values["return_lower_cvar_05_mean"] == 0
    assert values["paired_delta_vs_default_by_eval_seed"] == [0.] * 5
    other = dict(values, success_per_seed=[0.75] * 5, success_matrix=[[0.75] * 5] * 5)
    arms = dict(ppo_scratch=values, bc_ppo=other)
    a._paired(dict(methods=arms, baselines={"default": values}), list(arms))
    assert other["paired_delta_vs_scratch_by_train_seed"] == [0.25] * 5


def test_precommitment(matrix, monkeypatch):
    from scripts import holdout as h
    monkeypatch.setattr(h, "revision", lambda: dict(git_commit="abc", git_dirty=False))
    root = matrix.parent
    public, secret, lock, out = [root / x for x in ("public", "secret", "lock", "out")]
    h.seal(secret, public, ["transfer"], ["ppo_scratch"], [123])
    assert "seeds" not in r._read(public)
    seeds = r._read(secret)["seeds"]
    assert len(set(seeds)) == 5 and not set(seeds).intersection(r._read(public)["excluded"])
    h._save(lock, h.snapshot(root, public))
    pinned = h.digest(lock)
    with pytest.raises(ValueError, match="wrong externally"):
        h.evaluate(root, public, lock, "wrong", secret, out)
    with pytest.raises(ValueError, match="wrong reveal"):
        h.evaluate(root, public, lock, pinned, public, out)
    (matrix / "ppo_scratch/seed_11/checkpoint.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        h.evaluate(root, public, lock, pinned, secret, out)
    assert not out.exists()
    (matrix / "ppo_scratch/seed_11/checkpoint.pt").write_bytes(b"model")

    def replay(job, *, output):
        if len(job) == 3:
            task, variant, es = job
            folder = matrix / "baselines" / (variant or "default")
            src = folder / "seed_1011"
            dest = output / folder.relative_to(root) / f"seed_{es}"
            dump(dest / "config.json", **r._read(src / "config.json"))
            source = next(src.glob("baseline*.json"))
            path = dest / source.name
        else:
            task, method, seed, es = job
            folder = matrix / method / f"seed_{seed}"
            source = folder / "eval_seed_1011.json"
            path = output / folder.relative_to(root) / f"eval_seed_{es}.json"
        rep = r._read(source)
        rep["runtime_contract"]["seed"] = rep["seed"] = es
        dump(path, **rep)

    monkeypatch.setattr(r, "_baseline_one", replay)
    monkeypatch.setattr(r, "_eval_one", replay)
    summary = h.evaluate(root, public, lock, pinned, secret, out)
    assert summary["eval_seeds"] == seeds and summary["holdout_lock_sha256"] == pinned
    with pytest.raises(FileExistsError):
        h.evaluate(root, public, lock, pinned, secret, root / "second")

def test_reject_tampered_physical_data(matrix):
    path = next(matrix.rglob("eval_seed_*.json"))
    rep = json.loads(path.read_text())
    rep["episodes"][0]["metrics"]["fuel"] += 1
    dump(path, **rep)
    with pytest.raises(ValueError, match="Invalid experiment matrix"):
        subset()
