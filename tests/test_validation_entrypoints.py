"""End-to-end CPU checks. Tiny runs are integration tests, never benchmark scores."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from algorithms.provenance import digest
from scripts.first_episode import lower_tail
from scripts.validation_profiles import apply_profile

ROOT = Path(__file__).resolve().parents[1]


def test_profiles_do_not_modify_training(tmp_path):
    training = {"domain_randomize": {"mass": [0.9, 1.1]}, "aero": "realistic", "dryden": .3}
    assert apply_profile("quadx", training, "E0")["aero"] == "legacy"
    assert apply_profile("quadx", training, "E1")["domain_randomize"] is False
    assert apply_profile("quadx", training, "E2")["dryden"] == 0
    assert apply_profile("quadx", training, "E3")["domain_randomize"] is False
    assert apply_profile("quadx", training, "E4")["dryden"] == .3
    shift = tmp_path / "ood.json"
    shift.write_text('{"mass":[1.12,1.2]}')
    assert apply_profile("quadx", training, "E5", shift)["domain_randomize"]["mass"][0] == 1.12
    assert training["domain_randomize"]["mass"] == [.9, 1.1]
    shift.write_text('{"mass":[1.05,1.2]}')
    with pytest.raises(ValueError):
        apply_profile("quadx", training, "E5", shift)
    with pytest.raises(ValueError):
        apply_profile("satellite", training, "E3")


def test_tail_fractional_boundary():
    assert lower_tail([]) is None
    assert lower_tail([1., 3., 5.], .5) == pytest.approx(5/3)


@pytest.mark.parametrize("method", ["ppo_scratch", "bc_ppo", "residual_ppo"])
def test_train_save_reload_and_matched_baseline(method, tmp_path, monkeypatch):
    from scripts.run_experiment import _runner_template
    import environments.satellite.rendezvous_docking.train_docking as entry
    from algorithms.train_utils import run_training
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    bc = "dict(steps=16,epochs=1,batch_size=32,fit_critic=True)" if method == "bc_ppo" else "None"
    def tiny(**options):
        from environments import SpaceDockingEnv
        options.update(num_envs=8, updates=1, backend="cpu", num_steps_per_env=8,
                       performance=False, env_kwargs={"domain_randomize": {"mass": [.97, 1.03]}})
        run_training("docking", SpaceDockingEnv, **options)
    monkeypatch.setattr(entry, "main", tiny)
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        exec(_runner_template("docking", method, 11, str(tmp_path), bc), {})
    finally:
        torch.set_num_threads(prev)
    def load(name):
        return json.loads((tmp_path / name).read_text())
    cfg, run = load("config.json"), load("run.json")
    assert run["checkpoint_hash"] == digest(tmp_path / "checkpoint.pt")
    assert run["config_hash"] == digest(tmp_path / "config.json")
    assert cfg["experiment_meta"]["method"] == method
    assert bool(cfg.get("bc_warmstart")) == (method == "bc_ppo")
    assert bool(cfg.get("residual")) == (method == "residual_ppo")
    if method == "bc_ppo":
        assert run["expert_transitions"] == 16 * 8
        assert run["total_transitions"] == (16 + 8) * 8
        assert run["total_learning_seconds"] > run["train_wall_seconds"]
    else:
        assert run["total_transitions"] == run["transitions"] == 8 * 8
    if method == "residual_ppo":
        assert cfg["residual"]["residual_rho"] == pytest.approx([.05]*3)
    for script, args in (("eval", []), ("baseline_eval", ["--domain-randomize", "config"])):
        subprocess.run([sys.executable, str(ROOT / "scripts" / (script + ".py")), "docking",
                        "--out", str(tmp_path), "--num-envs", "8", "--backend", "cpu",
                        "--seed", "1011", *args], check=True, cwd=ROOT, timeout=120)
    policy, baseline = load("eval.json"), load("baseline.json")
    for field in ("scenario_hash", "runtime_contract", "env_kwargs", "config_hash"):
        assert policy[field] == baseline[field]
    for report in (policy, baseline):
        assert report["complete"] and report["episodes_finished"] == 8
        assert report["env_kwargs"]["domain_randomize"]["mass"] == [.97, 1.03]
        assert report["return_lower_cvar_05"] == min(x["episode_return"] for x in report["episodes"])
        assert 0 <= report["task_metrics"]["command_saturation_fraction"] <= 1


def test_parameter_draws_change_hash():
    from types import SimpleNamespace
    from algorithms.provenance import initial_hash
    obs = {"policy": torch.zeros(2, 3)}
    env = SimpleNamespace(_dr_scales={"mass": torch.tensor([1., 1.05])})
    before = initial_hash(env, obs)
    env._dr_scales["mass"][1] = .95
    assert before != initial_hash(env, obs)


def test_zero_success_never_meets_sample_efficiency_threshold():
    from scripts.aggregate_5seed import _steps_to_threshold
    assert _steps_to_threshold([1, 2, 3], [0., 0., 0.]) is None


@pytest.mark.parametrize("error", ["exception", "observation", "reward", "action"])
def test_expert_faults_do_not_become_demonstrations(error):
    from algorithms.warmstart.bc_warmstart import collect_expert

    class Fault:
        num_envs = num_actions = 1
        device = "cpu"
        count = 0

        def conventional_controller(self, env, design=None):
            return self

        def reset_idx(self, done):
            pass

        def actions(self, obs):
            return torch.tensor([[2. if self.count and error == "action" else 0.]])

        def get_observations(self):
            return {"policy": torch.tensor([[float("nan") if self.count and error == "observation" else 0.]])}

        def step(self, actions):
            self.count += 1
            if error == "exception":
                raise RuntimeError("simulator failed")
            flag = torch.tensor([False])
            return {}, torch.tensor([float("nan") if error == "reward" else 0.]), flag, flag, {}

    with pytest.raises({"exception": RuntimeError, "action": ValueError}.get(error, FloatingPointError)):
        collect_expert(Fault(), 2)
