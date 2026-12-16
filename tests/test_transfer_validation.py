"""Transfer-v2 regression tests on the actual CPU plant."""
import numpy as np
import pytest
import torch

from environments.satellite.orbit_transfer.env import LowThrustTransferEnv, TransferCriteria
from environments.satellite.orbit_transfer.validate_transfer import propagate


def test_criteria():
    c = TransferCriteria()
    assert c.reached(10_000, -4_000, 0.012)
    assert not c.reached(9999, 0, 0)
    assert not c.reached(10_000, -4001, 0)
    assert not c.reached(10_000, 0, 0.012001)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TransferCriteria(min_perigee_raise_m=bad)


def test_terminal_physics_and_scoring():
    # Coast and four constant-thrust histories. Include each
    # initial phase under a feasible, independently propagated reference burn.
    n = 8
    env = LowThrustTransferEnv(num_envs=5+n, domain_randomize=False)
    assert env.r.dtype == env.v.dtype == env.m.dtype == torch.float64
    assert env.cfg["benchmark"]["task_version"] == "transfer-v2"
    phases = torch.arange(n, dtype=torch.float64)*(2*np.pi/n)-np.pi
    env.r[5:], env.v[5:] = env._kepler_to_cartesian(phases)
    env.ra0[:], env.rp0[:] = env._radii(env.r, env.v, env.mu)
    action = torch.zeros(env.num_envs, 3)
    action[1:5] = torch.tensor([[1, 0, 0], [1, 0.5, 0], [1, 1, 0], [1, 1, 1]])
    total = torch.zeros(env.num_envs, dtype=torch.float64)
    for _ in range(env.max_steps):
        r, v = env.r[5:], env.v[5:]
        action[5:] = (v / v.norm(dim=-1, keepdim=True)) * (r.norm(dim=-1, keepdim=True) > env.sma0)
        obs, reward, term, trunc, extras = env.step(action)
        total += reward
    assert obs["policy"].dtype == reward.dtype == torch.float32
    assert term.all() and not trunc.any() and not extras["time_outs"].any()
    assert (env.completed_episodes == 1).all()
    assert env.completed_successes[0].item() == 0
    assert env.completed_successes[5:].all()
    metrics = env.completed_metrics
    assert abs(metrics["perigee_raise_km"][0]) < 1e-6
    assert abs(metrics["apo_drift_km"][0]) < 1e-6
    expected = action[:5].double().abs().sum(1) * 49800 * 0.01 / (4000*9.80665)
    torch.testing.assert_close(metrics["propellant_kg"][:5], expected, rtol=0, atol=1e-10)
    outcome = 2*env.completed_successes.double()-1
    torch.testing.assert_close(env.completed_returns, outcome, rtol=0, atol=1e-11)
    torch.testing.assert_close(total, outcome, rtol=0, atol=1e-7)
    diagnostic = 0.1*(metrics["perigee_raise_km"]-metrics["apo_drift_km"])-20*metrics["propellant_kg"]
    torch.testing.assert_close(diagnostic, metrics["terminal_reward"])
    reference = propagate(substeps=60, n=n)
    np.testing.assert_allclose(metrics["perigee_raise_km"][5:]*1000, reference[:, 0], rtol=0, atol=.002)
    np.testing.assert_allclose(metrics["apo_drift_km"][5:]*1000, abs(reference[:, 1]), rtol=0, atol=.002)
    np.testing.assert_allclose(metrics["propellant_kg"][5:], reference[:, 2], rtol=0, atol=1e-9)


def test_randomized_mass_balance():
    env = LowThrustTransferEnv(num_envs=4, domain_randomize=True,
                               transfer_criteria={"min_perigee_raise_m": 5000.0})
    assert env.cfg["benchmark"]["criteria"]["min_perigee_raise_m"] == 5000
    before = env.m.clone()
    env.step(torch.ones((4, 3)))
    expected = env.f_max * 3 * env.dt / (env.isp * env.g0)
    torch.testing.assert_close(before-env.m, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("variant", ["gauss_tangential", "q_law", "edelbaum"])
def test_shared_budget_and_historical_profile(variant):
    from algorithms.baselines.baselines import build_baseline

    env = LowThrustTransferEnv(num_envs=3, domain_randomize=False,
                               transfer_criteria={"min_perigee_raise_m": 7000,
                                                  "max_propellant_kg": 0.008})
    ctrl = build_baseline("transfer", env, variant)
    old = build_baseline("transfer", env, variant, legacy=True)
    assert ctrl.config()["profile"] == "transfer-v2"
    assert old.config()["profile"] == "historical"
    assert ctrl.budget.raise_m == pytest.approx(7000 + ctrl.budget.margin)
    obs = env.obs_buf.clone()
    u = torch.ones((3, 3))
    torch.testing.assert_close(ctrl.budget.cap(obs, u), u)
    obs[:, 0] += 300
    obs[:, 7] -= .008
    assert not ctrl.budget.cap(obs, u).any()
    torch.testing.assert_close(old.budget.cap(obs, u), u)
    ctrl.reset_idx(torch.tensor([True, False, False]))
    assert ctrl.budget.initial_mass.tolist() == [0, 100, 100]


@pytest.mark.parametrize("profile", ["engineering", "casas_2022_train"])
def test_dop853(profile, record_property):
    from environments.satellite.orbit_transfer.validate_transfer import compare_dop853
    error = compare_dop853(profile)
    for key, value in error.items():
        record_property("peak_" + key, value)
    assert error["position_m"] < 0.1
    assert error["velocity_mps"] < 1e-4
    assert error["mass_kg"] < 1e-9


def test_literature_profile():
    from algorithms.baselines.baselines import build_baseline
    with pytest.raises(ValueError):
        LowThrustTransferEnv(transfer_profile="casas_2022_train", domain_randomize=True)
    env = LowThrustTransferEnv(num_envs=3, transfer_profile="casas_2022_train")
    assert env.ra_ref == 11e6 and env.rp_ref == 9e6
    assert env.cfg["benchmark"]["primary_metric"] == "terminal_reward"
    assert env.obs_buf.abs().max() <= 1
    for variant in (None, "edelbaum", "q_law"):
        ctrl = build_baseline("transfer", env, variant)
        obs = ctrl.budget.physical_observation(env.obs_buf)
        torch.testing.assert_close(obs[:, 1:4], env.r.float(), atol=1, rtol=1e-6)
        assert torch.isfinite(ctrl.actions(env.get_observations())).all()
    for t in range(env.max_steps):
        obs, rew, term, trunc, extra = env.step(torch.ones((3, 3)))
        if t < env.max_steps-1:
            assert not rew.any()
    assert extra["terminal_observations"]["policy"][:, 0].eq(1).all()
    torch.testing.assert_close(rew, env.completed_metrics["terminal_reward"].float())


def test_bc_return_and_policy_update():
    from algorithms.warmstart.bc_warmstart import collect_expert, returns_to_go
    env = LowThrustTransferEnv(num_envs=4, domain_randomize=False,
                               transfer_criteria={"min_perigee_raise_m": 1e6})
    # Include a failed full mission so its valid return cannot be silently
    # discarded as a rollout cut by the warm-start critic.
    obs, acts, rewards, dones, terms, successes = collect_expert(env, steps=env.max_steps)
    assert dones[-1].all() and not dones[:-1].any()
    assert not successes.any()
    empirical, valid = returns_to_go(rewards, dones, gamma=1.0, terminated=terms | successes)
    assert valid.all()
    torch.testing.assert_close(empirical[0], 2*successes[-1].float()-1, atol=2e-6, rtol=0)
    actor = torch.nn.Sequential(torch.nn.Linear(8, 3), torch.nn.Tanh())
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    scale = obs.abs().amax((0, 1)).clamp_min(1)
    loss = (actor(obs/scale)-acts).square().mean()
    opt.zero_grad()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters())
    opt.step()
    with torch.no_grad():
        _, reward, _, _, _ = env.step(actor(env.obs_buf/scale))
    assert torch.isfinite(reward).all()


def test_early_violation_is_failure():
    env = LowThrustTransferEnv(num_envs=2, domain_randomize=False)
    _, first, *_ = env.step(torch.ones((2, 3)))
    first = first.clone()
    env.m.fill_(0.9)
    _, last, term, trunc, _ = env.step(torch.zeros((2, 3)))
    assert term.all() and not trunc.any()
    torch.testing.assert_close(first+last, -torch.ones(2))
