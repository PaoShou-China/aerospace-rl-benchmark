"""Regression tests for audited P0/P1 physics, tier, Residual RL, and eval invariants."""
from __future__ import annotations

import torch

from algorithms.baselines.baselines import build_baseline
from algorithms.residual.residual_env import ResidualVecEnv
from environments.common.tiers import tier_env_kwargs
from environments.satellite.attitude_control.env import SatelliteAttitudeEnv
from environments.satellite.orbit_transfer.env import LowThrustTransferEnv
from environments.satellite.rendezvous_docking.env import SpaceDockingEnv, SpaceRendezvousEnv
from scripts.eval_common import run_deterministic_eval
from scripts.run_experiment import _runner_template


def test_transfer_float64_no_free_fuel_and_zero_thrust_sr():
    env = LowThrustTransferEnv(num_envs=16, backend="cpu", seed=7, domain_randomize=False)
    zero = torch.zeros((16, 3), dtype=torch.float32)
    for _ in range(166):
        env.step(zero)
    assert int(env.completed_successes.sum().item()) == 0

    env2 = LowThrustTransferEnv(num_envs=2, backend="cpu", seed=7, domain_randomize=False)
    one_axis = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    for _ in range(165):
        env2.step(one_axis)
    dm_sim = float((env2.mass0 - env2.m).mean().item())
    dm_exact = 165 * 300.0 * 0.01 / (4000.0 * 9.80665)
    assert abs(dm_sim - dm_exact) / dm_exact < 1e-6


def test_satellite_wie_pyramid_geometry_and_zero_home_momentum():
    env = SatelliteAttitudeEnv(num_envs=4, backend="cpu", seed=7, domain_randomize=False)
    # Gimbal axes g_i must be orthogonal to r_i(0) and tilted (non-zero z component)
    g_dot_r = (env.gimbal_axes * env.rotor_axes_ref).sum(-1)
    assert float(g_dot_r.abs().max().item()) < 1e-6
    assert float(env.gimbal_axes[:, 2].abs().min().item()) > 0.5
    # Sum r_i(0) == 0 natively at theta = 0
    assert float(env.rotor_axes_ref.sum(0).abs().max().item()) < 1e-6
    assert float(env.gimbal_home.abs().max().item()) == 0.0


def test_docking_and_rendezvous_vbar_observable_and_no_goal_trap():
    vbar = torch.tensor([0.0, 1.0, 0.0])
    for cls in (SpaceDockingEnv, SpaceRendezvousEnv):
        env = cls(num_envs=16, backend="cpu", seed=7, domain_randomize=False)
        assert torch.allclose(env.port_dir, vbar.expand_as(env.port_dir))
        assert bool((env.p[:, 1] >= -1e-6).all())


def test_t2_tier_widens_dr_ranges_by_1_5x():
    kw1 = tier_env_kwargs("satellite", "T1_realistic_dr", SatelliteAttitudeEnv)
    kw2 = tier_env_kwargs("satellite", "T2_ood_mismatch", SatelliteAttitudeEnv)
    e1 = SatelliteAttitudeEnv(num_envs=2, backend="cpu", seed=7, **kw1)
    e2 = SatelliteAttitudeEnv(num_envs=2, backend="cpu", seed=7, **kw2)
    w1 = e1._domain_randomize["inertia"][1] - e1._domain_randomize["inertia"][0]
    w2 = e2._domain_randomize["inertia"][1] - e2._domain_randomize["inertia"][0]
    assert abs(w2 / w1 - 1.5) < 1e-6


def test_residual_identity_squash_full_authority_and_eval_uses_applied():
    base = SpaceDockingEnv(num_envs=4, backend="cpu", seed=7, domain_randomize=False)
    ctrl = build_baseline("docking", base, None)
    env = ResidualVecEnv(base, ctrl, residual_rho=0.05, task="docking")
    assert env.residual_squash == "identity"
    env.step(torch.ones((4, 3), dtype=torch.float32))
    assert abs(float(env.last_residual.abs().max().item()) - 0.10) < 1e-5
    # Deterministic eval runs cleanly on ResidualVecEnv using last_applied
    res = run_deterministic_eval(env, lambda o: torch.zeros((4, 3)), max_steps=600)
    assert res["episodes_finished"] == 4
    assert res["successes"] == 4


def test_bc_ppo_stable_runner_template_enables_stabilizers():
    tpl = _runner_template("satellite", "bc_ppo_stable", 11, "/tmp/out", "{'checkpoint': 'x.pt'}")
    for key in ("freeze_obs_norm", "kl_anchor_coef", "bc_anchor", "actor_freeze_updates"):
        assert key in tpl


def test_run_experiment_supports_tier_and_flashsac_methods():
    for m in ("flashsac_scratch", "bc_flashsac", "residual_flashsac"):
        tpl = _runner_template("docking", m, 11, "/tmp/out", "None", tier="T1")
        assert "overrides['algo'] = 'flash_sac'" in tpl
        assert "tier_env_kwargs('docking', 'T1_realistic_dr'" in tpl
        if m == "residual_flashsac":
            assert "ResidualVecEnv" in tpl
            assert "residual_squash='identity'" in tpl


def test_flashsac_bc_pretrain_huber_and_optimizer_checkpoint(tmp_path):
    from algorithms.flash_sac import FlashSACRunner
    from algorithms.residual.residual_env import zero_init_policy_output
    from algorithms.train_utils import RslVecEnv

    env = SpaceDockingEnv(num_envs=4, backend="cpu", seed=7, domain_randomize=False)
    cfg = {
        "num_steps_per_env": 4,
        "algorithm": {"gamma": 0.99, "batch_size": 8, "utd": 1, "buffer_size": 256, "hidden_dim": 32},
    }
    runner = FlashSACRunner(RslVecEnv(env), cfg, log_dir=str(tmp_path), device="cpu")
    zero_init_policy_output(runner)
    det0 = runner.get_inference_policy("cpu")(env.get_observations())
    assert float(det0.abs().max().item()) == 0.0
    obs = torch.randn(32, 6)
    acts = torch.tanh(torch.randn(32, 3))
    rews = torch.zeros(32)
    next_obs = torch.randn(32, 6)
    terms = torch.zeros(32)
    rep = runner.bc_pretrain(obs, acts, rews, next_obs, terms, epochs=3, batch_size=16, critic_warmup_steps=2)
    assert rep["buffer_seeded"] == 32
    runner.learn(num_learning_iterations=1)
    ckpt = tmp_path / "flashsac.pt"
    saved = runner.save(str(ckpt))
    assert "actor_opt" in saved and "critic_opt" in saved and "alpha_opt" in saved
    runner.load(str(ckpt), load_optimizer=True)
