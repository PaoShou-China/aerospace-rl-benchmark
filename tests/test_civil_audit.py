"""Independent algebra checks and hidden-state counterfactuals on CPU."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from algorithms.baselines.baselines import BASELINE_VARIANTS, build_baseline
from algorithms.controller_inputs import nominal_inputs, policy_only
from environments import make
from environments.common.dynamics import QuadDynamics, inverse_rotate, quat_from_euler
from scripts.first_episode import FirstEpisodes


@pytest.mark.parametrize("task", ["satellite", "transfer", "docking", "rendezvous"])
def test_fixed_observations_hide_random_draws(task):
    env = make(task, num_envs=4, backend="cpu", seed=123, domain_randomize=True)
    other = make(task, num_envs=4, backend="cpu", seed=321, domain_randomize=True)
    try:
        assert any(not torch.equal(env._dr_scales[k], other._dr_scales[k]) for k in env._dr_scales)
        obs = env.get_observations()["policy"].clone()
        for variant in [None, *BASELINE_VARIANTS[task]]:
            a, b = (build_baseline(task, e, variant) for e in (env, other))
            assert not hasattr(a.env, "_dr_scales") and not hasattr(b.env, "reset")
            for i in range(3):
                x, y = (policy_only({"policy": obs, "critic": torch.full_like(obs, value)})
                        for value in (1., -1.))
                assert set(x) == {"policy"}
                torch.testing.assert_close(a.actions(x), b.actions(y), rtol=0., atol=0.)
    finally:
        env.close()
        other.close()


@pytest.mark.parametrize("task", ["quadx", "quadx_track", "fixedwing", "quadplane", "rocket"])
def test_air_model_access(task):
    source = SimpleNamespace(device="cpu", num_envs=3, num_actions=7 if task == "rocket" else 4,
                             cfg=dict(task=task, vehicle="quadx" if task == "quadx_track" else task),
                             agent_hz=40, plant=SimpleNamespace(realistic=True, secret=123),
                             f9_real=True, ALT_REF=3., REF_OFFSET_XY=(0., 0.), secret=123)
    view = nominal_inputs(source)
    assert not hasattr(view, "secret") and not hasattr(getattr(view, "plant", None), "secret")
    for variant in [None, *BASELINE_VARIANTS[task]]:
        assert not hasattr(build_baseline(task, source, variant).env, "secret")


def test_world_body_roundtrip_vs_scipy():
    rng = np.random.default_rng(98)
    rpy = rng.uniform(-np.pi, np.pi, size=(128, 3))
    world = rng.normal(size=(128, 3))
    expected = Rotation.from_euler("xyz", rpy).inv().apply(world)
    q = quat_from_euler(torch.from_numpy(rpy))
    for signed in (q, -q):
        np.testing.assert_allclose(inverse_rotate(signed, torch.from_numpy(world)), expected, atol=3e-14)


def test_quad_moments_and_lag_vs_closed_form():
    motor = QuadDynamics(4, "cpu")
    origin = np.array([[1,-1,0],[-1,1,0],[1,1,0],[-1,-1,0]])*.028
    zeros = torch.zeros(4, 3)
    for i in range(1, 31):
        force, moment = motor.step(torch.eye(4), zeros, zeros)
        speed_sq = (1 - (1 - 1/2.4)**i)**2 * 2 / (4*3.16e-10)
        thrust = np.tile([0, 0, 3.16e-10*speed_sq], (4, 1))
        reference = np.cross(origin, thrust)
        reference[:, 2] += np.array([-1,-1,1,1])*7.94e-12*speed_sq
        np.testing.assert_allclose(force, thrust, rtol=5e-7)
        np.testing.assert_allclose(moment, reference, rtol=5e-7)
    pwm = (.027*9.81/2)**.5
    motor.reset(slice(None), pwm)
    f, t = motor.step(torch.full((4,4), pwm), zeros, zeros)
    torch.testing.assert_close(f[:,2], torch.full((4,), .027*9.81))
    assert torch.count_nonzero(t) == 0


def test_tail_excludes_no_contact_and_rejects_nan():
    env = SimpleNamespace(num_envs=3, device="cpu", completed_episodes=torch.zeros(3).long(),
                          completed_returns=torch.zeros(3), completed_successes=torch.zeros(3),
                          completed_metrics=dict(pad_touch_rate=torch.zeros(3), touch_speed=torch.zeros(3)))
    c = FirstEpisodes(env)
    env.completed_episodes += 1
    env.completed_metrics["pad_touch_rate"][:2] = 1.
    env.completed_metrics["touch_speed"][:] = torch.tensor([2., 8., 0.])
    c.update(env)
    r = c.report()
    assert r["metric_tails"]["touch_speed"] == dict(n=2, lower_mean_05=2., upper_mean_05=8.)
    assert "touch_speed" not in r["episodes"][2]["metrics"]
    c.returns[0] = float("nan")
    with pytest.raises(ValueError):
        c.report()
