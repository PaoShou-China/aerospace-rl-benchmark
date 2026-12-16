"""Terminal event, dwell, and metric checks on the tensor environments."""
import pytest
import torch

from environments.satellite.attitude_control import SatelliteAttitudeEnv
from environments.satellite.rendezvous_docking import SpaceDockingEnv, SpaceRendezvousEnv
from scripts.first_episode import FirstEpisodes


def test_attitude_dwell_interrupt_and_masked_reset():
    env = SatelliteAttitudeEnv(2, domain_randomize=False)
    env.q.copy_(env.target_quat)
    env.omega.zero_()
    commands = torch.zeros_like(env.action)
    cohort = FirstEpisodes(env)
    assert env.hold_samples == 41
    for step in range(41):
        if step == 20:
            env.q[1] = torch.tensor([1., 0., 0., 0.])
            env.target_quat[1] = torch.tensor([0., 1., 0., 0.])
        if step == 21:
            env.q[1].copy_(env.target_quat[1])
        env.step(commands)
        cohort.update(env)
        if step < 40:
            assert not env.completed_episodes.any()
    assert env.completed_successes.tolist() == [1, 0]
    assert env.hold_streak.tolist() == [0, 20]
    for _ in range(21):
        env.step(commands)
        cohort.update(env)
    assert cohort.finished()
    report = cohort.report()
    assert report["successes"] == 2
    assert report["metric_counts"]["max_hold_seconds"] == pytest.approx(2.)
    assert report["metric_counts"]["first_entry_seconds_censored"] == pytest.approx(.05)


def test_legacy_attitude_and_unreachable_hold():
    env = SatelliteAttitudeEnv(1, hold_seconds=0)
    env.q.copy_(env.target_quat)
    env.omega.zero_()
    env.step(torch.zeros_like(env.action))
    assert env.completed_successes.item() == 1
    for seconds in [-1, 30, float("nan")]:
        with pytest.raises(ValueError, match="hold_seconds"):
            SatelliteAttitudeEnv(1, hold_seconds=seconds)


def test_rendezvous_keep_out_and_dwell():
    env = SpaceRendezvousEnv(2, hold_seconds=1, domain_randomize=False)
    env.port_dir[:] = torch.tensor([0., 1., 0.])
    env.v.zero_()
    env.p[:] = torch.tensor([[0., 4., 0.], [0., 7., 0.]])
    env.step(torch.zeros_like(env.action))
    assert env.completed_episodes.tolist() == [1, 0]
    assert env.hold_streak.tolist() == [0, 1]
    env.step(torch.zeros_like(env.action))
    assert env.completed_successes.tolist() == [0, 1]
    assert env.completed_metrics["violation_rate"].tolist() == [1., 0.]
    assert env.completed_metrics["terminal_axial_m"].tolist() == pytest.approx([4., 7.])


@pytest.mark.parametrize("randomize", [False, True])
def test_docking_terminal_metrics(randomize):
    env = SpaceDockingEnv(2, domain_randomize=randomize)
    env.port_dir[:] = torch.tensor([0., 1., 0.])
    env.p[:] = torch.tensor([0., .75, 0.])
    env.v.zero_()
    env.fuel[1] = env.fuel0
    cmd = torch.zeros_like(env.action)
    cmd[:, 1] = 1.
    dv = env.f_max / env.mass
    fuel = env.f_max / (env.isp * env.g0)
    env.step(cmd)
    assert env.completed_successes.tolist() == [1, 0]
    assert env.completed_metrics["delta_v_m_s"][0].item() == pytest.approx(float(torch.as_tensor(dv).flatten()[0]))
    assert env.completed_metrics["propellant_kg"][0].item() == pytest.approx(float(torch.as_tensor(fuel).flatten()[0]))
    # Along-track thrust generates a radial Coriolis displacement already
    # in the first interval. The RK4 coefficient is n * a_y * dt^3 / 3.
    radial = env.n * float(torch.as_tensor(dv).flatten()[0]) * env.dt**2 / 3
    assert env.completed_metrics["terminal_lateral_m"][0].item() == pytest.approx(radial)
    assert env.delta_v.tolist() == [0., 0.]


@pytest.mark.parametrize("cmgs", [4, 6])
def test_internal_gimbal_motion_preserves_total_momentum_norm(cmgs):
    env = SatelliteAttitudeEnv(3, num_cmgs=cmgs, domain_randomize=False)

    def momentum():
        rotor = env.rotor_h_dyn * env._rotor_axes(env.gimbal).sum(1)
        return (env.inertia * env.omega + rotor).norm(dim=-1)

    before = momentum()
    rates = torch.linspace(-.5, .8, cmgs).expand_as(env.action)
    for _ in range(10):
        env._integrate(rates, torch.ones(3, dtype=torch.bool))
    torch.testing.assert_close(momentum(), before, atol=5e-4, rtol=2e-5)
    torch.testing.assert_close(env.q.norm(dim=-1), torch.ones(3))


def test_cwh_cross_track_free_motion_converges():
    import math

    env = SpaceRendezvousEnv(1, domain_randomize=False, integrator="euler")
    # Analytic z'' = -n² z. Hold final time fixed under step refinement.
    reference = 100 * math.cos(env.n * 500)
    errors = []
    for dt in (1., .5, .25):
        env.dt = dt
        env.p.zero_()
        env.p[0, 2] = 100.
        env.v.zero_()
        thrust = torch.zeros_like(env.action)
        mask = torch.ones(1, dtype=torch.bool)
        for _ in range(round(500 / dt)):
            env._integrate(thrust, mask)
        errors.append(abs(env.p[0, 2].item() - reference))
        assert env.fuel[0].item() == 0.
    assert errors[0] < .04
    assert errors[2] < .6 * errors[1] < .36 * errors[0]
