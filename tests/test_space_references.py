"""G1 differential tests with independent high-accuracy state propagation."""
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from environments.satellite.attitude_control import SatelliteAttitudeEnv
from environments.satellite.rendezvous_docking import SpaceDockingEnv, SpaceRendezvousEnv


@pytest.mark.parametrize("cls", [SpaceDockingEnv, SpaceRendezvousEnv])
@pytest.mark.parametrize("profile", ["benchmark", "ucin_table_4_1"])
@pytest.mark.parametrize("method", ["euler", "rk4"])
def test_cwh_forced_exact_zoh(cls, profile, method, record_property):
    """Augment with three held acceleration states for a matrix exponential."""
    env = cls(3, plant_profile=profile, integrator=method)
    n = env.n
    if profile == "ucin_table_4_1":
        assert (env.mass, env.f_max, env.n) == (12., 1., .001027)
    assert env.controller_design["n"] == n
    a = np.zeros((9, 9))
    a[:3, 3:6] = a[3:6, 6:] = np.eye(3)
    a[3, 0], a[3, 4], a[4, 3], a[5, 2] = 3*n*n, 2*n, -2*n, -n*n
    zoh = expm(a*env.dt)[:6].T
    initial = torch.cat((env.p, env.v), 1).double().numpy()
    mask = torch.ones(3, dtype=torch.bool)
    thrust = env.f_max * torch.tensor([[0., 0., 0.], [.05, -.03, .02], [-.02, .01, .03]])
    accel = thrust.double().numpy() / env.mass
    truth = initial
    err = np.zeros(2)
    for i in range(env.max_steps):
        sign = 1 if i % 20 < 10 else -1
        env._integrate(sign*thrust, mask)
        truth = np.column_stack([truth, sign*accel]) @ zoh
        error = torch.cat((env.p, env.v), 1).numpy() - truth
        err = np.maximum(err, np.linalg.norm(error.reshape(-1, 2, 3), axis=2).max(axis=0))
    record_property("peak_position_m", float(err[0]))
    record_property("peak_speed_error_mps", float(err[1]))
    if method == "rk4":
        assert err[0] < .01 and err[1] < 2e-5
    else:
        # Legacy regression envelope only. Do not use for RK4 acceptance.
        assert err[0] < 5 and err[1] < .01
    fuel = np.linalg.norm(thrust.double().numpy(), axis=1)*env.max_steps*env.dt/(env.isp*env.g0)
    np.testing.assert_allclose(env.fuel.numpy(), fuel, atol=1e-5, rtol=2e-5)


@pytest.mark.parametrize("cmgs,profile", [(4, "benchmark"), (6, "benchmark"),
                                          (4, "aerospace_2026_phase1")])
def test_cmg_inertial_momentum_reference(cmgs, profile, record_property):
    """Integrate quaternion only. Recover angular velocity from constant inertial H."""
    env = SatelliteAttitudeEnv(1, num_cmgs=cmgs, plant_profile=profile)
    inertia = env.inertia.double().numpy()
    h = env.rotor_h_dyn
    axes = env.gimbal_axes.double().numpy()
    initial_rotors = env.rotor_axes_ref.double().numpy()
    if profile == "aerospace_2026_phase1":
        np.testing.assert_allclose(inertia, [.034, .034, .0067])
        assert h == 1.41e-3
        b = np.deg2rad(54.73)
        c, s = np.cos(b), np.sin(b)
        np.testing.assert_allclose(np.cross(axes, initial_rotors).T,
                                   [[-c, 0, c, 0], [0, -c, 0, c], [s, s, s, s]])
    q0 = np.roll(env.q[0].double().numpy(), -1)
    theta0 = env.gimbal[0].double().numpy()
    rates = torch.linspace(-1.6, 2.2, cmgs)[None]
    rate = rates[0].double().numpy()

    def wheel_momentum(t):
        rot = Rotation.from_rotvec((theta0 + rate*t)[:, None] * axes)
        return h * rot.apply(initial_rotors).sum(0)

    momentum = Rotation.from_quat(q0).apply(inertia*env.omega[0].numpy() + wheel_momentum(0))

    def body_rate(t, q):
        return (Rotation.from_quat(q).inv().apply(momentum) - wheel_momentum(t)) / inertia

    def deriv(t, q):
        w = body_rate(t, q)
        return .5*np.r_[q[3]*w + np.cross(q[:3], w), -q[:3]@w]

    times = np.arange(1, 81)/env.agent_hz
    sol = solve_ivp(deriv, (0., times[-1]), q0, method="DOP853",
                    t_eval=times, rtol=1e-12, atol=1e-14)
    assert sol.success
    peak = np.zeros(2)
    for t, q in zip(times, sol.y.T):
        env._integrate(rates, torch.ones(1, dtype=torch.bool))
        observed = Rotation.from_quat(np.roll(env.q[0].numpy(), -1))
        angle = (observed.inv()*Rotation.from_quat(q)).magnitude()
        omega = np.linalg.norm(env.omega[0].numpy() - body_rate(t, q))
        peak = np.maximum(peak, [angle, omega])
    record_property("peak_orientation_rad", float(peak[0]))
    record_property("peak_rate_radps", float(peak[1]))
    assert peak[0] < 1e-4 and peak[1] < 1e-4


def test_frozen_profiles_reject_overrides():
    with pytest.raises(ValueError):
        SatelliteAttitudeEnv(1, num_cmgs=6, plant_profile="aerospace_2026_phase1")
    with pytest.raises(ValueError):
        SpaceDockingEnv(1, domain_randomize=None, plant_profile="ucin_table_4_1")
