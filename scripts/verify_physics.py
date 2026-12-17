"""5-level Physics & Numerical Verification Suite for AerospaceRL.

Verifies mathematical integrators and physical invariants against exact
analytical solutions and step-size convergence references (pure NumPy/SciPy
reference equations PLUS live PyTorch environment cross-checks).

Usage:
    python scripts/verify_physics.py --out results/physics_verification.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environments.satellite.attitude_control.env import (  # noqa: E402
    SatelliteAttitudeEnv,
    _CMG_GIMBAL_AXES,
    _rotor_axes_ref,
)
from environments.satellite.orbit_transfer.env import LowThrustTransferEnv  # noqa: E402
from environments.satellite.rendezvous_docking.env import (  # noqa: E402
    SpaceDockingEnv,
    SpaceRendezvousEnv,
)


def verify_cwh_analytical() -> dict:
    """Compare CWH symplectic Euler (dt=1s) vs exact analytical STM expm(A*T) over 500s."""
    mu = 3.986e14
    sma = 6.778e6
    n = math.sqrt(mu / sma**3)
    A = np.array([
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [3 * n**2, 0, 0, 0, 2 * n, 0],
        [0, 0, 0, -2 * n, 0, 0],
        [0, 0, -n**2, 0, 0, 0],
    ], dtype=np.float64)

    x0 = np.array([80.0, -50.0, 25.0, 0.15, -0.20, 0.05], dtype=np.float64)
    T = 500.0
    x_exact = expm(A * T) @ x0

    def sim_symp(dt: float):
        steps = int(round(T / dt))
        p = x0[:3].copy()
        v = x0[3:].copy()
        for _ in range(steps):
            acc = np.array([3 * n**2 * p[0] + 2 * n * v[1], -2 * n * v[0], -n**2 * p[2]])
            v = v + acc * dt
            p = p + v * dt
        return np.concatenate([p, v])

    errs = {}
    for dt in (1.0, 0.5, 0.1):
        xs = sim_symp(dt)
        errs[f"dt_{dt}s_pos_err_m"] = float(np.linalg.norm(xs[:3] - x_exact[:3]))
        errs[f"dt_{dt}s_vel_err_mps"] = float(np.linalg.norm(xs[3:] - x_exact[3:]))
    order = math.log(errs["dt_1.0s_pos_err_m"] / errs["dt_0.5s_pos_err_m"], 2)
    return {
        "task": "Docking / Rendezvous (CWH)",
        "reference": "Exact continuous STM expm(A*500s)",
        **errs,
        "observed_order": round(order, 2),
        "pass": errs["dt_1.0s_pos_err_m"] < 0.1 and order > 0.9,
    }


def verify_twobody_rk4() -> dict:
    """Verify Two-Body RK4 (h=10s) energy & angular momentum conservation over 5 orbits (~49.8 ks)."""
    mu = 3.986004418e14
    a0, e0 = 1.0e7, 0.15
    # Start at perigee in orbital plane
    rp = a0 * (1.0 - e0)
    vp = math.sqrt(mu * (1.0 + e0) / rp)
    r0 = np.array([rp, 0.0, 0.0], dtype=np.float64)
    v0 = np.array([0.0, vp, 0.0], dtype=np.float64)
    E0 = 0.5 * np.dot(v0, v0) - mu / np.linalg.norm(r0)
    H0 = np.linalg.norm(np.cross(r0, v0))

    def deriv(y):
        r, v = y[:3], y[3:]
        return np.concatenate([v, -mu * r / (np.linalg.norm(r) ** 3)])

    def run_rk4(h: float, T: float = 49800.0):
        y = np.concatenate([r0, v0])
        steps = int(round(T / h))
        for _ in range(steps):
            k1 = deriv(y)
            k2 = deriv(y + 0.5 * h * k1)
            k3 = deriv(y + 0.5 * h * k2)
            k4 = deriv(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return y

    y10 = run_rk4(10.0)
    y5 = run_rk4(5.0)
    E10 = 0.5 * np.dot(y10[3:], y10[3:]) - mu / np.linalg.norm(y10[:3])
    H10 = np.linalg.norm(np.cross(y10[:3], y10[3:]))
    E5 = 0.5 * np.dot(y5[3:], y5[3:]) - mu / np.linalg.norm(y5[:3])
    rel_E10 = abs(E10 - E0) / abs(E0)
    rel_H10 = abs(H10 - H0) / abs(H0)
    rel_E5 = abs(E5 - E0) / abs(E0)
    order = math.log(rel_E10 / max(rel_E5, 1e-18), 2)
    return {
        "task": "Low-Thrust Transfer (Two-Body RK4)",
        "reference": "Vis-viva energy & angular momentum invariants (49.8 ks)",
        "rel_energy_err_h10s": float(rel_E10),
        "rel_angmom_err_h10s": float(rel_H10),
        "rel_energy_err_h5s": float(rel_E5),
        "observed_order": round(order, 2),
        "pass": bool(rel_E10 < 1e-10 and rel_H10 < 1e-10),
    }


def verify_cmg_attitude_rk4() -> dict:
    """Verify Satellite 4-CMG rigid-body RK4 (dt=2.5ms) torque-free |H_inert| & |q| conservation over 30s."""
    I_diag = np.array([75.0, 60.0, 113.0], dtype=np.float64)
    I_inv = 1.0 / I_diag

    def qmul(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    def deriv(q, w):
        dq = 0.5 * qmul(q, np.array([0.0, w[0], w[1], w[2]]))
        dw = -I_inv * np.cross(w, I_diag * w)
        return dq, dw

    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w = np.array([0.4, -0.3, 0.25], dtype=np.float64)
    H0 = np.linalg.norm(I_diag * w)
    T0 = 0.5 * np.dot(w, I_diag * w)
    dt = 0.0025
    max_q_err = 0.0
    for _ in range(int(30.0 / dt)):
        dq1, dw1 = deriv(q, w)
        dq2, dw2 = deriv(q + 0.5 * dt * dq1, w + 0.5 * dt * dw1)
        dq3, dw3 = deriv(q + 0.5 * dt * dq2, w + 0.5 * dt * dw2)
        dq4, dw4 = deriv(q + dt * dq3, w + dt * dw3)
        q = q + (dt / 6.0) * (dq1 + 2 * dq2 + 2 * dq3 + dq4)
        max_q_err = max(max_q_err, abs(np.linalg.norm(q) - 1.0))
        q /= np.linalg.norm(q)
        w = w + (dt / 6.0) * (dw1 + 2 * dw2 + 2 * dw3 + dw4)
    H_err = abs(np.linalg.norm(I_diag * w) - H0) / H0
    T_err = abs(0.5 * np.dot(w, I_diag * w) - T0) / T0
    return {
        "task": "Satellite Attitude (CMG RK4)",
        "reference": "Torque-free rigid-body |H|, T & |q|=1 invariants (30 s, dt=2.5 ms)",
        "rel_angmom_err": float(H_err),
        "rel_rot_energy_err": float(T_err),
        "max_pre_renorm_quat_err": float(max_q_err),
        "pass": bool(H_err < 1e-12 and T_err < 1e-12 and max_q_err < 1e-10),
    }


def verify_isa_atmosphere() -> dict:
    """Verify ISA troposphere model against ICAO Doc 7488 reference table (0..11 km)."""
    T0, P0, L, R, g0 = 288.15, 101325.0, 0.0065, 287.05287, 9.80665
    # ICAO standard table: (alt_m, rho_kg_m3)
    table = [(0.0, 1.2250), (4000.0, 0.81935), (8000.0, 0.52579), (11000.0, 0.36392)]
    max_rel = 0.0
    for h, rho_ref in table:
        T = T0 - L * h
        P = P0 * (T / T0) ** (g0 / (R * L))
        rho = P / (R * T)
        max_rel = max(max_rel, abs(rho - rho_ref) / rho_ref)
    return {
        "task": "Atmospheric ISA Model (6 Atmo Tasks)",
        "reference": "ICAO Doc 7488 Standard Atmosphere (0-11 km)",
        "max_rel_density_err": float(max_rel),
        "pass": bool(max_rel < 2e-3),
    }


def _quat_rotate_body_to_inertial(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate body vector ``v`` (..., 3) to inertial frame via wxyz unit quaternion ``q``."""
    qv = q[..., 1:]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + q[..., :1] * t + torch.linalg.cross(qv, t, dim=-1)


def verify_live_cmg_envs() -> dict:
    """Live SatelliteAttitudeEnv 4-CMG & 6-CMG checks: 30 s |H_inert| conservation + pyramid isotropy."""
    g4 = _CMG_GIMBAL_AXES[4].to(torch.float64)
    r4 = _rotor_axes_ref(4).to(torch.float64)
    max_dot = float((g4 * r4).sum(dim=-1).abs().max().item())
    h_env = {}
    for axis, u_vec in (("x", [1.0, 0.0, 0.0]), ("y", [0.0, 1.0, 0.0]), ("z", [0.0, 0.0, 1.0])):
        u = torch.tensor(u_vec, dtype=torch.float64)
        proj = torch.sqrt((1.0 - (g4 @ u) ** 2).clamp_min(0.0)).sum().item()
        h_env[axis] = float(proj)
    isotropic = all(v > 3.0 for v in h_env.values()) and max_dot < 1e-15

    rel_errs = {}
    for n_cmg in (4, 6):
        env = SatelliteAttitudeEnv(
            num_envs=2, backend="cpu", seed=7, num_cmgs=n_cmg, domain_randomize=False
        )
        try:
            env.q.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float64))
            env.omega.copy_(torch.tensor([[0.25, -0.18, 0.12], [-0.15, 0.22, -0.10]], dtype=torch.float64))
            env.gimbal.copy_(env.gimbal_home[None].expand(2, -1))
            env.target_quat.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64))
            env.terminated.zero_()
            env.truncated.zero_()
            env.complete.zero_()
            env.count.zero_()
            env._prev_phi.copy_(env._potential(env._attitude_error().norm(dim=-1), env._manipulability()[0]))

            def total_H():
                r_ax = env._rotor_axes(env.gimbal)
                H_body = env.inertia * env.omega + float(env.rotor_h_dyn) * r_ax.sum(dim=1)
                return _quat_rotate_body_to_inertial(env.q, H_body)

            H0 = total_H()
            # 1200 control steps * 0.025 s = 30.0 s with active nonzero gimbal-rate excitation
            base = torch.arange(n_cmg, dtype=torch.float32)
            for k in range(1200):
                t = k * (env.dt * env.substeps)
                act = torch.stack((
                    0.8 * torch.sin(1.7 * t + 0.6 * base),
                    0.7 * torch.cos(1.3 * t - 0.5 * base),
                ), dim=0)
                env._integrate(act * env.action_scale, torch.ones(2, dtype=torch.bool))
            Hf = total_H()
            denom = H0.norm(dim=-1).clamp_min(1e-12)
            rel_errs[f"{n_cmg}_cmg_rel_angmom_err_30s"] = float(((Hf - H0).norm(dim=-1) / denom).max().item())
        finally:
            env.close()

    ok = isotropic and all(v < 1e-10 for v in rel_errs.values())
    return {
        "task": "Live SatelliteAttitudeEnv (4/6-CMG)",
        "reference": "Wie (2008) pyramid isotropy + 30 s active CMG inertial |H| conservation",
        "pyramid_max_abs_g_dot_r0": max_dot,
        "pyramid_hmax_over_h": {k: round(v, 6) for k, v in h_env.items()},
        **rel_errs,
        "pass": bool(ok),
    }


def verify_live_transfer_env() -> dict:
    """Live LowThrustTransferEnv: Tsiolkovsky burns + 64 zero-thrust anomalies."""
    env = LowThrustTransferEnv(num_envs=64, backend="cpu", seed=7, domain_randomize=False)
    try:
        # 1. Single-axis full burn [1, 0, 0] for 10 steps (3000 s)
        n_burn = 10
        act_x = torch.zeros((64, 3), dtype=torch.float32)
        act_x[:, 0] = 1.0
        m_start = env.m.clone()
        for _ in range(n_burn):
            env.step(act_x)
        dm_sim_x = float((m_start - env.m).mean().item())
        dm_ref_x = float(env.f_max) * 1.0 * (n_burn * float(env.dt)) / (float(env.isp) * float(env.g0))
        rel_err_x = abs(dm_sim_x - dm_ref_x) / dm_ref_x
        prop_rel_err_x = float(((env.propellant_burned - dm_ref_x).abs() / dm_ref_x).max().item())

        # 2. Half prograde velocity burn 0.5 * v_hat for 10 steps
        env.reset()
        m_start = env.m.clone()
        dm_ref_v = torch.zeros(64, dtype=torch.float64)
        for _ in range(n_burn):
            v_hat = env.v / env.v.norm(dim=-1, keepdim=True)
            act_v = (0.5 * v_hat).to(torch.float32)
            dm_ref_v += (
                float(env.f_max)
                * act_v.to(torch.float64).abs().sum(dim=-1)
                * float(env.dt)
                / (float(env.isp) * float(env.g0))
            )
            env.step(act_v)
        dm_sim_v = m_start - env.m
        rel_err_v = float(((dm_sim_v - dm_ref_v).abs() / dm_ref_v).max().item())
        prop_rel_err_v = float(((env.propellant_burned - dm_ref_v).abs() / dm_ref_v).max().item())

        # 3. 64 uniform zero-thrust mean anomalies over full 166-step horizon
        env.reset()
        M = torch.linspace(-math.pi, math.pi, 65, dtype=torch.float64)[:-1]
        r0, v0 = env._kepler_to_cartesian(M)
        env.r.copy_(r0)
        env.v.copy_(v0)
        env.m.fill_(float(env.mass0))
        ra0, rp0 = env._radii(env.r, env.v, env.mu)
        env.ra0.copy_(ra0)
        env.rp0.copy_(rp0)
        env._phi.zero_()
        env.count.zero_()
        env.terminated.zero_()
        env.truncated.zero_()
        env.complete.zero_()
        E0 = 0.5 * (env.v * env.v).sum(dim=-1) - env.mu / env.r.norm(dim=-1)
        zero_act = torch.zeros((64, 3), dtype=torch.float32)
        for _ in range(env.max_steps):
            env._step_core(zero_act)
        Ef = 0.5 * (env.v * env.v).sum(dim=-1) - env.mu / env.r.norm(dim=-1)
        rel_E_err = float(((Ef - E0).abs() / E0.abs()).max().item())
        false_pos = int(env.complete.sum().item())
        max_phi = float(env._phi.max().item())
        max_abs_phi = float(env._phi.abs().max().item())
        dm_zero = float((float(env.mass0) - env.m).abs().max().item())
    finally:
        env.close()

    ok = (
        dm_sim_x > 0.0
        and rel_err_x < 1e-9
        and prop_rel_err_x < 1e-13
        and float(dm_sim_v.min().item()) > 0.0
        and rel_err_v < 1e-9
        and prop_rel_err_v < 1e-13
        and false_pos == 0
        and max_phi <= 0.0
        and max_abs_phi < 1e-6
        and rel_E_err < 1e-10
        and dm_zero == 0.0
    )
    return {
        "task": "Live LowThrustTransferEnv (Tsiolkovsky & Zero-Thrust)",
        "reference": "Float64 RK4 (h=10 s) propellant drain & 64-anomaly coast (166 steps)",
        "burn_x_mass_rel_err": rel_err_x,
        "burn_x_prop_rel_err": prop_rel_err_x,
        "burn_half_vhat_mass_rel_err": rel_err_v,
        "burn_half_vhat_prop_rel_err": prop_rel_err_v,
        "zero_thrust_false_positives": false_pos,
        "zero_thrust_max_phi": max_phi,
        "zero_thrust_max_abs_phi": max_abs_phi,
        "zero_thrust_rel_energy_err": rel_E_err,
        "pass": bool(ok),
    }


def verify_live_cwh_env() -> dict:
    """Live SpaceRendezvousEnv/SpaceDockingEnv: expose_resources, swept KOZ, p=0 nose, STM drift."""
    # 1. expose_resources=True: no AttributeError + exact rem_time at step 0, 1, timeout
    env_r = SpaceRendezvousEnv(
        num_envs=4, backend="cpu", seed=7, domain_randomize=False, expose_resources=True
    )
    try:
        o0 = env_r.get_observations()["policy"]
        rem_t0 = float(o0[0, 7].item())
        rem_f0 = float(o0[0, 6].item())
        o1, _, _, _, _ = env_r.step(torch.zeros((4, 3), dtype=torch.float32))
        rem_t1 = float(o1["policy"][0, 7].item())
        exp_t1 = 1.0 - 1.0 / float(env_r.max_steps)
        env_r.p.copy_(torch.tensor([1200.0, 0.0, 0.0], dtype=env_r.p.dtype).expand(4, 3))
        env_r.v.zero_()
        env_r.port_dir.copy_(torch.tensor([1.0, 0.0, 0.0], dtype=env_r.p.dtype).expand(4, 3))
        env_r.count.fill_(env_r.max_steps - 1)
        _, _, term_to, trunc_to, ex_to = env_r.step(torch.zeros((4, 3), dtype=torch.float32))
        rem_t_end = float(ex_to["terminal_observations"]["policy"][0, 7].item())
        resources_ok = (
            o0.shape == (4, 8)
            and abs(rem_t0 - 1.0) < 1e-6
            and abs(rem_f0 - 1.0) < 1e-6
            and abs(rem_t1 - exp_t1) < 1e-6
            and bool(trunc_to.all() and ~term_to.any() and ex_to["time_outs"].all())
            and rem_t_end == 0.0
        )
    finally:
        env_r.close()

    # 2. Swept-segment KOZ tunneling test
    env_k = SpaceRendezvousEnv(num_envs=2, backend="cpu", seed=7, domain_randomize=False)
    try:
        env_k.p.copy_(torch.tensor([[6.0, 2.0, 0.0], [6.0, 6.0, 0.0]], dtype=env_k.p.dtype))
        env_k.v.copy_(torch.tensor([[-12.0, 0.0, 0.0], [-12.0, 0.0, 0.0]], dtype=env_k.v.dtype))
        env_k.port_dir.copy_(torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=env_k.p.dtype))
        _, _, term_k, _, _ = env_k.step(torch.zeros((2, 3), dtype=torch.float32))
        swept_koz_ok = bool(term_k[0].item()) and not bool(term_k[1].item())
    finally:
        env_k.close()

    # 3. SpaceDockingEnv p = 0 nose singularity test
    env_d = SpaceDockingEnv(num_envs=1, backend="cpu", seed=7, domain_randomize=False)
    try:
        env_d.p.zero_()
        env_d.v.zero_()
        env_d.port_dir.copy_(torch.tensor([[1.0, 0.0, 0.0]], dtype=env_d.p.dtype))
        _, _, term_d, _, _ = env_d.step(torch.zeros((1, 3), dtype=torch.float32))
        origin_nose_ok = bool(term_d[0].item())
    finally:
        env_d.close()

    # 4. Live CWH 1000 s free-drift vs exact STM: symplectic_euler vs exact_rk4
    mu, sma = 3.986e14, 6.778e6
    n = math.sqrt(mu / sma**3)
    A = np.array([
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [3 * n**2, 0, 0, 0, 2 * n, 0],
        [0, 0, 0, -2 * n, 0, 0],
        [0, 0, -n**2, 0, 0, 0],
    ], dtype=np.float64)
    x0 = np.array([1500.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x_exact = expm(A * 1000.0) @ x0
    drifts = {}
    for integ in ("symplectic_euler", "exact_rk4"):
        env_c = SpaceRendezvousEnv(
            num_envs=1, backend="cpu", seed=7, domain_randomize=False, integrator=integ
        )
        try:
            env_c.range_fail = 1e9
            env_c.max_steps = 1005
            env_c.p.copy_(torch.as_tensor(x0[:3], dtype=env_c.p.dtype).unsqueeze(0))
            env_c.v.copy_(torch.as_tensor(x0[3:], dtype=env_c.v.dtype).unsqueeze(0))
            env_c.port_dir.copy_(torch.tensor([[1.0, 0.0, 0.0]], dtype=env_c.p.dtype))
            z = torch.zeros((1, 3), dtype=torch.float32)
            for _ in range(1000):
                env_c._step_core(z)
            p_end = env_c.p[0].to(torch.float64).numpy()
            drifts[f"{integ}_1000s_pos_err_m"] = float(np.linalg.norm(p_end - x_exact[:3]))
        finally:
            env_c.close()

    ok = (
        resources_ok
        and swept_koz_ok
        and origin_nose_ok
        and drifts["exact_rk4_1000s_pos_err_m"] < 1e-3
    )
    return {
        "task": "Live SpaceRendezvousEnv / SpaceDockingEnv",
        "reference": "expose_resources + swept KOZ + p=0 nose + 1000 s STM comparison",
        "expose_resources_ok": resources_ok,
        "swept_koz_tunnel_caught": swept_koz_ok,
        "docking_origin_nose_caught": origin_nose_ok,
        **drifts,
        "pass": bool(ok),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "physics_verification.json")
    args = ap.parse_args()

    results = [
        verify_cwh_analytical(),
        verify_twobody_rk4(),
        verify_cmg_attitude_rk4(),
        verify_isa_atmosphere(),
        verify_live_cmg_envs(),
        verify_live_transfer_env(),
        verify_live_cwh_env(),
    ]
    all_pass = all(r["pass"] for r in results)
    payload = {"all_passed": all_pass, "checks": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    for r in results:
        print(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['task']}: {r}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
