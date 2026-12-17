"""Zero-Shot High-Fidelity Sim-to-Sim & T2 Plant-Mismatch Physics Audit.

Requires ZERO additional RL training: loads already-trained checkpoints
(PPO / BC-PPO / BC-Stable / Residual / FlashSAC) and classical GNC controllers
and evaluates them deterministically zero-shot under:
  1. High-Fidelity Orbital Mechanics (Docking / Rendezvous):
       Replaces linearized CWH propagation with nonlinear ECI Two-Body + J2
       oblateness RK4 propagation (400 km circular LEO) transformed to LVLH.
  2. Actuator Realism (Rocket-Landing T1):
       Applies 1st-order servo lag (tau = 40 ms) + slew-rate limits to TVC
       gimbal and throttle commands.
  3. T2 Static Plant Mismatch:
       Evaluates nominal-model GNC and already-trained RL policies under static
       mass/inertia/thrust shifts.

Usage:
    python scripts/sim2sim_audit.py --track orbit --task docking --ckpt <path>
    python scripts/sim2sim_audit.py --track actuator --ckpt <path>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from algorithms.baselines.baselines import build_baseline  # noqa: E402
from environments import ENV_REGISTRY  # noqa: E402
from scripts.first_episode import FirstEpisodes  # noqa: E402

# WGS84 constants used consistently across ECI+J2 gravity and circular-orbit
# initialization (r0_orb = R_EARTH + 400e3 = 6778.137 km). Note: _CWHBase in
# rendezvous_docking/env.py uses SpaceGym's rounded mu = 3.986e14 m^3/s^2 and
# sma = 6778.0 km (~3e-5 relative difference in mean motion n), matching the
# zero-shot sim-to-sim specification in papers/rendezvous/manuscript/main.tex.
MU_EARTH = 3.986004418e14  # m^3 / s^2
R_EARTH = 6.378137e6       # m
J2_EARTH = 1.08262668e-3   # dimensionless


def _default_backend(backend: str | None = None) -> tuple[torch.device, str]:
    """Resolve backend ('auto'/'cpu'/'gpu'/None) without requiring CUDA."""
    if backend == "cpu":
        return torch.device("cpu"), "cpu"
    if backend == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested backend='gpu', but torch.cuda.is_available() is False")
        return torch.device("cuda"), "gpu"
    if torch.cuda.is_available():
        return torch.device("cuda"), "gpu"
    return torch.device("cpu"), "cpu"


def _accel_j2(r: torch.Tensor) -> torch.Tensor:
    """ECI J2 zonal harmonic perturbation acceleration [N, 3] float64."""
    r2 = (r * r).sum(dim=-1, keepdim=True)
    rmag = torch.sqrt(r2.clamp_min(1.0))
    z2_r2 = (r[:, 2:3] ** 2) / r2.clamp_min(1.0)
    k = 1.5 * J2_EARTH * MU_EARTH * (R_EARTH ** 2) / (r2 * r2 * rmag).clamp_min(1.0)
    ax = -k * r[:, 0:1] * (1.0 - 5.0 * z2_r2)
    ay = -k * r[:, 1:2] * (1.0 - 5.0 * z2_r2)
    az = -k * r[:, 2:3] * (3.0 - 5.0 * z2_r2)
    return torch.cat([ax, ay, az], dim=-1)


def _accel_twobody_j2(r: torch.Tensor) -> torch.Tensor:
    """ECI gravitational acceleration with J2 zonal harmonic [N, 3] float64."""
    r2 = (r * r).sum(dim=-1, keepdim=True)
    rmag = torch.sqrt(r2.clamp_min(1.0))
    r3 = (r2 * rmag).clamp_min(1.0)
    return -MU_EARTH * r / r3 + _accel_j2(r)


def _rk4_step_eci(r: torch.Tensor, v: torch.Tensor, a_cmd: torch.Tensor, dt: float):
    """One RK4 step of ECI two-body + J2 + constant inertial thrust accel."""
    def deriv(ri, vi):
        return vi, _accel_twobody_j2(ri) + a_cmd

    k1r, k1v = deriv(r, v)
    k2r, k2v = deriv(r + 0.5 * dt * k1r, v + 0.5 * dt * k1v)
    k3r, k3v = deriv(r + 0.5 * dt * k2r, v + 0.5 * dt * k2v)
    k4r, k4v = deriv(r + dt * k3r, v + dt * k3v)
    r_new = r + (dt / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
    v_new = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r_new, v_new


def _lvlh_frame(rt: torch.Tensor, vt: torch.Tensor, a_j2: torch.Tensor | None = None):
    """LVLH basis vectors (R-bar, V-bar, H-bar) and angular rate omega [N, 3].

    When ``a_j2`` (target J2/perturbing acceleration in ECI) is supplied,
    includes the exact out-of-plane nodal-precession component
    ``omega_x = (||r|| / ||h||) * (a_j2 . h_hat) * r_hat`` so
    ``dh_hat/dt = omega x h_hat`` holds.
    """
    r2 = (rt * rt).sum(dim=-1, keepdim=True).clamp_min(1.0)
    r_norm = torch.sqrt(r2)
    r_hat = rt / r_norm
    h = torch.cross(rt, vt, dim=-1)
    h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1.0)
    h_hat = h / h_norm
    t_hat = torch.cross(h_hat, r_hat, dim=-1)
    omega = h / r2
    if a_j2 is not None:
        omega_x = (r_norm / h_norm) * (a_j2 * h_hat).sum(dim=-1, keepdim=True)
        omega = omega + omega_x * r_hat
    return r_hat, t_hat, h_hat, omega


def _rk4_step_pair_eci(
    rt: torch.Tensor,
    vt: torch.Tensor,
    rc: torch.Tensor,
    vc: torch.Tensor,
    a_lvlh: torch.Tensor,
    dt: float,
):
    """Coupled RK4 step for target + chaser, rotating ``a_lvlh`` into ECI at each stage."""
    def deriv(rti, vti, rci, vci):
        at = _accel_twobody_j2(rti)
        rh, th, hh, _ = _lvlh_frame(rti, vti)
        a_eci = a_lvlh[:, 0:1] * rh + a_lvlh[:, 1:2] * th + a_lvlh[:, 2:3] * hh
        return vti, at, vci, _accel_twobody_j2(rci) + a_eci

    k1 = deriv(rt, vt, rc, vc)
    k2 = deriv(rt + 0.5 * dt * k1[0], vt + 0.5 * dt * k1[1], rc + 0.5 * dt * k1[2], vc + 0.5 * dt * k1[3])
    k3 = deriv(rt + 0.5 * dt * k2[0], vt + 0.5 * dt * k2[1], rc + 0.5 * dt * k2[2], vc + 0.5 * dt * k2[3])
    k4 = deriv(rt + dt * k3[0], vt + dt * k3[1], rc + dt * k3[2], vc + dt * k3[3])
    w = dt / 6.0
    return (
        rt + w * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        vt + w * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
        rc + w * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
        vc + w * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
    )


def eval_orbit_j2_zero_shot(
    task: str,
    policy_fn,
    num_envs: int = 128,
    seed: int = 1011,
    backend: str | None = None,
):
    """Evaluate a policy zero-shot in nonlinear ECI Two-Body + J2 relative motion.

    Matches Docking (H=500, ||p||<1m, ||v||<0.1m/s, fuel<2kg, rear-hull cylinder)
    and Rendezvous (H=1000, ||p||<10m, ||v||<0.5m/s, swept KOZ 5m, rear-hull
    cylinder, fuel<4kg) geometry and termination rules from ``env.py``.
    """
    device, _ = _default_backend(backend)
    gen = torch.Generator(device=device).manual_seed(seed)
    env_cls = ENV_REGISTRY[task][0]
    max_steps = int(env_cls.max_steps)
    mass = 500.0
    f_max = 10.0
    isp_g0 = 300.0 * 9.80665
    fuel0 = float(env_cls.fuel0)
    p_lo, p_hi = float(env_cls.init_range[0]), float(env_cls.init_range[1])
    v_hi = float(env_cls.init_vmax)
    p_max_oob = float(env_cls.range_fail)
    pos_goal = float(env_cls.pos_goal)
    vel_goal = float(env_cls.vel_goal)
    keep_out = float(env_cls.keep_out) if env_cls.keep_out is not None else None
    solid = env_cls.station_body_length is not None
    if solid:
        body_len = float(env_cls.station_body_length)
        body_r = float(env_cls.station_body_radius)
        nose_off = float(env_cls.chaser_nose_offset)
        tol = float(env_cls.collision_tol)

    # Target spacecraft in 400 km circular LEO (inclination 51.6 deg for realistic J2!)
    r0_orb = R_EARTH + 400e3
    v0_orb = math.sqrt(MU_EARTH / r0_orb)
    inc = math.radians(51.6)
    rt = torch.tensor([r0_orb, 0.0, 0.0], dtype=torch.float64, device=device).expand(num_envs, 3).clone()
    vt = torch.tensor([0.0, v0_orb * math.cos(inc), v0_orb * math.sin(inc)], dtype=torch.float64, device=device).expand(num_envs, 3).clone()

    # Sample initial LVLH relative position & velocity matching benchmark IC
    dir_p = torch.randn((num_envs, 3), generator=gen, device=device, dtype=torch.float64)
    dir_p = dir_p / dir_p.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    rad_p = p_lo + (p_hi - p_lo) * torch.rand((num_envs, 1), generator=gen, device=device, dtype=torch.float64)
    p_lvlh = dir_p * rad_p
    port_dir = p_lvlh / p_lvlh.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    dir_v = torch.randn((num_envs, 3), generator=gen, device=device, dtype=torch.float64)
    dir_v = dir_v / dir_v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    rad_v = v_hi * torch.rand((num_envs, 1), generator=gen, device=device, dtype=torch.float64)
    v_lvlh = dir_v * rad_v

    r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt, _accel_j2(rt))
    # ECI chaser state from LVLH
    d_r = p_lvlh[:, 0:1] * r_hat + p_lvlh[:, 1:2] * t_hat + p_lvlh[:, 2:3] * h_hat
    d_v = v_lvlh[:, 0:1] * r_hat + v_lvlh[:, 1:2] * t_hat + v_lvlh[:, 2:3] * h_hat + torch.cross(omega, d_r, dim=-1)
    rc = rt + d_r
    vc = vt + d_v

    fuel = torch.zeros(num_envs, dtype=torch.float64, device=device)
    active = torch.ones(num_envs, dtype=torch.bool, device=device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=device)
    violated = torch.zeros(num_envs, dtype=torch.bool, device=device)

    with torch.no_grad():
        for _ in range(max_steps):
            if not active.any():
                break
            r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt, _accel_j2(rt))
            dr = rc - rt
            dv_rel = (vc - vt) - torch.cross(omega, dr, dim=-1)
            px = (dr * r_hat).sum(-1, keepdim=True)
            py = (dr * t_hat).sum(-1, keepdim=True)
            pz = (dr * h_hat).sum(-1, keepdim=True)
            vx = (dv_rel * r_hat).sum(-1, keepdim=True)
            vy = (dv_rel * t_hat).sum(-1, keepdim=True)
            vz = (dv_rel * h_hat).sum(-1, keepdim=True)
            p_prev = torch.cat([px, py, pz], dim=-1)
            obs = torch.cat([p_prev, vx, vy, vz], dim=-1).to(torch.float32)

            raw_act = policy_fn(obs).to(device=device, dtype=torch.float64)
            act = torch.where(torch.isfinite(raw_act), raw_act, 0.0).clamp(-1.0, 1.0)
            f_lvlh = act * f_max
            a_lvlh = f_lvlh / mass

            # 2 coupled substeps of 0.5 s RK4; a_lvlh is re-rotated into the
            # instantaneous LVLH frame at each RK4 stage.
            for _sub in range(2):
                rt_n, vt_n, rc_n, vc_n = _rk4_step_pair_eci(rt, vt, rc, vc, a_lvlh, 0.5)
                rt = torch.where(active.unsqueeze(-1), rt_n, rt)
                vt = torch.where(active.unsqueeze(-1), vt_n, vt)
                rc = torch.where(active.unsqueeze(-1), rc_n, rc)
                vc = torch.where(active.unsqueeze(-1), vc_n, vc)

            df = (f_lvlh.norm(dim=-1) * 1.0) / isp_g0
            fuel = torch.where(active, fuel + df, fuel)

            # Check termination (violation > success)
            r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt, _accel_j2(rt))
            dr_post = rc - rt
            p_post = torch.cat(
                [
                    (dr_post * r_hat).sum(-1, keepdim=True),
                    (dr_post * t_hat).sum(-1, keepdim=True),
                    (dr_post * h_hat).sum(-1, keepdim=True),
                ],
                dim=-1,
            )
            dist = p_post.norm(dim=-1)
            vel = ((vc - vt) - torch.cross(omega, dr_post, dim=-1)).norm(dim=-1)
            oob = dist > p_max_oob
            dry = fuel >= fuel0
            if keep_out is not None:
                koz = (dist < keep_out) | (env_cls._segment_min_dist(p_prev, p_post) < keep_out)
            else:
                koz = torch.zeros_like(active)
            if solid:
                hull = env_cls._swept_hull_hit(
                    p_prev, p_post, port_dir, body_len, body_r, nose_off, tol
                )
            else:
                hull = torch.zeros_like(active)
            viol = active & (oob | dry | koz | hull)
            succ = active & ~viol & (dist < pos_goal) & (vel < vel_goal)
            violated |= viol
            success |= succ
            active = active & ~(viol | succ)

    return {
        "task": task,
        "physics": "nonlinear_twobody_J2_400km_inc51.6deg",
        "num_envs": num_envs,
        "seed": seed,
        "success_rate_pct": round(float(success.float().mean().item() * 100.0), 2),
        "violation_rate_pct": round(float(violated.float().mean().item() * 100.0), 2),
        "mean_fuel_kg": round(float(fuel.mean().item()), 4),
    }


def eval_rocket_actuator_lag(policy_fn, tau_s: float = 0.04, rate_limit: float = 8.0, num_envs: int = 128, seed: int = 1011, dryden: float = 0.20, backend: str | None = None):
    """Evaluate a Rocket-Landing policy zero-shot under 1st-order actuator lag + rate limit."""
    _, be = _default_backend(backend)
    env = ENV_REGISTRY["rocket"][0](
        num_envs=num_envs, backend=be, seed=seed,
        benchmark_version="v2", domain_randomize=True, aero="realistic", dryden=dryden, severity="moderate"
    )
    dt = 1.0 / 40.0
    alpha = min(1.0, dt / max(tau_s, 1e-4))
    max_delta = rate_limit * dt
    fe = FirstEpisodes(env)
    obs = env.get_observations()
    a_state = torch.zeros((num_envs, env.num_actions), device=env.device, dtype=torch.float32)
    cap = getattr(env, "max_steps", 1200) + 10
    with torch.no_grad():
        for s in range(cap):
            cmd = policy_fn(obs).clamp(-1.0, 1.0)
            a_lag = a_state + alpha * (cmd - a_state)
            delta = (a_lag - a_state).clamp(-max_delta, max_delta)
            a_state = (a_state + delta).clamp(-1.0, 1.0)
            obs, _, term, trunc, _ = env.step(a_state)
            done = term | trunc
            a_state[done] = 0.0
            fe.update(env)
            if s % 32 == 31 and fe.finished():
                break
    rep = fe.report()
    del env
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "task": "rocket_v2_T1",
        "physics": f"1st_order_lag_tau{int(tau_s*1000)}ms_rate{rate_limit}",
        "dryden": dryden,
        "success_rate_pct": round(rep["success_rate"] * 100.0, 2),
    }


def load_trained_policy_fn(task: str, run_dir: str | Path, num_envs: int = 128, seed: int = 1011, backend: str | None = None):
    """Load any trained PPO or FlashSAC checkpoint (including Residual) into policy_fn(obs_tensor)."""
    run_path = Path(run_dir)
    ckpt = run_path / "checkpoint.pt"
    cfg_path = run_path / "config.json"
    assert ckpt.exists(), f"missing {ckpt}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    device, be = _default_backend(backend)
    res_cfg = cfg.get("residual") or {}
    rho = float(cfg.get("residual_rho", 0.05))
    base_gnc = None
    if res_cfg.get("controller"):
        dummy_env = ENV_REGISTRY[task][0](num_envs=num_envs, backend=be, seed=seed, domain_randomize=False)
        base_gnc = build_baseline(task, dummy_env, res_cfg.get("variant"), design=res_cfg.get("controller_design"))
        del dummy_env

    # Detect FlashSAC either from config.json or checkpoint dict
    is_sac = cfg.get("algo") in ("flashsac", "flash_sac")
    if not is_sac:
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        is_sac = isinstance(raw, dict) and raw.get("algo") == "flashsac"

    if is_sac:
        from algorithms.common.policy_io import load_policy

        dummy_env = ENV_REGISTRY[task][0](num_envs=num_envs, backend=be, seed=seed, domain_randomize=False)
        sac_pol, _, _ = load_policy(task, ckpt.parent, dummy_env, checkpoint=ckpt, device=str(device))
        del dummy_env

        def _pol_sac(obs):
            td = obs if hasattr(obs, "keys") else {"policy": obs}
            u = sac_pol(td)
            if base_gnc is not None:
                a0 = base_gnc.actions(td)
                return (a0 + (2.0 * rho) * u.clamp(-1.0, 1.0)).clamp(-1.0, 1.0)
            return u
        return _pol_sac

    # Otherwise load RSL-RL PPO actor
    import tempfile
    from algorithms.train_utils import RslVecEnv
    from rsl_rl.runners import OnPolicyRunner

    init_std = cfg.get("actor", {}).get("distribution_cfg", {}).get("init_std")
    if isinstance(init_std, list):
        cfg["actor"]["distribution_cfg"]["init_std"] = torch.tensor(init_std)
    dummy_env = ENV_REGISTRY[task][0](num_envs=num_envs, backend=be, seed=seed, domain_randomize=False)
    _tb = tempfile.TemporaryDirectory(prefix="sim2sim_tb_")
    runner = OnPolicyRunner(RslVecEnv(dummy_env), cfg, log_dir=_tb.name, device=str(device))
    runner.load(str(ckpt))
    actor = runner.alg.actor.eval()
    del dummy_env

    @torch.no_grad()
    def _pol_ppo(obs):
        td = obs if hasattr(obs, "keys") else {"policy": obs}
        u = actor(td)
        if base_gnc is not None:
            a0 = base_gnc.actions(td)
            return (a0 + (2.0 * rho) * u.clamp(-1.0, 1.0)).clamp(-1.0, 1.0)
        return u

    return _pol_ppo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="orbit", choices=["orbit", "actuator"])
    ap.add_argument("--task", default="docking", choices=["docking", "rendezvous", "rocket"])
    ap.add_argument("--run-dir", type=str, default=None, help="Trained run dir (None = classical GNC)")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1011)
    ap.add_argument("--dryden", type=float, default=0.20)
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "gpu"])
    args = ap.parse_args()

    _, be = _default_backend(args.backend)
    if args.run_dir:
        pol = load_trained_policy_fn(args.task, args.run_dir, num_envs=args.num_envs, seed=args.seed, backend=be)
    else:
        dummy_env = ENV_REGISTRY[args.task][0](num_envs=args.num_envs, backend=be, seed=args.seed, domain_randomize=False)
        gnc = build_baseline(args.task, dummy_env, None)
        del dummy_env
        pol = lambda o: gnc.actions(o if hasattr(o, "keys") else {"policy": o})

    if args.track == "orbit":
        res = eval_orbit_j2_zero_shot(args.task, pol, num_envs=args.num_envs, seed=args.seed, backend=be)
    else:
        res = eval_rocket_actuator_lag(pol, num_envs=args.num_envs, seed=args.seed, dryden=args.dryden, backend=be)
    print(json.dumps(res, indent=2))
