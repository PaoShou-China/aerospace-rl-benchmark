"""Non-Data-Driven Online Convex MPC / SCP Reference & Latency Benchmark.

Evaluates receding-horizon convex optimization baselines (zero RL training)
on constrained aerospace tasks and measures per-step wall-clock solve latency
(ms/step) alongside physical cost and success rate:
  1. Rendezvous: Two-stage CWH Convex MPC (far dt=20s approach + near dt=2s
     precision braking with linearized 5 m KOZ halfspace via CVXPY/OSQP).
  2. Rocket-Landing (v2, T1): Receding-horizon Lossless Convexification
     Powered-Descent Guidance (Acikmese & Ploen, JGCD 2007) SOCP via
     CVXPY/CLARABEL mapped to thrust magnitude + TVC gimbal/attitude control.

Usage:
    python scripts/mpc_reference.py --task rendezvous --episodes 16 --seed 1011
    python scripts/mpc_reference.py --task rocket --episodes 8 --seed 1011 --dryden 0.20
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from environments import ENV_REGISTRY  # noqa: E402


def _cwh_discrete_matrices(n: float = 1.1314e-3, dt: float = 1.0):
    """Exact discrete CWH matrices matching symplectic Euler in SpaceRendezvousEnv."""
    A = np.eye(6, dtype=np.float64)
    Av = np.array([
        [3 * n * n, 0.0, 0.0, 0.0, 2 * n, 0.0],
        [0.0, 0.0, 0.0, -2 * n, 0.0, 0.0],
        [0.0, 0.0, -n * n, 0.0, 0.0, 0.0],
    ])
    A[3:6, :] += dt * Av
    A[0:3, :] += dt * A[3:6, :]
    B = np.zeros((6, 3), dtype=np.float64)
    B[3:6, :] = dt * np.eye(3)
    B[0:3, :] = (dt * dt) * np.eye(3)
    return A, B


def _make_cwh_stage_qp(horizon: int, dt_mpc: float, a_max: float, q_pos: float, q_vel: float, r_u: float):
    A1, B1 = _cwh_discrete_matrices(dt=1.0)
    Ah = np.eye(6)
    Bh = np.zeros((6, 3))
    for _ in range(int(dt_mpc)):
        Bh = A1 @ Bh + B1
        Ah = A1 @ Ah

    x = cp.Variable((6, horizon + 1))
    u = cp.Variable((3, horizon))
    x0 = cp.Parameter(6)
    x_ref = cp.Parameter(6)
    koz_n = cp.Parameter(3)
    koz_b = cp.Parameter()

    Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
    R = np.diag([r_u, r_u, r_u])
    cost = 0
    cons = [x[:, 0] == x0]
    for k in range(horizon):
        err = x[:, k] - x_ref
        cost += cp.quad_form(err, Q) + cp.quad_form(u[:, k], R)
        cons += [
            x[:, k + 1] == Ah @ x[:, k] + Bh @ u[:, k],
            u[:, k] <= a_max,
            u[:, k] >= -a_max,
            koz_n @ x[:3, k + 1] >= koz_b,
        ]
    err_T = x[:, horizon] - x_ref
    cost += 10.0 * cp.quad_form(err_T, Q)
    prob = cp.Problem(cp.Minimize(cost), cons)
    return dict(prob=prob, x=x, u=u, x0=x0, x_ref=x_ref, koz_n=koz_n, koz_b=koz_b)


class RendezvousConvexMPC:
    """Two-stage receding-horizon Convex MPC for CWH Rendezvous with 5 m KOZ."""

    def __init__(self, a_max: float = 0.02, koz_r: float = 5.8):
        self.a_max = a_max
        self.koz_r = koz_r
        # Far-range fast approach (25 x 20s = 500s lookahead)
        self.far_qp = _make_cwh_stage_qp(horizon=25, dt_mpc=20.0, a_max=a_max, q_pos=1.0, q_vel=200.0, r_u=150.0)
        # Near-range precision braking (< 45 m, 20 x 2s = 40s lookahead)
        self.near_qp = _make_cwh_stage_qp(horizon=20, dt_mpc=2.0, a_max=a_max, q_pos=10.0, q_vel=2000.0, r_u=100.0)

    def solve_action(self, obs_np: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        p = obs_np[:3].astype(np.float64)
        dist = float(np.linalg.norm(p))
        p_hat = p / max(dist, 1e-6)
        qp = self.near_qp if dist < 45.0 else self.far_qp
        x_ref = np.zeros(6, dtype=np.float64)
        x_ref[:3] = 7.8 * p_hat  # centered inside [5, 10) m capture shell
        qp["x0"].value = obs_np[:6].astype(np.float64)
        qp["x_ref"].value = x_ref
        qp["koz_n"].value = p_hat
        qp["koz_b"].value = self.koz_r if dist < 60.0 else -1e5
        try:
            qp["prob"].solve(solver=cp.OSQP, warm_start=True, max_iter=500, eps_abs=1e-3, eps_rel=1e-3, verbose=False)
            u0 = qp["u"][:, 0].value
            if u0 is None or not np.all(np.isfinite(u0)):
                u0 = np.zeros(3)
        except Exception:
            u0 = np.zeros(3)
        ms = 1000.0 * (time.perf_counter() - t0)
        act = np.clip(u0 / self.a_max, -1.0, 1.0).astype(np.float32)
        return act, ms


class RocketLosslessConvexPDG:
    """Receding-horizon Lossless Convexification PDG (Acikmese & Ploen, 2007) SOCP."""

    def __init__(self, horizon: int = 15, g: float = 9.80665, a_min: float = 9.0, a_max: float = 28.0, tilt_max_deg: float = 18.0):
        self.H = horizon
        self.g = g
        self.a_min = a_min
        self.a_max = a_max
        self.cos_tilt = math.cos(math.radians(tilt_max_deg))

    def solve_accel(self, p: np.ndarray, v: np.ndarray, t_go: float) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        dt = max(0.15, t_go / self.H)
        x = cp.Variable((6, self.H + 1))
        u = cp.Variable((3, self.H))
        sig = cp.Variable(self.H)  # slack for lossless convexification ||u||_2 <= sig

        g_vec = np.array([0.0, 0.0, -self.g])
        cons = [x[:3, 0] == p, x[3:6, 0] == v]
        cost = 0
        for k in range(self.H):
            cons += [
                x[:3, k + 1] == x[:3, k] + dt * x[3:6, k] + 0.5 * (dt ** 2) * (u[:, k] + g_vec),
                x[3:6, k + 1] == x[3:6, k] + dt * (u[:, k] + g_vec),
                cp.norm(u[:, k], 2) <= sig[k],
                sig[k] >= self.a_min,
                sig[k] <= self.a_max,
                u[2, k] >= self.cos_tilt * sig[k],
                x[2, k + 1] >= 0.0,
            ]
            cost += sig[k] * dt
        # Soft terminal constraint for recursive feasibility under gusts
        cost += 50.0 * cp.sum_squares(x[:3, self.H]) + 80.0 * cp.sum_squares(x[3:6, self.H])
        prob = cp.Problem(cp.Minimize(cost), cons)
        try:
            prob.solve(solver=cp.CLARABEL, max_iter=60, verbose=False)
            a_cmd = u[:, 0].value
            if a_cmd is None or not np.all(np.isfinite(a_cmd)):
                a_cmd = np.array([0.0, 0.0, self.g])
        except Exception:
            a_cmd = np.array([0.0, 0.0, self.g])
        ms = 1000.0 * (time.perf_counter() - t0)
        return a_cmd, ms


def run_rendezvous_mpc(episodes: int = 16, seed: int = 1011):
    env = ENV_REGISTRY["rendezvous"][0](num_envs=1, backend="cpu", seed=seed)
    mpc = RendezvousConvexMPC()
    succs, fuels, lats = [], [], []
    prev_ok = 0.0
    for _ in range(episodes):
        obs = env.get_observations()
        last_act = np.zeros(3, dtype=np.float32)
        ep_fuel = 0.0
        for s in range(1000):
            o_np = obs["policy"][0].cpu().numpy()
            dist = float(np.linalg.norm(o_np[:3]))
            replan_every = 1 if dist < 45.0 else 5
            if s % replan_every == 0:
                last_act, ms = mpc.solve_action(o_np)
                lats.append(ms)
            a_t = torch.from_numpy(last_act).unsqueeze(0)
            ep_fuel += float(np.linalg.norm(last_act) * 10.0 / (300.0 * 9.80665))
            obs, _, term, trunc, _ = env.step(a_t)
            if bool((term | trunc)[0]):
                cur_ok = float(env.completed_successes[0].item())
                succs.append(1.0 if cur_ok > prev_ok else 0.0)
                prev_ok = cur_ok
                break
        else:
            succs.append(0.0)
        fuels.append(ep_fuel)
    return {
        "task": "rendezvous",
        "method": "two_stage_convex_mpc_osqp",
        "episodes": episodes,
        "success_rate_pct": round(100.0 * float(np.mean(succs)), 2),
        "mean_fuel_kg": round(float(np.mean(fuels)), 4),
        "solve_latency_ms_mean": round(float(np.mean(lats)), 3),
        "solve_latency_ms_p95": round(float(np.percentile(lats, 95)), 3),
    }


def benchmark_rocket_socp_latency(n_solves: int = 40):
    """Benchmark Lossless Convexification SOCP solve latency (ms/step) on Rocket PDG."""
    pdg = RocketLosslessConvexPDG()
    rng = np.random.default_rng(1011)
    lats = []
    for _ in range(n_solves):
        p = np.array([rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(40, 420)])
        v = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-80, -10)])
        t_go = max(2.0, p[2] / max(10.0, -0.5 * v[2]))
        _, ms = pdg.solve_accel(p, v, t_go)
        lats.append(ms)
    return {
        "task": "rocket_v2_T1",
        "method": "lossless_convex_pdg_clarabel",
        "n_solves": n_solves,
        "solve_latency_ms_mean": round(float(np.mean(lats)), 3),
        "solve_latency_ms_p95": round(float(np.percentile(lats, 95)), 3),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rendezvous", choices=["rendezvous", "rocket_latency"])
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1011)
    args = ap.parse_args()
    if args.task == "rendezvous":
        res = run_rendezvous_mpc(episodes=args.episodes, seed=args.seed)
    else:
        res = benchmark_rocket_socp_latency()
    print(json.dumps(res, indent=2))
