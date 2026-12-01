"""Tailored 3D + GNC diagnostic plots & interactive Mission-Control HTML dashboards
for all 10 AerospaceRL Benchmark environments.

Usage:
    # 1. Single task (classical baseline)
    python scripts/plot_diagnostics.py docking --backend cpu

    # 2. Multiple tasks or all 10 tasks + gallery index HTML
    python scripts/plot_diagnostics.py docking rendezvous satellite transfer --backend cpu
    python scripts/plot_diagnostics.py --all --backend gpu

    # 3. Trained RL checkpoint (+ optional baseline comparison & vector PDF)
    python scripts/plot_diagnostics.py quadx --checkpoint results/quadx/checkpoint.pt --compare --pdf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401, E402

from algorithms.baselines.baselines import BASELINE_VARIANTS, build_baseline  # noqa: E402
from environments.multirotor import QuadXWaypointsEnv, QuadXTrackEnv  # noqa: E402
from environments.fixedwing import FixedwingWaypointsEnv  # noqa: E402
from environments.rocket import RocketLandingEnv  # noqa: E402
from environments.missile import MissileInterceptEnv  # noqa: E402
from environments.vtol.env import QuadplaneWaypointsEnv  # noqa: E402
from environments.satellite.attitude_control import SatelliteAttitudeEnv  # noqa: E402
from environments.satellite.orbit_transfer import LowThrustTransferEnv  # noqa: E402
from environments.satellite.rendezvous_docking import (  # noqa: E402
    SpaceDockingEnv,
    SpaceRendezvousEnv,
)

ENVS = {
    "quadx": QuadXWaypointsEnv,
    "quadx_track": QuadXTrackEnv,
    "fixedwing": FixedwingWaypointsEnv,
    "quadplane": QuadplaneWaypointsEnv,
    "rocket": RocketLandingEnv,
    "missile": MissileInterceptEnv,
    "satellite": SatelliteAttitudeEnv,
    "transfer": LowThrustTransferEnv,
    "docking": SpaceDockingEnv,
    "rendezvous": SpaceRendezvousEnv,
}

SPACE_TASKS = {"satellite", "transfer", "docking", "rendezvous"}

# Per-environment metadata: display title, category, named actuator channels
TASK_META = {
    "quadx": {
        "title": "QuadX-Waypoints",
        "category": "Atmospheric · Multirotor",
        "actions": ["Roll Rate", "Pitch Rate", "Yaw Rate", "Thrust"],
        "goal_m": 0.2,
    },
    "quadx_track": {
        "title": "QuadX-Track",
        "category": "Atmospheric · Vision Tracking",
        "actions": ["Roll Rate", "Pitch Rate", "Yaw Rate", "Thrust"],
        "vis_goal": 0.85,
    },
    "fixedwing": {
        "title": "Fixedwing-Waypoints",
        "category": "Atmospheric · Fixed-Wing UAV",
        "actions": ["Aileron", "Elevator", "Rudder", "Throttle"],
        "goal_m": 10.0,
    },
    "quadplane": {
        "title": "Quadplane-VTOL",
        "category": "Atmospheric · Hybrid VTOL",
        "actions": ["Motor 1", "Motor 2", "Motor 3", "Motor 4", "Aileron", "Elevator", "Rudder", "Pusher"],
        "goal_m": 15.0,
    },
    "rocket": {
        "title": "Rocket-Landing",
        "category": "Atmospheric · Reusable Booster",
        "actions": ["Gimbal X", "Gimbal Y", "Throttle", "Fin 1", "Fin 2", "Fin 3", "Fin 4"],
        "tilt_deg": math.degrees(0.1),
    },
    "missile": {
        "title": "Missile-Intercept",
        "category": "Atmospheric · Terminal Guidance",
        "actions": ["Roll Fin", "Pitch Fin", "Yaw Fin"],
        "goal_m": 15.0,
    },
    "satellite": {
        "title": "Satellite Attitude (CMG)",
        "category": "Spacecraft · Attitude Control",
        "actions": ["CMG-1 Rate", "CMG-2 Rate", "CMG-3 Rate", "CMG-4 Rate"],
        "att_goal": 0.05,
        "omega_goal": 0.02,
    },
    "transfer": {
        "title": "Low-Thrust Orbit Transfer",
        "category": "Spacecraft · Orbital Mechanics",
        "actions": ["Thrust X", "Thrust Y", "Thrust Z"],
        "r_earth_Mm": 6.371,
    },
    "docking": {
        "title": "Space Docking (CWH)",
        "category": "Spacecraft · Proximity Ops",
        "actions": ["Thrust R", "Thrust T", "Thrust N"],
        "goal_m": 1.0,
        "vel_goal": 0.1,
    },
    "rendezvous": {
        "title": "Space Rendezvous (CWH)",
        "category": "Spacecraft · Proximity Ops",
        "actions": ["Thrust R", "Thrust T", "Thrust N"],
        "goal_m": 10.0,
        "keep_out_m": 5.0,
        "vel_goal": 0.5,
    },
}

# Okabe-Ito colorblind-friendly palette (light background)
PALETTE = [
    "#0072B2",  # Deep Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish Green
    "#CC79A7",  # Reddish Purple
    "#E69F00",  # Amber
    "#56B4E9",  # Sky Blue
    "#334155",  # Slate
    "#94A3B8",  # Muted Gray
]

# High-contrast neon-pastel palette (dark aerospace theme)
DARK_PALETTE = [
    "#38BDF8",  # Cyan
    "#FB923C",  # Orange
    "#34D399",  # Emerald
    "#F472B6",  # Pink
    "#FBBF24",  # Amber
    "#A78BFA",  # Violet
    "#E2E8F0",  # Light Slate
    "#94A3B8",  # Gray
]


# ---------------------------------------------------------------------------
# Geometry & quaternion helpers
# ---------------------------------------------------------------------------

def _quat_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by wxyz quaternion q (supports (N,4) or (4,))."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if q.ndim == 1:
        w, x, y, z = q
        u = np.array([x, y, z])
        return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)
    w = q[:, 0:1]
    u = q[:, 1:4]
    vv = np.broadcast_to(v, u.shape)
    return vv + 2.0 * np.cross(u, np.cross(u, vv) + w * vv)


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) between wxyz quaternions q1 and q2."""
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    return 2.0 * np.arccos(dots)


def _tilt_from_quat_deg(q: np.ndarray) -> np.ndarray:
    """Tilt angle (deg) of body +Z axis relative to world +Z."""
    bz = _quat_rot_vec(q, np.array([0.0, 0.0, 1.0]))
    cos_t = np.clip(bz[:, 2], -1.0, 1.0)
    return np.degrees(np.arccos(cos_t))


def _sphere_mesh(radius: float, center=(0.0, 0.0, 0.0), n_u: int = 28, n_v: int = 18):
    u = np.linspace(0.0, 2.0 * np.pi, n_u)
    v = np.linspace(0.0, np.pi, n_v)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


# ---------------------------------------------------------------------------
# Environment & rollout capture (native state extraction for all 10 tasks)
# ---------------------------------------------------------------------------

def _build_env(vehicle: str, backend: str, seed: int, cfg_path: Path | None, domain_randomize: str):
    torch.manual_seed(seed)
    cfg = json.loads(cfg_path.read_text()) if (cfg_path and cfg_path.exists()) else {}
    env_kwargs = dict(cfg.get("env_kwargs") or {})
    if domain_randomize == "off":
        env_kwargs["domain_randomize"] = False
    else:
        env_kwargs.pop("domain_randomize", None)
    eff_backend = "cpu" if (vehicle in SPACE_TASKS and backend == "cpu") else backend
    env = ENVS[vehicle](num_envs=1, backend=eff_backend, seed=seed, **env_kwargs)
    return env, cfg


def _get_dt(env) -> float:
    for attr in ("dt", "step_dt", "control_dt"):
        val = getattr(env, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    hz = getattr(env, "agent_hz", None)
    if isinstance(hz, (int, float)) and hz > 0:
        return 1.0 / float(hz)
    return 1.0


def _capture_static_extras(task: str, env) -> dict:
    ex: dict = {}
    if task in ("quadx", "fixedwing", "quadplane") and hasattr(env, "targets"):
        ex["targets"] = env.targets.cpu().numpy()[0].copy()
    elif task in ("docking", "rendezvous"):
        ex["keep_out"] = float(getattr(env, "keep_out", 0.0) or 0.0)
        ex["pos_goal"] = float(getattr(env, "pos_goal", 1.0))
        ex["vel_goal"] = float(getattr(env, "vel_goal", 0.1))
    elif task == "transfer":
        ex["ra0_Mm"] = float(env.ra0.cpu()[0]) * 1e-6 if hasattr(env, "ra0") else 0.0
        ex["rp0_Mm"] = float(env.rp0.cpu()[0]) * 1e-6 if hasattr(env, "rp0") else 0.0
        ex["mu"] = float(getattr(env, "mu", 3.986004418e14))
    return ex


def _snap_state(task: str, env) -> dict:
    s: dict = {}
    if task in ("quadx", "fixedwing", "quadplane", "rocket", "missile", "quadx_track"):
        s["pos"] = env.plant.drone.get_pos().cpu().numpy()[0].copy()
        s["quat"] = env.plant.drone.get_quat().cpu().numpy()[0].copy()
        if hasattr(env.plant.drone, "get_vel"):
            s["vel"] = env.plant.drone.get_vel().cpu().numpy()[0].copy()
        if task in ("quadx", "fixedwing", "quadplane"):
            ti = min(int(env.target_index[0]), env.targets.shape[1] - 1)
            s["goal"] = env.targets[0, ti].cpu().numpy().copy()
            s["wpt"] = ti
        elif task == "quadx_track":
            s["tgt"] = env.target_pos.cpu().numpy()[0].copy()
            s["visible"] = 1.0 if bool(env.vis.cpu()[0]) else 0.0
        elif task == "missile":
            s["tgt"] = env.target_pos.cpu().numpy()[0].copy()
    elif task == "satellite":
        s["pos"] = np.zeros(3, dtype=np.float32)
        s["quat"] = env.q.cpu().numpy()[0].copy()
        s["target_quat"] = env.target_quat.cpu().numpy()[0].copy()
        s["omega"] = env.omega.cpu().numpy()[0].copy()
        s["gimbal"] = env.gimbal.cpu().numpy()[0].copy()
    elif task == "transfer":
        s["pos"] = env.r.cpu().numpy()[0].copy() * 1e-6  # 1000 km (Mm)
        s["vel"] = env.v.cpu().numpy()[0].copy() * 1e-6  # Mm/s
    else:  # docking / rendezvous
        s["pos"] = env.p.cpu().numpy()[0].copy()
        s["vel"] = env.v.cpu().numpy()[0].copy()
    return s


def _stack_snaps(snaps: list[dict]) -> dict[str, np.ndarray]:
    if not snaps:
        return {}
    keys = snaps[0].keys()
    return {k: np.asarray([s[k] for s in snaps], dtype=np.float32) for k in keys}


def _extract_outcome(env, trunc_flag: bool) -> str:
    ex = getattr(env, "extras", None) or {}
    ep = ex.get("episode")
    if ep and "success_rate" in ep:
        sr = float(ep["success_rate"])
        if sr > 0.5:
            return "SUCCESS"
    succ = getattr(env, "completed_successes", None)
    if succ is not None and int(succ) > 0:
        return "SUCCESS"
    to = ex.get("time_outs")
    if (to is not None and bool(to.any())) or trunc_flag:
        return "TIMEOUT"
    return "FAILURE"


def _rollout_episode(task: str, env, action_fn, reset_fn, label: str, max_steps: int) -> dict:
    static_extras = _capture_static_extras(task, env)
    obs = env.get_observations()
    dt = _get_dt(env)

    obs_list, act_list, rew_list, snaps = [], [], [], []
    outcome = "TIMEOUT"

    with torch.no_grad():
        for _ in range(max_steps):
            pol_obs = obs["policy"] if hasattr(obs, "keys") else obs
            obs_list.append(pol_obs[0].detach().cpu().numpy().copy())
            snaps.append(_snap_state(task, env))

            action = action_fn(obs)
            act_list.append(action[0].detach().cpu().numpy().copy())

            obs, rew, term, trunc, _ = env.step(action)
            rew_list.append(float(rew[0].item()))

            reset_buf = term | trunc
            if reset_fn is not None:
                reset_fn(reset_buf)
            if bool(reset_buf[0].item()):
                outcome = _extract_outcome(env, bool(trunc[0].item()))
                break

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_arr = np.asarray(act_list, dtype=np.float32)
    rew_arr = np.asarray(rew_list, dtype=np.float32)
    t_arr = np.arange(len(rew_arr), dtype=np.float32) * dt

    return {
        "task": task,
        "label": label,
        "t": t_arr,
        "dt": dt,
        "obs": obs_arr,
        "action": act_arr,
        "reward": rew_arr,
        "state": _stack_snaps(snaps),
        "extras": static_extras,
        "outcome": outcome,
    }


def _run_baseline(task: str, env, variant: str | None, max_steps: int) -> dict:
    controller = build_baseline(
        task, env, variant, design=getattr(env, "controller_design", None)
    )
    return _rollout_episode(
        task, env, controller.actions, controller.reset_idx, f"Baseline ({controller.name})", max_steps
    )


def _run_checkpoint(task: str, env, cfg: dict, ckpt_path: Path, max_steps: int) -> dict:
    """Load an rsl-rl 5.3 checkpoint (pure PPO or ResidualVecEnv) and roll out one episode."""
    import copy
    import tempfile
    from algorithms.train_utils import RslVecEnv, build_cfg
    from algorithms.baselines.baselines import build_baseline
    from algorithms.residual.residual_env import ResidualVecEnv
    from rsl_rl.runners import OnPolicyRunner

    # Wrap with ResidualVecEnv if this checkpoint was trained with residual RL.
    residual_cfg = cfg.get("residual")
    if isinstance(residual_cfg, dict) and residual_cfg.get("enabled", True):
        controller = build_baseline(
            task, env, residual_cfg.get("variant"), design=residual_cfg.get("controller_design")
        )
        rho = residual_cfg.get("residual_rho", cfg.get("residual_rho", 0.05))
        squash = residual_cfg.get("residual_squash", cfg.get("residual_squash", "tanh"))
        env = ResidualVecEnv(
            env,
            controller,
            residual_rho=rho if isinstance(rho, (list, tuple)) else float(rho),
            residual_squash=squash,
            task=task,
        )

    # Support both rsl-rl 5.3 top-level schema (`actor`/`critic`/`algorithm`) and legacy `train_cfg`.
    if "actor" in cfg and "algorithm" in cfg:
        train_cfg = copy.deepcopy(cfg)
    elif isinstance(cfg.get("train_cfg"), dict) and "actor" in cfg["train_cfg"]:
        train_cfg = copy.deepcopy(cfg["train_cfg"])
    else:
        train_cfg = build_cfg(task)

    vec_env = RslVecEnv(env)
    with tempfile.TemporaryDirectory(prefix="diag_tb_") as tb_dir:
        runner = OnPolicyRunner(vec_env, train_cfg, log_dir=tb_dir, device=str(env.device))
        runner.load(str(ckpt_path), map_location=str(env.device))
        runner.alg.actor.eval()
        policy = runner.get_inference_policy(device=str(env.device))
        return _rollout_episode(
            task, env, policy, None, f"RL ({ckpt_path.parent.name})", max_steps
        )


# ---------------------------------------------------------------------------
# Task-specific GNC primary metric computation
# ---------------------------------------------------------------------------

def _compute_gnc_series(traj: dict) -> dict:
    """Return task-tailored primary GNC curves, units, thresholds, and KPI summary."""
    task = traj["task"]
    st = traj["state"]
    ex = traj["extras"]
    t = traj["t"]
    meta = TASK_META[task]

    series: list[dict] = []  # {name, y, unit, secondary}
    thresholds: list[dict] = []  # {y, label, color, secondary}
    kpi_extra = ""

    if task in ("quadx", "fixedwing", "quadplane"):
        dist = np.linalg.norm(st["pos"] - st["goal"], axis=1)
        series.append({"name": "Waypoint Dist", "y": dist, "unit": "m", "secondary": False})
        series.append({"name": "Altitude (z)", "y": st["pos"][:, 2], "unit": "m", "secondary": True})
        thresholds.append({"y": meta["goal_m"], "label": f"Goal ({meta['goal_m']} m)", "color": "#10B981", "secondary": False})
        wpts_hit = int(np.max(st["wpt"])) + (1 if traj["outcome"] == "SUCCESS" else 0)
        kpi_extra = f"Min Dist: {np.min(dist):.2f} m · Wpts: {min(wpts_hit, 4)}/4"
        title = "Waypoint Tracking Distance & Altitude"

    elif task == "quadx_track":
        dist = np.linalg.norm(st["pos"] - st["tgt"], axis=1)
        vis = st["visible"]
        cum_vis = np.cumsum(vis) / np.arange(1, len(vis) + 1)
        series.append({"name": "Visible Frac", "y": cum_vis, "unit": "ratio", "secondary": False})
        series.append({"name": "Target Range", "y": dist, "unit": "m", "secondary": True})
        thresholds.append({"y": meta["vis_goal"], "label": f"Vis Goal ({meta['vis_goal']:.2f})", "color": "#10B981", "secondary": False})
        kpi_extra = f"Visible Frac: {cum_vis[-1]*100:.1f}% · Mean Range: {np.mean(dist):.2f} m"
        title = "Target Visibility Fraction & Slant Range"

    elif task == "rocket":
        alt = st["pos"][:, 2]
        spd = np.linalg.norm(st["vel"], axis=1) if "vel" in st else np.zeros_like(alt)
        tilt = _tilt_from_quat_deg(st["quat"])
        series.append({"name": "Altitude z", "y": alt, "unit": "m", "secondary": False})
        series.append({"name": "Speed ||v||", "y": spd, "unit": "m/s", "secondary": False})
        series.append({"name": "Tilt Angle", "y": tilt, "unit": "deg", "secondary": True})
        thresholds.append({"y": meta["tilt_deg"], "label": f"Max Tilt ({meta['tilt_deg']:.1f}°)", "color": "#F59E0B", "secondary": True})
        kpi_extra = f"Final z: {alt[-1]:.2f} m · Final |v|: {spd[-1]:.2f} m/s · Final Tilt: {tilt[-1]:.1f}°"
        title = "Powered Descent Profile (Altitude, Speed & Tilt)"

    elif task == "missile":
        miss = np.linalg.norm(st["pos"] - st["tgt"], axis=1)
        spd = np.linalg.norm(st["vel"], axis=1) if "vel" in st else np.zeros_like(miss)
        series.append({"name": "Miss Distance", "y": miss, "unit": "m", "secondary": False})
        series.append({"name": "Missile Speed", "y": spd, "unit": "m/s", "secondary": True})
        thresholds.append({"y": meta["goal_m"], "label": f"Fuse ({meta['goal_m']} m)", "color": "#10B981", "secondary": False})
        kpi_extra = f"Min Miss: {np.min(miss):.2f} m · Peak Speed: {np.max(spd):.0f} m/s"
        title = "Terminal Intercept Miss Distance & Speed"

    elif task == "satellite":
        att_err = _quat_angle_rad(st["quat"], st["target_quat"])
        w_norm = np.linalg.norm(st["omega"], axis=1)
        series.append({"name": "Attitude Error", "y": att_err, "unit": "rad", "secondary": False})
        series.append({"name": "Body Rate ||ω||", "y": w_norm, "unit": "rad/s", "secondary": True})
        thresholds.append({"y": meta["att_goal"], "label": f"Att Goal ({meta['att_goal']} rad)", "color": "#10B981", "secondary": False})
        thresholds.append({"y": meta["omega_goal"], "label": f"|ω| Goal ({meta['omega_goal']} rad/s)", "color": "#3B82F6", "secondary": True})
        kpi_extra = f"Final Att Err: {att_err[-1]:.4f} rad · Final |ω|: {w_norm[-1]:.4f} rad/s"
        title = "Attitude Slew Convergence & Angular Rate"

    elif task == "transfer":
        r_mag = np.linalg.norm(st["pos"], axis=1) * 1000.0  # km
        v_mag = np.linalg.norm(st["vel"], axis=1) * 1000.0  # km/s
        ra0_km = ex.get("ra0_Mm", 0.0) * 1000.0
        series.append({"name": "Orbit Radius r", "y": r_mag, "unit": "km", "secondary": False})
        series.append({"name": "Orbital Speed v", "y": v_mag, "unit": "km/s", "secondary": True})
        if ra0_km > 0:
            thresholds.append({"y": ra0_km, "label": f"Target r_a0 ({ra0_km:.0f} km)", "color": "#10B981", "secondary": False})
        kpi_extra = f"r: {r_mag[0]:.0f}→{r_mag[-1]:.0f} km · v: {v_mag[-1]:.2f} km/s"
        title = "Orbital Radius & Velocity Evolution"

    elif task == "docking":
        rng = np.linalg.norm(st["pos"], axis=1)
        spd = np.linalg.norm(st["vel"], axis=1)
        pos_goal = ex.get("pos_goal", meta["goal_m"])
        vel_goal = ex.get("vel_goal", meta["vel_goal"])
        series.append({"name": "Range ||p||", "y": rng, "unit": "m", "secondary": False})
        series.append({"name": "Rel Speed ||v||", "y": spd, "unit": "m/s", "secondary": True})
        thresholds.append({"y": pos_goal, "label": f"Goal ({pos_goal} m)", "color": "#10B981", "secondary": False})
        thresholds.append({"y": vel_goal, "label": f"Vel Goal ({vel_goal} m/s)", "color": "#3B82F6", "secondary": True})
        kpi_extra = f"Final Range: {rng[-1]:.2f} m · Final Speed: {spd[-1]:.3f} m/s"
        title = "Docking Approach Range & Relative Speed"

    else:  # rendezvous
        rng = np.linalg.norm(st["pos"], axis=1)
        spd = np.linalg.norm(st["vel"], axis=1)
        pos_goal = ex.get("pos_goal", meta["goal_m"])
        keep_out = ex.get("keep_out", meta["keep_out_m"])
        series.append({"name": "Range ||p||", "y": rng, "unit": "m", "secondary": False})
        series.append({"name": "Rel Speed ||v||", "y": spd, "unit": "m/s", "secondary": True})
        thresholds.append({"y": pos_goal, "label": f"Goal ({pos_goal} m)", "color": "#10B981", "secondary": False})
        if keep_out > 0:
            thresholds.append({"y": keep_out, "label": f"Keep-Out ({keep_out} m)", "color": "#EF4444", "secondary": False})
        kpi_extra = f"Min Range: {np.min(rng):.2f} m · Final Speed: {spd[-1]:.3f} m/s"
        title = "Rendezvous Range, Keep-Out & Relative Speed"

    return {"title": title, "series": series, "thresholds": thresholds, "kpi_extra": kpi_extra, "t": t}


def _compute_metrics(traj: dict) -> dict:
    act = traj["action"]
    rew = traj["reward"]
    du = np.diff(act, axis=0) if len(act) > 1 else np.zeros_like(act)
    du_norm = np.linalg.norm(du, axis=1)
    sat_ratio = float(np.mean(np.abs(act) >= 0.95) * 100.0)
    return {
        "steps": len(rew),
        "duration": float(traj["t"][-1]) if len(traj["t"]) else 0.0,
        "total_return": float(np.sum(rew)),
        "mean_du": float(np.mean(du_norm)) if len(du_norm) else 0.0,
        "sat_pct": sat_ratio,
        "outcome": traj["outcome"],
    }


# ---------------------------------------------------------------------------
# Matplotlib 5-Panel Publication Figure (3D Scene + 2x2 GNC Telemetry)
# ---------------------------------------------------------------------------

def _style_2d(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=8.5)


def _plot_3d_matplotlib(ax, trajs: list[dict]):
    primary = trajs[0]
    task = primary["task"]
    st = primary["state"]
    ex = primary["extras"]

    ax.set_facecolor("#FFFFFF")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#E2E8F0")
    ax.yaxis.pane.set_edgecolor("#E2E8F0")
    ax.zaxis.pane.set_edgecolor("#E2E8F0")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.tick_params(labelsize=8, colors="#475569")

    if task == "satellite":
        # Unit attitude sphere: trace of body +X axis vs target +X axis
        sx, sy, sz = _sphere_mesh(1.0, n_u=24, n_v=14)
        ax.plot_wireframe(sx, sy, sz, color="#CBD5E1", alpha=0.35, linewidth=0.5)
        for idx, tr in enumerate(trajs):
            bx = _quat_rot_vec(tr["state"]["quat"], np.array([1.0, 0.0, 0.0]))
            ax.plot(bx[:, 0], bx[:, 1], bx[:, 2], color=PALETTE[idx], linewidth=2.2, label=f"{tr['label']} +X")
            ax.scatter([bx[0, 0]], [bx[0, 1]], [bx[0, 2]], color="#64748B", s=45, marker="o", label="Start" if idx == 0 else None)
            ax.scatter([bx[-1, 0]], [bx[-1, 1]], [bx[-1, 2]], color=PALETTE[idx], s=55, marker="^", label="End" if idx == 0 else None)
        tgt_x = _quat_rot_vec(st["target_quat"][-1], np.array([1.0, 0.0, 0.0]))
        ax.scatter([tgt_x[0]], [tgt_x[1]], [tgt_x[2]], color="#10B981", s=140, marker="*", label="Target +X", zorder=10)
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_zlim(-1.15, 1.15)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("3D Attitude Sphere (Body +X Trace)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
        ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
        return

    # Spatial 3D trajectory tasks
    unit = "Mm (10³ km)" if task == "transfer" else "m"
    all_pts = []
    for idx, tr in enumerate(trajs):
        p = tr["state"]["pos"]
        all_pts.append(p)
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=PALETTE[idx], linewidth=2.2, label=tr["label"])
        ax.scatter([p[0, 0]], [p[0, 1]], [p[0, 2]], color="#64748B", s=45, marker="o", label="Start" if idx == 0 else None)
        ax.scatter([p[-1, 0]], [p[-1, 1]], [p[-1, 2]], color=PALETTE[idx], s=60, marker="^", label="End" if idx == 0 else None)

    if task in ("quadx", "fixedwing", "quadplane") and "targets" in ex:
        tgts = ex["targets"]
        all_pts.append(tgts)
        ax.scatter(tgts[:, 0], tgts[:, 1], tgts[:, 2], color="#EF4444", s=75, marker="D", label="Waypoints", zorder=8)
        for i, wp in enumerate(tgts):
            ax.text(wp[0], wp[1], wp[2], f" WP{i+1}", fontsize=7.5, color="#B91C1C", fontweight="bold")
        # Ground shadow
        p0 = primary["state"]["pos"]
        zmin = min(0.0, float(np.min(p0[:, 2])))
        ax.plot(p0[:, 0], p0[:, 1], np.full(len(p0), zmin), color="#94A3B8", alpha=0.35, linestyle="--", linewidth=1.0)

    elif task == "quadx_track" and "tgt" in st:
        tp = st["tgt"]
        all_pts.append(tp)
        ax.plot(tp[:, 0], tp[:, 1], tp[:, 2], color="#EF4444", linewidth=1.8, linestyle="--", label="Ground Target")
        # Sample LOS lines
        stride = max(1, len(tp) // 18)
        p0 = primary["state"]["pos"]
        for k in range(0, len(tp), stride):
            c = "#10B981" if st["visible"][k] > 0.5 else "#EF4444"
            ax.plot([p0[k, 0], tp[k, 0]], [p0[k, 1], tp[k, 1]], [p0[k, 2], tp[k, 2]], color=c, alpha=0.25, linewidth=0.8)

    elif task == "rocket":
        # Landing pad at origin
        th = np.linspace(0, 2 * np.pi, 48)
        rad = max(5.0, 0.05 * float(np.max(np.abs(primary["state"]["pos"][:, :2])) + 1.0))
        ax.plot(rad * np.cos(th), rad * np.sin(th), np.zeros_like(th), color="#10B981", linewidth=2.0, label="Landing Pad")
        p0 = primary["state"]["pos"]
        ax.plot(p0[:, 0], p0[:, 1], np.zeros(len(p0)), color="#94A3B8", alpha=0.35, linestyle="--", linewidth=1.0)

    elif task == "missile" and "tgt" in st:
        tp = st["tgt"]
        all_pts.append(tp)
        ax.plot(tp[:, 0], tp[:, 1], tp[:, 2], color="#EF4444", linewidth=2.0, linestyle="--", label="Target Aircraft")
        ax.scatter([tp[-1, 0]], [tp[-1, 1]], [tp[-1, 2]], color="#F59E0B", s=130, marker="*", label="Intercept", zorder=10)

    elif task == "transfer":
        sx, sy, sz = _sphere_mesh(TASK_META["transfer"]["r_earth_Mm"], n_u=28, n_v=16)
        ax.plot_surface(sx, sy, sz, color="#3B82F6", alpha=0.28, edgecolor="#1D4ED8", linewidth=0.2)
        ra0 = ex.get("ra0_Mm", 0.0)
        if ra0 > 0:
            th = np.linspace(0, 2 * np.pi, 90)
            ax.plot(ra0 * np.cos(th), ra0 * np.sin(th), np.zeros_like(th), color="#10B981", linestyle=":", linewidth=1.4, label="Target Circular Orbit")

    elif task in ("docking", "rendezvous"):
        ax.scatter([0], [0], [0], color="#10B981", s=100, marker="*", label="Target Station", zorder=10)
        ko = ex.get("keep_out", 0.0)
        if ko > 0:
            sx, sy, sz = _sphere_mesh(ko, n_u=20, n_v=12)
            ax.plot_wireframe(sx, sy, sz, color="#EF4444", alpha=0.35, linewidth=0.6, label=f"Keep-Out ({ko:.0f} m)")

    # Equal-aspect bounding box for undistorted 3D geometry
    pts = np.vstack(all_pts)
    mid = 0.5 * (pts.max(axis=0) + pts.min(axis=0))
    span = max(float(np.max(pts.max(axis=0) - pts.min(axis=0))) * 0.55, 1.0)
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)

    ax.set_xlabel(f"X ({unit})")
    ax.set_ylabel(f"Y ({unit})")
    ax.set_zlabel(f"Z ({unit})")
    ax.set_title(f"3D Flight / Orbit Trajectory ({unit})", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")


def plot_matplotlib(task: str, seed: int, trajs: list[dict], out_dir: Path, save_pdf: bool = False) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
        }
    )

    fig = plt.figure(figsize=(18.0, 9.4), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.25, 1.0, 1.0], left=0.035, right=0.965, top=0.84, bottom=0.075, wspace=0.26, hspace=0.32)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[1, 2])

    primary = trajs[0]
    meta = TASK_META[task]
    m0 = _compute_metrics(primary)
    gnc0 = _compute_gnc_series(primary)

    # Header banner
    fig.text(
        0.035,
        0.945,
        f"AerospaceRL Diagnostics  |  {meta['title']}  ({meta['category']})  ·  seed={seed}",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    kpi_lines = [
        f"{primary['label']}: {m0['outcome']}  ·  Steps: {m0['steps']} ({m0['duration']:.1f}s)  ·  "
        f"Return: {m0['total_return']:.2f}  ·  {gnc0['kpi_extra']}  ·  Mean ||Δu||: {m0['mean_du']:.4f}  ·  Sat(≥95%): {m0['sat_pct']:.1f}%"
    ]
    if len(trajs) > 1:
        m1 = _compute_metrics(trajs[1])
        gnc1 = _compute_gnc_series(trajs[1])
        kpi_lines.append(
            f"{trajs[1]['label']}: {m1['outcome']}  ·  Steps: {m1['steps']} ({m1['duration']:.1f}s)  ·  "
            f"Return: {m1['total_return']:.2f}  ·  {gnc1['kpi_extra']}  ·  Mean ||Δu||: {m1['mean_du']:.4f}  ·  Sat(≥95%): {m1['sat_pct']:.1f}%"
        )
    fig.text(0.035, 0.892, "\n".join(kpi_lines), fontsize=9.2, color="#475569", linespacing=1.45)

    # Outcome pill badge
    badge_color = "#10B981" if m0["outcome"] == "SUCCESS" else ("#F59E0B" if m0["outcome"] == "TIMEOUT" else "#EF4444")
    badge = FancyBboxPatch(
        (0.885, 0.912),
        0.08,
        0.048,
        boxstyle="round,pad=0.005,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=badge_color,
        edgecolor="none",
        zorder=10,
    )
    fig.patches.append(badge)
    fig.text(0.925, 0.936, m0["outcome"], ha="center", va="center", fontsize=10, fontweight="bold", color="#FFFFFF", zorder=11)

    # --- Left: 3D Trajectory / Attitude Sphere ---
    _plot_3d_matplotlib(ax3d, trajs)

    # --- Panel 1 (Top-Center): Task-specific GNC Primary Metric ---
    _style_2d(ax1)
    has_sec = any(s["secondary"] for s in gnc0["series"])
    ax1_r = ax1.twinx() if has_sec else None
    if ax1_r is not None:
        ax1_r.spines["top"].set_visible(False)
        ax1_r.spines["right"].set_color("#94A3B8")
        ax1_r.tick_params(colors="#D55E00", labelsize=8.5)

    p_units, s_units = [], []
    for idx, tr in enumerate(trajs):
        gnc = _compute_gnc_series(tr)
        ls = "-" if idx == 0 else "--"
        for si, s in enumerate(gnc["series"]):
            target_ax = ax1_r if (s["secondary"] and ax1_r is not None) else ax1
            color = PALETTE[(si + idx * 2) % len(PALETTE)]
            lbl = s["name"] if len(trajs) == 1 else f"{tr['label']} {s['name']}"
            target_ax.plot(gnc["t"], s["y"], color=color, linestyle=ls, linewidth=1.8, label=lbl)
            (s_units if s["secondary"] else p_units).append(s["unit"])

    for th in gnc0["thresholds"]:
        target_ax = ax1_r if (th["secondary"] and ax1_r is not None) else ax1
        target_ax.axhline(th["y"], color=th["color"], linestyle=":", linewidth=1.4, label=th["label"])

    ax1.set_title(gnc0["title"], color="#0F172A", loc="left", pad=8)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(p_units[0] if p_units else "Value")
    if ax1_r is not None and s_units:
        ax1_r.set_ylabel(s_units[0], color="#D55E00")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels() if ax1_r is not None else ([], [])
    ax1.legend(h1 + h2, l1 + l2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5, loc="best")

    # --- Panel 2 (Top-Right): Named Actuator Commands ---
    _style_2d(ax2)
    act = primary["action"]
    t = primary["t"]
    act_names = meta["actions"]
    ax2.axhspan(0.95, 1.14, color="#FEE2E2", alpha=0.55, zorder=0)
    ax2.axhspan(-1.14, -0.95, color="#FEE2E2", alpha=0.55, zorder=0)
    ax2.axhline(1.0, color="#EF4444", linestyle=":", linewidth=1.0, alpha=0.8)
    ax2.axhline(-1.0, color="#EF4444", linestyle=":", linewidth=1.0, alpha=0.8)
    for i in range(act.shape[1]):
        nm = act_names[i] if i < len(act_names) else f"u[{i}]"
        ax2.plot(t, act[:, i], label=nm, color=PALETTE[i % len(PALETTE)], linewidth=1.45, alpha=0.92)
    ax2.set_ylim(-1.14, 1.14)
    ax2.set_title(f"Actuator Commands — {primary['label']}", color="#0F172A", loc="left", pad=8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Normalized Command")
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5, ncol=min(4, act.shape[1]), loc="best")

    # --- Panel 3 (Bottom-Center): Step Reward & Cumulative Return ---
    _style_2d(ax3)
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.spines["right"].set_color("#94A3B8")
    ax3_r.tick_params(colors="#0F766E", labelsize=8.5)
    for idx, tr in enumerate(trajs):
        c = PALETTE[idx]
        cum = np.cumsum(tr["reward"])
        ax3.plot(tr["t"], tr["reward"], color=c, alpha=0.38, linewidth=1.1, label=f"{tr['label']} step r")
        ax3_r.plot(tr["t"], cum, color=c, linestyle="-" if idx == 0 else "--", linewidth=2.1, label=f"{tr['label']} cum R")
    ax3.set_title("Step Reward & Cumulative Return", color="#0F172A", loc="left", pad=8)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Step Reward")
    ax3_r.set_ylabel("Cumulative Return", color="#0F766E")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5, loc="best")

    # --- Panel 4 (Bottom-Right): Control Smoothness (||Δu||_2) ---
    _style_2d(ax4)
    for idx, tr in enumerate(trajs):
        a = tr["action"]
        if len(a) > 1:
            du = np.linalg.norm(np.diff(a, axis=0), axis=1)
            ax4.plot(tr["t"][1:], du, color=PALETTE[idx], linewidth=1.5, alpha=0.9, label=f"{tr['label']} ||Δu||₂")
            ax4.fill_between(tr["t"][1:], 0, du, color=PALETTE[idx], alpha=0.12)
    ax4.set_title("Control Smoothness / Chattering Monitor (||Δu||₂)", color="#0F172A", loc="left", pad=8)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("||u(t) - u(t-1)||₂")
    ax4.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5, loc="best")

    png_path = out_dir / "diagnostics.png"
    fig.savefig(png_path, dpi=180)
    if save_pdf:
        fig.savefig(out_dir / "diagnostics.pdf")
    plt.close(fig)
    return png_path


# ---------------------------------------------------------------------------
# Interactive Dark-Theme Mission-Control HTML Dashboard (Plotly 3D + 2x2)
# ---------------------------------------------------------------------------

def plot_plotly_html(task: str, seed: int, trajs: list[dict], out_dir: Path) -> Path:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    primary = trajs[0]
    meta = TASK_META[task]
    m0 = _compute_metrics(primary)
    gnc0 = _compute_gnc_series(primary)
    st = primary["state"]
    ex = primary["extras"]

    fig = make_subplots(
        rows=2,
        cols=3,
        column_widths=[0.38, 0.31, 0.31],
        specs=[
            [{"type": "scene", "rowspan": 2}, {"type": "xy"}, {"type": "xy"}],
            [None, {"type": "xy"}, {"type": "xy"}],
        ],
        subplot_titles=(
            "Interactive 3D Trajectory / Attitude",
            gnc0["title"],
            f"Actuator Commands ({primary['label']})",
            "Cumulative Return",
            "Control Smoothness ||Δu||₂",
        ),
        vertical_spacing=0.13,
        horizontal_spacing=0.06,
    )

    # --- 3D Interactive Scene (col 1, spanning both rows) ---
    if task == "satellite":
        sx, sy, sz = _sphere_mesh(1.0, n_u=24, n_v=14)
        fig.add_trace(
            go.Surface(x=sx, y=sy, z=sz, showscale=False, opacity=0.15, colorscale=[[0, "#64748B"], [1, "#94A3B8"]], name="Unit Sphere", hoverinfo="skip"),
            row=1,
            col=1,
        )
        for idx, tr in enumerate(trajs):
            bx = _quat_rot_vec(tr["state"]["quat"], np.array([1.0, 0.0, 0.0]))
            fig.add_trace(
                go.Scatter3d(x=bx[:, 0], y=bx[:, 1], z=bx[:, 2], mode="lines", name=f"{tr['label']} +X", line=dict(color=DARK_PALETTE[idx], width=5)),
                row=1,
                col=1,
            )
        tgt_x = _quat_rot_vec(st["target_quat"][-1], np.array([1.0, 0.0, 0.0]))
        fig.add_trace(
            go.Scatter3d(x=[tgt_x[0]], y=[tgt_x[1]], z=[tgt_x[2]], mode="markers", name="Target +X", marker=dict(size=8, color="#34D399", symbol="diamond")),
            row=1,
            col=1,
        )
    else:
        for idx, tr in enumerate(trajs):
            p = tr["state"]["pos"]
            fig.add_trace(
                go.Scatter3d(
                    x=p[:, 0],
                    y=p[:, 1],
                    z=p[:, 2],
                    mode="lines",
                    name=tr["label"],
                    line=dict(color=tr["t"] if idx == 0 else DARK_PALETTE[idx], colorscale="Viridis" if idx == 0 else None, width=5),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter3d(x=[p[0, 0]], y=[p[0, 1]], z=[p[0, 2]], mode="markers", name="Start" if idx == 0 else f"Start {idx}", marker=dict(size=5, color="#94A3B8")),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter3d(x=[p[-1, 0]], y=[p[-1, 1]], z=[p[-1, 2]], mode="markers", name="End" if idx == 0 else f"End {idx}", marker=dict(size=6, color="#38BDF8")),
                row=1,
                col=1,
            )

        if task in ("quadx", "fixedwing", "quadplane") and "targets" in ex:
            tgts = ex["targets"]
            fig.add_trace(
                go.Scatter3d(
                    x=tgts[:, 0],
                    y=tgts[:, 1],
                    z=tgts[:, 2],
                    mode="markers+text",
                    text=[f"WP{i+1}" for i in range(len(tgts))],
                    textposition="top center",
                    name="Waypoints",
                    marker=dict(size=7, color="#F87171", symbol="diamond"),
                ),
                row=1,
                col=1,
            )
        elif task in ("quadx_track", "missile") and "tgt" in st:
            tp = st["tgt"]
            fig.add_trace(
                go.Scatter3d(x=tp[:, 0], y=tp[:, 1], z=tp[:, 2], mode="lines", name="Target Path", line=dict(color="#F87171", width=4, dash="dash")),
                row=1,
                col=1,
            )
        elif task == "transfer":
            sx, sy, sz = _sphere_mesh(TASK_META["transfer"]["r_earth_Mm"], n_u=28, n_v=16)
            fig.add_trace(
                go.Surface(x=sx, y=sy, z=sz, showscale=False, opacity=0.45, colorscale=[[0, "#1E3A8A"], [1, "#38BDF8"]], name="Earth", hoverinfo="skip"),
                row=1,
                col=1,
            )
        elif task in ("docking", "rendezvous"):
            fig.add_trace(
                go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", name="Target Station", marker=dict(size=8, color="#34D399", symbol="diamond")),
                row=1,
                col=1,
            )
            ko = ex.get("keep_out", 0.0)
            if ko > 0:
                sx, sy, sz = _sphere_mesh(ko, n_u=20, n_v=12)
                fig.add_trace(
                    go.Surface(x=sx, y=sy, z=sz, showscale=False, opacity=0.22, colorscale=[[0, "#EF4444"], [1, "#F87171"]], name=f"Keep-Out ({ko:.0f}m)", hoverinfo="skip"),
                    row=1,
                    col=1,
                )

    # --- Panel 1 (row=1, col=2): GNC Primary Metric ---
    for idx, tr in enumerate(trajs):
        gnc = _compute_gnc_series(tr)
        for si, s in enumerate(gnc["series"]):
            if s["secondary"] and len(gnc["series"]) > 1 and task not in ("docking", "rendezvous", "satellite"):
                continue  # keep primary axis crisp in Plotly
            fig.add_trace(
                go.Scatter(
                    x=gnc["t"],
                    y=s["y"],
                    mode="lines",
                    name=f"{s['name']} ({s['unit']})",
                    line=dict(color=DARK_PALETTE[(si + idx * 2) % len(DARK_PALETTE)], width=2.2),
                ),
                row=1,
                col=2,
            )
    t_span = [float(primary["t"][0]), float(primary["t"][-1])] if len(primary["t"]) else [0.0, 1.0]
    for th in gnc0["thresholds"]:
        if not th["secondary"]:
            fig.add_trace(
                go.Scatter(
                    x=t_span,
                    y=[th["y"], th["y"]],
                    mode="lines",
                    name=th["label"],
                    line=dict(color=th["color"], width=1.5, dash="dot"),
                ),
                row=1,
                col=2,
            )

    # --- Panel 2 (row=1, col=3): Named Actuator Commands ---
    act = primary["action"]
    act_names = meta["actions"]
    for i in range(act.shape[1]):
        nm = act_names[i] if i < len(act_names) else f"u[{i}]"
        fig.add_trace(
            go.Scatter(x=primary["t"], y=act[:, i], mode="lines", name=nm, line=dict(color=DARK_PALETTE[i % len(DARK_PALETTE)], width=1.8)),
            row=1,
            col=3,
        )
    for lim in (1.0, -1.0):
        fig.add_trace(
            go.Scatter(
                x=t_span,
                y=[lim, lim],
                mode="lines",
                showlegend=False,
                hoverinfo="skip",
                line=dict(color="#F87171", width=1.1, dash="dot"),
            ),
            row=1,
            col=3,
        )

    # --- Panel 3 (row=2, col=2): Cumulative Return ---
    for idx, tr in enumerate(trajs):
        fig.add_trace(
            go.Scatter(
                x=tr["t"],
                y=np.cumsum(tr["reward"]),
                mode="lines",
                name=f"{tr['label']} Cum R",
                line=dict(color=DARK_PALETTE[idx], width=2.4),
            ),
            row=2,
            col=2,
        )

    # --- Panel 4 (row=2, col=3): Control Smoothness ---
    for idx, tr in enumerate(trajs):
        if len(tr["action"]) > 1:
            du = np.linalg.norm(np.diff(tr["action"], axis=0), axis=1)
            fig.add_trace(
                go.Scatter(
                    x=tr["t"][1:],
                    y=du,
                    mode="lines",
                    fill="tozeroy",
                    name=f"{tr['label']} ||Δu||₂",
                    line=dict(color=DARK_PALETTE[idx], width=1.8),
                ),
                row=2,
                col=3,
            )

    badge_hex = "#10B981" if m0["outcome"] == "SUCCESS" else ("#F59E0B" if m0["outcome"] == "TIMEOUT" else "#EF4444")
    fig.update_layout(
        title=dict(
            text=(
                f"<b>AerospaceRL Mission Control</b> — {meta['title']} "
                f"<span style='color:{badge_hex};font-size:15px;'>[{m0['outcome']}]</span><br>"
                f"<span style='font-size:12.5px;color:#94A3B8;'>"
                f"{primary['label']} · seed={seed} · Steps: {m0['steps']} ({m0['duration']:.1f}s) · "
                f"Return: {m0['total_return']:.2f} · {gnc0['kpi_extra']} · Sat: {m0['sat_pct']:.1f}%"
                f"</span>"
            ),
            x=0.015,
            font=dict(size=18, color="#F8FAFC"),
        ),
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        hovermode="x unified",
        height=840,
        margin=dict(l=30, r=30, t=105, b=45),
        scene=dict(
            bgcolor="#0F172A",
            aspectmode="data",
            xaxis=dict(gridcolor="#1E293B", backgroundcolor="#0F172A"),
            yaxis=dict(gridcolor="#1E293B", backgroundcolor="#0F172A"),
            zaxis=dict(gridcolor="#1E293B", backgroundcolor="#0F172A"),
        ),
        legend=dict(bgcolor="rgba(15,23,42,0.75)", bordercolor="#334155", borderwidth=1, font=dict(size=10.5)),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155", title_text="Time (s)")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")

    html_path = out_dir / "diagnostics.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    return html_path


# ---------------------------------------------------------------------------
# Multi-task Gallery Index HTML
# ---------------------------------------------------------------------------

def write_gallery_index(results_root: Path, summaries: list[dict]) -> Path:
    cards = []
    for s in summaries:
        color = "#10B981" if s["outcome"] == "SUCCESS" else ("#F59E0B" if s["outcome"] == "TIMEOUT" else "#EF4444")
        rel_png = f"{s['task']}/diagnostics.png"
        rel_html = f"{s['task']}/diagnostics.html"
        cards.append(
            f"""
        <div class="card">
          <div class="card-head">
            <div>
              <div class="cat">{s['category']}</div>
              <h2>{s['title']}</h2>
            </div>
            <span class="badge" style="background:{color};">{s['outcome']}</span>
          </div>
          <a href="{rel_html}" target="_blank">
            <img src="{rel_png}" alt="{s['title']} diagnostics" loading="lazy"/>
          </a>
          <div class="kpi">{s['label']} · Steps: {s['steps']} ({s['duration']:.1f}s) · Return: <b>{s['total_return']:.2f}</b></div>
          <div class="kpi sub">{s['kpi_extra']}</div>
          <div class="links">
            <a class="btn primary" href="{rel_html}" target="_blank">Open 3D Interactive Dashboard ↗</a>
            <a class="btn" href="{rel_png}" target="_blank">PNG</a>
          </div>
        </div>"""
        )

    n_ok = sum(1 for s in summaries if s.get("outcome") == "SUCCESS")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>AerospaceRL Benchmark — 3D &amp; GNC Diagnostics Gallery</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Microsoft YaHei', sans-serif; background:#0b1120; color:#f8fafc; }}
  nav.topbar {{ position:sticky; top:0; z-index:40; background:#003f7d; border-bottom:1px solid rgba(103,215,242,.22); padding:0 36px; height:64px; display:flex; align-items:center; justify-content:space-between; gap:16px; }}
  .brand {{ display:inline-flex; align-items:center; gap:10px; color:#fff; text-decoration:none; font-size:16px; font-weight:600; }}
  .brand em {{ font-style:normal; color:#c9d8eb; font-weight:400; }}
  .nav-links {{ display:flex; align-items:center; gap:12px; }}
  .nav-btn {{ text-decoration:none; color:#e2f1ff; font-size:13px; font-weight:600; padding:7px 13px; border-radius:6px; border:1px solid rgba(238,244,248,.28); transition:all .15s ease; }}
  .nav-btn:hover {{ background:rgba(255,255,255,.12); border-color:rgba(103,215,242,.65); }}
  header {{ padding:32px 36px 22px; border-bottom:1px solid #1e293b; background:linear-gradient(180deg,#0f172a 0%,#0b1120 100%); display:flex; flex-wrap:wrap; align-items:flex-end; justify-content:space-between; gap:16px; }}
  header h1 {{ margin:0; font-size:26px; letter-spacing:-0.02em; }}
  header p {{ margin:8px 0 0; color:#94a3b8; font-size:14.5px; max-width:70ch; }}
  .pill-ok {{ display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px; background:rgba(16,185,129,.14); border:1px solid rgba(16,185,129,.45); color:#34d399; font-size:13px; font-weight:700; white-space:nowrap; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap:24px; padding:28px 36px 56px; max-width:1680px; margin:0 auto; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:12px; overflow:hidden; display:flex; flex-direction:column; transition:transform .18s ease, border-color .18s ease, box-shadow .18s ease; }}
  .card:hover {{ transform:translateY(-3px); border-color:#38bdf8; box-shadow:0 14px 32px rgba(0,0,0,.35); }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; padding:16px 18px 12px; }}
  .cat {{ font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:#38bdf8; margin-bottom:2px; font-weight:600; }}
  .card h2 {{ margin:0; font-size:18px; color:#f8fafc; }}
  .badge {{ padding:4px 10px; border-radius:999px; font-size:11px; font-weight:700; color:#ffffff; }}
  .card img {{ width:100%; display:block; border-top:1px solid #1e293b; border-bottom:1px solid #1e293b; background:#f8fafc; }}
  .kpi {{ padding:12px 18px 0; font-size:13px; color:#cbd5e1; }}
  .kpi.sub {{ padding-top:4px; color:#94a3b8; font-size:12px; }}
  .links {{ padding:14px 18px 18px; display:flex; gap:10px; margin-top:auto; }}
  .btn {{ text-decoration:none; font-size:12.5px; font-weight:600; padding:8px 13px; border-radius:7px; border:1px solid #334155; color:#e2e8f0; transition:opacity .15s ease; }}
  .btn.primary {{ background:#00549d; border-color:#0284c7; color:#ffffff; }}
  .btn:hover {{ opacity:0.88; }}
  @media (max-width:600px) {{ nav.topbar, header, .grid {{ padding-left:18px; padding-right:18px; }} .grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
  <nav class="topbar">
    <a class="brand" href="../../index.html">AerospaceRL <em>Benchmark · 3D Diagnostics</em></a>
    <div class="nav-links">
      <a class="nav-btn" href="../../index.html">← Project Home</a>
      <a class="nav-btn" href="https://github.com/PaoShou-China/aerospace-rl-benchmark" target="_blank" rel="noopener">GitHub ↗</a>
    </div>
  </nav>
  <header>
    <div>
      <h1>10-Environment 3D &amp; GNC Diagnostics Gallery</h1>
      <p>Task-tailored 3D flight paths, orbital transfers, and attitude spheres paired with actuator saturation monitors, control smoothness (||Δu||₂), and interactive Plotly Mission-Control dashboards.</p>
    </div>
    <span class="pill-ok">● {n_ok}/{len(summaries)} BASELINES VERIFIED</span>
  </header>
  <main class="grid">
    {''.join(cards)}
  </main>
</body>
</html>"""
    idx_path = results_root / "diagnostics_index.html"
    idx_path.write_text(html, encoding="utf-8")
    return idx_path


# ---------------------------------------------------------------------------
# CLI Entry
# ---------------------------------------------------------------------------

def run_single_task(task: str, args) -> dict:
    out_dir = args.out if (args.out and len(args.vehicles) == 1 and not args.all) else (_ROOT / "results" / task)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = (args.checkpoint.parent / "config.json") if args.checkpoint else (out_dir / "config.json")

    trajs = []
    if args.checkpoint is not None:
        env, cfg = _build_env(task, args.backend, args.seed, cfg_path, args.domain_randomize)
        trajs.append(_run_checkpoint(task, env, cfg, args.checkpoint, args.max_steps))
        env.close()
        if args.compare:
            env_b, _ = _build_env(task, args.backend, args.seed, cfg_path, args.domain_randomize)
            trajs.append(_run_baseline(task, env_b, args.baseline, args.max_steps))
            env_b.close()
    else:
        env, _ = _build_env(task, args.backend, args.seed, cfg_path, args.domain_randomize)
        trajs.append(_run_baseline(task, env, args.baseline, args.max_steps))
        env.close()

    npz_path = out_dir / "traj.npz"
    save_dict = {
        "t": trajs[0]["t"],
        "obs": trajs[0]["obs"],
        "action": trajs[0]["action"],
        "reward": trajs[0]["reward"],
        "outcome": trajs[0]["outcome"],
        "label": trajs[0]["label"],
    }
    for k, v in trajs[0]["state"].items():
        save_dict[f"state_{k}"] = v
    np.savez(npz_path, **save_dict)

    png_path = plot_matplotlib(task, args.seed, trajs, out_dir, save_pdf=args.pdf)
    html_path = plot_plotly_html(task, args.seed, trajs, out_dir)

    m = _compute_metrics(trajs[0])
    gnc = _compute_gnc_series(trajs[0])
    print(f"[OK] {task:11s} | {trajs[0]['label']:24s} | {m['outcome']:7s} | steps={m['steps']:4d} | R={m['total_return']:8.2f} | {gnc['kpi_extra']}")
    print(f"     Plot: {png_path}")
    print(f"     HTML: {html_path}")

    summary = {
        "task": task,
        "title": TASK_META[task]["title"],
        "category": TASK_META[task]["category"],
        "label": trajs[0]["label"],
        "kpi_extra": gnc["kpi_extra"],
        **m,
    }
    (out_dir / "diag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def rebuild_gallery(results_root: Path) -> Path | None:
    summaries = []
    for task in ENVS.keys():
        sp = results_root / task / "diag_summary.json"
        if sp.exists():
            summaries.append(json.loads(sp.read_text(encoding="utf-8")))
    if not summaries:
        return None
    return write_gallery_index(results_root, summaries)


def main():
    parser = argparse.ArgumentParser(description="Tailored 3D + GNC diagnostic plots & HTML dashboards for all 10 tasks")
    parser.add_argument("vehicles", nargs="*", choices=list(ENVS), help="one or more task names")
    parser.add_argument("--all", action="store_true", help="run all 10 environments and build gallery index")
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--baseline", default=None, help="classical baseline variant name")
    parser.add_argument("--checkpoint", type=Path, default=None, help="path to trained RL checkpoint.pt")
    parser.add_argument("--compare", action="store_true", help="compare RL checkpoint against classical baseline")
    parser.add_argument("--domain-randomize", choices=["off", "on", "default"], default="off")
    parser.add_argument("--out", type=Path, default=None, help="output directory (single-task mode)")
    parser.add_argument("--pdf", action="store_true", help="also save vector PDF (diagnostics.pdf)")
    args = parser.parse_args()

    tasks = list(ENVS.keys()) if args.all else args.vehicles
    if not tasks:
        parser.error("specify one or more task names, or pass --all")
    if args.baseline is not None and len(tasks) == 1:
        if args.baseline not in BASELINE_VARIANTS.get(tasks[0], {}):
            parser.error(f"unknown baseline {args.baseline!r} for {tasks[0]}")

    for task in tasks:
        run_single_task(task, args)

    idx_path = rebuild_gallery(_ROOT / "results")
    if idx_path is not None:
        print(f"\n[GALLERY] {idx_path}")


if __name__ == "__main__":
    main()
