"""Single-source declarative specification for all 10 AerospaceRL benchmark tasks.

Centralizes dynamics metadata, default budgets, residual authority, and module
entry points so CLI tools, training runners, and paper-reproduction scripts
never drift out of sync.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    domain: str  # "atmospheric" | "spacecraft"
    control_rate: str
    horizon: int
    obs_dim: int
    act_dim: int
    default_gnc: str
    ppo_updates: int
    ppo_steps_per_env: int
    flashsac_transitions: int
    residual_rho: float
    train_module: str


TASK_SPECS: dict[str, TaskSpec] = {
    "quadx": TaskSpec(
        task_id="quadx",
        domain="atmospheric",
        control_rate="40 Hz",
        horizon=800,
        obs_dim=37,
        act_dim=4,
        default_gnc="SE(3) Geometric",
        ppo_updates=1000,
        ppo_steps_per_env=100,
        flashsac_transitions=4_500_000,
        residual_rho=0.05,
        train_module="environments.multirotor.train_quadx",
    ),
    "quadx_track": TaskSpec(
        task_id="quadx_track",
        domain="atmospheric",
        control_rate="40 Hz",
        horizon=1200,
        obs_dim=25,
        act_dim=4,
        default_gnc="CV-KF + SE(3)",
        ppo_updates=500,
        ppo_steps_per_env=100,
        flashsac_transitions=4_000_000,
        residual_rho=0.05,
        train_module="environments.multirotor.train_quadx_track",
    ),
    "fixedwing": TaskSpec(
        task_id="fixedwing",
        domain="atmospheric",
        control_rate="30 Hz",
        horizon=3600,
        obs_dim=39,
        act_dim=4,
        default_gnc="L1 + TECS",
        ppo_updates=1000,
        ppo_steps_per_env=64,
        flashsac_transitions=5_500_000,
        residual_rho=0.05,
        train_module="environments.fixedwing.train_fixedwing",
    ),
    "quadplane": TaskSpec(
        task_id="quadplane",
        domain="atmospheric",
        control_rate="40 Hz",
        horizon=1200,
        obs_dim=47,
        act_dim=8,
        default_gnc="SE(3) + Pusher",
        ppo_updates=500,
        ppo_steps_per_env=64,
        flashsac_transitions=4_500_000,
        residual_rho=0.05,
        train_module="environments.vtol.train_quadplane",
    ),
    "rocket": TaskSpec(
        task_id="rocket",
        domain="atmospheric",
        control_rate="40 Hz",
        horizon=2400,
        obs_dim=30,
        act_dim=7,
        default_gnc="ZEM/ZEV PDG",
        ppo_updates=2000,
        ppo_steps_per_env=100,
        flashsac_transitions=5_500_000,
        residual_rho=0.05,
        train_module="environments.rocket.train_rocket",
    ),
    "missile": TaskSpec(
        task_id="missile",
        domain="atmospheric",
        control_rate="60 Hz",
        horizon=900,
        obs_dim=34,
        act_dim=3,
        default_gnc="APN (N=15)",
        ppo_updates=1500,
        ppo_steps_per_env=64,
        flashsac_transitions=6_000_000,
        residual_rho=0.05,
        train_module="environments.missile.train_missile",
    ),
    "satellite": TaskSpec(
        task_id="satellite",
        domain="spacecraft",
        control_rate="40 Hz",
        horizon=1200,
        obs_dim=27,
        act_dim=4,
        default_gnc="Quat-PD CMG",
        ppo_updates=500,
        ppo_steps_per_env=150,
        flashsac_transitions=2_500_000,
        residual_rho=0.05,
        train_module="environments.satellite.attitude_control.train_satellite",
    ),
    "transfer": TaskSpec(
        task_id="transfer",
        domain="spacecraft",
        control_rate="300 s/step",
        horizon=166,
        obs_dim=8,
        act_dim=3,
        default_gnc="Gauss Greedy",
        ppo_updates=500,
        ppo_steps_per_env=32,
        flashsac_transitions=3_000_000,
        residual_rho=0.05,
        train_module="environments.satellite.orbit_transfer.train_transfer",
    ),
    "docking": TaskSpec(
        task_id="docking",
        domain="spacecraft",
        control_rate="1 s/step",
        horizon=500,
        obs_dim=6,
        act_dim=3,
        default_gnc="CWH-LQR",
        ppo_updates=1500,
        ppo_steps_per_env=32,
        flashsac_transitions=2_500_000,
        residual_rho=0.05,
        train_module="environments.satellite.rendezvous_docking.train_docking",
    ),
    "rendezvous": TaskSpec(
        task_id="rendezvous",
        domain="spacecraft",
        control_rate="1 s/step",
        horizon=1000,
        obs_dim=6,
        act_dim=3,
        default_gnc="2-Imp. CWH",
        ppo_updates=2000,
        ppo_steps_per_env=250,
        flashsac_transitions=5_500_000,
        residual_rho=0.05,
        train_module="environments.satellite.rendezvous_docking.train_rendezvous",
    ),
}


def get_task_spec(task_id: str) -> TaskSpec:
    """Return the declarative :class:`TaskSpec` for ``task_id``."""
    if task_id not in TASK_SPECS:
        raise KeyError(f"unknown task {task_id!r}; known: {sorted(TASK_SPECS)}")
    return TASK_SPECS[task_id]
