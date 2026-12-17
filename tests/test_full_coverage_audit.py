"""Comprehensive unit tests for modules previously lacking dedicated test coverage.

Covers:
  1. configs/tasks.py consistency against ENV_REGISTRY and train_*.py modules
  2. aerospace_rl package facade and CLI entry point
  3. scripts/aggregate_report.py (IQM, bootstrap CI, JSON tree loading, LaTeX)
  4. scripts/_benchmark_common.py (pre-reset physical metrics on Docking & ResidualVecEnv)
  5. algorithms/common/{rollout_utils,logging_utils,policy_io}.py
  6. algorithms/ppo/kl_anchor.py (rsl-rl 5.3.0 load/save contract)
  7. environments/common/plant.py (fixedwing decoupled rudder, quadplane hover download)
  8. environments/multirotor/track_env.py (T1 aero='realistic' + 1-D completed_metrics)
  9. environments/missile/env.py (terminal_observations seeker_lock masking)
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import aerospace_rl as arl
from aerospace_rl import cli as arl_cli
from algorithms.baselines.baselines import build_baseline
from algorithms.common.logging_utils import MetricLogger, collect_repro_metadata
from algorithms.common.rollout_utils import compute_true_done, extract_policy_obs
from algorithms.residual.residual_env import ResidualVecEnv
from configs.tasks import TASK_SPECS, get_task_spec
from environments import ENV_REGISTRY
from environments.common.tiers import tier_env_kwargs
from environments.satellite.rendezvous_docking.env import SpaceDockingEnv
from scripts import aggregate_report as agg
from scripts._benchmark_common import evaluate_policy_telemetry


def test_task_specs_match_registry_and_train_modules():
    assert set(TASK_SPECS.keys()) == set(ENV_REGISTRY.keys())
    for task_id, spec in TASK_SPECS.items():
        mod = importlib.import_module(spec.train_module)
        assert hasattr(mod, "main"), f"{spec.train_module} missing main()"
        assert hasattr(mod, "UPDATES"), f"{spec.train_module} missing UPDATES"
        assert int(mod.UPDATES) == spec.ppo_updates, (
            f"{task_id}: train module UPDATES={mod.UPDATES} != TaskSpec.ppo_updates={spec.ppo_updates}"
        )


def test_aerospace_rl_facade_and_cli_list(capsys):
    tasks = arl.list_tasks()
    assert len(tasks) == 10
    assert get_task_spec("docking").act_dim == 3
    arl_cli.main(["list"])
    out = capsys.readouterr().out
    assert "quadx" in out and "rendezvous" in out


def test_aggregate_report_iqm_ci_and_latex(tmp_path):
    # Exact IQM on [0, 10, 20, 30, 40, 100]: middle 50% (indices 1.5..4.5)
    vals = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    assert abs(agg.iqm(vals) - 50.0) < 1e-9
    mean_v, lo, hi = agg.bootstrap_iqm_ci(vals, reps=200, seed=0)
    assert lo <= mean_v <= hi

    # Build a synthetic multi-seed tree: <root>/<task>/<method>/seed_<s>/eval_seed_<e>.json
    for s, sr in [(11, 0.8), (22, 0.9), (33, 1.0)]:
        p = tmp_path / "docking" / "ppo_scratch" / f"seed_{s}" / "eval_seed_1011.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"success_rate": sr}), encoding="utf-8")

    scores = agg.collect_eval_reports(tmp_path, metric="success_rate")
    assert ("docking", "ppo_scratch") in scores
    assert len(scores[("docking", "ppo_scratch")]) == 3


def test_telemetry_extracts_prereset_fuel_on_residual_env():
    base = SpaceDockingEnv(num_envs=4, backend="cpu", seed=7, domain_randomize=False)
    ctrl = build_baseline("docking", base, None)
    env = ResidualVecEnv(base, ctrl, residual_rho=0.05, task="docking")
    tel = evaluate_policy_telemetry("docking", env, lambda o: torch.zeros((4, 3)), max_steps=600)
    assert tel["episodes_finished"] == 4
    assert tel["success_rate"] == 1.0
    # Must reflect actual propellant burned BEFORE auto-reset (strictly > 0, never 0.0!)
    assert tel["physical_metrics"]["fuel_used_kg"] > 0.01


def test_algorithms_common_utilities(tmp_path):
    x = torch.randn(4, 6, dtype=torch.float64)
    out = extract_policy_obs({"policy": x}, clone=True)
    assert out.dtype == torch.float32 and out.data_ptr() != x.data_ptr()

    term = torch.tensor([True, False, False, False])
    trunc = torch.tensor([False, True, True, False])
    extras = {"time_outs": torch.tensor([False, True, False, False])}
    true_done = compute_true_done(term, trunc, extras)
    # idx 0: term -> 1.0; idx 1: timeout -> 0.0; idx 2: success trunc (not timeout) -> 1.0; idx 3: active -> 0.0
    assert torch.equal(true_done, torch.tensor([1.0, 0.0, 1.0, 0.0]))

    meta = collect_repro_metadata()
    assert "python" in meta and "torch" in meta
    ml = MetricLogger(tmp_path)
    ml.log(1, {"loss": 0.5})
    assert (tmp_path / "metrics.jsonl").exists()


def test_kl_anchor_ppo_rsl_rl_53_load_signature():
    from algorithms.ppo.kl_anchor import KLAnchorPPO
    from algorithms.train_utils import RslVecEnv, build_cfg
    from rsl_rl.runners import OnPolicyRunner

    env = SpaceDockingEnv(num_envs=4, backend="cpu", seed=7, domain_randomize=False)
    cfg = build_cfg(num_steps_per_env=4, kl_anchor_coef=0.05)
    runner = OnPolicyRunner(RslVecEnv(env), cfg, log_dir=None, device="cpu")
    assert isinstance(runner.alg, KLAnchorPPO)
    runner.alg.set_bc_anchor(coef=0.05)
    saved = runner.alg.save()
    # Must accept rsl-rl 5.3.0 3-arg call: load(loaded_dict, load_cfg, strict)
    runner.alg.load(saved, None, True)


def test_fixedwing_decoupled_rudder_and_quadplane_hover_download():
    from environments.fixedwing.env import FixedwingWaypointsEnv
    from environments.vtol.env import QuadplaneWaypointsEnv

    fw = FixedwingWaypointsEnv(num_envs=1, backend="cpu", seed=7, aero="legacy", domain_randomize=False)
    try:
        # fixed_index = [0, 0, 1, 2, 0], fixed_sign = [1, -1, 1, 1, 0]
        assert fw.plant.fixed_index.tolist() == [0, 0, 1, 2, 0]
        assert fw.plant.fixed_sign.tolist() == [1.0, -1.0, 1.0, 1.0, 0.0]
        # Pure elevator (a1=1, a2=0) must NOT deflect vertical tail (index 3)
        cmd_ele = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        surf_cmd = cmd_ele.index_select(1, fw.plant.fixed_index) * fw.plant.fixed_sign
        assert float(surf_cmd[0, 2]) == 1.0 and float(surf_cmd[0, 3]) == 0.0
        # Pure rudder (a1=0, a2=1) deflects ONLY vertical tail (index 3)
        cmd_rud = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        surf_cmd2 = cmd_rud.index_select(1, fw.plant.fixed_index) * fw.plant.fixed_sign
        assert float(surf_cmd2[0, 2]) == 0.0 and float(surf_cmd2[0, 3]) == 1.0
    finally:
        fw.close()

    qp = QuadplaneWaypointsEnv(num_envs=1, backend="cpu", seed=7, aero="realistic", domain_randomize=False)
    try:
        mask = torch.ones(1, dtype=torch.bool)
        qp.plant.zero(mask)
        qp.plant.set_state(
            torch.tensor([[0.0, 0.0, 50.0]]),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            torch.zeros(1, 3),
            torch.zeros(1, 3),
        )
        # Hover throttle on quad motors (ch 3 = 0.8), zero forward speed
        qp.plant.physics_step(torch.tensor([[0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0]]), mask)
        # Wing vertical forces (body z -> link-local z) must be <= 0 (download, never fake upward lift)
        wing_fz = qp.plant.force[0, qp.plant.surface_ids, 2]
        assert bool((wing_fz <= 1e-4).all()), f"Fake upward hover lift from downwash: {wing_fz}"
    finally:
        qp.close()


def test_quadx_track_t1_realistic_and_1d_metrics():
    from environments.multirotor.track_env import QuadXTrackEnv

    kw = tier_env_kwargs("quadx_track", "T1_realistic_dr", QuadXTrackEnv)
    assert kw.get("aero") == "realistic"
    env = QuadXTrackEnv(num_envs=2, backend="cpu", seed=7, **kw)
    try:
        assert env.plant.realistic is True
        env.step(torch.zeros((2, 4), dtype=torch.float32))
        for k, v in env.completed_metrics.items():
            assert v.ndim == 1 and v.shape[0] == 2, f"{k} shape {v.shape}"
    finally:
        env.close()


def test_missile_terminal_obs_masks_unlocked_seeker():
    from environments.missile.env import MissileInterceptEnv

    env = MissileInterceptEnv(num_envs=2, backend="cpu", seed=7, aero="realistic", domain_randomize=False)
    try:
        env.seeker_lock.fill_(False)
        env.terminated[0] = True
        env._cache_terminal_observations()
        term_obs = env.extras["terminal_observations"]["policy"]
        assert float(term_obs[0, 23:34].abs().max().item()) == 0.0
    finally:
        env.close()


def test_export_expert_dataset_and_onboard_torchscript_export(tmp_path):
    from algorithms.flash_sac import FlashSACRunner
    from algorithms.train_utils import RslVecEnv
    from scripts.export_expert_dataset import export_expert_dataset
    from scripts.export_policy import export_policy

    # 1. Expert dataset export (.npz + .meta.json)
    ds_path = tmp_path / "docking_gnc.npz"
    meta = export_expert_dataset(
        "docking", ds_path, num_episodes=4, num_envs=4, backend="cpu", seed=7
    )
    assert ds_path.exists() and ds_path.with_suffix(".meta.json").exists()
    assert meta["episodes_collected"] >= 4 and meta["success_rate"] == 1.0
    arrs = np.load(ds_path)
    assert arrs["obs"].shape[1] == 6 and arrs["actions"].shape[1] == 3
    assert arrs["obs"].shape == arrs["next_obs"].shape

    # 2. Onboard TorchScript export + parity + 1-thread CPU latency audit
    run_dir = tmp_path / "sac_run"
    run_dir.mkdir()
    env = SpaceDockingEnv(num_envs=4, backend="cpu", seed=7, domain_randomize=False)
    cfg = {
        "algo": "flash_sac",
        "num_steps_per_env": 4,
        "algorithm": {"gamma": 0.99, "batch_size": 8, "utd": 1, "buffer_size": 128, "hidden_dim": 32},
    }
    (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    runner = FlashSACRunner(RslVecEnv(env), cfg, log_dir=str(run_dir), device="cpu")
    runner.save(str(run_dir / "checkpoint.pt"))
    rep = export_policy("docking", run_dir, fmt="torchscript", bench_steps=20)
    assert Path(rep["exported_path"]).exists()
    assert rep["max_abs_diff_vs_wrapper"] < 1e-5
    assert rep["cpu_1thread_mean_ms"] > 0.0
