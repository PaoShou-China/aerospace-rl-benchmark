"""Exercise the actual first-episode diagnostic with a synthetic auto-reset batch."""
from pathlib import Path
import runpy
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
collect = runpy.run_path(str(ROOT / "environments/rocket/rocket_pdg_test.py"))["_collect"]


class Batch:
    device = "cpu"
    num_envs = 2
    max_steps = 2

    def __init__(self):
        self.completed_episodes = torch.zeros(2, dtype=torch.long)
        self.completed_successes = torch.zeros_like(self.completed_episodes)
        self.completed_returns = torch.zeros(2)
        self.completed_metrics = {k: torch.zeros(2) for k in (
            "ever_stable_2s", "pad_touch_rate", "touch_speed", "touch_ang_vel",
            "touch_tilt", "touch_xy_error_m", "fatal_collision_rate",
            "out_of_bounds_rate", "timeout_without_stability",
        )}

    def get_observations(self):
        x = torch.zeros(2, 30)
        x[:, 25] = torch.tensor([.05, .07])
        return {"policy": x}

    def step(self, actions):
        second = self.completed_episodes[0].item() == 1
        done = torch.tensor([True, second])
        self.completed_episodes += done.long()
        # The first slot fails once and succeeds on a later, excluded repeat.
        self.completed_successes += int(second)
        self.completed_metrics["ever_stable_2s"] += int(second)
        self.completed_metrics["fatal_collision_rate"][0] += int(not second)
        self.completed_metrics["pad_touch_rate"] += done.float()
        terminal = self.get_observations()
        terminal["policy"][:, 25] = 0.02 if second else 0.04
        return self.get_observations(), None, done, ~done & False, {"terminal_observations": terminal}


class Controller:
    T_MAX = M_DRY = FUEL_FULL = G = 1.

    def __init__(self):
        self.diag = {k: torch.zeros(2) for k in (
            "steps", "coast", "floor", "ignitions", "sat_max", "infeasible",
        )}

    def actions(self, obs):
        self.diag["steps"] += 1
        self.diag["ignitions"] += 1

    def reset_idx(self, mask):
        pass


class LandingValidation(unittest.TestCase):
    def test_first_completion_and_terminal_snapshot(self):
        report = collect(Batch(), Controller(), "test", None)
        self.assertEqual(report["episodes_finished"], 2)
        self.assertEqual(report["episodes_completed_total"], 3)
        self.assertEqual(report["success_rate"], 0.5)
        self.assertEqual(report["fatal_collision_rate"], 0.5)
        self.assertAlmostEqual(report["fuel_used_kg"], .03)
        self.assertAlmostEqual(report["fuel_remaining_frac"]["mean"], 0.03)
        self.assertEqual(report["guidance"]["ignition_toggles_total"], 3)

    def test_incomplete_cohort_rejected(self):
        env = Batch()
        env.max_steps = 1
        with self.assertRaisesRegex(RuntimeError, "Incomplete landing"):
            collect(env, Controller(), "test", None)


def test_full_scale_only():
    import inspect
    import pytest
    from algorithms.provenance import require_landing_config
    from environments.rocket import RocketLandingEnv
    from environments.common.consistency import verify_f9_real_assets
    from environments.rocket import train_rocket
    from scripts.validation_profiles import apply_profile
    verify_f9_real_assets()
    sig = inspect.signature(RocketLandingEnv)
    assert sig.parameters["benchmark_version"].default == "v1"
    assert sig.parameters["aero"].default == "realistic"
    assert train_rocket.BENCHMARK_VERSION == "v1"
    good = dict(benchmark_version="v1", aero="realistic")
    require_landing_config({"env_kwargs": good})
    for bad in (dict(benchmark_version="v2"), dict(aero="legacy")):
        with pytest.raises(ValueError):
            RocketLandingEnv(**bad)
        with pytest.raises(ValueError):
            train_rocket.main(env_kwargs=bad)
        with pytest.raises(ValueError):
            require_landing_config({"env_kwargs": {**good, **bad}})
    with pytest.raises(ValueError):
        require_landing_config({})
    with pytest.raises(ValueError):
        apply_profile("rocket", {}, "E0")


def test_contact_means_are_conditional():
    from scripts.first_episode import task_means
    counts = {"pad_touch_rate": 1, "touch_speed": 4., "touch_xy_error_m": 8.}
    report = {"episodes_finished": 4, "metric_counts": counts}
    assert task_means(report) == {"pad_touch_rate": .25, "touch_speed": 4., "touch_xy_error_m": 8.}
    counts.update(pad_touch_rate=0, touch_speed=0, touch_xy_error_m=0)
    assert task_means(report)["touch_speed"] is None


class FullScaleMetricOracleTests(unittest.TestCase):
    """Offline SI checks. Compare sampled events against exact timestamp spans."""

    def test_stability_oracle_uses_duration_and_vector_norms(self):
        from fractions import Fraction
        from math import radians
        from environments.common.rocket_benchmark import LandingMetrics

        for hz in (40, 60):
            # Independent oracle uses the elapsed time since the first valid
            # observation. No engine step, training reward or streak length.
            meter = LandingMetrics(7, "cpu", hz)
            self.assertAlmostEqual(meter.velocity_limit, 0.1)
            self.assertAlmostEqual(meter.spin_limit, 0.02)
            self.assertAlmostEqual(meter.tilt_limit, radians(5))
            starts = [None] * 7
            attained = [False] * 7
            for index in range(4 * hz + 3):
                t = Fraction(index, hz)
                contact = torch.ones(7, dtype=torch.bool)
                failed = torch.zeros_like(contact)
                v = torch.zeros(7, 3, dtype=torch.float64)
                w = torch.zeros_like(v)
                tilt = torch.zeros(7, dtype=torch.float64)
                # Subthreshold individual components with excessive norm.
                v[1, :2] = 0.08
                w[2, :2] = 0.015
                tilt[3] = radians(5)
                # One missing sample interrupts an otherwise valid window.
                contact[4] = t != 2
                v[5, 2] = 0.1
                w[6, 1] = 0.02
                failed[0] = index == 4 * hz + 2
                valid = [not failed[0].item(), False, False, False, t != 2, False, False]
                stable_now = []
                for slot, good in enumerate(valid):
                    if not good:
                        starts[slot] = None
                    elif starts[slot] is None:
                        starts[slot] = t
                    stable_now.append(good and t - starts[slot] >= 2)
                    attained[slot] |= stable_now[-1]
                meter.update(contact, v, w, tilt, failed)
                values = meter.values(meter.ever_stable, failed)
                self.assertEqual(values["ever_stable_2s"].tolist(), attained)
                self.assertEqual(values["terminal_stable_2s"].tolist(), stable_now)
                self.assertEqual(values["terminal_single_point"].tolist(), valid)
                self.assertEqual(values["stable_then_failure"].tolist(), failed.tolist())
            meter.reset(torch.tensor([False, False, False, False, True, False, False]))
            self.assertEqual(meter.ever_stable.tolist(), [True] + [False] * 6)

    def test_contact_denominators_and_units(self):
        from math import degrees, radians
        from scripts.first_episode import task_means

        # Hand-calculated sums for two touched episodes in a five-episode cohort.
        counts = dict(pad_touch_rate=2, touch_speed=1.5, touch_ang_vel=0.06,
                      touch_tilt=radians(2) + radians(4), touch_xy_error_m=7,
                      ever_stable_2s=1, terminal_stable_2s=0, stable_then_failure=1)
        means = task_means({"episodes_finished": 5, "metric_counts": counts})
        self.assertAlmostEqual(means["pad_touch_rate"], 0.4)
        self.assertAlmostEqual(means["touch_speed"], 0.75)
        self.assertAlmostEqual(means["touch_ang_vel"], 0.03)
        self.assertAlmostEqual(degrees(means["touch_tilt"]), 3)
        self.assertAlmostEqual(means["touch_xy_error_m"], 3.5)
        self.assertAlmostEqual(means["ever_stable_2s"], 0.2)
        self.assertEqual(means["terminal_stable_2s"], 0)
        self.assertAlmostEqual(means["stable_then_failure"], 0.2)
