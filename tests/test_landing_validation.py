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
        return {"policy": torch.zeros(2, 30)}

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
        self.assertAlmostEqual(report["fuel_remaining_frac"]["mean"], 0.03)
        self.assertEqual(report["guidance"]["ignition_toggles_total"], 3)

    def test_incomplete_cohort_rejected(self):
        env = Batch()
        env.max_steps = 1
        with self.assertRaisesRegex(RuntimeError, "Incomplete landing"):
            collect(env, Controller(), "test", None)
