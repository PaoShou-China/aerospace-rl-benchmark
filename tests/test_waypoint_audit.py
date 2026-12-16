"""CPU-only tests, no dependency on Genesis or TensorDict."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

spec = importlib.util.spec_from_file_location(
    "waypoint_audit", Path(__file__).resolve().parents[1] / "environments/common/waypoint_audit.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Draws:
    def __init__(self):
        self.generator = torch.Generator().manual_seed(33)

    def uniform(self, n, mask):
        return torch.rand(len(mask), n, generator=self.generator)


class WaypointAudit(unittest.TestCase):
    def test_legacy_draw_order(self):
        mask = torch.ones(100, dtype=torch.bool)
        expected = Draws()
        t = expected.uniform(4, mask) * 2 * math.pi
        p = expected.uniform(4, mask) * 2 * math.pi
        r = 20 + expected.uniform(4, mask) * 45
        points = torch.stack((r*p.sin()*t.cos(), r*p.sin()*t.sin(),
                              (r*p.cos()).abs().clamp_min(20)), -1)
        self.assertTrue(torch.equal(points, audit.sample_courses(Draws(), mask, 20, 65, 20, 10, "legacy")))

    def test_separation(self):
        for geometry in [(1.5, 4.8, .4, .2), (20, 65, 20, 10), (40, 75, 25, 15)]:
            mask = torch.ones(128, dtype=torch.bool)
            points = audit.sample_courses(Draws(), mask, *geometry, "separated")
            self.assertTrue((points.diff(dim=1).norm(dim=-1) >= 2 * geometry[-1]).all())
            self.assertTrue((points[:, :, 2] >= geometry[2]).all())
        with self.assertRaises(RuntimeError):
            audit.sample_courses(Draws(), mask, 1, 2, 1, 10, "separated")

    def test_failure_first(self):
        hit = audit.capture_event(torch.tensor([0., 0., 0., 1.]), 1.,
                                  torch.tensor([True, False, False, False]),
                                  torch.tensor([False, True, False, False]))
        self.assertEqual(hit.tolist(), [False, False, True, False])

    def test_per_replica_metrics(self):
        env = SimpleNamespace(targets=torch.zeros(2, 4, 3), returns=torch.zeros(2),
                              completed_metrics={}, plant=SimpleNamespace(control_hz=10),
                              action=torch.ones(2, 8))
        metric = audit.TraversalMetrics(env, 1, hybrid=True)
        active = torch.tensor([True, False])
        pos = torch.tensor([[3., 4., 0.], [5., 0., 0.]])
        metric.reset(active, torch.zeros_like(pos))
        metric.record(env, active, pos, pos, pos * 5)
        metric.finish(env, active)
        self.assertEqual(env.completed_metrics['flight_distance_m'].tolist(), [5., 0.])
        self.assertEqual(env.completed_metrics['forward_12mps_fraction'].tolist(), [1., 0.])
        metric.reset(active, pos)
        self.assertEqual(metric.path.tolist(), [0., 0.])
