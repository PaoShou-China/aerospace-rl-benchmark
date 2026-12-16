"""CPU-only tests with no Genesis simulation."""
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
                              completed_metrics={}, plant=SimpleNamespace(control_hz=10, wind=None),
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

    def test_preset_and_default_isolation(self):
        default = audit.WaypointParameters(20., 65., 20., 10., 30, 120)
        self.assertIs(audit.resolve_course("fixedwing", "benchmark", "separated", default), default)
        self.assertEqual(audit.resolve_course("fixedwing", "pyflyt_v3", "legacy", default),
                         (1., 90., .5, 2., 30, 120))
        self.assertEqual(audit.resolve_course("quadx", "pyflyt_v3", "legacy", default),
                         (1., 4.5, .1, .2, 30, 10))
        for vehicle, mode in [("quadplane", "legacy"), ("quadx", "separated")]:
            with self.assertRaises(ValueError):
                audit.resolve_course(vehicle, "pyflyt_v3", mode, default)

    def test_wind_relative_speed_and_course_geometry(self):
        v = torch.tensor([[12., 0., 0.], [12., 0., 0.]])
        wind = torch.tensor([[2., 0., 0.], [-2., 0., 0.]])
        self.assertEqual(audit.airspeed(v, wind).tolist(), [10., 14.])
        course = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., 2., 0.]]])
        self.assertAlmostEqual(audit.course_turn_deg(course).item(), 90.)
        course[:, 3] = course[:, 1]
        self.assertAlmostEqual(audit.course_turn_deg(course).item(), 180.)

    def test_camera_geometry(self):
        from environments.multirotor.track_env import QuadXTrackEnv, _occluded
        starts = torch.tensor([[4.5, 3., 6.], [4.5, 3., 8.], [0., 0., 4.]])
        ends = torch.tensor([[4.5, 3., 0.], [4.5, 3., 6.], [0., 0., 0.]])
        self.assertEqual(_occluded(starts, ends).tolist(), [True, False, False])
        positions = torch.tensor([[0., 0., 1.5], [0., 0., 12.], [0., 0., 12.1], [0., 0., 3.]])
        targets = torch.zeros_like(positions)
        targets[3, 0] = 2.
        stub = SimpleNamespace(
            plant=SimpleNamespace(state=lambda: (positions, None, None, None)),
            target_pos=targets, tan_fov=math.tan(math.pi / 6),
            sensor_rng=SimpleNamespace(normal=lambda mask, mean: torch.zeros(4)))
        visible, _, _, _, obs = QuadXTrackEnv._perception(stub, torch.ones(4, dtype=torch.bool))
        self.assertEqual(visible.tolist(), [True, True, False, False])
        self.assertTrue((obs[~visible] == 0).all())

    def test_constructor_presets_without_physics(self):
        from unittest.mock import patch
        from environments.multirotor.env import QuadXWaypointsEnv
        from environments.fixedwing.env import FixedwingWaypointsEnv

        plant = SimpleNamespace(control_hz=120, wind=None, device="cpu",
                                realistic=False, realism_version="test")
        for cls, modes in [
            (QuadXWaypointsEnv, [(40, 800, .2), (30, 300, .2)]),
            (FixedwingWaypointsEnv, [(30, 3600, 10.), (30, 3600, 2.)]),
        ]:
            with patch(cls.__module__ + ".TensorPlant", return_value=plant), patch.object(cls, "reset"):
                for preset, expected in zip(("benchmark", "pyflyt_v3"), modes):
                    env = cls(num_envs=2, domain_randomize=False, waypoint_preset=preset)
                    self.assertEqual((env.agent_hz, env.max_steps, env.traversal.capture), expected)
                    self.assertEqual(env.inner_steps * env.agent_hz, plant.control_hz)
                    self.assertEqual(env.cfg["waypoint_preset"], preset)
