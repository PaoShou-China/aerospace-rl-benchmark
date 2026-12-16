"""Geometry and per-replica physical diagnostics for four-point traversal tasks."""
import math

import torch


def sample_courses(rng, mask, low, high, floor, capture, mode):
    """Sample independent polar courses, optionally conditioning on adjacent separation.

    The legacy path consumes exactly three groups of four variates. A fixed
    candidate batch keeps separated draws independent of other replicas.
    """
    if mode not in ("legacy", "separated") or not (0 < low < high and 0 < floor <= high and capture > 0):
        raise ValueError("invalid waypoint geometry or sampling mode")
    n = 1 if mode == "legacy" else 32
    theta = rng.uniform(4 * n, mask) * 2 * math.pi
    phi = rng.uniform(4 * n, mask) * 2 * math.pi
    r = low + rng.uniform(4 * n, mask) * (high - low)
    points = torch.stack((r * torch.sin(phi) * torch.cos(theta),
                          r * torch.sin(phi) * torch.sin(theta),
                          (r * torch.cos(phi)).abs().clamp_min(floor)), -1)
    if mode == "legacy":
        return points
    courses = points.reshape(mask.numel(), n, 4, 3)
    valid = (courses.diff(dim=2).norm(dim=-1) >= 2 * capture).all(dim=2)
    torch._assert_async((~mask | valid.any(dim=1)).all(), "no separated course found")
    first = valid.int().argmax(dim=1)
    return courses[torch.arange(mask.numel(), device=mask.device), first]


def capture_event(distance, radius, collision, bounds):
    """A simultaneous violation must never increment the waypoint counter."""
    return (distance < radius) & ~(collision | bounds)


class TraversalMetrics:
    def __init__(self, env, capture, hybrid=False):
        self.capture = capture
        self.prev = torch.zeros_like(env.targets[:, 0])
        self.seconds = torch.zeros_like(env.returns)
        self.path = torch.zeros_like(env.returns)
        self.speed = torch.zeros_like(env.returns)
        self.hybrid = hybrid
        names = ["episode_seconds", "flight_distance_m", "terminal_speed_mps",
                 "minimum_leg_m", "inter_waypoint_distance_m", "adjacent_overlap"]
        if hybrid:
            self.fast = torch.zeros_like(env.returns)
            self.pusher = torch.zeros_like(env.returns)
            names.extend(["forward_12mps_fraction", "pusher_command_mean"])
        env.completed_metrics.update({k: torch.zeros_like(env.returns) for k in names})

    def reset(self, mask, pos):
        self.prev.copy_(torch.where(mask[:, None], pos, self.prev))
        self.seconds.masked_fill_(mask, 0)
        self.path.masked_fill_(mask, 0)
        if self.hybrid:
            self.fast.masked_fill_(mask, 0)
            self.pusher.masked_fill_(mask, 0)

    def record(self, env, active, pos, velocity, body_velocity):
        dt = 1.0 / env.plant.control_hz
        self.path.add_(torch.where(active, (pos - self.prev).norm(dim=-1), 0.0))
        self.prev.copy_(torch.where(active[:, None], pos, self.prev))
        self.seconds.add_(active * dt)
        if self.hybrid:
            self.fast.add_((active & (body_velocity[:, 0] >= 12.0)) * dt)
            self.pusher.add_(torch.where(active, env.action[:, 7] * dt, 0.0))
        # Retain the last active measurement across inactive control ticks.
        self.speed.copy_(torch.where(active, velocity.norm(dim=-1), self.speed))

    def finish(self, env, done):
        legs = env.targets.diff(dim=1).norm(dim=-1)
        shortest = legs.amin(dim=1)
        values = dict(episode_seconds=self.seconds, flight_distance_m=self.path,
                      terminal_speed_mps=self.speed, minimum_leg_m=shortest,
                      inter_waypoint_distance_m=legs.sum(1),
                      adjacent_overlap=(shortest < 2 * self.capture))
        if self.hybrid:
            duration = self.seconds.clamp_min(1e-8)
            values.update(forward_12mps_fraction=self.fast / duration,
                          pusher_command_mean=self.pusher / duration)
        for key, value in values.items():
            env.completed_metrics[key].add_(torch.where(done, value, 0.0))
