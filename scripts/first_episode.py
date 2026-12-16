"""Complete first-episode accounting for auto-reset vector environments."""

import math

import torch


def lower_tail(values, fraction=0.05):
    """Average the lowest fraction of empirical returns, splitting the boundary atom."""
    if not 0 < fraction <= 1:
        raise ValueError("Invalid tail mass")
    if not values:
        return None
    ordered = sorted(values)
    if fraction == 1:
        return sum(values) / len(values)
    mass = fraction * len(values)
    n = math.floor(mass)
    return (sum(ordered[:n]) + (mass - n) * ordered[n]) / mass



def task_means(report):
    """Contact-only sums have one contribution per touched episode."""
    counts = report["metric_counts"]
    means = {}
    for name, total in counts.items():
        denominator = report["episodes_finished"]
        if name in {"touch_speed", "touch_ang_vel", "touch_tilt", "touch_xy_error_m"}:
            denominator = counts["pad_touch_rate"]
        means[name] = total / denominator if denominator else None
    return means


class FirstEpisodes:
    def __init__(self, env):
        self.seen = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.previous_command = None
        self.lengths = torch.zeros_like(env.completed_episodes)
        self.ep0 = env.completed_episodes.clone()
        self.ok0 = env.completed_successes.clone()
        self.ret0 = env.completed_returns.clone()
        self.metric0 = {k: v.clone() for k, v in getattr(env, "completed_metrics", {}).items()}
        self.success = torch.zeros_like(self.ret0)
        self.returns = torch.zeros_like(self.ret0)
        self.episodes_completed = torch.zeros_like(self.ep0)
        # per-replica metrics must be per-env tensors; scalar entries are
        # global counters (quadx/fixedwing), tracked as run-wide deltas
        self.metrics = {
            k: torch.zeros_like(v) for k, v in self.metric0.items() if v.shape == self.ret0.shape
        }
        self.global_metrics = {
            k: torch.zeros_like(v) for k, v in self.metric0.items() if v.shape != self.ret0.shape
        }

    def update(self, env, command=None):
        """Refresh the per-replica first-episode stats (device ops only).

        Deliberately returns nothing: ``bool(self.seen.all())`` is a host
        synchronisation that stalls the GPU queue on every step.  Call
        ``finished()`` at a coarse cadence instead.
        """
        active = ~self.seen
        if command is not None:
            u = command.detach().float().clamp(-1, 1)
            if self.previous_command is None:
                self.previous_command = u.clone()
                self.effort = torch.zeros_like(self.returns)
                self.changes = torch.zeros_like(self.returns)
                self.saturated = torch.zeros_like(self.returns)
                self.invalid = torch.zeros_like(self.seen)
            self.invalid |= active & ~torch.isfinite(command).all(dim=-1)
            self.effort += torch.where(active, u.square().mean(-1), 0.)
            self.changes += torch.where(active, (u - self.previous_command).square().mean(-1), 0.)
            self.saturated += torch.where(active, (u.abs() >= 1.).float().mean(-1), 0.)
            self.previous_command.copy_(u)
        self.lengths += active.long()
        new = ~self.seen & (env.completed_episodes > self.ep0)
        self.success.copy_(torch.where(new, env.completed_successes - self.ok0, self.success))
        self.returns.copy_(torch.where(new, env.completed_returns - self.ret0, self.returns))
        for k, value in self.metrics.items():
            value.copy_(torch.where(new, env.completed_metrics[k] - self.metric0[k], value))
        for k, value in self.global_metrics.items():
            value.copy_(env.completed_metrics[k] - self.metric0[k])
        self.seen |= new
        self.episodes_completed = env.completed_episodes - self.ep0

    def finished(self):
        """True once every replica has completed a full episode (one host sync)."""
        return bool(self.seen.all())

    def report(self):
        seen = self.seen.cpu().tolist()
        # Two bulk device->host copies instead of two scalar reads per replica
        # (1024 envs used to mean 2048 ``.item()`` synchronisations).
        success_flags = self.success.to(torch.float32).cpu().tolist()
        returns = self.returns.cpu().tolist()
        n = sum(seen)
        metrics = {k: v.cpu().tolist() for k, v in self.metrics.items()}
        if self.previous_command is not None:
            if self.invalid.any():
                raise ValueError("Non-finite command in the first cohort")
            metrics.update(
                command_mean_square=(self.effort / self.lengths.clamp_min(1)).cpu().tolist(),
                command_delta_mean_square=(self.changes / (self.lengths - 1).clamp_min(1)).cpu().tolist(),
                command_saturation_fraction=(self.saturated / self.lengths.clamp_min(1)).cpu().tolist(),
            )
        lengths = self.lengths.cpu().tolist()
        # Keep paired measurements. Zero-filled no-contact slots are missing data.
        conditional = {"touch_speed", "touch_ang_vel", "touch_tilt", "touch_xy_error_m"}
        if any(done and (flag not in (0., 1.) or not math.isfinite(ret))
               for done, flag, ret in zip(seen, success_flags, returns)):
            raise ValueError("Invalid first-episode return or success flag")
        tails = {}
        for name, series in metrics.items():
            values = [x for i, x in enumerate(series) if seen[i] and
                      (name not in conditional or metrics["pad_touch_rate"][i])]
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Nonfinite metric {name}")
            tails[name] = dict(n=len(values), lower_mean_05=lower_tail(values),
                               upper_mean_05=-lower_tail([-x for x in values]) if values else None)
        rows = [
            dict(
                replica=i,
                complete=seen[i],
                success=bool(success_flags[i]),
                episode_return=returns[i],
                policy_steps=lengths[i],
                metrics={k: v[i] for k, v in metrics.items() if seen[i] and
                         (k not in conditional or metrics["pad_touch_rate"][i])},
            )
            for i in range(len(seen))
        ]
        return dict(
            protocol="first_episode_per_replica",
            complete=all(seen),
            episodes_finished=n,
            episodes_expected=len(seen),
            successes=int(sum(success_flags)),
            success_rate=sum(success_flags) / n if n else None,
            return_lower_cvar_05=lower_tail([r for r, done in zip(returns, seen) if done]),
            mean_episode_return=(sum(returns) / n) if n else None,
            metric_tails=tails,
            metric_counts={k: sum(x for x, done in zip(v, seen) if done) for k, v in metrics.items()},
            global_metric_counts={k: float(v.cpu()) for k, v in self.global_metrics.items()},
            episodes_completed_total=int(self.episodes_completed.sum().item()),
            episodes=rows,
        )
