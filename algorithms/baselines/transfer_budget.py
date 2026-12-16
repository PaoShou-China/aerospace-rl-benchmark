"""Shared, observation-only propellant accounting for civil transfer-v2 arms."""
import math

import torch


class TransferBudget:
    def __init__(self, controller, env, legacy):
        self.obs_scale = env.obs_scale.float() if env.obs_scale is not None else None
        self.enabled = not legacy
        self.initial_mass = torch.zeros(env.num_envs, device=env.device, dtype=torch.float64)
        if legacy:
            return
        self.limit = env.criteria.max_propellant_kg
        self.drain = controller.dt * controller.f_max / (controller.isp * controller.g0)
        # Allow one discrete burn of headroom at the threshold. For a
        # tangential impulse at apogee, drp/dv = 4 a² (1-e) / h (Gauss).
        a, e = env.sma0, env.ecc0
        h = math.sqrt(controller.mu * a * (1-e*e))
        dv = controller.f_max * controller.dt / controller._design_scalar("mass0")
        self.margin = 4*a*a*(1-e)/h * dv
        self.raise_m = env.criteria.min_perigee_raise_m + self.margin
        self.target_m = env.rp_ref + self.raise_m

    def physical_observation(self, observation):
        """Undo only the public observation transform of the literature profile."""
        return observation if self.obs_scale is None else observation * self.obs_scale

    def cap(self, observation, command):
        if not self.enabled:
            return command
        mass = observation[:, 7].double()
        fresh = (observation[:, 0] == 0) | (self.initial_mass == 0)
        self.initial_mass.copy_(torch.where(fresh, mass, self.initial_mass))
        # Allow for FP32 rounding at both ends of the observed mass change.
        # Under DR this is a nominal forecast, never an oracle for actual Isp.
        reserve = self.initial_mass * torch.finfo(torch.float32).eps
        remaining = (self.limit - reserve - (self.initial_mass - mass)).clamp_min(0)
        required = command.double().abs().sum(-1) * self.drain
        scale = (remaining / required.clamp_min(1e-30)).clamp_max(1)
        return command * scale[:, None].to(command.dtype)

    def reset_idx(self, mask):
        self.initial_mass.masked_fill_(mask, 0.)

    def config(self):
        if not self.enabled:
            return {"profile": "historical"}
        return {"profile": "transfer-v2" if self.obs_scale is None else "transfer-casas-2022-train", "max_propellant_kg": self.limit,
                "reference_margin_m": self.margin}
