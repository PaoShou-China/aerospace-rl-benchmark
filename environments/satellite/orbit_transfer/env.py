"""Low-thrust perigee-raising orbital transfer RL environment in the
official Genesis RL environment format.

Task reference: ``PerigeeRaisingEnv`` from gym-satellite-trajectory
(github.com/zampanteymedio/gym-satellite-trajectory), the environment
published with Casas, Carro & Sanchez-Esguevillas, "Low-Thrust Orbital
Transfer using Dynamics-Agnostic Reinforcement Learning" (arXiv:2211.08272,
IEEE). A 100 kg medium-Earth-orbit satellite with three orthogonal thruster
pairs (10 mN per pair, Isp 4000 s) fires for 166 control steps of 5 minutes
(~5 revolutions) to raise the pericenter radius of an initial a=10000 km,
e=0.15, i=pi/3 orbit while keeping the apocenter radius and propellant use
low; the initial mean anomaly is re-sampled uniformly at every reset.

Dynamics: two-body point-mass gravity (WGS84 mu) + constant thrust over
each control step, fully tensorized on one device (no engine, no gym).
The reference integrates the same ODE with Orekit's adaptive Dormand-Prince
8(5,3); here it is integrated with fixed-step RK4 (10 s substeps), whose
per-revolution phase error stays far below the reward granularity.
The reference reward is sparse and terminal only,
R = 1e-4 * (-|dra| + drp + 2e5 * dm), radii in meters, mass in kg
(== +0.1/km pericenter raise, -0.1/km |apocenter drift|, -20/kg propellant,
the paper's Table I weights), granted once when the step limit is reached.
The engineering profile uses a success-aligned return (+1 or -1) and
bounded potential shaping. The casas_2022_train profile uses the paper's
initial apsides, normalized observations and sparse terminal objective.
Both run the tensor RK4 plant. See docs/transfer-validation.md for the
profile differences, thresholds and solver verification.
Defensive terminations (impact, escape, mass depletion) are unreachable
at the reference thrust but guard the metric against hyperparameter
changes. Masked (inactive) replicas are frozen and consume no random
numbers.
"""

import math
from dataclasses import asdict, dataclass
import torch
from environments.common.plant import TensorRandom
from environments.common.dynamics import COMPUTE_DTYPE
from algorithms.baselines.baselines import TransferGaussBaseline


from environments.common.residual import ResidualActionMixin
from environments.common.base_env import BaseEnv
from environments.common.domain_randomization import (
    apply_static_perturbation,
    apply_staged_domain_randomization,
    stage_domain_randomization,
    resolve_domain_randomize,
)


@dataclass(frozen=True)
class TransferCriteria:
    """SI thresholds for transfer-v2. See docs/transfer-validation.md."""

    min_perigee_raise_m: float = 10_000.0
    max_apogee_drift_m: float = 4_000.0
    max_propellant_kg: float = 0.012

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.min_perigee_raise_m < 1.0:
            raise ValueError("min_perigee_raise_m must be at least 1 m")

    def reached(self, gain, drift, spent):
        return ((gain >= self.min_perigee_raise_m)
                & (abs(drift) <= self.max_apogee_drift_m)
                & (spent >= 0) & (spent <= self.max_propellant_kg))


class LowThrustTransferEnv(BaseEnv, ResidualActionMixin):
    """Low-thrust perigee-raising orbital transfer RL environment.

    Task objective: raise the pericenter radius of an initial a=10000 km,
    e=0.15, i=pi/3 medium-Earth orbit with a 10 mN Hall thruster (f_max=0.01 N,
    Isp=4000 s) over 166 control steps of 5 minutes, while keeping apocenter
    drift and propellant use low. The agent observes the raw 8-dim state:
    elapsed time, world position (3), world velocity (3), and remaining mass
    (1). Actions are 3-D normalized thrust direction in [-1, 1]^3 (physical
    units after normalization by f_max). Dynamics are two-body point-mass
    gravity (WGS84 mu) integrated with fixed-step RK4 (10 s substeps per
    300 s control step). The 166-step limit is a true terminal. Domain randomization covers f_max (0.95, 1.05), Isp
    (0.97, 1.03), and mass0 (0.98, 1.02).
    """
    # conventional controller: Gauss planetary-equation tangential-thrust perigee
    # raising (baselines.py; greedy coast/burn decision on the policy obs)
    conventional_controller = TransferGaussBaseline
    PERTURBABLE_PARAMS = {"f_max": 1.0, "isp": 1.0, "mass0": 1.0}
    # Benchmark sensitivity ranges, separate from the paper training plant.
    DEFAULT_DOMAIN_RANDOMIZE = {
        "f_max": (0.95, 1.05),
        "isp": (0.97, 1.03),
        "mass0": (0.98, 1.02),
    }

    def __init__(self, num_envs=64, backend="cpu", seed=7, residual=False,
                 param_mismatch=None, domain_randomize=False, transfer_criteria=None,
                 transfer_profile="engineering"):
        """Initialize the LowThrustTransfer environment.

        Set two-body constants, Keplerian initial orbit, thrust/mass/ISP,
        RK4 substep timing, and allocate buffers (r, v, m, reward, potential,
        domain-randomization counters). Finalizes with a reset().
        """
        if num_envs < 1:
            raise ValueError("n must be positive")
        if backend not in ("cpu", "gpu"):
            raise ValueError(backend)
        if transfer_profile not in ("engineering", "casas_2022_train"):
            raise ValueError(f"Unknown transfer_profile: {transfer_profile!r}")
        self.literature = transfer_profile == "casas_2022_train"
        if self.literature and (param_mismatch or domain_randomize not in (False, {})):
            raise ValueError("casas_2022_train requires nominal, unperturbed dynamics")
        self.num_envs = num_envs
        self.criteria = TransferCriteria(**({} if transfer_criteria is None else transfer_criteria))
        self.benchmark_env_kwargs = {
            "transfer_profile": transfer_profile,
            "transfer_criteria": asdict(self.criteria),
        }
        self.task_cfg = {
            "benchmark": {
                "task_version": "transfer-casas-2022-train" if self.literature else "transfer-v2",
                "transfer_profile": transfer_profile,
                "reward_version": "casas-eq1" if self.literature else "mission-sign-v1",
                "physics_dtype": "float64",
                "primary_metric": "terminal_reward" if self.literature else "terminal_constraints_met",
                "criteria": asdict(self.criteria),
            },
            "vehicle": "transfer",
            "num_envs": num_envs,
            "backend": backend,
            "implementation": "fully_tensorized",
            "task_defaults": "gym-satellite-trajectory PerigeeRaisingEnv (arXiv:2211.08272, IEEE)",
        }
        # Resolve the concrete device (with index) so action-device checks
        # compare equal against tensors created on the default device.
        self.device = str(torch.empty(0, device="cuda" if backend == "gpu" else "cpu").device)
        d = self.device
        # Reference-model constants (PerigeeRaisingEnv defaults, Table I).
        self.mu = 3.986004418e14  # WGS84_EARTH_MU [m^3/s^2]
        self.f_max = 0.01  # thruster-pair force [N]
        self.isp = 4000.0  # specific impulse [s]
        self.g0 = 9.80665  # standard gravity [m/s^2]
        self.mass0 = 100.0  # initial mass [kg]
        self.sma0 = 1.0e7  # initial semi-major axis [m]
        self.ecc0 = 0.10 if self.literature else 0.15
        self.inc0 = math.pi / 3
        self.raan0 = 2 * math.pi / 3
        self.argp0 = 4 * math.pi / 3
        self.dt = 300.0  # control step [s]
        self.substeps = 30  # 10 s RK4 substeps per control step
        self.max_steps = 166  # ~5 revolutions
        self.max_episode_length = self.max_steps + 2
        self.num_actions = 3
        self.clip_actions = 1.0
        # physical actuator bounds: normalized thrust direction; step() uses the
        # policy value directly (no scaling), so physical == policy space.
        self.action_low = -torch.ones(self.num_actions, device=d, dtype=COMPUTE_DTYPE)
        self.action_high = torch.ones(self.num_actions, device=d, dtype=COMPUTE_DTYPE)
        self.ra_ref = self.sma0 * (1 + self.ecc0)
        self.rp_ref = self.sma0 * (1 - self.ecc0)
        self.vel_ref = math.sqrt(self.mu * (2 / self.rp_ref - 1 / self.sma0))

        self.obs_scale = None
        if self.literature:
            self.obs_scale = torch.tensor(
                [self.dt*self.max_steps, *([self.ra_ref]*3), *([self.vel_ref]*3), self.mass0],
                device=d, dtype=torch.float64,
            )
        self.task_cfg["benchmark"].update(
            initial_perigee_m=self.rp_ref, initial_apogee_m=self.ra_ref,
            initial_mass_kg=self.mass0, axis_thrust_n=self.f_max, isp_s=self.isp,
            observations="characteristic_scales" if self.literature else "SI",
            solver="RK4", substep_s=self.dt/self.substeps, step_s=self.dt, steps=self.max_steps,
            source="https://arxiv.org/pdf/2211.08272#page=5",
        )

        # initialize buffers
        self.action = torch.zeros((num_envs, self.num_actions), device=d, dtype=COMPUTE_DTYPE)
        # At 100 kg a 10 s, one-axis burn consumes 2.55e-6 kg, below
        # half a float32 ULP. Keep the entire propagation and score in FP64.
        self.r = torch.zeros((num_envs, 3), device=d, dtype=torch.float64)
        self.v = torch.zeros_like(self.r)
        self.m = torch.full((num_envs,), self.mass0, device=d, dtype=torch.float64)
        self.ra0 = torch.zeros(num_envs, device=d, dtype=torch.float64)
        self.rp0 = torch.zeros_like(self.ra0)
        self._phi = torch.zeros(
            num_envs, device=d, dtype=torch.float64
        )  # PBRS potential at the current state
        self.reward = torch.zeros(num_envs, device=d, dtype=torch.float64)
        self.terminal_reward = torch.zeros(
            num_envs, device=d, dtype=torch.float64
        )  # terminal R, metrics only
        self.count = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.terminated = torch.zeros(num_envs, device=d, dtype=torch.bool)
        self.truncated = self.terminated.clone()
        self.complete = self.terminated.clone()
        self._observation = None
        self.obs_buf = None
        self.rew_buf = torch.zeros(num_envs, device=d, dtype=torch.float32)
        self.reset_buf = torch.zeros(num_envs, device=d, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.returns = torch.zeros_like(self.reward)
        self.completed_returns = torch.zeros_like(self.returns)
        self.completed_episodes = torch.zeros_like(self.episode_length_buf)
        self.completed_successes = torch.zeros_like(self.episode_length_buf)
        self.completed_metrics = {
            "perigee_raise_km": torch.zeros_like(self.returns),
            "apo_drift_km": torch.zeros_like(self.returns),
            "propellant_kg": torch.zeros_like(self.returns),
            "terminal_reward": torch.zeros_like(self.returns),
            "positive_reward_rate": torch.zeros_like(self.returns),
        }

        self._seed = seed
        self.extras = dict()
        self.cfg = dict(self.task_cfg)
        self.rng = TensorRandom(num_envs, d, seed)
        self.controller_design = {
            "f_max": self.f_max,
            "isp": self.isp,
            "mass0": self.mass0,
            "mu": self.mu,
            "g0": self.g0,
            "dt": self.dt,
        }
        apply_static_perturbation(self, param_mismatch)
        self._dr_counter = 0
        self._domain_randomize = resolve_domain_randomize(
            domain_randomize, self.DEFAULT_DOMAIN_RANDOMIZE
        )
        self.residual = residual
        self._init_residual()

        self.reset()

    def _kepler_to_cartesian(self, mean_anomaly):
        """Perifocal -> GCRF state for the fixed (a,e,i,raan,argp) and given M."""
        e, a, mu = self.ecc0, self.sma0, self.mu
        mean_anomaly = mean_anomaly.to(self.r.dtype)
        E = mean_anomaly.clone()
        for _ in range(8):
            E = E - (E - e * E.sin() - mean_anomaly) / (1 - e * E.cos())
        b = a * math.sqrt(1 - e * e)
        n_a = math.sqrt(mu / a**3)
        den = 1 - e * E.cos()
        r_pf = torch.stack((a * (E.cos() - e), b * E.sin(), torch.zeros_like(E)), -1)
        v_pf = torch.stack(
            (-a * n_a * E.sin() / den, b * n_a * E.cos() / den, torch.zeros_like(E)), -1
        )
        cO, sO = math.cos(self.raan0), math.sin(self.raan0)
        ci, si = math.cos(self.inc0), math.sin(self.inc0)
        cw, sw = math.cos(self.argp0), math.sin(self.argp0)
        elements = (self.raan0, self.inc0, self.argp0)
        if getattr(self, "_rot_elements", None) != elements:
            # Fixed orbital elements: the host-to-device copy is made once.
            self._rot = torch.tensor(
                [
                    [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                    [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                    [sw * si, cw * si, ci],
                ],
                device=self.device,
                dtype=self.r.dtype,
            )
            self._rot_elements = elements
        rot = self._rot
        return r_pf @ rot.T, v_pf @ rot.T

    @staticmethod
    def _radii(r, v, mu):
        """(ra, rp) from a Cartesian state: a(1+e), a(1-e)."""
        rm = r.norm(dim=-1, keepdim=True)
        a = 1.0 / (2.0 / rm - (v * v).sum(-1, keepdim=True) / mu)
        h = torch.linalg.cross(r, v, dim=-1)
        e_vec = torch.linalg.cross(v, h, dim=-1) / mu - r / rm
        e = e_vec.norm(dim=-1, keepdim=True)
        return (a * (1 + e)).squeeze(-1), (a * (1 - e)).squeeze(-1)

    def _deriv(self, s, action):
        """Point-mass gravity + constant thrust ODE for state [r,v,m]."""
        r, v, m = s[:, :3], s[:, 3:6], s[:, 6]
        d = torch.zeros_like(s)
        d[:, :3] = v
        force = self.f_max[:, None] if torch.is_tensor(self.f_max) else self.f_max
        d[:, 3:6] = (
            -self.mu * r / r.norm(dim=-1, keepdim=True) ** 3 + force * action / m[:, None]
        )
        d[:, 6] = -self.f_max * action.abs().sum(-1) / (self.isp * self.g0)
        return d

    def _integrate(self, action, mask):
        """RK4 the [r,v,m] state under constant thrust for one control step."""
        action = action.to(self.r.dtype)
        s = torch.cat((self.r, self.v, self.m[:, None]), -1)
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            k1 = self._deriv(s, action)
            k2 = self._deriv(s + h * 0.5 * k1, action)
            k3 = self._deriv(s + h * 0.5 * k2, action)
            k4 = self._deriv(s + h * k3, action)
            s = torch.where(mask[:, None], s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), s)
        self.r.copy_(s[:, :3])
        self.v.copy_(s[:, 3:6])
        self.m.copy_(s[:, 6])

    def _observe(self, mask):
        """Refresh the internal observation buffer from elapsed time, r, v, m."""
        t = self.count.to(self.r.dtype) * self.dt
        obs = torch.cat((t[:, None], self.r, self.v, self.m[:, None]), -1)
        if self.obs_scale is not None:
            obs = obs / self.obs_scale
        if self._observation is None:
            self._observation = obs.clone()
        else:
            self._observation.copy_(torch.where(mask[:, None], obs, self._observation))

    def _update_observation(self):
        """Copy the float64 internal observation into the float32 obs_buf used downstream."""
        if self.obs_buf is None:
            self.obs_buf = torch.zeros(
                self._observation.shape, device=self.device, dtype=torch.float32
            )
        self.obs_buf.copy_(self._observation)

    def get_observations(self):
        """Return the current observation packed in a TensorDict under 'policy'."""
        return self._observations_from_buf()

    def step(self, actions):
        """Advance one policy step (see ``_step_core`` for the dynamics and reward).

        The tensor work up to the done decision runs in ``_step_core``, which
        updates persistent buffers in place, so an execution backend may replay
        it as one CUDA graph; the reset and logging decisions stay here.
        """
        if actions.device != torch.device(self.device):
            raise ValueError(
                "Actions must already be on env.device; implicit host/device copies are disabled"
            )
        actions = self._residual_input(actions)
        term_out, trunc_out, done, time_outs, *episode = self._step_core(actions)
        # Fresh tensors per step, as before: callers may keep them.
        term_out, trunc_out = term_out.clone(), trunc_out.clone()
        self.reset_buf = done = done.clone()
        self.extras["time_outs"] = time_outs.clone()
        self.extras["terminal_observations"] = self._terminal_obs_td
        done_any = bool(done.any())
        if done_any:
            self.extras["episode"] = dict(
                zip(
                    ("success_rate", "perigee_raise_km", "apo_drift_km", "propellant_kg"),
                    (x.clone() for x in episode),
                )
            )
        else:
            self.extras.pop("episode", None)

        if done_any or not getattr(self, "_skip_empty_resets", False):
            self.reset_idx(self.reset_buf)
        elif self._domain_randomize:
            # Preserve the original per-step randomization seed sequence.
            self._dr_counter += 1
        self._update_observation()
        return self.get_observations(), self.rew_buf, term_out, trunc_out, self.extras

    def _step_core(self, actions):
        """Dynamics, reward and episode bookkeeping of one policy step."""
        raw = actions.to(COMPUTE_DTYPE)
        rates = torch.where(torch.isfinite(raw), raw, 0.0).clamp(-self.clip_actions, self.clip_actions)
        self.action.copy_(rates)
        active = ~(self.terminated | self.truncated)
        self._integrate(rates, active)
        self.count += 1
        self._observe(active)
        ra, rp = self._radii(self.r, self.v, self.mu)
        # Eq. (1) remains available under both profiles.
        score = 1.0e-4 * (-(ra - self.ra0).abs() + (rp - self.rp0) + 2.0e5 * (self.m - self.mass0))
        # Defensive terminations (unreachable at the reference 10 mN thrust):
        # impact below the WGS84 equatorial radius, escape (non-negative
        # orbital energy -> negative semi-major axis), mass depletion.
        violation = (rp < 6.378137e6) | (ra <= 0) | (self.m <= 1.0) | ~torch.isfinite(score)
        self.terminated |= violation & active
        ok = active & ~violation
        timeout = self.count >= self.max_steps
        grant = ok & timeout
        self.terminal_reward.copy_(torch.where(grant, score, self.terminal_reward))
        self.complete |= grant & self.criteria.reached(
            rp - self.rp0, ra - self.ra0, self.mass0 - self.m
        )
        # The time is observable and the final orbit defines the mission.
        # Treat both successful and failed transfers as true terminal samples.
        self.terminated |= grant
        done = self.terminated | self.truncated
        if self.literature:
            # Casas et al. Eq. (1), sparse at the natural horizon only.
            reward = torch.where(grant, score, 0.0)
        else:
            # With gamma=1, intermediate potentials cancel and G = 2*S-1
            # on every trajectory, even for a premature physical violation.
            phi = torch.where(done, 0.0, 0.5 * torch.tanh(score))
            outcome = 2.0*self.complete.double() - 1.0
            reward = phi - self._phi + torch.where(done, outcome, 0.0)
            self._phi.copy_(phi)
        self.reward.copy_(torch.where(active, reward, 0.0))

        # update buffers
        self.rew_buf.copy_(self.reward)
        self.episode_length_buf += 1
        self.returns += self.reward
        self.completed_returns += torch.where(done, self.returns, 0.0)
        self.completed_episodes += done.to(torch.long)
        self.completed_successes += (done & self.complete).to(torch.long)
        # snapshot for the step return: reset_idx below clears terminated/truncated
        term_out, trunc_out = self.terminated.clone(), self.truncated.clone()
        n_done = done.sum().clamp_min(1)
        drp_km = torch.where(done, (rp - self.rp0) * 1e-3, 0.0)
        dra_km = torch.where(done, (ra - self.ra0).abs() * 1e-3, 0.0)
        dm_kg = torch.where(done, self.mass0 - self.m, 0.0)
        self.completed_metrics["perigee_raise_km"] += drp_km
        self.completed_metrics["apo_drift_km"] += dra_km
        self.completed_metrics["propellant_kg"] += dm_kg
        self.completed_metrics["positive_reward_rate"] += (grant & (score > 0)).double()
        self.completed_metrics["terminal_reward"] += torch.where(done, self.terminal_reward, 0.0)

        # Fixed-horizon task: the step limit is a true terminal, so the rsl_rl
        # gamma*V timeout bootstrap is disabled (all-False key kept for API
        # parity with the other environments).
        time_outs = torch.zeros_like(self.truncated)
        self._cache_terminal_observations()
        episode = (
            (done & self.complete).to(COMPUTE_DTYPE).sum() / n_done,
            drp_km.sum() / n_done,
            dra_km.sum() / n_done,
            dm_kg.sum() / n_done,
        )
        return term_out, trunc_out, done, time_outs, *episode

    def _apply_perturbation(self, name, scale):
        """Scale f_max, isp or mass0; called by the DR helper."""
        nom = self.controller_design[name]
        if name not in ("f_max", "isp", "mass0"):
            raise KeyError(name)
        val = nom * (scale.double() if torch.is_tensor(scale) else scale)
        cur = getattr(self, name)
        if torch.is_tensor(cur) and torch.is_tensor(val) and cur.shape == val.shape:
            cur.copy_(val)
        else:
            setattr(self, name, val)

    def reset_idx(self, envs_idx):
        """Reset selected replicas; envs_idx is a device-resident boolean mask."""
        if self._domain_randomize:
            self._dr_counter += 1
            stage_domain_randomization(self, self._domain_randomize, self._seed, self._dr_counter)
        self._reset_replicas(envs_idx)

    def _reset_replicas(self, mask):
        """Device half of reset_idx (graph-capturable)."""
        if self._domain_randomize:
            apply_staged_domain_randomization(self, mask)
        phase = self.rng.uniform(1, mask).double().reshape(-1)
        mean_anomaly = (2 * phase - (0 if self.literature else 1)) * math.pi
        r0, v0 = self._kepler_to_cartesian(mean_anomaly)
        self.r.copy_(torch.where(mask[:, None], r0, self.r))
        self.v.copy_(torch.where(mask[:, None], v0, self.v))
        mass0 = self.mass0 if torch.is_tensor(self.mass0) else torch.full_like(self.m, self.mass0)
        self.m.copy_(torch.where(mask, mass0, self.m))
        ra, rp = self._radii(self.r, self.v, self.mu)
        self.ra0.copy_(torch.where(mask, ra, self.ra0))
        self.rp0.copy_(torch.where(mask, rp, self.rp0))
        # Phi is exactly zero at every fresh initial condition.
        self._phi.copy_(torch.where(mask, 0.0, self._phi))
        self.terminal_reward.masked_fill_(mask, 0)
        self.count.masked_fill_(mask, 0)
        self.terminated.masked_fill_(mask, False)
        self.truncated.masked_fill_(mask, False)
        self.complete.masked_fill_(mask, False)
        self.action.masked_fill_(mask[:, None], 0)
        self.reward.masked_fill_(mask, 0)
        self._observe(mask)
        self.episode_length_buf.masked_fill_(mask, 0)
        self.returns.masked_fill_(mask, 0)
        self._residual_reset(mask)

    def reset(self):
        """Reset every replica by delegating to reset_idx on an all-True mask."""
        mask = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reset_idx(mask)
        self.reset_buf = mask.clone()
        self._update_observation()
        return self.get_observations()

    def close(self):
        """No engine resources to release; kept for API parity."""
