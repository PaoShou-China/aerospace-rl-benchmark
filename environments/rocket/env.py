"""Full-scale reusable booster landing with two seconds of sampled stability.
See docs/landing-validation.md for the v1 scoring and evaluation contract.
"""

import math
import torch
from tensordict import TensorDict
from environments.common.plant import TensorPlant
from environments.common.dynamics import COMPUTE_DTYPE, euler, inverse_rotate, quat_from_euler
from algorithms.baselines.baselines import RocketPDGBaseline
from environments.common.residual import ResidualActionMixin
from environments.common.base_env import BaseEnv
from environments.common.domain_randomization import (
    apply_static_perturbation,
    apply_staged_domain_randomization,
    stage_domain_randomization,
    resolve_domain_randomize,
)


HOVER_COST = 0.3  # per policy step, always (time pressure)
HOLD_COEF = 0.005  # holding reward HOLD_COEF/(||p_xy||+0.1), max 0.05 -- too
# small to farm against the hover cost
LATERAL_COEF = 10.0  # telescoping lateral progress toward the pad axis
DESCENT_COEF = 0.1  # descent progress (0.2 -> 0.1 by the dive analysis: a pure
# vertical dive then stays net-negative up to 150 m/s)
DECEL_COEF = 0.1  # -DECEL_COEF*exp(-z)*|vz| in Phi_aux (potential-based since
# 2026-11-17; at cruise altitude exp(-z) underflows, so this only acts near the
# ground when the descent speed changes).
YAW_COEF = 10.0  # -YAW_COEF*|body yaw rate| in Phi_aux (2026-11-17 calibration)
TILT_COEF = 10.0  # -TILT_COEF*||roll/pitch|| in Phi_aux (same calibration)
CONTACT_BASE = 0.5  # per policy step with any pad contact
CONTACT_VEL_COEF = 1.0  # -CONTACT_VEL_COEF*|vz| on contact steps
SUCCESS_BONUS = 5000.0  # one-shot on first settle-success (B >> gamma*c/(1-gamma))
CORRIDOR_COEF = 8.0  # per-step potential penalty per m/s above the feasible
# descent corridor (2026-11-17 calibration; worst-case potential range ~500).
CORRIDOR_ACCEL = 2.0  # m/s^2; nominal net decel is ~3.55, leaving control margin
CORRIDOR_V0 = 0.5  # m/s shaping reference, separate from success
FATAL_COST = 500.0  # one-shot on a new terminal transition, not per contact step

REWARD_KEYS = (
    "hover",
    "hold",
    "lateral",
    "descent",
    "decel",
    "corridor",
    "attitude",
    "contact",
    "fatal",
    "success",
)


def _corridor_excess(z, vel_z, cfg, fuel=None):
    """Descent speed above the feasible corridor at altitude ``z``."""
    corridor_accel = cfg["corridor_accel"]
    if fuel is not None:
        mass = cfg["dry_mass"] + fuel * cfg["fuel_full"]
        corridor_accel = 0.6 * (cfg["max_thrust"] / mass - 9.81).clamp_min(0.5)
    v_allow = cfg["corridor_v0"] + torch.sqrt(2.0 * corridor_accel * z)
    return ((-vel_z).clamp_min(0.0) - v_allow).clamp_min(0.0)


def _aux_potential(cfg, p, vel_z, rpy, body_omega, fuel=None):
    """State potential of the auxiliary terms: hold, decel, corridor, attitude.

    Shaping pays Phi(s_t) - Phi(s_{t-1}), so each term telescopes over an
    episode instead of charging the absolute per-step penalty.
    """
    dxy = p[:, :2].norm(dim=-1)
    z = p[:, 2].clamp_min(0.0)
    tilt = rpy[:, :2].square().sum(-1).sqrt()
    return (
        cfg["hold"] / (dxy + 0.1)
        - cfg["corridor"] * _corridor_excess(z, vel_z, cfg, fuel)
        - cfg["decel"] * torch.exp(-z) * vel_z.abs()
        - cfg["yaw"] * body_omega[:, 2].abs()
        - cfg["tilt"] * tilt
    )


def rocket_shaping(
    cfg,
    p,
    previous_position,
    vel_z,
    previous_vel_z,
    rpy,
    previous_rpy,
    body_omega,
    previous_body_omega,
    contact,
    contact_vz,
    newly_complete,
    newly_fatal,
    fuel=None,
):
    """Dense reward per POLICY step, returned as (total, per-component dict).

    vel_z is the WORLD-frame vertical velocity. `contact` marks any pad
    contact during this policy step, `contact_vz` the world descent speed at
    the first contact inner step; `newly_complete` and `newly_fatal` fire once
    per episode on settle success and termination respectively. All
    coefficients come from cfg (see the module constants).

    The auxiliary terms (hold, decel, corridor, attitude) are potential-based:
    each component is Phi(s_t) - Phi(s_{t-1}) for the shared `_aux_potential`,
    so their episode sum telescopes. Hover is a constant time pressure and
    contact/fatal/success are events.
    """
    dxy = p[:, :2].norm(dim=-1)
    dxy_prev = previous_position[:, :2].norm(dim=-1)
    z = p[:, 2].clamp_min(0.0)
    z_prev = previous_position[:, 2].clamp_min(0.0)
    tilt = rpy[:, :2].square().sum(-1).sqrt()
    tilt_prev = previous_rpy[:, :2].square().sum(-1).sqrt()
    v_excess = _corridor_excess(z, vel_z, cfg, fuel)
    v_excess_prev = _corridor_excess(z_prev, previous_vel_z, cfg, fuel)
    comps = {
        "hover": torch.full_like(dxy, -cfg["hover"]),
        "hold": cfg["hold"] * (1.0 / (dxy + 0.1) - 1.0 / (dxy_prev + 0.1)),
        "lateral": cfg["lateral"] * (dxy_prev - dxy),
        "descent": cfg["descent"] * (previous_position[:, 2] - p[:, 2]),
        "decel": -cfg["decel"]
        * (
            torch.exp(-z) * vel_z.abs()
            - torch.exp(-z_prev) * previous_vel_z.abs()
        ),
        "corridor": -cfg["corridor"] * (v_excess - v_excess_prev),
        "attitude": -cfg["yaw"] * (body_omega[:, 2].abs() - previous_body_omega[:, 2].abs())
        - cfg["tilt"] * (tilt - tilt_prev),
        "contact": torch.where(
            contact,
            cfg["contact_base"] - cfg["contact_vel"] * contact_vz.abs(),
            torch.zeros_like(dxy),
        ),
        "fatal": -cfg["fatal"] * newly_fatal.to(dxy.dtype),
        "success": newly_complete.to(dxy.dtype) * cfg["success"],
    }
    total = sum(comps.values())
    return total, comps


class RocketLandingEnv(BaseEnv, ResidualActionMixin):
    """Full-scale v1. Observe 30 channels and supply seven normalized commands.

    Contact alone does not complete the task. Record both ever-stable and
    terminal stability over the 60 second horizon.
    """
    conventional_controller = RocketPDGBaseline
    PERTURBABLE_PARAMS = {
        "thrust": 1.0,
        "mass": 1.0,
        "aero": 1.0,
        "cl_alpha": 1.0,
        "cd0": 1.0,
        "stall": 1.0,
        "oswald": 1.0,
        "actuator": 1.0,
        "actuator_deadband": 1.0,
        "actuator_backlash": 1.0,
        "actuator_asymmetry": 1.0,
        "actuator_delay": 1.0,
        "sensor": 1.0,
        "cg": 1.0,
        "cg_y": 1.0,
        "cg_z": 1.0,
        "inertia": 1.0,
        "inertia_x": 1.0,
        "inertia_y": 1.0,
        "inertia_z": 1.0,
    }
    # Literature: rocket Monte Carlo dispersion analyses (e.g. SpaceDelta
    # Falcon-9 landing design verification) use thrust +/-3% (3 sigma) and
    # specific impulse +/-1% for the propulsion system.  Dry mass is not
    # randomized by default; it remains available as an explicit
    # param_mismatch / domain_randomize override.
    DEFAULT_DOMAIN_RANDOMIZE = {"thrust": (0.97, 1.03)}

    def __init__(
        self,
        num_envs=64,
        backend="cpu",
        seed=7,
        steady_wind=None,
        dryden=0.0,
        severity="moderate",
        reward=None,
        variation="nominal",
        agent_hz=None,
        benchmark_version="v1",
        residual=False,
        param_mismatch=None,
        domain_randomize=False,
        warmup_iterations=None,
        aero="realistic",
        measured_wind=None,
    ):
        """Initialize the RocketLanding environment.

        Construct the Genesis-backed rocket plant at the selected agent_hz
        (40 or 60 Hz), allocate task buffers (touch telemetry, reward
        components, landing metrics, domain-randomization counters), and
        finalize with a reset().
        """
        if benchmark_version != "v1" or aero != "realistic":
            raise ValueError("Rocket requires full-scale v1 with realistic aero. Use the original revision for legacy data.")
        from environments.common.rocket_benchmark import VARIATIONS, LandingMetrics

        if variation not in VARIATIONS:
            raise ValueError(variation)
        if measured_wind is not None:
            other_wind = steady_wind is not None or VARIATIONS[variation]["wind"] != (0.0, 0.0)
            if other_wind:
                raise ValueError(
                    "Measured wind requires full-scale v1 with no added steady or variation wind"
                )
        self.measured_wind = measured_wind
        self.benchmark_version = benchmark_version
        self.f9_real = True
        if agent_hz is None:
            agent_hz = 40
        if type(agent_hz) is not int or agent_hz not in (40, 60):
            raise ValueError("Rocket v1 supports 40 or 60 Hz")
        self.num_envs = num_envs
        self.task_cfg = {
            "vehicle": "rocket",
            "num_envs": num_envs,
            "backend": backend,
            "implementation": "fully_tensorized",
            "task_defaults": "RocketLanding-FullScale-v1",
        }
        self.clip_actions = 1.0
        # reward coefficients (module defaults; `reward` overrides per-key for
        # the evolution sweep arms, recorded into cfg -> run.json)
        self.reward_cfg = dict(
            hover=HOVER_COST,
            hold=HOLD_COEF,
            lateral=LATERAL_COEF,
            descent=DESCENT_COEF,
            decel=DECEL_COEF,
            yaw=YAW_COEF,
            tilt=TILT_COEF,
            contact_base=CONTACT_BASE,
            contact_vel=CONTACT_VEL_COEF,
            success=SUCCESS_BONUS,
            corridor=CORRIDOR_COEF,
            corridor_accel=CORRIDOR_ACCEL,
            corridor_v0=CORRIDOR_V0,
            fatal=FATAL_COST,
        )
        if reward:
            self.reward_cfg.update(reward)

        self.plant = TensorPlant(
            "rocket",
            num_envs,
            backend,
            seed,
            rocket_variation=variation,
            rocket_benchmark=benchmark_version,
            warmup_iterations=warmup_iterations,
            aero=aero,
        )
        self.device = self.plant.device
        self._sensor = None
        if self.plant.realistic:
            from environments.common.sensors import SensorModel

            self._sensor = SensorModel(
                num_envs,
                self.device,
                seed,
                gyro_sigma=0.002,
                attitude_sigma=0.002,
                velocity_sigma=0.05,
                position_sigma=0.5,
                bias_step=5e-5,
                dt=1.0 / float(agent_hz),
            )
        # agent_hz validation: must divide the plant control loop. All rates
        # are read from the plant, never hardcoded here.
        self.agent_hz = agent_hz
        if agent_hz <= 0 or agent_hz != int(agent_hz) or self.plant.control_hz % agent_hz != 0:
            raise ValueError(
                f"agent_hz must be a positive divisor of the "
                f"{self.plant.control_hz} Hz control loop; 50 Hz is not "
                f"(use 40 or 60)"
            )
        self.inner_steps = int(self.plant.control_hz // agent_hz)
        self.max_steps = 60 * agent_hz
        self.landing_metrics = LandingMetrics(
            num_envs,
            self.device,
            agent_hz,
            velocity_limit=0.1,
            tilt_limit=math.radians(5.0),
        )
        self.max_episode_length = self.max_steps + 2
        # Unified 7-dim upstream finlet mixer convention (matches external benchmark):
        #   finlet x/y/yaw [-1,1], ignition [0,1], throttle [0,1], gimbals [-1,1]
        self.num_actions = 7
        self.action_low = torch.tensor(
            [-1.0, -1.0, -1.0, 0.0, 0.0, -1.0, -1.0], device=self.device, dtype=COMPUTE_DTYPE
        )
        self.action_high = torch.ones(self.num_actions, device=self.device, dtype=COMPUTE_DTYPE)

        # initialize buffers
        self.action = torch.zeros(
            (num_envs, self.num_actions), device=self.device, dtype=COMPUTE_DTYPE
        )
        self.reward = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self.count = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.terminated = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.truncated = self.terminated.clone()
        self.collision = self.terminated.clone()
        self.out_of_bounds = self.terminated.clone()
        self.complete = self.terminated.clone()
        self.fatal_collision = self.terminated.clone()
        self.obs_pad = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self._observation = None
        self.obs_buf = None
        self.rew_buf = torch.zeros(num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.returns = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self.completed_returns = torch.zeros_like(self.returns)
        self.completed_episodes = torch.zeros_like(self.episode_length_buf)
        self.completed_successes = torch.zeros_like(self.episode_length_buf)
        # first-touch telemetry (monitoring only; NOT part of episode logic --
        # upstream keeps simulating after a touch so the rocket can settle)
        self.touch_flag = self.terminated.clone()
        # policy-step snapshots/accumulators (persistent so a step segment
        # updates them in place)
        self._p_start = torch.zeros((num_envs, 3), device=self.device, dtype=COMPUTE_DTYPE)
        self._vz_start = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self._rpy_start = torch.zeros((num_envs, 3), device=self.device, dtype=COMPUTE_DTYPE)
        self._wb_start = torch.zeros((num_envs, 3), device=self.device, dtype=COMPUTE_DTYPE)
        self._stable_start = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self._terminated_start = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self._contact_any = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self._contact_vz = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self.touch_speed = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self.touch_ang_vel = torch.zeros_like(self.touch_speed)
        self.touch_tilt = torch.zeros_like(self.touch_speed)
        self.touch_xy_error = torch.zeros_like(self.touch_speed)
        self.completed_metrics = {
            "pad_touch_rate": torch.zeros_like(self.touch_speed),
            "nonfatal_touch_rate": torch.zeros_like(self.touch_speed),
            "touch_speed": torch.zeros_like(self.touch_speed),
            "touch_ang_vel": torch.zeros_like(self.touch_speed),
            "touch_tilt": torch.zeros_like(self.touch_speed),
            "touch_xy_error_m": torch.zeros_like(self.touch_speed),
            "fatal_collision_rate": torch.zeros_like(self.touch_speed),
            "out_of_bounds_rate": torch.zeros_like(self.touch_speed),
            "timeout_without_stability": torch.zeros_like(self.touch_speed),
        }
        for key in self.landing_metrics.values(self.complete, self.terminated):
            self.completed_metrics[key] = torch.zeros_like(self.touch_speed)
        # per-component reward accounting: Episode/rew_* tensorboard scalars and
        # run.json completed_metrics keys, so reward attribution is observable
        keys = REWARD_KEYS
        self.reward_components = {
            k: torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE) for k in keys
        }
        for k in keys:
            self.completed_metrics[f"rew_{k}"] = torch.zeros_like(self.touch_speed)

        self.extras = dict()
        self.cfg = dict(self.task_cfg)
        self.cfg["reward"] = dict(self.reward_cfg)
        self.cfg["aero"] = aero
        self.cfg["realism_version"] = self.plant.realism_version
        self._init_wind(num_envs, seed, steady_wind, dryden, severity)
        self.benchmark_env_kwargs = dict(
            benchmark_version=benchmark_version, variation=variation, agent_hz=agent_hz
        )
        if measured_wind is not None:
            self.benchmark_env_kwargs.update(
                measured_wind=measured_wind, dryden=dryden, severity=severity
            )
        from pathlib import Path
        import hashlib

        rocket_model_dir = (
            Path(__file__).parents[1] / "common/original_pyflyt/models/vehicles/rocket"
        )
        model = rocket_model_dir / "rocket_falcon9_stage1.urdf"
        primary_metric = "ever_stable_2s"
        self.cfg["benchmark"] = dict(
            task_id="RocketLanding-FullScale-v1",
            aero=aero,
            velocity_limit_m_s=self.landing_metrics.velocity_limit,
            spin_limit_rad_s=self.landing_metrics.spin_limit,
            tilt_limit_rad=self.landing_metrics.tilt_limit,
            version=benchmark_version,
            variation=variation,
            variation_ranges=VARIATIONS[variation],
            variation_seed_offset=104729,
            policy_hz=agent_hz,
            control_hz=self.plant.control_hz,
            physics_hz=self.plant.physics_hz,
            horizon_seconds=60,
            stable_samples=self.landing_metrics.required_samples,
            primary_metric=primary_metric,
            collision_asset_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            physics_and_success_predicate_modified=True,
            integration="full-scale-v1",
            external_wind=self.cfg.get("wind"),
        )
        self._seed = seed
        self.controller_design = {}
        apply_static_perturbation(self, param_mismatch)
        self._dr_counter = 0
        default_dr = self.DEFAULT_DOMAIN_RANDOMIZE
        if self.plant.realistic:
            default_dr = dict(default_dr)
            default_dr.update(
                {
                    "sensor": (0.8, 1.2),
                    "cg": (0.98, 1.02),
                    "cg_y": (0.98, 1.02),
                    "cg_z": (0.98, 1.02),
                    "inertia": (0.9, 1.1),
                    "inertia_x": (0.9, 1.1),
                    "inertia_y": (0.9, 1.1),
                    "inertia_z": (0.9, 1.1),
                    "cl_alpha": (0.92, 1.08),
                    "cd0": (0.85, 1.15),
                    "stall": (0.90, 1.10),
                    "oswald": (0.95, 1.05),
                    "actuator_deadband": (0.50, 2.0),
                    "actuator_backlash": (0.50, 2.0),
                    "actuator_asymmetry": (0.70, 1.30),
                    "actuator_delay": (0.0, 2.0),
                }
            )
        self._domain_randomize = resolve_domain_randomize(domain_randomize, default_dr)
        self.cfg["domain_randomize"] = (
            dict(self._domain_randomize) if self._domain_randomize else None
        )
        self.cfg["benchmark"]["domain_randomize"] = self.cfg["domain_randomize"] or False
        self.benchmark_env_kwargs.update(
            aero=aero, domain_randomize=self.cfg["domain_randomize"] or False,
            steady_wind=steady_wind, dryden=dryden, severity=severity,
        )
        self.residual = residual
        self._init_residual()

        self.reset()

    def _init_wind(self, n, seed, steady_wind, dryden, severity):
        """Optional wind disturbance (environments/common/disturbances.py).

        Calm air (default) leaves the plant dynamics bit-for-bit unchanged;
        with wind configured, the gust filters advance once per control step
        and the fin/body aerodynamic terms evaluate v_air = v - wind.
        """
        self._wind = None
        if self.measured_wind is not None:
            from .measured_wind import measured_field

            self._wind = measured_field(
                self.measured_wind, n, self.device, seed, self.agent_hz, dryden, severity
            )
            self.plant.wind = torch.zeros((n, 3), device=self.device, dtype=COMPUTE_DTYPE)
            self.cfg["wind"] = dict(
                measured_wind=self.measured_wind, dryden=dryden, severity=severity
            )
            return
        if steady_wind is not None or dryden > 0.0:
            from environments.common.disturbances import WindDisturbance

            self._wind = WindDisturbance(
                n,
                self.device,
                seed,
                steady_wind=steady_wind,
                dryden=dryden,
                severity=severity,
                dt=1.0 / self.agent_hz,
                airspeed=150.0 if self.plant.realistic else 15.0,
                reference_altitude=150.0 if self.plant.realistic else None,
                model="dryden" if self.plant.realistic else "first_order",
                shear_exponent=0.14 if self.plant.realistic else 0.0,
                time_varying=self.plant.realistic,
            )
            self.plant.wind = torch.zeros((n, 3), device=self.device, dtype=COMPUTE_DTYPE)
            self.cfg["wind"] = dict(
                steady_wind=list(steady_wind) if steady_wind is not None else None,
                dryden=dryden,
                severity=severity,
            )

    def _scale_actions(self, actions):
        """Affinely map [-1, 1] policy actions onto the physical action bounds."""
        raw = actions.to(COMPUTE_DTYPE)
        # Guard against non-finite policy outputs: NaN.clamp == NaN, so a
        # diverged actor can otherwise push NaN through the action pipeline
        # into the motor solver and crash Genesis.
        raw = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
        raw = raw.clamp(-self.clip_actions, self.clip_actions)
        return self.action_low + (raw + 1) * 0.5 * (self.action_high - self.action_low)

    def step(self, actions):
        """Advance one policy step through inner control steps.

        Scale actions, run the plant controller and physics substeps for each
        inner step, detect pad contacts, fatal impacts and bounds violations,
        accumulate per-component dense reward, and return
        (observations, reward, terminated, truncated, extras).

        The tensor work is split at the host decisions (pause-restore and
        reset) into segments that update persistent buffers in place, so an
        execution backend may replay each segment as one CUDA graph.
        """
        if actions.device != torch.device(self.device):
            raise ValueError(
                "Actions must already be on env.device; implicit host/device copies are disabled"
            )
        actions = self._residual_input(actions)
        self._step_begin(actions)
        for i in range(self.inner_steps):
            # Constant for the whole control step: one sync here lets every
            # substep skip the no-op pause-restore write-back. Every replica is
            # active when a step starts (each step ends by resetting all done
            # replicas), so the first control step needs no sync.
            restore = i > 0 and not bool((~(self.terminated | self.truncated)).all())
            last = self._control_step(restore)
        outputs = self._step_end(*last)
        term_out, trunc_out, done, time_outs, primary, landed, nonfatal_touch = outputs
        # Fresh tensors per step, as before: callers may keep them.
        term_out, trunc_out = term_out.clone(), trunc_out.clone()
        self.reset_buf = done.clone()
        self.extras["time_outs"] = time_outs.clone()
        self.extras["terminal_observations"] = self._terminal_obs_td
        # single host sync per agent step (done == reset_buf; the same bool
        # gates both the episode extras and the reset path)
        done_any = bool(self.reset_buf.any())
        if done_any:
            keys = (
                "success_rate",
                "pad_touch_rate",
                "nonfatal_touch_rate",
                "touch_speed",
                "touch_ang_vel",
                "touch_tilt",
            ) + tuple(f"rew_{k}" for k in self.reward_components)
            stats = self._episode_stats(self.reset_buf, primary, landed, nonfatal_touch)
            self.extras["episode"] = dict(zip(keys, (x.clone() for x in stats)))
            # empty-mask reset is fully safe (warmup early-exits; pause-restore
            # is unconditional); the gate reuses the already-synced done_any
            self.reset_idx(self.reset_buf, nonempty=True)
        else:
            self.extras.pop("episode", None)
        self._update_observation()
        return self.get_observations(), self.rew_buf, term_out, trunc_out, self.extras

    def _step_begin(self, actions):
        """Map the action onto the plant and snapshot the policy-step start."""
        physical = self._scale_actions(actions)
        # Upstream passes the gym action straight to set_setpoint; the plant
        # applies the ignition>0.5 rule per physics step (240 Hz, reignitable)
        # and the throttle -> [0.39, 1.0] min/max thrust remap (boosters.py
        # L231-233). No extra env-level reshaping.
        command = physical.clone()
        self.action.copy_(command)
        if self._wind is not None:
            _p0, _, _v0, _ = self.plant.state()
            self.plant.wind.copy_(
                self._wind.step(altitude=_p0[:, 2], airspeed=_v0.norm(dim=-1))
            )
        self.count += 1
        # policy-step snapshots for the per-policy-step reward deltas
        p_start, q_start, v_start, w_start = self.plant.state()
        self._p_start.copy_(p_start)
        self._vz_start.copy_(v_start[:, 2])
        self._rpy_start.copy_(euler(q_start))
        self._wb_start.copy_(inverse_rotate(q_start, w_start))
        self._stable_start.copy_(self.landing_metrics.ever_stable)
        self._terminated_start.copy_(self.terminated)
        self._contact_any.fill_(False)
        self._contact_vz.zero_()

    def _control_step(self, restore):
        """One control step; returns the post-step (p, rpy, v, wb) for the reward."""
        active = ~(self.terminated | self.truncated)
        p0, q0, v0, w0 = self.plant.state()
        vb0 = inverse_rotate(q0, v0)
        wb0 = inverse_rotate(q0, w0)
        self.plant.clear_contacts()
        self.plant.controller(self.action, active)
        for _ in range(self.plant.physics_per_control):
            self.plant.physics_step(self.action, active, restore=restore)
        self.obs_pad.copy_(
            torch.where(active, self.plant.pad_contact.to(COMPUTE_DTYPE), self.obs_pad)
        )
        p, rpy, v, wb, vb = self._observe(active)
        # Upstream compute_base_term_trunc_reward: any contact other than
        # (rocket, pad) is a fatal collision, as is dropping below ground.
        collision = self.plant.ground_contact | (p[:, 2] < 0)
        bounds = (p[:, :2].norm(dim=-1) > 1000) | (p[:, 2] > 3000)
        touch = self.plant.pad_contact & active
        speed0 = vb0.norm(dim=-1)
        spin0 = wb0.norm(dim=-1)
        tilt0 = rpy[:, :2].norm(dim=-1)
        # Impact classification uses the pre-contact speed and spin.
        hard_touch = (speed0 > 6.0) | (spin0 > 0.35) | (tilt0 > math.radians(15.0))
        fatal = collision | (touch & hard_touch)
        new_touch = touch & ~self.touch_flag
        self.touch_flag |= new_touch
        self.touch_speed.copy_(torch.where(new_touch, speed0, self.touch_speed))
        self.touch_ang_vel.copy_(torch.where(new_touch, spin0, self.touch_ang_vel))
        self.touch_xy_error.copy_(torch.where(new_touch, p[:, :2].norm(dim=-1), self.touch_xy_error))
        self.touch_tilt.copy_(torch.where(new_touch, tilt0, self.touch_tilt))
        # per-policy-step contact bookkeeping: any contact while active,
        # and the world descent speed at the FIRST contact inner step
        self._contact_vz.copy_(torch.where(touch & ~self._contact_any, v0[:, 2], self._contact_vz))
        self._contact_any |= touch
        self.fatal_collision |= fatal & active
        term = fatal | bounds
        # success does NOT truncate: the rocket keeps earning the settled
        # contact stream until the time limit below
        trunc = torch.zeros_like(fatal)
        self.terminated |= term & active
        self.truncated |= trunc & active
        self.collision |= collision & active
        self.out_of_bounds |= bounds & active
        return p, rpy, v, wb

    def _step_end(self, p, rpy, v, wb):
        """Time limit, reward and episode bookkeeping; returns step outputs."""
        # the time limit is applied AFTER the full control step (all physics
        # substeps) so the final control step is not cut short; accidents still
        # terminate inside the substep loop above. This is the ONLY truncation:
        # a landed rocket keeps simulating (and earning) until here.
        active = ~(self.terminated | self.truncated)
        self.truncated |= (self.count >= self.max_steps) & active
        self.landing_metrics.update(
            self.obs_pad.bool(), v, wb, rpy[:, :2].norm(dim=-1), self.terminated
        )
        self.complete.copy_(self.landing_metrics.ever_stable)
        newly_success = self.landing_metrics.ever_stable & ~self._stable_start
        shaping_cfg = dict(
            self.reward_cfg,
            dry_mass=25600.0,
            fuel_full=self.plant.params["propellant_params"]["total_fuel"],
            max_thrust=self.plant.params["booster_params"]["max_thrust"],
        )
        fuel = self.plant.fuel
        shaping, comps = rocket_shaping(
            shaping_cfg,
            p,
            self._p_start,
            v[:, 2],
            self._vz_start,
            rpy,
            self._rpy_start,
            wb,
            self._wb_start,
            self._contact_any,
            self._contact_vz,
            newly_success,
            self.terminated & ~self._terminated_start,
            fuel=fuel,
        )
        self.reward.copy_(shaping)
        for k in comps:
            self.reward_components[k] += comps[k]

        done = self.terminated | self.truncated
        # update buffers
        self.rew_buf.copy_(self.reward)
        self.episode_length_buf += 1
        self.returns += self.reward
        self.completed_returns += torch.where(done, self.returns, 0.0)
        self.completed_episodes += done.to(torch.long)
        metrics = self.landing_metrics.values(self.complete, self.terminated)
        primary = metrics["ever_stable_2s"]
        self.completed_successes += (done & primary).to(torch.long)
        for key, value in metrics.items():
            self.completed_metrics[key] += (done & value).to(COMPUTE_DTYPE)
        landed = done & self.touch_flag
        nonfatal_touch = landed & ~self.fatal_collision
        self.completed_metrics["pad_touch_rate"] += landed.to(COMPUTE_DTYPE)
        self.completed_metrics["nonfatal_touch_rate"] += nonfatal_touch.to(COMPUTE_DTYPE)
        self.completed_metrics["touch_speed"] += torch.where(landed, self.touch_speed, 0.0)
        self.completed_metrics["touch_ang_vel"] += torch.where(landed, self.touch_ang_vel, 0.0)
        self.completed_metrics["touch_tilt"] += torch.where(landed, self.touch_tilt, 0.0)
        self.completed_metrics["touch_xy_error_m"] += torch.where(landed, self.touch_xy_error, 0.0)
        self.completed_metrics["fatal_collision_rate"] += (done & self.fatal_collision).to(COMPUTE_DTYPE)
        self.completed_metrics["out_of_bounds_rate"] += (done & self.out_of_bounds).to(COMPUTE_DTYPE)
        self.completed_metrics["timeout_without_stability"] += (
            done & self.truncated & ~primary
        ).to(COMPUTE_DTYPE)
        # reward attribution at done: accumulate the per-episode component sums
        for k, buf in self.reward_components.items():
            self.completed_metrics[f"rew_{k}"] += torch.where(done, buf, 0.0)
        # snapshot for the step return: reset_idx below clears terminated/truncated
        term_out, trunc_out = self.terminated.clone(), self.truncated.clone()

        time_outs = self.truncated & ~self.terminated & ~primary
        self._cache_terminal_observations()
        return term_out, trunc_out, done, time_outs, primary, landed, nonfatal_touch

    def _episode_stats(self, done, primary, landed, nonfatal_touch):
        """Episode summary over the finishing replicas (``done`` non-empty)."""
        stats = [
            (done & primary).to(COMPUTE_DTYPE).sum() / done.sum().clamp_min(1),
            landed.to(COMPUTE_DTYPE).sum() / done.sum().clamp_min(1),
            nonfatal_touch.to(COMPUTE_DTYPE).sum() / done.sum().clamp_min(1),
        ]
        touched = done & self.touch_flag
        n = touched.to(COMPUTE_DTYPE).sum()
        # torch.where instead of a bool(touched.any()) sync: when no done
        # replica has touched the pad the masked sums are 0, so report 0
        zero = torch.zeros((), device=self.device, dtype=COMPUTE_DTYPE)
        stats.append(torch.where(n > 0, (self.touch_speed * touched).sum() / n, zero))
        stats.append(torch.where(n > 0, (self.touch_ang_vel * touched).sum() / n, zero))
        stats.append(torch.where(n > 0, (self.touch_tilt * touched).sum() / n, zero))
        for buf in self.reward_components.values():
            stats.append((buf * done).sum() / done.sum().clamp_min(1))
        return tuple(stats)

    def get_observations(self):
        """Return the current observation packed in a TensorDict under 'policy'."""
        return self._observations_from_buf()

    def _observe(self, mask):
        """Refresh the internal observation buffer from plant state and pad contact."""
        p, q, v, w = self.plant.state()
        rpy = euler(q)
        wb = inverse_rotate(q, w)
        vb = inverse_rotate(q, v)
        attitude = torch.cat(
            (wb, q[:, 1:], q[:, :1], vb, p, self.action, self.plant.auxiliary()), -1
        )
        observation = torch.cat((attitude, self.obs_pad[:, None]), -1)
        if self._observation is None:
            self._observation = observation.clone()
        else:
            self._observation.copy_(torch.where(mask[:, None], observation, self._observation))
        return p, rpy, v, wb, vb

    def _update_observation(self):
        """Copy the float64 internal observation into the float32 obs_buf used downstream."""
        if self.obs_buf is None:
            self.obs_buf = torch.zeros(
                self._observation.shape, device=self.device, dtype=torch.float32
            )
        self.obs_buf.copy_(self._observation)
        if self._sensor is not None:
            active = ~(self.terminated | self.truncated)
            self.obs_buf.copy_(self._sensor.apply(self.obs_buf, active))

    def _apply_perturbation(self, name, scale):
        if name == "thrust":
            self.plant.perturb_thrust(scale)
        elif name == "mass":
            self.plant.perturb_mass(scale)
        elif name == "aero":
            self.plant.perturb_aero(scale)
        elif name == "actuator":
            self.plant.perturb_actuator(scale)
        elif name == "cl_alpha":
            self.plant.perturb_cl_alpha(scale)
        elif name == "cd0":
            self.plant.perturb_cd0(scale)
        elif name == "stall":
            self.plant.perturb_stall(scale)
        elif name == "oswald":
            self.plant.perturb_oswald(scale)
        elif name == "actuator_deadband":
            self.plant.perturb_actuator_deadband(scale)
        elif name == "actuator_backlash":
            self.plant.perturb_actuator_backlash(scale)
        elif name == "actuator_asymmetry":
            self.plant.perturb_actuator_asymmetry(scale)
        elif name == "actuator_delay":
            self.plant.perturb_actuator_delay(scale)
        elif name == "sensor":
            if self._sensor is None:
                raise KeyError("sensor perturbation requires the realistic preset")
            self._sensor.set_scale(scale)
        elif name == "cg":
            self.plant.perturb_cg(scale, axis=0)
        elif name == "cg_y":
            self.plant.perturb_cg(scale, axis=1)
        elif name == "cg_z":
            self.plant.perturb_cg(scale, axis=2)
        elif name == "inertia":
            self.plant.perturb_inertia(scale)
        elif name == "inertia_x":
            self.plant.perturb_inertia(scale, axis=0)
        elif name == "inertia_y":
            self.plant.perturb_inertia(scale, axis=1)
        elif name == "inertia_z":
            self.plant.perturb_inertia(scale, axis=2)
        else:
            raise KeyError(name)

    def reset_idx(self, envs_idx, nonempty=None):
        """Reset selected replicas; envs_idx is a device-resident boolean mask.

        ``nonempty`` (optional) states whether the mask selects any replica,
        sparing the reset warmup its host read when the caller already knows.

        Full-scale starting state and fuel are sampled per replica.
        """
        if self._domain_randomize:
            self._dr_counter += 1
            stage_domain_randomization(self, self._domain_randomize, self._seed, self._dr_counter)
        if nonempty is None:
            nonempty = bool(envs_idx.any())
        self._reset_replicas(envs_idx, nonempty)
        if getattr(self, "_dr_scales", None):
            self.extras["dr_scales"] = {
                name: value.detach() for name, value in self._dr_scales.items()
            }

    def _reset_replicas(self, mask, nonempty):
        """Device half of reset_idx (graph-capturable for a fixed ``nonempty``)."""
        if self._domain_randomize:
            apply_staged_domain_randomization(self, mask)
        p, q, v, w = self.plant.state()
        u = self.plant.rng.uniform(13, mask)
        spawn = torch.zeros_like(p)
        spawn[:, :2] = (u[:, :2] * 2.0 - 1.0) * 100.0
        spawn[:, 2] = 0.65 + 800.0 + u[:, 2] * 700.0
        rpy = torch.zeros_like(p)
        rpy[:, :2] = (u[:, 3:5] * 2.0 - 1.0) * math.radians(3.0)
        rpy[:, 2] = (u[:, 5] * 2.0 - 1.0) * math.pi
        rotation = quat_from_euler(rpy)
        velocity = torch.zeros_like(v)
        velocity[:, :2] = (u[:, 6:8] * 2.0 - 1.0) * 5.0
        velocity[:, 2] = -(60.0 + 60.0 * u[:, 8])
        omega = (u[:, 9:12] * 2.0 - 1.0) * 0.02
        self.plant.set_state(
            torch.where(mask[:, None], spawn, p),
            torch.where(mask[:, None], rotation, q),
            torch.where(mask[:, None], velocity, v),
            torch.where(mask[:, None], omega, w),
        )
        self.count.masked_fill_(mask, 0)
        self.terminated.masked_fill_(mask, False)
        self.truncated.masked_fill_(mask, False)
        self.collision.masked_fill_(mask, False)
        self.out_of_bounds.masked_fill_(mask, False)
        self.complete.masked_fill_(mask, False)
        self.fatal_collision.masked_fill_(mask, False)
        self.landing_metrics.reset(mask)
        self.touch_flag.masked_fill_(mask, False)
        self.touch_xy_error.masked_fill_(mask, 0)
        self.touch_speed.masked_fill_(mask, 0)
        self.touch_ang_vel.masked_fill_(mask, 0)
        self.touch_tilt.masked_fill_(mask, 0)
        for buf in self.reward_components.values():
            buf.masked_fill_(mask, 0.0)
        self.action.masked_fill_(mask[:, None], 0)
        self.plant.zero(mask)
        low, high = self.plant.params["propellant_params"]["initial_range"]
        sampled_fuel = (low + (high - low) * u[:, 12]) / self.plant.params["propellant_params"]["total_fuel"]
        self.plant.fuel.copy_(torch.where(mask, sampled_fuel, self.plant.fuel))
        # Apply the reset fuel load to the tank links before the first warmup
        # substep; otherwise that substep integrates the fully-fuelled URDF
        # tank mass and inertia.
        if self.plant.realistic:
            self.plant.sync_propellant_mass()
        self.obs_pad.masked_fill_(mask, 0)
        if self.measured_wind is not None:
            # A restarted lane must warm up with its new weather, before frame zero advances.
            self._wind.reset(mask)
            flow = self._wind.sample(spawn[:, 2])
            self.plant.wind.copy_(torch.where(mask[:, None], flow, self.plant.wind))
        elif self._wind is not None:
            self._wind.reset(mask)
            if self.plant.wind is not None:
                self.plant.wind.masked_fill_(mask[:, None], 0.0)
        if nonempty:
            self.plant.warmup(mask, nonempty=True)
        self._observe(mask)
        if self._sensor is not None:
            self._sensor.reset(mask)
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
        """Release the underlying Genesis plant and any other resources."""
        self.plant.close()
