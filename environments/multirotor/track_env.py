"""QuadX-Track: persistent observation of a cooperative ground moving target.

Task
    A 27 g Crazyflie 2.x quadrotor must keep a cooperative ground vehicle
    inside a nadir-stabilized camera's field of view while holding a fixed
    standoff offset and a fixed altitude. The target drives on the ground
    plane with a pre-drawn schedule of straight, turning and stop-and-go
    segments inside a 15 m radius area.

Sensing (geometric, no rendering)
    The camera is a downward cone of half-angle FOV_HALF_DEG mounted on a
    stabilized gimbal, so the optical axis is world -z and the ground
    footprint radius at altitude dz is dz * tan(FOV_HALF_DEG). A detection
    requires ALL of:
      * the target inside the FOV cone (and below the vehicle),
      * the slant range inside [SENSOR_RANGE_MIN, SENSOR_RANGE_MAX],
      * an unobstructed line of sight past the static cylindrical occluders.
    A detection yields a 3-D position measurement in WORLD axes relative to
    the vehicle, y - p, corrupted by isotropic N(0, POS_NOISE_STD^2) per
    axis. When any condition fails the environment reports a ZERO relative
    measurement and a 0 visibility flag: the true target state is never
    exposed. The static cylinders are SOLID obstacles: a sphere of radius
    UAV_COLLISION_RADIUS centred on the vehicle is tested against each
    cylinder each control step, and an intersection is a fatal collision
    (same termination and crash penalty as ground contact).

Action Space (4,)
    Same interface as QuadX-Waypoints: policy output in [-1, 1]^4 affinely
    remapped onto roll/pitch/yaw rate commands [-pi, pi] rad/s and
    collective throttle [0, 0.8], feeding the plant's 120 Hz rate PID.

Observation Space (25,)
    float32, 'policy' TensorDict group:
    [body angular velocity (3), quaternion xyzw (4), body-frame linear
    velocity (3), world position (3), last physical action (4), per-rotor
    throttle (4), visible target measurement relative to the vehicle in
    world axes (3, zero when invisible), visibility flag (1)].

Reward
    Per policy step, evaluated on the end-of-step state:
        r = +0.10 * vis - 0.10 * (1 - vis)
            - 0.05 * ref_error * vis - 0.01 * (z - ALT_REF)^2
            - 0.002 * |a_phys|^2 - 10 * crash,
    where ref_error is the horizontal distance from the vehicle to the
    reference point (target_xy + REF_OFFSET_XY). The tracking term is only
    paid while visible: when the target is lost the agent receives no
    target-derived signal beyond the -0.10 loss penalty, matching the
    observation (there is no hidden target state in the reward channel
    that the policy could exploit through observations).

Episode End
    Termination: ground contact, collision with a static cylinder obstacle,
    or ||p|| > 30 m.
    Truncation: 1200 policy steps (30 s).
    Success: recorded at the time-limit truncation when the episode's
    visible-time fraction is at least SUCCESS_VISIBLE_FRACTION and the
    vehicle has not crashed. Success does not cut the episode short.

Metrics (per completed episode, accumulated in completed_metrics)
    visible_fraction, lost_seconds (total invisible time), max_dropout_seconds,
    track_error (mean horizontal standoff error over visible steps),
    flight_distance (path length), collisions, out_of_bounds, timeouts, plus
    the loss-cause counts fov_loss, range_loss and occlusion_steps.

References
    - PyFlyt QuadX-Waypoints vehicle/plant defaults (cf2x, Genesis backend).
    - Method documentation: docs/method/env-quadx-track.md.
"""

import math
import torch
from tensordict import TensorDict
from environments.common.plant import TensorPlant, TensorRandom
from environments.common.dynamics import COMPUTE_DTYPE, inverse_rotate
from algorithms.baselines.baselines import QuadXTrackKFBaseline
from environments.common.residual import ResidualActionMixin
from environments.common.base_env import BaseEnv
from environments.common.domain_randomization import (
    apply_static_perturbation,
    apply_staged_domain_randomization,
    stage_domain_randomization,
    resolve_domain_randomize,
)

# ---- camera / geometry -----------------------------------------------------
FOV_HALF_DEG = 30.0
SENSOR_RANGE_MIN = 1.5  # m
SENSOR_RANGE_MAX = 12.0  # m
POS_NOISE_STD = 0.15  # m, per axis
ALT_REF = 6.0  # m, commanded camera altitude
REF_OFFSET_XY = (1.5, 0.0)  # m, fixed horizontal offset of the reference point
TARGET_Z = 0.15  # m, ground vehicle antenna height
TARGET_SPAWN_MIN = 0.5  # m, initial horizontal distance from the vehicle
TARGET_SPAWN_MAX = 2.0  # m
TARGET_AREA_RADIUS = 15.0  # m, the target reflects off this circle
BOUNDS_RADIUS = 30.0  # m, vehicle out-of-bounds termination

# ---- target motion schedule ------------------------------------------------
NUM_SEGMENTS = 12
SEG_DURATION_MIN, SEG_DURATION_MAX = 2.0, 5.0  # s
SEG_SPEED_MIN, SEG_SPEED_MAX = 0.4, 1.2  # m/s
SEG_TURN_MIN, SEG_TURN_MAX = 0.3, 1.0  # rad/s
MODE_STRAIGHT, MODE_TURN, MODE_STOP = 0, 1, 2

# ---- static line-of-sight occluders: (x, y, radius, height) -----------------
OCCLUDERS = (
    (4.5, 3.0, 1.0, 5.0),
    (-3.5, 5.5, 1.2, 6.0),
    (6.0, -4.0, 1.0, 4.5),
    (-6.0, -3.0, 1.1, 5.5),
    (1.0, -6.5, 1.0, 4.0),
    (-1.5, 8.5, 1.0, 6.5),
)

# The Crazyflie-class airframe is modelled as a sphere for obstacle collision:
# the cf2x body box is 0.09 m and the propeller tips sweep a ~0.065 m radius,
# so 0.08 m covers the airframe and prop disc with a small contact margin.
UAV_COLLISION_RADIUS = 0.08

# ---- reward -----------------------------------------------------------------
VIS_BONUS = 0.10
LOST_PENALTY = 0.10
TRACK_GAIN = 2.0  # potential weight on the reference-offset error (2026-11-17
# calibration; restores the old per-step gradient order, range ~28).
ALT_GAIN = 0.4  # potential weight on the altitude error (same calibration)
ACTION_GAIN = 0.002
CRASH_PENALTY = 10.0
SUCCESS_VISIBLE_FRACTION = 0.85
MAX_STEPS = 1200  # 30 s at 40 Hz


def _occluded(p_uav, p_tgt):
    """(n,) bool: any static cylinder intersects the UAV-target line of sight."""
    ux, uy, uz = p_uav.unbind(-1)
    dx, dy, dz = (p_tgt - p_uav).unbind(-1)
    a = dx * dx + dy * dy
    a_safe = a.clamp_min(1e-12)
    vertical = a <= 1e-12
    blocked = torch.zeros_like(ux, dtype=torch.bool)
    for cx, cy, radius, height in OCCLUDERS:
        ox = ux - cx
        oy = uy - cy
        b = ox * dx + oy * dy
        c_val = ox * ox + oy * oy - radius * radius
        disc = b * b - a * c_val
        sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
        t_lo = ((-b - sqrt_disc) / a_safe).clamp(0.0, 1.0)
        t_hi = ((-b + sqrt_disc) / a_safe).clamp(0.0, 1.0)
        t_lo = torch.where(vertical, torch.zeros_like(t_lo), t_lo)
        t_hi = torch.where(vertical, torch.ones_like(t_hi), t_hi)
        xy_hit = torch.where(vertical, c_val < 0.0, (disc > 0.0) & (t_hi > t_lo))
        z0 = uz + t_lo * dz
        z1 = uz + t_hi * dz
        z_hit = (torch.minimum(z0, z1) < height) & (torch.maximum(z0, z1) > 0.0)
        blocked |= xy_hit & z_hit
    return blocked


def _cylinder_collision(p, uav_radius=UAV_COLLISION_RADIUS):
    """(n,) bool: the UAV sphere (radius ``uav_radius``) intersects any static
    vertical cylinder in ``OCCLUDERS`` (axis along z, grounded at z=0).

    Sphere-vs-finite-cylinder test: for each cylinder the closest point on its
    surface to the UAV centre is found by clamping z to [0, h] and, when the
    horizontal projection falls outside the radius, projecting onto the rim;
    collision when that distance is below the UAV radius.
    """
    px, py, pz = p.unbind(-1)
    hit = torch.zeros_like(px, dtype=torch.bool)
    r2 = uav_radius * uav_radius
    for cx, cy, radius, height in OCCLUDERS:
        dx, dy = px - cx, py - cy
        dxy = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-9)
        zc = pz.clamp(0.0, height)
        inside_xy = dxy <= radius
        # closest point on the cylindrical surface
        sx = torch.where(inside_xy, px, cx + radius * dx / dxy)
        sy = torch.where(inside_xy, py, cy + radius * dy / dxy)
        sz = zc
        dist2 = (px - sx) ** 2 + (py - sy) ** 2 + (pz - sz) ** 2
        hit |= dist2 < r2
    return hit


class QuadXTrackEnv(BaseEnv, ResidualActionMixin):
    """QuadX multirotor cooperative-ground-target tracking RL environment.

    Task objective: keep a cooperative ground vehicle inside a nadir-stabilized
    camera's FOV while holding a fixed standoff offset and a fixed altitude.
    The target drives on a 15 m radius area with straight, turning and stop-
    and-go segments. Observation is a flat float32 tensor (25 dims) containing
    body angular velocity (3), quaternion wxyz (4), body-frame velocity (3),
    world position (3), last physical action (4), per-rotor throttle (4),
    visible target measurement relative to the vehicle in world axes (3, zero
    when invisible), and a visibility flag (1). Actions are 4-D: roll, pitch,
    yaw rate commands [-pi, pi] rad/s and collective throttle [0, 1], mapped
    affinely from [-1, 1]. Termination on ground contact or |p| > 30 m;
    truncation at 1200 policy steps (30 s). The vehicle is a 27 g Crazyflie-
    class quadrotor. Domain randomization covers thrust (0.80, 1.20) and mass
    (0.85, 1.15).
    """

    # public device-side constants (the classical baseline reads these at
    # construction, like every other baseline in the suite)
    ALT_REF = ALT_REF
    REF_OFFSET_XY = REF_OFFSET_XY
    FOV_HALF_DEG = FOV_HALF_DEG
    SENSOR_RANGE_MIN = SENSOR_RANGE_MIN
    SENSOR_RANGE_MAX = SENSOR_RANGE_MAX
    POS_NOISE_STD = POS_NOISE_STD
    TARGET_Z = TARGET_Z
    TARGET_AREA_RADIUS = TARGET_AREA_RADIUS
    SUCCESS_VISIBLE_FRACTION = SUCCESS_VISIBLE_FRACTION
    conventional_controller = QuadXTrackKFBaseline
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
        "cg": 1.0,
        "cg_y": 1.0,
        "cg_z": 1.0,
        "inertia": 1.0,
        "inertia_x": 1.0,
        "inertia_y": 1.0,
        "inertia_z": 1.0,
    }
    # Same Crazyflie-class airframe as quadx (see multirotor/env.py for the
    # literature backing the +/-20% thrust / +/-15% mass ranges).
    DEFAULT_DOMAIN_RANDOMIZE = {"thrust": (0.80, 1.20), "mass": (0.85, 1.15)}

    bounds_radius = BOUNDS_RADIUS

    def __init__(self, num_envs=64, backend="cpu", seed=7, residual=False,
                 param_mismatch=None, domain_randomize=False, warmup_iterations=None,
                 max_dropout_s=None):
        """Initialize the QuadX tracking environment.

        Construct the Genesis-backed quadrotor plant at 40 Hz agent / 120 Hz
        control, allocate task buffers (target state, perception metrics,
        reward, reset, domain-randomization counters), and finalize with a
        reset().
        """
        if num_envs < 1:
            raise ValueError("n must be positive")
        self.num_envs = num_envs
        self.task_cfg = {
            "vehicle": "quadx",
            "task": "quadx_track",
            "num_envs": num_envs,
            "backend": backend,
            "implementation": "fully_tensorized",
            "task_defaults": "AerospaceRL quadx-track v1",
        }
        self.clip_actions = 1.0

        # same plant, rate-PID and solver guard as QuadX-Waypoints
        self.plant = TensorPlant(
            "quadx", num_envs, backend, seed, vel_clamp=(15.0, 30.0),
            warmup_iterations=warmup_iterations,
        )
        self.device = self.plant.device
        self.agent_hz = 40
        self.inner_steps = int(self.plant.control_hz // self.agent_hz)
        self.max_steps = MAX_STEPS
        self.max_episode_length = self.max_steps + 2
        self.num_actions = 4
        self.dt = 1.0 / self.agent_hz
        if max_dropout_s is not None and (not math.isfinite(max_dropout_s) or max_dropout_s < 0):
            raise ValueError("max_dropout_s must be finite and nonnegative")
        self.max_dropout_steps = (None if max_dropout_s is None
                                  else math.floor(max_dropout_s * self.agent_hz + 1e-9))
        self.action_low = torch.tensor(
            [-math.pi, -math.pi, -math.pi, 0.0], device=self.device, dtype=COMPUTE_DTYPE
        )
        self.action_high = torch.tensor(
            [math.pi, math.pi, math.pi, 0.8], device=self.device, dtype=COMPUTE_DTYPE
        )
        # a separate counter stream keeps the camera noise from perturbing the
        # plant's motor-noise sequence
        self.sensor_rng = TensorRandom(num_envs, self.device, seed + 7919)
        self.tan_fov = math.tan(math.radians(FOV_HALF_DEG))
        self.ref_offset = torch.tensor(REF_OFFSET_XY, device=self.device, dtype=COMPUTE_DTYPE)

        d = self.device

        def zeros(*s):
            return torch.zeros(*s, device=d, dtype=COMPUTE_DTYPE)

        self.action = zeros(num_envs, self.num_actions)
        self.reward = zeros(num_envs)
        self._phi_start = zeros(num_envs)
        self.count = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.terminated = torch.zeros(num_envs, device=d, dtype=torch.bool)
        self.truncated = self.terminated.clone()
        self.collision = self.terminated.clone()
        self.out_of_bounds = self.terminated.clone()
        self.complete = self.terminated.clone()
        self._observation = None
        self.obs_buf = None
        self.rew_buf = torch.zeros(num_envs, device=d, dtype=torch.float32)
        self.reset_buf = torch.zeros(num_envs, device=d, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.returns = zeros(num_envs)
        self.completed_returns = zeros(num_envs)
        self.completed_episodes = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.completed_successes = torch.zeros(num_envs, device=d, dtype=torch.long)

        # target kinematic state (reset-owned)
        self.target_pos = zeros(num_envs, 3)
        self.target_heading = zeros(num_envs)
        self.target_speed = zeros(num_envs)
        self.target_yaw_rate = zeros(num_envs)
        self.target_mode = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.target_seg_index = torch.zeros(num_envs, device=d, dtype=torch.long)
        self.target_seg_timer = zeros(num_envs)
        self.seg_mode = torch.zeros((num_envs, NUM_SEGMENTS), device=d, dtype=torch.long)
        self.seg_dur = zeros(num_envs, NUM_SEGMENTS)
        self.seg_speed = zeros(num_envs, NUM_SEGMENTS)
        self.seg_yaw = zeros(num_envs, NUM_SEGMENTS)

        # perception / metric accumulators (per current episode)
        self.vis = torch.zeros(num_envs, device=d, dtype=torch.bool)
        # per-step accumulators (persistent so a step segment updates them in place)
        self._active0 = torch.zeros(num_envs, device=d, dtype=torch.bool)
        self._crash = torch.zeros(num_envs, device=d, dtype=torch.bool)
        self.ep_visible = zeros(num_envs)
        self.ep_invisible = zeros(num_envs)
        self.ep_dropout = zeros(num_envs)
        self.ep_max_dropout = zeros(num_envs)
        self.ep_ref_err = zeros(num_envs)
        self.ep_full_sq = zeros(num_envs)
        self.ep_slant_range = zeros(num_envs)
        self.ep_off_nadir = zeros(num_envs)
        self.ep_recoveries = zeros(num_envs)
        self.ep_recovery_steps = zeros(num_envs)
        self.ep_visible_steps = zeros(num_envs)
        self.ep_path = zeros(num_envs)
        self.ep_fov_loss = zeros(num_envs)
        self.ep_range_loss = zeros(num_envs)
        self.ep_occlusion = zeros(num_envs)

        keys = (
            "visible_fraction",
            "lost_seconds",
            "max_dropout_seconds",
            "track_error",
            "full_track_rmse_m",
            "mean_target_range_m",
            "mean_off_nadir_deg",
            "recoveries",
            "recovered_dropout_seconds",
            "unrecovered_dropout",
            "no_visible_samples",
            "flight_distance",
            "collisions",
            "out_of_bounds",
            "timeouts",
            "fov_loss_steps",
            "range_loss_steps",
            "occlusion_steps",
        )
        self.completed_metrics = {k: zeros(num_envs) for k in keys}

        self._seed = seed
        self.extras = dict()
        self.cfg = dict(self.task_cfg)
        self.cfg["max_dropout_s"] = max_dropout_s
        self.cfg["visibility_geometry"] = dict(
            half_angle_deg=FOV_HALF_DEG, min_range_m=SENSOR_RANGE_MIN,
            max_range_m=SENSOR_RANGE_MAX, visible_fraction=SUCCESS_VISIBLE_FRACTION,
            camera="world_nadir", occluders=OCCLUDERS,
        )
        self.controller_design = {}
        apply_static_perturbation(self, param_mismatch)
        self._dr_counter = 0
        default_dr = self.DEFAULT_DOMAIN_RANDOMIZE
        if self.plant.realistic:
            default_dr = dict(default_dr)
            default_dr.update(
                {
                    "cg": (0.9, 1.1),
                    "cg_y": (0.9, 1.1),
                    "cg_z": (0.9, 1.1),
                    "inertia": (0.9, 1.1),
                    "inertia_x": (0.9, 1.1),
                    "inertia_y": (0.9, 1.1),
                    "inertia_z": (0.9, 1.1),
                }
            )
        self._domain_randomize = resolve_domain_randomize(domain_randomize, default_dr)
        self.cfg["domain_randomize"] = (
            dict(self._domain_randomize) if self._domain_randomize else None
        )
        self.residual = residual
        self._init_residual()
        self.reset()

    # ------------------------------------------------------------------ #
    # action mapping: identical to QuadX-Waypoints
    # ------------------------------------------------------------------ #
    def _scale_actions(self, actions):
        """Affinely map [-1, 1] policy actions onto the physical action bounds."""
        raw = actions.to(COMPUTE_DTYPE)
        # Guard against non-finite policy outputs: NaN.clamp == NaN, so a
        # diverged actor can otherwise push NaN through the action pipeline
        # into the motor solver and crash Genesis.
        raw = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
        raw = raw.clamp(-self.clip_actions, self.clip_actions)
        return self.action_low + (raw + 1) * 0.5 * (self.action_high - self.action_low)

    # ------------------------------------------------------------------ #
    # cooperative ground target
    # ------------------------------------------------------------------ #
    def _advance_target(self, mask):
        """Advance the target by one policy period on active replicas."""
        t = self.target_pos
        moving = self.target_mode != MODE_STOP
        speed = torch.where(moving, self.target_speed, torch.zeros_like(self.target_speed))
        heading = self.target_heading
        vx = speed * torch.cos(heading)
        vy = speed * torch.sin(heading)
        nx = torch.where(mask, t[:, 0] + vx * self.dt, t[:, 0])
        ny = torch.where(mask, t[:, 1] + vy * self.dt, t[:, 1])
        nz = t[:, 2]
        heading = torch.where(mask, heading + self.target_yaw_rate * self.dt, heading)
        # reflect off the circular operating area so a 30 s episode cannot
        # drive the target (and the chase) outside the vehicle's flight bounds
        rad = torch.sqrt(nx * nx + ny * ny).clamp_min(1e-9)
        outside = mask & (rad > TARGET_AREA_RADIUS)
        normal = torch.stack((nx / rad, ny / rad), -1)
        scale = torch.where(outside, TARGET_AREA_RADIUS / rad, torch.ones_like(rad))
        nx, ny = nx * scale, ny * scale
        dvec = torch.stack((torch.cos(heading), torch.sin(heading)), -1)
        dot = (dvec * normal).sum(-1)
        dvec = torch.where(outside[:, None], dvec - 2.0 * dot[:, None] * normal, dvec)
        heading = torch.where(outside, torch.atan2(dvec[:, 1], dvec[:, 0]), heading)
        self.target_pos.copy_(torch.stack((nx, ny, nz), -1))
        self.target_heading.copy_(heading)

        # segment timer / schedule switch (at most one boundary per 25 ms step)
        timer = torch.where(mask, self.target_seg_timer - self.dt, self.target_seg_timer)
        switch = mask & (timer <= 0.0)
        nxt = (self.target_seg_index + switch.to(torch.long)).clamp_max(NUM_SEGMENTS - 1)
        idx = nxt[:, None]
        mode = self.seg_mode.gather(1, idx).squeeze(1)
        dur = self.seg_dur.gather(1, idx).squeeze(1)
        spd = self.seg_speed.gather(1, idx).squeeze(1)
        yaw = self.seg_yaw.gather(1, idx).squeeze(1)
        self.target_seg_index.copy_(torch.where(switch, nxt, self.target_seg_index))
        self.target_seg_timer.copy_(torch.where(switch, dur, timer))
        self.target_mode.copy_(torch.where(switch, mode, self.target_mode))
        self.target_speed.copy_(torch.where(switch, spd, self.target_speed))
        self.target_yaw_rate.copy_(torch.where(switch, yaw, self.target_yaw_rate))

    # ------------------------------------------------------------------ #
    # geometric perception
    # ------------------------------------------------------------------ #
    def _perception(self, mask):
        """Visibility, loss causes and the (possibly noisy) relative measurement."""
        p, _, _, _ = self.plant.state()
        tp = self.target_pos
        rel = tp - p
        dh = rel[:, :2].norm(dim=-1)
        d3 = rel.norm(dim=-1)
        dz = p[:, 2] - tp[:, 2]
        in_fov = (dz > 0.0) & (dh <= dz * self.tan_fov)
        in_range = (d3 >= SENSOR_RANGE_MIN) & (d3 <= SENSOR_RANGE_MAX)
        occ = _occluded(p, tp)
        vis = mask & in_fov & in_range & ~occ
        noise = (
            torch.stack([self.sensor_rng.normal(vis, 0.0) for _ in range(3)], -1) * POS_NOISE_STD
        )
        rel_meas = torch.where(vis[:, None], tp + noise - p, torch.zeros_like(rel))
        return vis, in_fov, in_range, occ, rel_meas

    def _build_observation(self, mask, rel_meas, vis):
        p, q, v, w = self.plant.state()
        wb = inverse_rotate(q, w)
        vb = inverse_rotate(q, v)
        observation = torch.cat(
            (
                wb,
                q[:, 1:],
                q[:, :1],
                vb,
                p,
                self.action,
                self.plant.auxiliary(),
                rel_meas,
                vis.to(COMPUTE_DTYPE)[:, None],
            ),
            -1,
        )
        if self._observation is None:
            self._observation = observation.clone()
        else:
            self._observation.copy_(torch.where(mask[:, None], observation, self._observation))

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

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #
    def step(self, actions):
        """Advance one policy step through inner control steps.

        Scale actions, advance the cooperative target, run the plant controller
        and physics substeps, evaluate camera perception (FOV, range, occlusion),
        accumulate reward and per-episode tracking metrics, and return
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
            self._control_step(restore)
        term_out, trunc_out, done, time_outs = self._step_end()
        # Fresh tensors per step, as before: callers may keep them.
        term_out, trunc_out = term_out.clone(), trunc_out.clone()
        self.reset_buf = done = done.clone()
        self.extras["time_outs"] = time_outs.clone()
        self.extras["terminal_observations"] = self._terminal_obs_td

        done_any = bool(done.any())
        # Boolean-indexed means over the finishing replicas (kept eager: a
        # masked full-width sum would reorder these float reductions).
        if done_any:
            n = done.sum().clamp_min(1)
            steps = self.count[done].to(COMPUTE_DTYPE).clamp_min(1)
            lengths = self.count.to(COMPUTE_DTYPE).clamp_min(1)
            values = dict(
                visible_fraction=self.ep_visible / lengths,
                lost_seconds=self.ep_invisible * self.dt,
                max_dropout_seconds=self.ep_max_dropout * self.dt,
                track_error=self.ep_ref_err / self.ep_visible_steps.clamp_min(1),
                full_track_rmse_m=(self.ep_full_sq / lengths).sqrt(),
                mean_target_range_m=self.ep_slant_range / lengths,
                mean_off_nadir_deg=(self.ep_off_nadir / lengths).rad2deg(),
                recoveries=self.ep_recoveries,
                recovered_dropout_seconds=self.ep_recovery_steps * self.dt,
                unrecovered_dropout=self.ep_dropout > 0,
                no_visible_samples=self.ep_visible_steps == 0,
                flight_distance=self.ep_path,
                collisions=self.collision,
                out_of_bounds=self.out_of_bounds,
                timeouts=self.truncated & ~self.complete,
                fov_loss_steps=self.ep_fov_loss,
                range_loss_steps=self.ep_range_loss,
                occlusion_steps=self.ep_occlusion,
            )
            for key, value in values.items():
                self.completed_metrics[key].add_(torch.where(done, value, 0.0))
            self.extras["episode"] = {
                "success_rate": (done & self.complete).to(COMPUTE_DTYPE).sum() / n,
                "visible_fraction": (self.ep_visible[done] / steps).mean(),
                "lost_seconds": (self.ep_invisible[done] * self.dt).mean(),
                "max_dropout_seconds": self.ep_max_dropout[done].mean() * self.dt,
                "full_track_rmse_m": values["full_track_rmse_m"][done].mean(),
                "track_error": (
                    self.ep_ref_err[done] / self.ep_visible_steps[done].clamp_min(1)
                ).mean(),
                "flight_distance": self.ep_path[done].mean(),
                "collision_rate": (done & self.collision).to(COMPUTE_DTYPE).sum() / n,
            }
        else:
            self.extras.pop("episode", None)

        if done_any:
            self.reset_idx(self.reset_buf, nonempty=True)
        self._update_observation()
        return self.get_observations(), self.rew_buf, term_out, trunc_out, self.extras

    def _aux_potential(self, p):
        """State potential of the auxiliary tracking/altitude terms.

        The visibility bonus stays a per-step task reward; the reference-offset
        and altitude errors are potential-based, so their episode sum
        telescopes to Phi(s_T) - Phi(s_0).
        """
        ref_err = ((self.target_pos[:, :2] + self.ref_offset) - p[:, :2]).norm(dim=-1)
        alt_err = p[:, 2] - ALT_REF
        return -TRACK_GAIN * ref_err - ALT_GAIN * alt_err * alt_err

    def _step_begin(self, actions):
        """Map the action, advance the target and open the step's accumulators."""
        physical = self._scale_actions(actions)
        self.action.copy_(physical)
        self._active0.copy_(~(self.terminated | self.truncated))
        p0, _, _, _ = self.plant.state()
        self._phi_start.copy_(self._aux_potential(p0))
        self._advance_target(self._active0)
        self.count += 1
        self._crash.zero_()

    def _control_step(self, restore):
        """One control step: mixer, physics substeps, collision/bounds events."""
        active = ~(self.terminated | self.truncated)
        self.plant.clear_contacts()
        self.plant.controller(self.action, active)
        for _ in range(self.plant.physics_per_control):
            self.plant.physics_step(self.action, active, restore=restore)
        p, _, v, _ = self.plant.state()
        collision = self.plant.ground_contact
        bounds = p.norm(dim=-1) > BOUNDS_RADIUS
        cyl_hit = _cylinder_collision(p)
        collision = collision | cyl_hit
        term = collision | bounds
        self._crash |= term & active
        self.terminated |= term & active
        self.collision |= collision & active
        self.out_of_bounds |= bounds & active


    def _step_end(self):
        """Time limit, perception, reward and episode bookkeeping."""
        # the time limit is applied after the full control step
        active = ~(self.terminated | self.truncated)
        timeout = (self.count >= self.max_steps) & active
        self.truncated |= timeout

        # perception and the step reward, evaluated on surviving replicas
        alive = active
        vis, in_fov, in_range, occ, rel_meas = self._perception(alive)
        vis_eff = vis & alive
        self.vis.copy_(torch.where(self._active0, vis_eff, self.vis))
        self._build_observation(self._active0, rel_meas, vis_eff)
        p, _, v, _ = self.plant.state()
        ref_err = ((self.target_pos[:, :2] + self.ref_offset) - p[:, :2]).norm(dim=-1)
        phi_delta = self._aux_potential(p) - self._phi_start
        # Gate the target-dependent tracking potential by visibility so hidden
        # target state never leaks through the reward channel.
        aux_term = torch.where(vis_eff, phi_delta, torch.zeros_like(phi_delta))
        self.reward.copy_(
            torch.where(
                self._active0,
                VIS_BONUS * vis_eff.to(COMPUTE_DTYPE)
                - LOST_PENALTY * (alive & ~vis_eff).to(COMPUTE_DTYPE)
                + aux_term
                - ACTION_GAIN * self.action.square().sum(-1)
                - CRASH_PENALTY * self._crash.to(COMPUTE_DTYPE),
                torch.zeros_like(self.reward),
            )
        )

        # per-episode metric accumulation (surviving steps only)
        self.ep_visible += vis_eff.to(COMPUTE_DTYPE)
        self.ep_invisible += (alive & ~vis_eff).to(COMPUTE_DTYPE)
        # Truth-based diagnostics never feed observations or rewards. Count
        # missed frames in whole ticks to avoid dropout threshold drift.
        self.ep_full_sq += torch.where(self._active0, ref_err.square(), 0.0)
        separation = p - self.target_pos
        angle = torch.atan2(separation[:, :2].norm(dim=-1), separation[:, 2])
        self.ep_slant_range += torch.where(self._active0, separation.norm(dim=-1), 0.0)
        self.ep_off_nadir += torch.where(self._active0, angle, 0.0)
        recovered = vis_eff & (self.ep_dropout > 0)
        self.ep_recoveries += recovered.to(COMPUTE_DTYPE)
        self.ep_recovery_steps += torch.where(recovered, self.ep_dropout, 0.0)
        self.ep_dropout.copy_(
            torch.where(
                alive,
                torch.where(vis_eff, torch.zeros_like(self.ep_dropout), self.ep_dropout + 1),
                self.ep_dropout,
            )
        )
        self.ep_max_dropout.copy_(
            torch.where(
                alive,
                torch.maximum(self.ep_max_dropout, self.ep_dropout),
                self.ep_max_dropout,
            )
        )
        self.ep_ref_err += torch.where(vis_eff, ref_err, torch.zeros_like(ref_err))
        self.ep_visible_steps += vis_eff.to(COMPUTE_DTYPE)
        self.ep_path += torch.where(
            self._active0, v.norm(dim=-1) * self.dt, torch.zeros_like(self.ep_path)
        )
        self.ep_fov_loss += (alive & ~in_fov).to(COMPUTE_DTYPE)
        self.ep_range_loss += (alive & in_fov & ~in_range).to(COMPUTE_DTYPE)
        self.ep_occlusion += (alive & in_fov & in_range & occ).to(COMPUTE_DTYPE)

        # success = full visible-time fraction at the natural time limit, no crash
        vis_frac = self.ep_visible / self.count.to(COMPUTE_DTYPE).clamp_min(1)
        passed = timeout & (vis_frac >= SUCCESS_VISIBLE_FRACTION)
        if self.max_dropout_steps is not None:
            passed = passed & (self.ep_max_dropout <= self.max_dropout_steps)
        self.complete |= passed

        done = self.terminated | self.truncated
        self.rew_buf.copy_(self.reward)
        self.episode_length_buf += 1
        self.returns += self.reward
        self.completed_returns += torch.where(done, self.returns, 0.0)
        self.completed_episodes += done.to(torch.long)
        self.completed_successes += (done & self.complete).to(torch.long)
        term_out, trunc_out = self.terminated.clone(), self.truncated.clone()

        time_outs = self.truncated & ~self.terminated
        self._cache_terminal_observations()
        return term_out, trunc_out, done, time_outs

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #
    def _apply_perturbation(self, name, scale):
        """Scale a live plant parameter; called by the DR helper."""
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
        spawn = torch.zeros_like(p)
        spawn[:, 2] = ALT_REF
        rotation = torch.zeros_like(q)
        rotation[:, 0] = 1.0
        self.plant.set_state(
            torch.where(mask[:, None], spawn, p),
            torch.where(mask[:, None], rotation, q),
            torch.where(mask[:, None], torch.zeros_like(v), v),
            torch.where(mask[:, None], torch.zeros_like(w), w),
        )
        self.count.masked_fill_(mask, 0)
        self.terminated.masked_fill_(mask, False)
        self.truncated.masked_fill_(mask, False)
        self.collision.masked_fill_(mask, False)
        self.out_of_bounds.masked_fill_(mask, False)
        self.complete.masked_fill_(mask, False)
        self.action.masked_fill_(mask[:, None], 0.0)
        self.plant.zero(mask)

        # target spawn inside the camera footprint + a full segment schedule;
        # one uniform draw for everything, reset-masked (inactive replicas do
        # not consume random numbers)
        width = 3 + 5 * NUM_SEGMENTS
        u = self.plant.rng.uniform(width, mask)
        radius = TARGET_SPAWN_MIN + u[:, 0] * (TARGET_SPAWN_MAX - TARGET_SPAWN_MIN)
        angle = u[:, 1] * 2.0 * math.pi
        heading = u[:, 2] * 2.0 * math.pi
        seg = u[:, 3:].unflatten(-1, (NUM_SEGMENTS, 5))
        mode = (seg[..., 0] * 3.0).clamp(0.0, 2.0).to(torch.long)
        dur = SEG_DURATION_MIN + seg[..., 1] * (SEG_DURATION_MAX - SEG_DURATION_MIN)
        speed = SEG_SPEED_MIN + seg[..., 2] * (SEG_SPEED_MAX - SEG_SPEED_MIN)
        turn = SEG_TURN_MIN + seg[..., 3] * (SEG_TURN_MAX - SEG_TURN_MIN)
        turn = torch.where(seg[..., 4] > 0.5, turn, -turn)
        speed = torch.where(mode == MODE_STOP, torch.zeros_like(speed), speed)
        turn = torch.where(mode == MODE_TURN, turn, torch.zeros_like(turn))
        self.seg_mode.copy_(torch.where(mask[:, None], mode, self.seg_mode))
        self.seg_dur.copy_(torch.where(mask[:, None], dur, self.seg_dur))
        self.seg_speed.copy_(torch.where(mask[:, None], speed, self.seg_speed))
        self.seg_yaw.copy_(torch.where(mask[:, None], turn, self.seg_yaw))

        target = torch.stack(
            (
                radius * torch.cos(angle),
                radius * torch.sin(angle),
                torch.full_like(radius, TARGET_Z),
            ),
            -1,
        )
        self.target_pos.copy_(torch.where(mask[:, None], target, self.target_pos))
        self.target_heading.copy_(torch.where(mask, heading, self.target_heading))
        self.target_mode.copy_(torch.where(mask, mode[:, 0], self.target_mode))
        self.target_speed.copy_(torch.where(mask, speed[:, 0], self.target_speed))
        self.target_yaw_rate.copy_(torch.where(mask, turn[:, 0], self.target_yaw_rate))
        self.target_seg_index.masked_fill_(mask, 0)
        self.target_seg_timer.copy_(torch.where(mask, dur[:, 0], self.target_seg_timer))

        self.ep_visible.masked_fill_(mask, 0.0)
        self.ep_invisible.masked_fill_(mask, 0.0)
        self.ep_dropout.masked_fill_(mask, 0.0)
        self.ep_max_dropout.masked_fill_(mask, 0.0)
        self.ep_ref_err.masked_fill_(mask, 0.0)
        self.ep_full_sq.masked_fill_(mask, 0.0)
        self.ep_slant_range.masked_fill_(mask, 0.0)
        self.ep_off_nadir.masked_fill_(mask, 0.0)
        self.ep_recoveries.masked_fill_(mask, 0.0)
        self.ep_recovery_steps.masked_fill_(mask, 0.0)
        self.ep_visible_steps.masked_fill_(mask, 0.0)
        self.ep_path.masked_fill_(mask, 0.0)
        self.ep_fov_loss.masked_fill_(mask, 0.0)
        self.ep_range_loss.masked_fill_(mask, 0.0)
        self.ep_occlusion.masked_fill_(mask, 0.0)

        # settle the vehicle, then seed the observation with the first
        # (guaranteed in-footprint) measurement
        self.plant.warmup(mask, nonempty=nonempty)
        vis, _, _, _, rel_meas = self._perception(mask)
        self.vis.copy_(torch.where(mask, vis, self.vis))
        self._build_observation(mask, rel_meas, vis)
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
