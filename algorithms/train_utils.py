"""Shared machinery for the per-task training entries (train_<task>.py).

Importing requires only the repository root on sys.path (so `algorithms.*` and
`environments.common.*`, including the vendored
`environments.common.original_pyflyt.*` sources, resolve).

`run_training()` drives the rsl-rl PPO loop with the checkpoint handling and
run reporting of the original train.py. All run parameters are passed in as
plain constants from the per-task entry files -- nothing is read from the
command line -- and the PPO/model configuration defaults are shared across
tasks so results stay directly comparable; an entry pins only the variables
under test.
"""

import copy
import json
import math
import shutil
import time
from pathlib import Path

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner


def _warmup_cosine_decay(step, init, peak, end, warmup_steps, decay_steps):
    """Linear warmup from ``init`` to ``peak`` over ``warmup_steps``, then a
    cosine decay from ``peak`` to ``end`` over the remaining ``decay_steps``.

    Used by PPO's opt-in ``lr_cosine`` schedule.
    """
    if step < warmup_steps:
        return init + (peak - init) * step / max(warmup_steps, 1)
    progress = min((step - warmup_steps) / max(decay_steps - warmup_steps, 1), 1.0)
    return end + 0.5 * (peak - end) * (1 + math.cos(math.pi * progress))


class RslVecEnv(VecEnv):
    """Adapts the project envs' 5-tuple step (obs, rew, terminated, truncated,
    extras) to the 4-tuple (obs, rew, dones, extras) rsl_rl expects.
    dones = terminated | truncated, identical to the env's internal reset_buf;
    timeout bootstrapping still flows through extras['time_outs'] untouched."""

    def __init__(self, env):
        self.__dict__["env"] = env  # bypass __getattr__ during construction
        self._obs_buffers = None
        self._obs_signature = None
        self._obs_slot = 0

    def _own_observations(self, obs):
        # Main reuses the environment's observation storage. RSL retains s_t
        # until after env.step, so keep it alive while filling s_(t+1). These
        # two buffers are borrowed through one following step, not full history.
        signature = (torch.is_inference_mode_enabled(),
                     tuple((key, tuple(value.shape), value.dtype, value.device)
                           for key, value in obs.items()))
        if signature != self._obs_signature:
            self._obs_buffers = [obs.clone(), obs.clone()]
            self._obs_signature = signature
            self._obs_slot = 0
        else:
            self._obs_slot = 1 - self._obs_slot
            self._obs_buffers[self._obs_slot].copy_(obs)
        return self._obs_buffers[self._obs_slot]

    def get_observations(self):
        return self._own_observations(self.env.get_observations())

    def step(self, actions):
        obs, rew, term, trunc, extras = self.env.step(actions)
        return self._own_observations(obs), rew, term | trunc, extras

    def __getattr__(self, name):
        return getattr(self.env, name)


def _actor_std(runner):
    dist = runner.alg.actor.distribution
    with torch.no_grad():
        if hasattr(dist, "log_std_param"):
            return float(dist.log_std_param.exp().mean())
        if hasattr(dist, "std_param"):
            return float(dist.std_param.mean())
        # BetaDistribution: std = sqrt(alpha*beta / ((alpha+beta)^2*(alpha+beta+1)))
        # scaled by range; report the mean unscaled std as a proxy.
        if hasattr(dist, "_alpha") and getattr(dist, "_alpha", None) is not None:
            a = dist._alpha.mean()
            b = dist._beta.mean()
            var = (a * b) / ((a + b) ** 2 * (a + b + 1))
            return float(var.sqrt() * getattr(dist, "_range_scale", 2.0))
    return float("nan")


def build_cfg(
    *,
    lr_schedule="fixed",
    learning_rate=0.001,
    desired_kl=0.01,
    entropy_coef=0.001,
    init_std=0.5,
    gamma=0.99,
    lam=0.95,
    num_steps_per_env=32,
    num_learning_epochs=4,
    num_mini_batches=4,
    clip_param=0.2,
    value_loss_coef=1.0,
    max_grad_norm=1.0,
    use_clipped_value_loss=True,
    normalize_advantage_per_mini_batch=False,
    kl_anchor_coef=0.0,
    kl_anchor_decay_updates=0,
    distribution="beta",
):
    """PPO/model config, identical for every task (fair-comparison baseline).

    Keyword overrides exist so a task entry can vary exactly the variables
    under test while everything else stays at the shared defaults.

    Actor and critic are the 2x128 tanh MLP (rsl-rl MLPModel) with running-
    stats EmpiricalNormalization.

    Shared lr defaults follow the 2026-10-20 tuning history: the KL-adaptive
    schedule is the project-wide pathology (rides its 1e-2 ceiling on
    rendezvous/satellite, slams to its 1e-5 floor on fixedwing, thrashes
    1e-5..8.65e-4 elsewhere) and fixed 3e-4 stalls from scratch (quadx stuck
    at -377 with 0% success, results/quadx_sweep). Fixed 1e-3 is the A/B
    winner on every task where the two were compared (quadx 300-update sweep,
    fixedwing 150-update A/B, docking, rendezvous), so it is the shared
    default; the shipped entries pin their per-task proven optimum
    (quadx/fixedwing/rocket/satellite/rendezvous/docking/missile fixed 3e-4,
    transfer fixed 2.5e-4)."""
    distribution = distribution.lower()
    if distribution == "beta":
        # Bounded action space: Beta(alpha, beta) rescaled to [-1, 1].
        # init_std is accepted for back-compat but has no effect on Beta.
        distribution_cfg = {
            "class_name": "BetaDistribution",
            "action_range": (-1.0, 1.0),
        }
    elif distribution == "gaussian":
        distribution_cfg = {
            "class_name": "GaussianDistribution",
            "init_std": init_std,
            "std_type": "log",
        }
    else:
        raise ValueError(f"unknown distribution {distribution!r}; use 'beta' or 'gaussian'")
    actor = {
        "class_name": "MLPModel",
        "hidden_dims": [128, 128],
        "activation": "tanh",
        "obs_normalization": True,
        "distribution_cfg": distribution_cfg,
    }
    critic = {
        "class_name": "MLPModel",
        "hidden_dims": [128, 128],
        "activation": "tanh",
        "obs_normalization": True,
    }
    algorithm = {
        "class_name": "PPO",
        "learning_rate": learning_rate,
        "num_learning_epochs": num_learning_epochs,
        "num_mini_batches": num_mini_batches,
        "schedule": lr_schedule,
        "desired_kl": desired_kl,
        "entropy_coef": entropy_coef,
        "gamma": gamma,
        "lam": lam,
        "clip_param": clip_param,
        "value_loss_coef": value_loss_coef,
        "max_grad_norm": max_grad_norm,
        "use_clipped_value_loss": bool(use_clipped_value_loss),
        "normalize_advantage_per_mini_batch": bool(normalize_advantage_per_mini_batch),
    }
    if kl_anchor_coef > 0:
        # Optimization ablation: freeze the BC actor as a KL target.  The
        # class lives in this repo, resolved by rsl-rl's qualified-name path.
        algorithm["class_name"] = "algorithms.ppo.kl_anchor:KLAnchorPPO"
        algorithm["kl_anchor_coef"] = float(kl_anchor_coef)
        algorithm["kl_anchor_decay_updates"] = int(kl_anchor_decay_updates)
    return {
        "num_steps_per_env": num_steps_per_env,
        "save_interval": 10_000_000,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": actor,
        "critic": critic,
        "algorithm": algorithm,
        "logger": "tensorboard",
    }


def _install_async_episode_logger(runner):
    """Keep rsl_rl's per-step episode bookkeeping device-side.

    ``Logger.process_env_step`` runs once per env step and calls
    ``.cpu().numpy().tolist()`` on the completed rows, i.e. a full host
    synchronisation inside the rollout loop.  Completions are instead written
    into fixed ``(num_steps_per_env, num_envs)`` mask/reward/length buffers with
    boolean-mask writes (no ``nonzero()``, no per-step list building), then
    selected and copied to the host once per update in ``Logger.log``.

    The writer check lives *inside* the replacement: rsl_rl creates the
    ``Logger`` in ``OnPolicyRunner.__init__`` but only creates ``writer`` when
    ``learn()`` calls ``init_logging_writer()``, so gating the installation on
    ``writer`` would silently keep the original per-step path for first runs.
    """
    logger = getattr(runner, "logger", None)
    if logger is None:
        return

    capacity = max(int(logger.cfg.get("num_steps_per_env", 1)), 1)
    num_envs = int(getattr(logger, "num_envs", logger.cur_reward_sum.shape[0]))
    device = logger.device
    has_intrinsic = hasattr(logger, "cur_ereward_sum")

    state = {"idx": 0, "intrinsic": False}
    done_buf = torch.zeros((capacity, num_envs), dtype=torch.bool, device=device)
    rew_buf = torch.zeros((capacity, num_envs), dtype=torch.float, device=device)
    len_buf = torch.zeros((capacity, num_envs), dtype=torch.float, device=device)
    if has_intrinsic:
        erew_buf = torch.zeros_like(rew_buf)
        irew_buf = torch.zeros_like(rew_buf)
    orig_log = logger.log

    def _flush():
        """Select the completed rows and copy them to the host once."""
        idx = state["idx"]
        if idx == 0:
            return
        mask = done_buf[:idx].reshape(-1)
        logger.rewbuffer.extend(rew_buf[:idx].reshape(-1)[mask].cpu().tolist())
        logger.lenbuffer.extend(len_buf[:idx].reshape(-1)[mask].cpu().tolist())
        if state["intrinsic"]:
            logger.erewbuffer.extend(erew_buf[:idx].reshape(-1)[mask].cpu().tolist())
            logger.irewbuffer.extend(irew_buf[:idx].reshape(-1)[mask].cpu().tolist())
            state["intrinsic"] = False
        state["idx"] = 0

    def process_env_step(rewards, dones, extras, intrinsic_rewards=None):
        if getattr(logger, "writer", None) is None:
            return
        if "episode" in extras:
            logger.ep_extras.append(extras["episode"])
        elif "log" in extras:
            logger.ep_extras.append(extras["log"])
        if intrinsic_rewards is not None:
            logger.cur_ereward_sum += rewards
            logger.cur_ireward_sum += intrinsic_rewards
            logger.cur_reward_sum += rewards + intrinsic_rewards
        else:
            logger.cur_reward_sum += rewards
        logger.cur_episode_length += 1
        # rsl_rl calls log() every num_steps_per_env; flush early only if not.
        if state["idx"] == capacity:
            _flush()
        idx = state["idx"]
        done = dones > 0
        done_buf[idx].copy_(done)
        rew_buf[idx].copy_(logger.cur_reward_sum)
        len_buf[idx].copy_(logger.cur_episode_length)
        if intrinsic_rewards is not None:
            erew_buf[idx].copy_(logger.cur_ereward_sum)
            irew_buf[idx].copy_(logger.cur_ireward_sum)
            state["intrinsic"] = True
        logger.cur_reward_sum[done] = 0
        logger.cur_episode_length[done] = 0
        if intrinsic_rewards is not None:
            logger.cur_ereward_sum[done] = 0
            logger.cur_ireward_sum[done] = 0
        state["idx"] = idx + 1

    def log(*args, **kwargs):
        _flush()
        return orig_log(*args, **kwargs)

    logger.process_env_step = process_env_step
    logger.log = log


def _save_runner(runner, path):
    """Save a runner even before the logger has been initialised (BC-only)."""
    logger = getattr(runner, "logger", None)
    if hasattr(logger, "writer") or not hasattr(runner, "alg"):
        # OnPolicyRunner with an initialised logger, or a runner that owns its
        # own save format (no ``alg`` attribute).
        runner.save(str(path))
    else:
        saved = runner.alg.save()
        saved["iter"] = runner.current_learning_iteration
        saved["infos"] = None
        torch.save(saved, str(path))


def run_training(
    task,
    env_cls,
    num_envs=64,
    updates=1000,
    seed=7,
    backend="gpu",
    resume=False,
    clean=True,
    out_dir=None,
    lr_decay_updates=None,
    lr_cosine=False,
    learning_rate_end=1.5e-4,
    freeze_obs_norm=False,
    lr_sigma_coupling=None,
    sigma_pin=None,
    algo="ppo",
    env_kwargs=None,
    bc_warmstart=None,
    env_wrapper=None,
    experiment_meta=None,
    extra_config=None,
    stage_updates=None,
    runner_init_hook=None,
    save_initial_checkpoint=False,
    bc_anchor=None,
    lr_warmup_updates=None,
    sigma_anneal_to=None,
    actor_freeze_updates=None,
    segment_updates=None,
    segment_hook=None,
    env_curriculum=None,
    performance=False,
    **algo_overrides,
):
    """Train one task end-to-end and write checkpoint.pt / run.json / config.json.

    env_kwargs: extra keyword arguments forwarded to the env constructor
    (e.g. the atmospheric tasks' wind disturbance config); None leaves
    every other task entry's call signature unchanged.

    lr_decay_updates: optional exponential lr half-life in updates (opt-in;
    None keeps the constant lr the other task entries use).

    lr_cosine (PPO only): warmup-cosine lr schedule. ``learning_rate_end``
    is the cosine floor. Applied at the START of each ``updates//100``
    learn-iteration chunk (the value at the chunk's START; the first chunk
    gets the schedule's step-0 value instead of the raw initial lr).

    freeze_obs_norm (PPO only): pin both empirical obs normalizers in eval
    mode after the checkpoint load -- EmpiricalNormalization.update() no-ops
    there, so a warm start's fitted input mapping cannot drift while PPO
    rollouts stream through. The pin is re-applied inside a wrapped
    alg.train_mode() because every learn() call recursively re-enables it.

    lr_sigma_coupling (PPO only): opt-in lr = k * sigma schedule, mutually
    exclusive with lr_decay_updates. The per-update mean policy drift scales
    as lr/sigma, so a fixed lr pushes the policy progressively harder as the
    exploration std anneals; after every 25-update chunk the lr is rewritten
    as k * mean action std to keep the drift rate constant. The coupling is
    applied once BEFORE the first chunk too -- at a pinned small sigma the
    uncoupled initial lr can sit in the collapse band (lr/sigma > ~3.3e-4).
    Gaussian-policy only: it reads the actor's ``log_std_param``, which the
    default ``BetaDistribution`` does not have.

    sigma_pin (PPO only): re-pin the exploration std to this value at every
    chunk (the entropy bonus and policy gradient otherwise drift it). With
    lr_sigma_coupling the lr follows the pinned sigma. Pinned sigma keeps the
    noisy-rollout objective aligned with greedy behavior: at sigma=0.5 the
    in-rollout success collapses and PPO's gradient chases noise (measured
    dose-response, 100-update gates: sigma 0.5 -> 12% greedy, 0.35 -> 46%,
    0.2 -> holds ~60-64%). Gaussian-policy only, like lr_sigma_coupling.

    algo: 'ppo' (default, rsl-rl OnPolicyRunner). Consumes the identical
    batched env protocol, checkpoint naming and reporting pipeline so results
    stay directly comparable across runs.

    bc_warmstart (PPO only): None disables; a dict enables the behavior-
    cloning warm start (algorithms/warmstart/bc_warmstart.py). Keys with defaults:
    'steps' (512 vectorized env steps of expert data by default; None collects
    one full episode horizon from the env's max_steps, which long-horizon tasks
    such as rocket require, collected ON the
    training env by driving the task's classical baseline controller (its
    ``conventional_controller``) directly through collect_expert), 'epochs'
    (100 supervised epochs), 'batch_size' (8192),
    'select' (optional dict; when set, full-episode data is reduced to the most
    informative transitions per replica -- episodes are located from the done
    mask, each is stratified into phases, and steps are ranked by the
    temporal-action-change (TSS) score with keyframe-neighbour clusters and a
    terminal-approach bonus for terminal tasks, or kept as stratified-uniform
    coverage for tracking tasks.  'drop_failed' (default True) removes expert
    episodes that did not succeed.  The exact full-trajectory returns are
    preserved for the critic; defaults to ``{'budget': 512, 'segments': 8}``
    with the method resolved per task), 'bc_val_fraction' (0.0 by default;
    withholds that fraction of replicas as a BC validation set -- monitoring
    only, no early stopping), 'lr' (1e-3, a separate Adam over the
    actor's parameters), 'gamma'
    (None -> the PPO config's gamma, used only for the critic's
    returns-to-go targets) and 'fit_critic' (True). The env's episode
    counters are zeroed and the env reset after collection so the PPO run's
    own reporting stays clean. Skipped when `resume` actually loads a
    checkpoint (the checkpoint would overwrite the warm start anyway).

    Extra keyword arguments are forwarded to ``build_cfg`` so a task entry can
    vary exactly the variables under test while everything else stays at the
    shared fair-comparison defaults.
    performance: opt-in CUDA tensor graphs/fusion for the existing task and
    BC and fixed-schedule MLP Beta PPO. Collection/BC optimize their own
    phases; PPO is configured after BC and checkpoint loading.
    """
    _t0 = time.perf_counter()
    torch.manual_seed(seed)
    root = Path(__file__).resolve().parents[1]  # repo root (this file: algorithms/train_utils.py)
    out = Path(out_dir) if out_dir is not None else root / "results" / task
    out.mkdir(parents=True, exist_ok=True)
    if not resume and clean:
        # Archive existing artifacts into a recoverable previous-* dir instead
        # of permanently deleting previous training runs.
        existing = [
            p for p in out.iterdir()
            if (
                p.name in {"checkpoint.pt", "run.json", "config.json", "params"}
                or p.match("model_*.pt")
                or p.match("events.out.tfevents.*")
                or p.match("eval*.json")
            )
        ]
        if existing:
            import tempfile
            archive = Path(tempfile.mkdtemp(prefix="previous-", dir=out))
            for artifact in existing:
                artifact.rename(archive / artifact.name)

    env_kwargs = dict(env_kwargs or {})
    # A saved rocket contract pins the physical variation and policy rate.
    # Resuming optimization must not silently change its physics/score.
    if resume and env_cls.__name__ == "RocketLandingEnv" and (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text()).get("env_kwargs") or {}
        for key, default in (("variation", "nominal"), ("agent_hz", 40)):
            value = saved.get(key, default)
            if key in env_kwargs and env_kwargs[key] != value:
                raise ValueError(f"Cannot change {key} while resuming; start a separate run")
            env_kwargs[key] = value
    if performance and backend == "gpu":
        # Process-global backend selection must precede the first env/scene.
        from algorithms.performance import configure_backend

        configure_backend()
    env = env_cls(num_envs=num_envs, backend=backend, seed=seed, **env_kwargs)
    base_env = env
    if env_wrapper is not None:
        # Residual / controller-prior experiments own a controller OUTSIDE the
        # env; the wrapper keeps the five-tuple step protocol intact.
        env = env_wrapper(env)
    if algo == "ppo":
        cfg = build_cfg(**algo_overrides)
        # OnPolicyRunner mutates cfg in place (resolving/popping class_name); pass a
        # deep copy so the dumped config.json stays a faithful training config.
        runner = OnPolicyRunner(
            RslVecEnv(env), copy.deepcopy(cfg), log_dir=str(out), device=str(env.device)
        )
        steps_per_iter = cfg["num_steps_per_env"]
    elif algo == "flash_sac":
        from algorithms.flash_sac import FlashSACRunner, get_flashsac_task_cfg

        cfg = get_flashsac_task_cfg(task, overrides=algo_overrides)
        steps_per_iter = int(cfg["num_steps_per_env"])
        runner = FlashSACRunner(
            RslVecEnv(env), copy.deepcopy(cfg), log_dir=str(out), device=str(env.device)
        )
    else:
        raise ValueError(f"unknown algo {algo!r} (expected 'ppo' or 'flash_sac')")
    if resume:
        cands = sorted(out.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        ckpt = cands[-1] if cands else out / "checkpoint.pt"
        if ckpt.exists():
            runner.load(str(ckpt))
            print(f"resumed from {ckpt}", flush=True)
            resumed = True
        else:
            print("no checkpoint found, training from scratch", flush=True)
            resumed = False
    else:
        resumed = False
    if runner_init_hook is not None and not resumed:
        # residual arms zero the actor's output layer so the untrained
        # deterministic residual is exactly zero; the hook never runs when
        # an existing checkpoint was actually resumed.
        hook_info = runner_init_hook(runner)
        if hook_info:
            experiment_meta = dict(experiment_meta or {})
            experiment_meta["runner_init_hook"] = hook_info
    cfg["env_kwargs"] = dict(env_kwargs)
    cfg["env_kwargs"].update(getattr(env, "benchmark_env_kwargs", {}))
    if "benchmark" in env.cfg:
        cfg["benchmark"] = env.cfg["benchmark"]
    if extra_config:
        cfg.update(copy.deepcopy(extra_config))
    if experiment_meta:
        cfg["experiment_meta"] = copy.deepcopy(experiment_meta)
    if hasattr(env, "physics_limits"):
        rho_t = getattr(env, "residual_rho", None)
        rho_val = rho_t.detach().cpu().tolist() if torch.is_tensor(rho_t) else rho_t
        cfg["residual"] = {
            "controller": getattr(env, "teacher_identity", None),
            "controller_design": getattr(env, "controller_design", {}),
            "variant": getattr(env, "variant", None),
            "authority": env.physics_limits(),
            "residual_rho": rho_val,
            "residual_squash": getattr(env, "residual_squash", "identity"),
            "phase_gate": getattr(env, "phase_gate", None),
        }
    # Persist the contract before training, including interrupted runs.
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    _init_seconds = time.perf_counter() - _t0
    if bc_warmstart:
        if algo not in ("ppo", "flash_sac"):
            raise ValueError(f"bc_warmstart is supported for ppo and flash_sac, got {algo!r}")
        if resumed:
            print("bc_warmstart skipped: a checkpoint was resumed", flush=True)
        elif algo == "flash_sac":
            from algorithms.warmstart.bc_warmstart import BC_DEFAULTS, collect_expert, save_bc_recipe

            bc_cfg = {**BC_DEFAULTS, **bc_warmstart}
            if bc_cfg.get("checkpoint"):
                runner.load(str(bc_cfg["checkpoint"]))
                bc_report = {
                    "initialization": "bc_checkpoint_loaded",
                    "checkpoint": str(bc_cfg["checkpoint"]),
                }
                print(f"[bc][flash_sac] loaded initialization from {bc_cfg['checkpoint']}", flush=True)
            else:
                steps_n = bc_cfg.get("steps") or int(getattr(env, "max_steps", 512))
                out_c = collect_expert(env, steps=steps_n)
                obs_seq, acts_seq, rews_seq, dones_seq = out_c[:4]
                term_seq = out_c[4] if len(out_c) > 4 else dones_seq
                # Exclude pure timeout auto-reset boundary steps (done & ~term) where
                # obs_seq[t+1] is the next episode's reset state rather than terminal_obs.
                valid_trans = ~(dones_seq[:-1].bool() & ~term_seq[:-1].bool())
                bc_report = runner.bc_pretrain(
                    obs_seq[:-1][valid_trans],
                    acts_seq[:-1][valid_trans],
                    rews_seq[:-1][valid_trans],
                    obs_seq[1:][valid_trans],
                    term_seq[:-1][valid_trans],
                    epochs=int(bc_cfg.get("epochs", 50)),
                    batch_size=int(bc_cfg.get("batch_size", 2048)),
                    lr=float(bc_cfg.get("lr", 1e-3)),
                    critic_warmup_steps=int(bc_cfg.get("critic_warmup_steps", 100)),
                )
                print(f"[bc][flash_sac] pretrain complete: {bc_report}", flush=True)
            bc_warmstart = {**bc_cfg, **bc_report}
            if bc_cfg.get("save_checkpoint"):
                runner.save(str(bc_cfg["save_checkpoint"]))
                save_bc_recipe(bc_cfg["save_checkpoint"], task, bc_cfg)
            env.reset()
            env.completed_episodes.zero_()
            env.completed_successes.zero_()
            env.completed_returns.zero_()
            for v in (getattr(env, "completed_metrics", None) or {}).values():
                v.zero_()
        else:
            from algorithms.warmstart.bc_warmstart import (
                BC_DEFAULTS,
                collect_expert,
                fit_behavior_cloning,
                resolve_bc_select,
                save_bc_recipe,
            )

            bc_cfg = {**BC_DEFAULTS, **bc_warmstart}
            if bc_cfg["gamma"] is None:
                bc_cfg["gamma"] = cfg["algorithm"]["gamma"]
            if bc_cfg.get("checkpoint"):
                # Reuse a BC-only checkpoint (same initialization for BC-only
                # and BC->PPO) instead of refitting the same data.
                runner.load(str(bc_cfg["checkpoint"]))
                bc_report = {
                    "initialization": "bc_checkpoint_loaded",
                    "checkpoint": str(bc_cfg["checkpoint"]),
                    "fit_critic": bool(bc_cfg["fit_critic"]),
                    "initial_output_std": _actor_std(runner),
                }
                print(f"[bc] loaded initialization from {bc_cfg['checkpoint']}", flush=True)
            elif bc_cfg.get("dataset"):
                from algorithms.warmstart.expert_dataset import (
                    load_expert_dataset,
                    split_dataset,
                    flatten_split,
                    merge_datasets,
                )

                paths = [bc_cfg["dataset"]] + list(bc_cfg.get("extra_datasets") or [])
                ds = load_expert_dataset(paths[0])
                if len(paths) > 1:
                    extra = [load_expert_dataset(p) for p in paths[1:]]
                    ds = merge_datasets([ds] + extra)
                    print(f"[bc] merged {len(paths)} datasets: {paths}", flush=True)
                split_name = bc_cfg.get("dataset_split", "train")
                splits = split_dataset(ds, seed=seed)
                pairs = flatten_split(ds, splits[split_name])
                val_pairs = flatten_split(ds, splits["val"]) if splits.get("val") else None
                # delta parameterization: the supervised target must be the
                # increment, not the absolute command (train_arm sets the scale
                # only for the dataset-fit arms under action_mode='delta').
                # Computed on the FULL episode sequence before any selection so
                # the increment stays the expert's true per-step delta.
                act_flat = pairs["act"]
                val_act_flat = None if val_pairs is None else val_pairs["act"]
                if bc_cfg.get("delta_action_scale") is not None:
                    from algorithms.warmstart.bc_warmstart import delta_action_targets

                    scale = float(bc_cfg["delta_action_scale"])
                    act_flat = delta_action_targets(act_flat, pairs["t_in_episode"], scale)
                    if val_act_flat is not None:
                        val_act_flat = delta_action_targets(
                            val_act_flat, val_pairs["t_in_episode"], scale
                        )
                # success ends the episode as a TRUE terminal event (the task
                # env marks it truncated); keep timeout tails out of critic
                # targets unless a bootstrap is supplied.
                term_eff = (pairs["terminated"] | pairs["success"]).reshape(-1, 1)
                trunc_eff = (pairs["truncated"] & ~pairs["success"]).reshape(-1, 1)
                cut = pairs["cut"].reshape(-1, 1)
                # Same informative-subset reduction as the rollout path, applied
                # per episode.  Critic targets are computed on the FULL split
                # first so selection cannot bias them.
                returns = returns_valid = None
                select_cfg = resolve_bc_select(task, bc_cfg.get("select"))
                collected_pairs = pairs["obs"].shape[0]
                if select_cfg:
                    from algorithms.warmstart.bc_warmstart import (
                        returns_to_go_flat,
                        select_informative_indices_flat,
                    )

                    targets, valid = None, None
                    if bc_cfg["fit_critic"]:
                        # Episode-vectorised boundary-aware targets on the FULL
                        # split, computed once before selection.  Success is a
                        # true terminal end; timeout tails are marked invalid.
                        targets, valid = returns_to_go_flat(
                            pairs["rew"], pairs["done"],
                            pairs["terminated"] | pairs["success"],
                            pairs["episode_id"], bc_cfg["gamma"],
                        )
                    keep = select_informative_indices_flat(
                        pairs["obs"], pairs["act"], pairs["done"],
                        pairs["episode_id"],
                        terminated=pairs["terminated"], success=pairs["success"],
                        **select_cfg,
                    )
                    if keep is not None:
                        pairs = {k: v[keep] for k, v in pairs.items()}
                        act_flat = act_flat[keep]
                        term_eff = term_eff[keep]
                        trunc_eff = trunc_eff[keep]
                        cut = cut[keep]
                        if targets is not None:
                            returns = targets[keep].reshape(-1, 1)
                            returns_valid = valid[keep].reshape(-1, 1)
                        print(
                            f"[bc] selected {keep.numel()}/{collected_pairs} informative "
                            f"dataset pairs (budget {select_cfg.get('budget')}/episode, "
                            f"{select_cfg.get('segments', 8)} phases, "
                            f"drop_failed={select_cfg.get('drop_failed', True)})",
                            flush=True,
                        )
                sample_weights = None
                if bc_cfg.get("sample_weighting"):
                    from algorithms.warmstart.bc_warmstart import phase_weights

                    sample_weights = phase_weights(pairs["obs"], bc_cfg["sample_weighting"])
                obs = pairs["obs"].reshape(-1, 1, pairs["obs"].shape[-1])
                acts = act_flat.reshape(-1, 1, act_flat.shape[-1])
                rews = pairs["rew"].reshape(-1, 1)
                dones = pairs["done"].reshape(-1, 1)
                val = None
                if val_pairs is not None and val_pairs["obs"].shape[0]:
                    val = {
                        "obs": val_pairs["obs"].reshape(-1, 1, val_pairs["obs"].shape[-1]),
                        "acts": val_act_flat.reshape(-1, 1, val_act_flat.shape[-1]),
                    }
                print(
                    f"[bc] dataset {bc_cfg['dataset']} split={split_name} "
                    f"pairs={obs.shape[0]} val_pairs={0 if val is None else val['obs'].shape[0]}",
                    flush=True,
                )
                _t_fit = time.perf_counter()
                bc_report = fit_behavior_cloning(
                    runner,
                    obs,
                    acts,
                    rews,
                    dones,
                    epochs=bc_cfg["epochs"],
                    batch_size=bc_cfg["batch_size"],
                    lr=bc_cfg["lr"],
                    gamma=bc_cfg["gamma"],
                    fit_critic=bc_cfg["fit_critic"],
                    val=val,
                    normalizer_mode=bc_cfg.get("normalizer_mode", "per_batch"),
                    freeze_normalizer=bc_cfg.get("freeze_normalizer", False),
                    terminated=term_eff,
                    truncated=trunc_eff,
                    cut=cut,
                    sample_weights=sample_weights,
                    performance=performance,
                    returns=returns,
                    returns_valid=returns_valid,
                )
                bc_report["fit_wall_seconds"] = round(time.perf_counter() - _t_fit, 1)
                bc_report["dataset_path"] = str(bc_cfg["dataset"])
                bc_report["extra_datasets"] = list(bc_cfg.get("extra_datasets") or [])
                bc_report["sample_weighting"] = bc_cfg.get("sample_weighting")
                bc_report["delta_action_scale"] = bc_cfg.get("delta_action_scale")
                bc_report["dataset_split"] = split_name
                bc_report["selection"] = dict(select_cfg) if select_cfg else None
                bc_report["pairs_collected"] = collected_pairs
                bc_report["pairs_selected"] = obs.shape[0]
                bc_report["split_episodes"] = {k: len(v) for k, v in splits.items()}
                bc_report["initial_output_std"] = _actor_std(runner)
            else:
                print(
                    f"[bc] collecting expert data: {bc_cfg['steps']} steps x {num_envs} envs",
                    flush=True,
                )
                t0 = time.perf_counter()
                (obs, acts, rews, dones, terms, succs) = collect_expert(
                    env, bc_cfg["steps"], performance=performance
                )
                collect_wall = time.perf_counter() - t0
                n_env = obs.shape[1]
                collected = obs.shape[0] * n_env
                print(
                    f"[bc] collected {collected} pairs in "
                    f"{time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                # Boundary-aware targets: a success is a true terminal end even
                # though the env reports it through ``truncated``; a plain
                # timeout leaves an invalid tail.
                terminated_eff = terms | succs
                truncated_eff = dones & ~succs & ~terms
                # Full-episode rollouts are mostly low-information steady
                # flight.  Keep only the most informative transitions, chosen
                # inside each episode (per replica), instead of storing/fitting
                # every step; failed expert episodes are dropped.  Critic
                # targets are computed on the FULL trajectory first.
                returns = returns_valid = None
                val = None
                flat = False
                n_idx = None
                selected = collected
                select_cfg = resolve_bc_select(task, bc_cfg.get("select"))
                if select_cfg:
                    from algorithms.warmstart.bc_warmstart import (
                        returns_to_go,
                        select_informative_indices_rollout,
                    )

                    if bc_cfg["fit_critic"]:
                        targets, valid = returns_to_go(
                            rews, dones, bc_cfg["gamma"],
                            terminated=terminated_eff, truncated=truncated_eff,
                        )
                    picked = select_informative_indices_rollout(
                        obs, acts, dones, terminated=terms, success=succs,
                        **select_cfg,
                    )
                    if picked is not None:
                        t_idx, n_idx = picked
                        obs = obs[t_idx, n_idx].unsqueeze(1)
                        acts = acts[t_idx, n_idx].unsqueeze(1)
                        rews = rews[t_idx, n_idx].unsqueeze(1)
                        dones = dones[t_idx, n_idx].unsqueeze(1)
                        terminated_eff = terminated_eff[t_idx, n_idx].unsqueeze(1)
                        truncated_eff = truncated_eff[t_idx, n_idx].unsqueeze(1)
                        if bc_cfg["fit_critic"]:
                            returns = targets[t_idx, n_idx].unsqueeze(1)
                            returns_valid = valid[t_idx, n_idx].unsqueeze(1)
                        flat = True
                        selected = obs.shape[0] * obs.shape[1]
                        print(
                            f"[bc] selected {selected}/{collected} "
                            f"informative pairs (budget {select_cfg.get('budget')}/env, "
                            f"{select_cfg.get('segments', 8)} phases/episode, "
                            f"drop_failed={select_cfg.get('drop_failed', True)})",
                            flush=True,
                        )
                if obs.shape[0] == 0:
                    raise RuntimeError(
                        "BC curation removed every expert pair (no successful episode "
                        "and/or budget too small); set select={'drop_failed': False} "
                        "or inspect the expert baseline"
                    )
                # Optional BC validation split by REPLICA.  No model selection
                # is performed with it (the protocol forbids early stopping);
                # it exists so curation variants can be compared on held-out
                # expert actions before spending PPO budget.
                frac = float(bc_cfg.get("bc_val_fraction") or 0.0)
                if frac > 0 and n_env > 1:
                    n_val = min(max(1, int(round(n_env * frac))), n_env - 1)
                    if flat:
                        is_val = n_idx >= (n_env - n_val)
                        val = {"obs": obs[is_val], "acts": acts[is_val]}
                        keep = ~is_val
                        obs, acts = obs[keep], acts[keep]
                        rews, dones = rews[keep], dones[keep]
                        terminated_eff = terminated_eff[keep]
                        truncated_eff = truncated_eff[keep]
                        if returns is not None:
                            returns, returns_valid = returns[keep], returns_valid[keep]
                    else:
                        cut = n_env - n_val
                        val = {"obs": obs[:, cut:], "acts": acts[:, cut:]}
                        obs, acts = obs[:, :cut], acts[:, :cut]
                        rews, dones = rews[:, :cut], dones[:, :cut]
                        terminated_eff = terminated_eff[:, :cut]
                        truncated_eff = truncated_eff[:, :cut]
                if val is not None and val["obs"].shape[0] == 0:
                    val = None
                if obs.shape[0] == 0:
                    raise RuntimeError(
                        "BC validation split left no training pairs; lower "
                        "bc_val_fraction or check the expert episodes"
                    )
                _t_fit = time.perf_counter()
                bc_report = fit_behavior_cloning(
                    runner,
                    obs,
                    acts,
                    rews,
                    dones,
                    epochs=bc_cfg["epochs"],
                    batch_size=bc_cfg["batch_size"],
                    lr=bc_cfg["lr"],
                    gamma=bc_cfg["gamma"],
                    fit_critic=bc_cfg["fit_critic"],
                    val=val,
                    terminated=terminated_eff,
                    truncated=truncated_eff,
                    performance=performance,
                    returns=returns,
                    returns_valid=returns_valid,
                )
                bc_report["collect_wall_seconds"] = round(collect_wall, 1)
                bc_report["selection"] = dict(select_cfg) if select_cfg else None
                bc_report["pairs_collected"] = collected
                bc_report["pairs_selected"] = selected
                bc_report["pairs_val"] = 0 if val is None else val["obs"].shape[0] * val["obs"].shape[1]
                bc_report["bc_val_fraction"] = frac
                bc_report["fit_wall_seconds"] = round(time.perf_counter() - _t_fit, 1)
            bc_warmstart = {**bc_cfg, **bc_report}
            if bc_cfg.get("save_checkpoint"):
                _save_runner(runner, bc_cfg["save_checkpoint"])
                save_bc_recipe(bc_cfg["save_checkpoint"], task, bc_cfg)
                print(f"[bc] saved initialization to {bc_cfg['save_checkpoint']}", flush=True)
            # fresh MDP state for the PPO run; zero the counters the expert
            # rollout inflated so run.json only reports PPO's own episodes
            env.reset()
            env.completed_episodes.zero_()
            env.completed_successes.zero_()
            env.completed_returns.zero_()
            for v in (getattr(env, "completed_metrics", None) or {}).values():
                v.zero_()
    if freeze_obs_norm:
        if algo != "ppo":
            raise ValueError("freeze_obs_norm is PPO-only")

        def _pin_norms():
            for m in (runner.alg.actor, runner.alg.critic):
                if hasattr(m, "obs_normalizer"):
                    m.obs_normalizer.eval()

        _orig_train_mode = runner.alg.train_mode

        def _train_mode():
            _orig_train_mode()
            _pin_norms()

        runner.alg.train_mode = _train_mode
        _pin_norms()
        print("obs normalizers frozen (eval mode)", flush=True)

    if bc_anchor:
        if algo != "ppo" or not hasattr(runner.alg, "set_bc_anchor"):
            raise ValueError("bc_anchor requires the KLAnchorPPO algorithm (kl_anchor_coef > 0)")
        if getattr(runner.alg, "bc_anchor", None) is None:
            runner.alg.set_bc_anchor(
                coef=bc_anchor.get("coef"), decay_updates=bc_anchor.get("decay_updates")
            )
        experiment_meta = dict(experiment_meta or {})
        experiment_meta["bc_anchor"] = dict(bc_anchor)
        cfg["experiment_meta"] = copy.deepcopy(experiment_meta)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"[anchor] frozen BC KL target enabled: {bc_anchor}", flush=True)

    improvement_schedule = any(
        (
            sigma_anneal_to is not None,
            actor_freeze_updates,
            env_curriculum,
            segment_hook,
            segment_updates,
        )
    )
    if improvement_schedule and (lr_decay_updates or lr_sigma_coupling or sigma_pin):
        raise ValueError(
            "improvement schedules (sigma/freeze/curriculum/hook) are "
            "mutually exclusive with lr_decay/lr_sigma/sigma_pin; "
            "warmup-cosine lr (lr_cosine) is applied per chunk instead"
        )
    if lr_decay_updates and (lr_sigma_coupling or sigma_pin):
        raise ValueError("lr_decay_updates and lr_sigma_coupling/sigma_pin are mutually exclusive")
    if lr_cosine and (lr_decay_updates or lr_sigma_coupling or sigma_pin):
        raise ValueError(
            "lr_cosine is mutually exclusive with lr_decay_updates/lr_sigma_coupling/sigma_pin"
        )
    if (
        stage_updates
        and not improvement_schedule
        and (lr_cosine or lr_decay_updates or lr_sigma_coupling or sigma_pin)
    ):
        # the improvement-schedule branch applies lr_cosine per chunk itself and
        # still honours stage milestones, so only the plain branches conflict
        raise ValueError("stage_updates cannot be combined with a custom lr schedule")
    if performance:
        from algorithms.performance import enable_performance
        cfg["performance"] = enable_performance(base_env, runner)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
    if save_initial_checkpoint:
        # stage 0 = the initialization under test (random / BC / zero residual),
        # evaluated with the same protocol as every learned stage.
        _save_runner(runner, out / "stage_0.pt")
    # Staged timing: env.step / reset / PPO update are instrumented per call so
    # run.json reports where the wall clock actually goes (init, BC, sampling,
    # PPO update, reset).  The wrapper overhead is ~1us per call.
    _install_async_episode_logger(runner)
    _timing = {"env_step": 0.0, "reset": 0.0, "ppo_update": 0.0}
    _orig_env_step = env.step

    def _timed_env_step(*a, **kwargs):
        t = time.perf_counter()
        result = _orig_env_step(*a, **kwargs)
        _timing["env_step"] += time.perf_counter() - t
        return result

    env.step = _timed_env_step
    for _name in ("reset", "reset_idx"):
        _fn = getattr(base_env, _name, None)
        if _fn is None:
            continue

        def _timed_reset(_fn=_fn):
            def _wrapper(*a, **kwargs):
                t = time.perf_counter()
                result = _fn(*a, **kwargs)
                _timing["reset"] += time.perf_counter() - t
                return result

            return _wrapper

        setattr(base_env, _name, _timed_reset())
    _orig_update = runner.alg.update

    def _timed_update(*a, **kwargs):
        t = time.perf_counter()
        result = _orig_update(*a, **kwargs)
        _timing["ppo_update"] += time.perf_counter() - t
        return result

    runner.alg.update = _timed_update
    _timing["init_seconds"] = round(_init_seconds, 2)
    if isinstance(bc_warmstart, dict):
        _timing["bc_seconds"] = round(
            float(bc_warmstart.get("collect_wall_seconds", 0.0))
            + float(bc_warmstart.get("fit_wall_seconds", 0.0)),
            2,
        )
    start = time.perf_counter()
    stage_saved = []
    hook_history = None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if updates <= 0:
        # BC-only arm: evaluate the warm start as-is; the final checkpoint is
        # the initialization (no RL updates, no rollout statistics).
        stage_saved = []
    elif improvement_schedule:
        # Chunked training for the improvement ablations: exploration-std
        # annealing, actor freeze/warmup, initial-condition curriculum and a
        # segment hook (used by the success-gated residual-authority
        # curriculum).  Stage checkpoints still work here.
        milestones = sorted({int(x) for x in (stage_updates or []) if int(x) > 0} | {int(updates)})
        chunk = max(1, int(segment_updates or 10))
        sigma0 = _actor_std(runner)
        raw = env
        seen = set()
        while hasattr(raw, "env") and id(raw) not in seen:
            seen.add(id(raw))
            raw = raw.env
        applied_curriculum = -1
        frozen = False
        hook_history = []
        done = 0
        applied_curriculum_items = []
        if segment_hook is not None and hasattr(segment_hook, "initial_fraction"):
            from algorithms.residual.residual_env import _find_residual
            _res = _find_residual(env)
            if _res is not None:
                _res.set_authority_fraction(segment_hook.initial_fraction)
        if lr_cosine:
            lr0 = cfg["algorithm"]["learning_rate"]
            lr_init = float(learning_rate_end) if lr_warmup_updates else lr0
            warmup = (
                max(1, int(lr_warmup_updates)) if lr_warmup_updates else max(1, int(1e-6 * updates))
            )

            def _apply_lr(at):
                lr = _warmup_cosine_decay(at, lr_init, lr0, learning_rate_end, warmup, updates)
                runner.alg.learning_rate = lr
                for group in runner.alg.optimizer.param_groups:
                    group["lr"] = lr

            _apply_lr(0)
        while done < updates:
            if actor_freeze_updates:
                should_freeze = done < int(actor_freeze_updates)
                if should_freeze != frozen:
                    frozen = should_freeze
                    for p in runner.alg.actor.parameters():
                        p.requires_grad_(not frozen)
                    print(
                        f"[freeze] actor requires_grad={not frozen} at {done}/{updates}", flush=True
                    )
            nxt = min([m for m in milestones if m > done] or [updates])
            n = min(chunk, nxt - done, updates - done)
            runner.learn(n)
            done += n
            if lr_cosine:
                _apply_lr(done)
            if sigma_anneal_to is not None:
                dist = runner.alg.actor.distribution
                if hasattr(dist, "log_std_param") or hasattr(dist, "std_param"):
                    if math.isnan(sigma0):
                        sigma0 = _actor_std(runner)
                    frac = min(1.0, done / float(updates))
                    sigma = max(1e-6, sigma0 + (float(sigma_anneal_to) - sigma0) * frac)
                    with torch.no_grad():
                        if hasattr(dist, "log_std_param"):
                            dist.log_std_param.fill_(math.log(sigma))
                        elif hasattr(dist, "std_param"):
                            dist.std_param.fill_(sigma)
                    print(f"[sigma] update {done}/{updates}: sigma {sigma:.4f}", flush=True)
            if env_curriculum:
                progress = done / float(updates)
                for idx, item in enumerate(env_curriculum):
                    if idx <= applied_curriculum:
                        continue
                    if progress >= float(item.get("fraction", 0.0)):
                        for key, value in (item.get("kwargs") or {}).items():
                            setattr(raw, key, value)
                        applied_curriculum = idx
                        applied_curriculum_items.append(item)
                        print(f"[curriculum] update {done}/{updates}: {item}", flush=True)
            if segment_hook is not None:
                info = segment_hook(runner, env, done, updates)
                if info:
                    hook_history.append({"update": done, **dict(info)})
            if done in milestones and done != updates:
                path = out / f"stage_{done}.pt"
                _save_runner(runner, path)
                stage_saved.append(str(path))
                print(f"[stage] saved {path}", flush=True)
        for p in runner.alg.actor.parameters():
            p.requires_grad_(True)
    elif stage_updates:
        milestones = sorted({int(x) for x in stage_updates if int(x) > 0} | {int(updates)})
        done = 0
        stage_saved = []
        while done < updates:
            nxt = min([m for m in milestones if m > done] or [updates])
            n = min(nxt, updates) - done
            runner.learn(n)
            done += n
            if done in milestones and done != updates:
                path = out / f"stage_{done}.pt"
                _save_runner(runner, path)
                stage_saved.append(str(path))
                print(f"[stage] saved {path}", flush=True)
    elif algo == "ppo" and lr_cosine:
        # warmup-cosine lr. Applied at the START of each chunk -- including
        # BEFORE the first chunk, so no update ever runs at a lr the schedule
        # never prescribes.
        lr0 = cfg["algorithm"]["learning_rate"]
        lr_init = float(learning_rate_end) if lr_warmup_updates else lr0
        warmup = (
            max(1, int(lr_warmup_updates)) if lr_warmup_updates else max(1, int(1e-6 * updates))
        )
        step = max(1, updates // 100)
        done = 0
        lr = _warmup_cosine_decay(0, lr_init, lr0, learning_rate_end, warmup, updates)
        runner.alg.learning_rate = lr
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = lr
        while done < updates:
            n = min(step, updates - done)
            runner.learn(n)
            done += n
            lr = _warmup_cosine_decay(done, lr_init, lr0, learning_rate_end, warmup, updates)
            runner.alg.learning_rate = lr
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = lr
    elif algo == "ppo" and lr_decay_updates:
        # exponential lr half-life; with schedule='fixed' rsl-rl never reapplies
        # alg.learning_rate to the optimizer (that path is inside the adaptive
        # branch), so write the optimizer's param_groups directly
        lr0 = cfg["algorithm"]["learning_rate"]
        step = max(1, lr_decay_updates // 4)
        done = 0
        while done < updates:
            n = min(step, updates - done)
            runner.learn(n)
            done += n
            lr = lr0 * 0.5 ** (done / lr_decay_updates)
            runner.alg.learning_rate = lr
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = lr
    elif algo == "ppo" and (lr_sigma_coupling or sigma_pin):
        if not hasattr(runner.alg.actor.distribution, "log_std_param"):
            raise ValueError(
                "lr_sigma_coupling / sigma_pin requires distribution='gaussian' "
                f"(got {type(runner.alg.actor.distribution).__name__})"
            )

        def _couple():
            if sigma_pin:
                with torch.no_grad():
                    runner.alg.actor.distribution.log_std_param.fill_(math.log(sigma_pin))
                sigma = sigma_pin
            else:
                with torch.no_grad():
                    sigma = float(runner.alg.actor.distribution.log_std_param.exp().mean())
            lr = lr_sigma_coupling * sigma if lr_sigma_coupling else None
            if lr is not None:
                runner.alg.learning_rate = lr
                for group in runner.alg.optimizer.param_groups:
                    group["lr"] = lr
            return sigma, lr

        sigma, lr = _couple()
        lr_str = f"{lr:.2e}" if lr is not None else "unchanged"
        print(f"[lr-sigma] init: sigma {sigma:.3f} -> lr {lr_str}", flush=True)
        done = 0
        while done < updates:
            n = min(25, updates - done)
            runner.learn(n)
            done += n
            sigma, lr = _couple()
            lr_str = f"{lr:.2e}" if lr is not None else "unchanged"
            print(
                f"[lr-sigma] update {done}/{updates}: sigma {sigma:.3f} -> lr {lr_str}", flush=True
            )
    else:
        runner.learn(updates)
    if torch.cuda.is_available() and "cuda" in str(env.device):
        # Single end-of-run sync so the wall clock includes the queued GPU tail.
        # Never per step: staged timings below stay host-side submission times.
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    _save_runner(runner, out / "checkpoint.pt")
    # keep results concise: drop periodic mid-training checkpoints, only the
    # final checkpoint.pt stays (PPO/rsl_rl saves model_{it}.pt along the way)
    for p in out.glob("model_*.pt"):
        p.unlink()

    # Phase breakdown of the wall clock (seconds).  ``reset_seconds`` is a
    # subset of ``sampling_seconds`` (resets run inside env.step()), not an
    # additive stage; ``learn_other`` covers rollout bookkeeping and logging.
    timing = {
        **_timing,
        "learn_seconds": round(elapsed, 2),
        "sampling_seconds": round(_timing["env_step"], 2),
        "reset_seconds": round(_timing["reset"], 2),
        "ppo_update_seconds": round(_timing["ppo_update"], 2),
        "learn_other_seconds": round(
            max(elapsed - _timing["env_step"] - _timing["ppo_update"], 0.0), 2
        ),
        "total_seconds": round(time.perf_counter() - _t0, 2),
        "basis": (
            "host perf_counter wall clock, no per-step CUDA sync; stage values "
            "include host-side kernel launch/submission time, so they rank "
            "bottlenecks but are not GPU-only durations"
        ),
    }
    for _k in ("env_step", "reset", "ppo_update"):
        timing.pop(_k, None)

    report = {
        "task": env.cfg,
        "device": str(env.device),
        "updates": updates,
        "algo": algo,
        "transitions": updates * steps_per_iter * num_envs,
        "train_wall_seconds": elapsed,
        "train_throughput_steps_per_s": round(
            updates * steps_per_iter * num_envs / max(elapsed, 1e-9), 1
        ),
        "peak_vram_gib": (
            round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if "cuda" in str(env.device)
            else None
        ),
        "completed_episodes": env.completed_episodes.detach().cpu().tolist(),
        "completed_successes": env.completed_successes.detach().cpu().tolist(),
        "physics_step_calls": getattr(getattr(env, "plant", None), "physics_steps", None),
        "timing": timing,
        "note": "Original default tasks on device-resident tensors; NumPy seeded RNG bitstreams and physics engine numerics are not identical to PyFlyt.",  # noqa: E501
    }
    if getattr(env, "completed_metrics", None):
        eps = max(int(env.completed_episodes.detach().sum()), 1)
        report["completed_metrics"] = {
            k: float(v.detach().sum()) / eps for k, v in env.completed_metrics.items()
        }
    if hasattr(env, "stats_snapshot"):
        report["residual_stats"] = env.stats_snapshot()
    if stage_saved:
        report["stage_checkpoints"] = stage_saved
    if improvement_schedule:
        report["improvement_schedule"] = {
            "sigma_anneal_to": sigma_anneal_to,
            "sigma_initial": locals().get("sigma0"),
            "sigma_final": _actor_std(runner),
            "actor_freeze_updates": actor_freeze_updates,
            "segment_updates": segment_updates,
            "env_curriculum": env_curriculum,
            "curriculum_applied": locals().get("applied_curriculum_items"),
            "hook_history": hook_history,
        }
    if experiment_meta:
        report["experiment_meta"] = copy.deepcopy(experiment_meta)
    if isinstance(bc_warmstart, dict):
        report["bc_warmstart"] = bc_warmstart
    # Persist a slim run.json: per-env completed_* lists (num_envs entries)
    # bloat the file for no downstream benefit; summarize.py only needs the
    # totals. The returned report keeps the full lists for evolve_reward.py's
    # tail-quarter success-rate calculation.
    from algorithms.common.logging_utils import collect_repro_metadata

    run_json = dict(report)
    run_json["completed_episodes"] = int(sum(report["completed_episodes"]))
    run_json["completed_successes"] = int(sum(report["completed_successes"]))
    run_json["repro"] = collect_repro_metadata(root)
    (out / "run.json").write_text(json.dumps(run_json, indent=2))
    cfg["env_kwargs"] = dict(env_kwargs) if env_kwargs else {}
    cfg["env_kwargs"].update(getattr(env, "benchmark_env_kwargs", {}))
    if "benchmark" in env.cfg:
        cfg["benchmark"] = env.cfg["benchmark"]
    if isinstance(bc_warmstart, dict):
        cfg["bc_warmstart"] = bc_warmstart
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    env.close()
    return report
