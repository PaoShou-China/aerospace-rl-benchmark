"""rsl-rl-compatible FlashSAC runner (`FlashSACRunner`).

What this module does
---------------------
Provides a drop-in off-policy `FlashSACRunner` that follows the exact same
interface as `rsl_rl.runners.OnPolicyRunner`:
  - Constructor: `FlashSACRunner(env: RslVecEnv, train_cfg: dict, log_dir: str, device: str)`
  - Methods: `learn(num_learning_iterations)`, `save(path)`, `load(path, map_location=...)`,
    `get_inference_policy(device=...)`

This allows `algorithms/train_utils.py` (`run_training(..., algo="flash_sac")`),
`scripts/eval.py`, and `scripts/run_offpolicy_crosscheck.py` to train, save,
reload, and evaluate FlashSAC checkpoints through the exact same `RslVecEnv`
pipeline as PPO.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GPUReplayBuffer:
    """Zero-copy circular replay buffer allocated directly on the training GPU."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.zeros((capacity, obs_dim), device=device, dtype=torch.float32)
        self.next_obs = torch.zeros((capacity, obs_dim), device=device, dtype=torch.float32)
        self.act = torch.zeros((capacity, act_dim), device=device, dtype=torch.float32)
        self.rew = torch.zeros((capacity, 1), device=device, dtype=torch.float32)
        self.term = torch.zeros((capacity, 1), device=device, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        term: torch.Tensor,
    ) -> None:
        n = obs.shape[0]
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew.reshape(-1, 1)
        self.next_obs[idx] = next_obs
        self.term[idx] = term.to(torch.float32).reshape(-1, 1)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.term[idx]


def _flash_mlp(in_dim: int, out_dim: int, hidden: int = 512) -> nn.Sequential:
    """LayerNorm + SiLU MLP block for high-UTD GPU-batched FlashSAC."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class _SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512):
        super().__init__()
        self.net = _flash_mlp(obs_dim, act_dim * 2, hidden=hidden)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        return mean, log_std.clamp(-5.0, 2.0)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        normal = torch.distributions.Normal(mean, log_std.exp())
        z = normal.rsample()
        act = torch.tanh(z)
        lp = normal.log_prob(z) - torch.log((1.0 - act.pow(2)).clamp_min(1e-6))
        return act, lp.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return torch.tanh(mean)


class _TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512):
        super().__init__()
        self.q1 = _flash_mlp(obs_dim + act_dim, 1, hidden=hidden)
        self.q2 = _flash_mlp(obs_dim + act_dim, 1, hidden=hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((obs, act), dim=-1)
        return self.q1(x), self.q2(x)


class _RunningObsNorm(nn.Module):
    """Running mean/std observation normalizer (mirrors rsl-rl EmpiricalNormalization)."""

    def __init__(self, obs_dim: int, eps: float = 1e-6, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(obs_dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))
        self.eps = eps
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_count = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean.add_(delta * (b_count / tot))
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta.square() * (self.count * b_count / tot)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


# Per-task FlashSAC hyperparameter presets.
# Each task's horizon, reward sparsity, action dimensionality, and dynamics
# stiffness differ substantially, so sharing one global preset degrades
# convergence (e.g. transfer/rendezvous need gamma=0.999, while 7-8 DoF
# quadplane/rocket need lower target_entropy_scale and conservative lr).
FLASHSAC_TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    "docking": {
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 2,
        "gamma": 0.995,
        "tau": 0.01,
        "learning_rate": 5e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.1,
        "target_entropy_scale": 1.0,
    },
    "rendezvous": {
        # Sweep winner: balanced (lowest keep-out violation 6.2% vs 43.8% high_utd).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 2,
        "gamma": 0.999,
        "tau": 0.005,
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "satellite": {
        # Sweep winner: balanced (only arm reaching 4.7% SR in 30 updates, 0% viol).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 2,
        "gamma": 0.99,
        "tau": 0.005,
        "learning_rate": 3e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "transfer": {
        # Sweep winner: high_utd (100% SR, highest terminal orbital-element return +0.19).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 1024,
        "utd": 4,
        "gamma": 0.999,
        "tau": 0.010,
        "learning_rate": 3e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "quadx": {
        # Sweep winner: high_utd (best return -9.00, lowest crash rate 93.8%).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 4,
        "gamma": 0.99,
        "tau": 0.010,
        "learning_rate": 3e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "quadx_track": {
        # Sweep winner: balanced (best return -9.83 vs -16.61 high_utd).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 2,
        "gamma": 0.99,
        "tau": 0.005,
        "learning_rate": 3e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "fixedwing": {
        # Sweep winner: high_utd (best return -23.14 vs -57.93 balanced).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 4,
        "gamma": 0.995,
        "tau": 0.010,
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "quadplane": {
        # Sweep winner: high_utd (best return -20.74, lowest violation 98.4%).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 4,
        "gamma": 0.99,
        "tau": 0.010,
        "learning_rate": 3e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "rocket": {
        # Sweep winner: fast_lr (best return -1577.52 vs -2064.89 low_ent).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 2,
        "gamma": 0.995,
        "tau": 0.010,
        "learning_rate": 5e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
    "missile": {
        # Sweep winner: fast_lr (1.6% SR, positive return +1.40 in 15 updates).
        "num_steps_per_env": 32,
        "hidden_dim": 512,
        "batch_size": 2048,
        "utd": 2,
        "gamma": 0.99,
        "tau": 0.010,
        "learning_rate": 5e-4,
        "buffer_size": 500_000,
        "obs_norm": True,
        "init_alpha": 0.10,
        "target_entropy_scale": 1.0,
    },
}


def get_flashsac_task_cfg(task: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a FlashSAC `train_cfg` tailored to `task`, with optional overrides."""
    base = dict(FLASHSAC_TASK_DEFAULTS.get(task, FLASHSAC_TASK_DEFAULTS["docking"]))
    if overrides:
        base.update({k: v for k, v in overrides.items() if v is not None})
    num_steps = int(base.pop("num_steps_per_env", 32))
    return {
        "algo": "flash_sac",
        "num_steps_per_env": num_steps,
        "algorithm": base,
    }


class FlashSACRunner:
    """Drop-in `OnPolicyRunner`-compatible runner for FlashSAC on `RslVecEnv`."""

    def __init__(self, env: Any, train_cfg: dict, log_dir: str | None = None, device: str = "cuda"):
        self.env = env
        self.cfg = copy.deepcopy(train_cfg)
        self.log_dir = log_dir
        self.device = torch.device(device)
        self.current_learning_iteration = 0

        obs_td = env.get_observations()
        obs = obs_td["policy"] if hasattr(obs_td, "keys") else obs_td
        self.obs_dim = int(obs.shape[-1])
        self.act_dim = int(env.num_actions)
        self.num_envs = int(env.num_envs)

        # Read FlashSAC hyperparameters from train_cfg["algorithm"] (tuned defaults).
        alg_cfg = dict(self.cfg.get("algorithm") or {})
        self.num_steps_per_env = int(self.cfg.get("num_steps_per_env", 32))
        self.hidden = int(alg_cfg.get("hidden_dim", 512))
        self.batch_size = int(alg_cfg.get("batch_size", 2048))
        self.utd = int(alg_cfg.get("utd", 2))
        self.gamma = float(alg_cfg.get("gamma", 0.995))
        self.tau = float(alg_cfg.get("tau", 0.01))
        self.lr = float(alg_cfg.get("learning_rate", 5e-4))
        self.buffer_size = int(alg_cfg.get("buffer_size", 500_000))
        self.use_obs_norm = bool(alg_cfg.get("obs_norm", True))
        init_alpha = float(alg_cfg.get("init_alpha", 0.1))
        ent_scale = float(alg_cfg.get("target_entropy_scale", 1.0))

        self.obs_norm = _RunningObsNorm(self.obs_dim).to(self.device) if self.use_obs_norm else None
        self.actor = _SquashedGaussianActor(self.obs_dim, self.act_dim, self.hidden).to(self.device)
        self.critic = _TwinCritic(self.obs_dim, self.act_dim, self.hidden).to(self.device)
        self.critic_tgt = copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self.log_alpha = torch.full((1,), float(torch.log(torch.tensor(init_alpha))), device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.lr)
        self.target_entropy = -ent_scale * float(self.act_dim)
        self.buf = _GPUReplayBuffer(self.buffer_size, self.obs_dim, self.act_dim, self.device)
        # Duck-type compatibility with OnPolicyRunner (`runner.alg.actor` / `runner.alg.update`).
        self.alg = self

    def update(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """No-op hook for OnPolicyRunner timing wrappers (updates run inside learn())."""
        return {}

    def _unwrap(self, td: Any) -> torch.Tensor:
        return (td["policy"] if hasattr(td, "keys") else td).to(self.device, dtype=torch.float32)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.obs_norm(x) if self.obs_norm is not None else x

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run `num_learning_iterations` outer rollout+update iterations on `RslVecEnv`."""
        self.actor.train()
        self.critic.train()
        obs = self._unwrap(self.env.get_observations())

        for _ in range(int(num_learning_iterations)):
            for _ in range(self.num_steps_per_env):
                if self.obs_norm is not None:
                    self.obs_norm.update(obs)
                with torch.no_grad():
                    if self.buf.size < self.batch_size:
                        act = torch.empty((self.num_envs, self.act_dim), device=self.device).uniform_(
                            -1.0, 1.0
                        )
                    else:
                        act, _ = self.actor.sample(self._norm(obs))

                next_td, rew, dones, extras = self.env.step(act)
                next_obs = self._unwrap(next_td)
                time_outs = extras.get("time_outs", torch.zeros_like(dones)) if isinstance(extras, dict) else torch.zeros_like(dones)
                term = dones.bool() & ~time_outs.bool()
                real_next = next_obs
                if isinstance(extras, dict) and "terminal_observations" in extras and bool(dones.any()):
                    t_obs = self._unwrap(extras["terminal_observations"])
                    real_next = torch.where(dones.bool()[:, None], t_obs, next_obs)
                self.buf.add_batch(obs, act, rew.to(self.device), real_next, term)
                obs = next_obs

                if self.buf.size < self.batch_size:
                    continue

                for _ in range(self.utd):
                    b_obs, b_act, b_rew, b_next, b_term = self.buf.sample(self.batch_size)
                    b_obs = self._norm(b_obs)
                    b_next = self._norm(b_next)
                    with torch.no_grad():
                        n_act, n_lp = self.actor.sample(b_next)
                        q1_t, q2_t = self.critic_tgt(b_next, n_act)
                        alpha = self.log_alpha.exp().detach()
                        target_q = b_rew + self.gamma * (1.0 - b_term) * (
                            torch.minimum(q1_t, q2_t) - alpha * n_lp
                        )

                    q1, q2 = self.critic(b_obs, b_act)
                    c_loss = F.smooth_l1_loss(q1, target_q) + F.smooth_l1_loss(q2, target_q)
                    self.critic_opt.zero_grad(set_to_none=True)
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
                    self.critic_opt.step()

                    pi, lp = self.actor.sample(b_obs)
                    q1_pi, q2_pi = self.critic(b_obs, pi)
                    alpha = self.log_alpha.exp().detach()
                    a_loss = (alpha * lp - torch.minimum(q1_pi, q2_pi)).mean()
                    self.actor_opt.zero_grad(set_to_none=True)
                    a_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
                    self.actor_opt.step()

                    alpha_loss = -(self.log_alpha * (lp.detach() + self.target_entropy)).mean()
                    self.alpha_opt.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    self.alpha_opt.step()

                    with torch.no_grad():
                        for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                            pt.lerp_(p, self.tau)

            self.current_learning_iteration += 1

    def bc_pretrain(
        self,
        obs: torch.Tensor,
        acts: torch.Tensor,
        rews: torch.Tensor | None = None,
        next_obs: torch.Tensor | None = None,
        terms: torch.Tensor | None = None,
        *,
        epochs: int = 50,
        batch_size: int = 2048,
        lr: float = 1e-3,
        critic_warmup_steps: int = 100,
    ) -> dict:
        """Behavior-cloning warm-start for FlashSAC (actor regression + buffer seeding + critic warmup)."""
        obs_t = obs.reshape(-1, obs.shape[-1]).to(device=self.device, dtype=torch.float32)
        acts_t = acts.reshape(-1, acts.shape[-1]).to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        n = obs_t.shape[0]
        if self.obs_norm is not None:
            self.obs_norm.update(obs_t)

        opt = torch.optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=1e-4)
        self.actor.train()
        last_loss = 0.0
        for _ in range(max(int(epochs), 1)):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                bo = self._norm(obs_t[idx])
                ba = acts_t[idx]
                mean, _ = self.actor(bo)
                pred = torch.tanh(mean)
                loss = F.mse_loss(pred, ba)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
                opt.step()
                last_loss = float(loss.item())

        seeded = 0
        if rews is not None and next_obs is not None and terms is not None:
            r_t = rews.reshape(-1).to(device=self.device, dtype=torch.float32)
            no_t = next_obs.reshape(-1, obs.shape[-1]).to(device=self.device, dtype=torch.float32)
            tm_t = terms.reshape(-1).to(device=self.device, dtype=torch.float32)
            # Seed replay buffer in chunks so capacity wraps cleanly.
            chunk = min(n, self.buf.capacity)
            for i in range(0, chunk, 4096):
                j = min(i + 4096, chunk)
                self.buf.add_batch(obs_t[i:j], acts_t[i:j], r_t[i:j], no_t[i:j], tm_t[i:j])
            seeded = chunk
            if self.buf.size >= self.batch_size and critic_warmup_steps > 0:
                for _ in range(int(critic_warmup_steps)):
                    b_obs, b_act, b_rew, b_next, b_term = self.buf.sample(self.batch_size)
                    b_obs = self._norm(b_obs)
                    b_next = self._norm(b_next)
                    with torch.no_grad():
                        n_act, n_lp = self.actor.sample(b_next)
                        q1_t, q2_t = self.critic_tgt(b_next, n_act)
                        alpha = self.log_alpha.exp().detach()
                        target_q = b_rew + self.gamma * (1.0 - b_term) * (
                            torch.minimum(q1_t, q2_t) - alpha * n_lp
                        )
                    q1, q2 = self.critic(b_obs, b_act)
                    c_loss = F.smooth_l1_loss(q1, target_q) + F.smooth_l1_loss(q2, target_q)
                    self.critic_opt.zero_grad(set_to_none=True)
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
                    self.critic_opt.step()
                    with torch.no_grad():
                        for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                            pt.lerp_(p, self.tau)

        return {
            "bc_actor_mse": round(last_loss, 6),
            "bc_pairs": int(n),
            "buffer_seeded": int(seeded),
        }

    def save(self, path: str | None = None, infos: dict | None = None) -> dict:
        state = {
            "algo": "flash_sac",
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_tgt": self.critic_tgt.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "obs_norm": self.obs_norm.state_dict() if self.obs_norm is not None else None,
            "log_alpha": self.log_alpha.detach().cpu(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        if path is not None:
            torch.save(state, str(path))
        return state

    def load(self, path: str, map_location: str | None = None, load_optimizer: bool = False) -> dict:
        data = torch.load(str(path), map_location=map_location or self.device, weights_only=False)
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.critic_tgt.load_state_dict(data["critic_tgt"])
        if load_optimizer:
            if "actor_opt" in data:
                self.actor_opt.load_state_dict(data["actor_opt"])
            if "critic_opt" in data:
                self.critic_opt.load_state_dict(data["critic_opt"])
            if "alpha_opt" in data:
                self.alpha_opt.load_state_dict(data["alpha_opt"])
        if self.obs_norm is not None and data.get("obs_norm") is not None:
            self.obs_norm.load_state_dict(data["obs_norm"])
        with torch.no_grad():
            self.log_alpha.copy_(data["log_alpha"].to(self.device))
        self.current_learning_iteration = int(data.get("iter", 0))
        return data.get("infos") or {}

    def get_inference_policy(self, device: str | None = None):
        dev = torch.device(device) if device is not None else self.device
        self.actor.to(dev).eval()
        if self.obs_norm is not None:
            self.obs_norm.to(dev).eval()

        def _policy(obs_td: Any) -> torch.Tensor:
            obs = (obs_td["policy"] if hasattr(obs_td, "keys") else obs_td).to(
                dev, dtype=torch.float32
            )
            if self.obs_norm is not None:
                obs = self.obs_norm(obs)
            return self.actor.deterministic(obs)

        return _policy
