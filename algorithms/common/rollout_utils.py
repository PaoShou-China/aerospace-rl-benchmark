"""Unified rollout and policy-initialization utilities shared across PPO, FlashSAC, and eval.

Centralizes three recurrent contracts that previously diverged across modules:
  1. ``extract_policy_obs(obs, clone=False)``: safely extracts the float32 policy
     tensor from either a TensorDict or raw Tensor, optionally cloning to avoid
     in-place buffer aliasing across ``env.step()``.
  2. ``compute_true_done(term, trunc, extras)``: masks value bootstrapping on ALL
     true episode endings (safety violations AND terminal successes) while
     bootstrapping strictly on pure horizon timeouts (``extras['time_outs']``).
  3. ``zero_init_actor_critic_output(runner)``: scoped runner_init_hook that
     zero-initializes the final linear heads of actor and critic without
     globally monkey-patching ``MLPModel.__init__``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def extract_policy_obs(obs, *, clone: bool = False) -> torch.Tensor:
    """Return the float32 policy observation tensor from a TensorDict or Tensor."""
    t = obs if torch.is_tensor(obs) else obs["policy"]
    t = t.to(torch.float32)
    return t.clone() if clone else t


def compute_true_done(term: torch.Tensor, trunc: torch.Tensor, extras: dict | None = None) -> torch.Tensor:
    """Return float32 mask (1.0 on true terminal/success, 0.0 on pure timeout)."""
    done_any = term.bool() | trunc.bool()
    if extras and "time_outs" in extras and extras["time_outs"] is not None:
        time_outs = extras["time_outs"].bool()
    else:
        time_outs = torch.zeros_like(done_any, dtype=torch.bool)
    return (done_any & ~time_outs).to(torch.float32)


def zero_init_actor_critic_output(runner) -> None:
    """Zero-initialize the final linear layer of actor and critic (do-nothing start).

    Replaces the legacy module-level ``MLPModel.__init__`` monkey-patch in
    ``train_rocket.py`` and ``train_missile.py`` so importing one task entry
    never mutates MLP initialization for other tasks in the same process.
    """
    alg = getattr(runner, "alg", None)
    if alg is None:
        return
    for net in (getattr(alg, "actor", None), getattr(alg, "critic", None)):
        if net is None:
            continue
        last = None
        for mod in net.modules():
            if isinstance(mod, nn.Linear):
                last = mod
        if last is not None:
            with torch.no_grad():
                nn.init.zeros_(last.weight)
                if last.bias is not None:
                    nn.init.zeros_(last.bias)
