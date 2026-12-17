# AerospaceRL Unified Framework API

This document summarizes the canonical entry points for external researchers, RL libraries, and reproducibility audits.

## 1. Unified Environment Factory (`environments.make`)

```python
from environments import list_tasks, make, register_gym_envs

print(list_tasks())
# ['docking', 'fixedwing', 'missile', 'quadplane', 'quadx',
#  'quadx_track', 'rendezvous', 'rocket', 'satellite', 'transfer']

# Native GPU-batched TensorDict environment with standardized difficulty tier:
env = make("rocket", num_envs=1024, backend="gpu", seed=11, tier="T1")

# Bounded Residual RL wrapper around the task's observation-isolated GNC baseline:
res_env = make("docking", num_envs=256, backend="gpu", seed=11, residual_wrapper=True, residual_rho=0.05)

# Gymnasium-compatible vector environment (for SB3 / CleanRL / TorchRL):
gym_env = make("satellite", num_envs=64, backend="cpu", seed=7, as_gym=True)
```

## 2. Unified Policy Loading & 4-Axis Evaluation

```python
from algorithms.common import load_policy, MetricLogger, collect_repro_metadata
from scripts.eval_common import ENVS, run_deterministic_eval

policy, perf_paths, cfg = load_policy("docking", "results/5seed/docking/residual_ppo/seed_11", env)
report = run_deterministic_eval(env, policy, max_steps=20000)
# report includes: success_rate, task_metrics, actuator_saturation_frac,
#                  action_smoothness, eval_step_ms, repro (git_sha, torch, gpu)
```

## 3. Multi-Seed Aggregation (`rliable` IQM + 95% CI) & Regression Probe

```bash
# Aggregate multi-seed eval reports (pure NumPy IQM + 95% bootstrap CI):
python scripts/aggregate_report.py --root results/5seed
python scripts/aggregate_report.py --root results/5seed --latex

# Deterministic cross-commit physics/contract regression check:
python -m scripts.check_environments results/checks/ref --tasks satellite transfer docking rendezvous
python -m scripts.check_environments results/checks/new --reference results/checks/ref --tasks satellite transfer docking rendezvous
```
