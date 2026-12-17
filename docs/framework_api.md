# AerospaceRL GPU-Native Framework API

AerospaceRL is designed for **zero-CPU-copy GPU-resident vectorized RL** using the `rsl-rl` `VecEnv` / `TensorDict` contract (no Gymnasium CPU/NumPy overhead).

## 1. Unified GPU Environment Factory (`environments.make`)

```python
from environments import list_tasks, make

print(list_tasks())
# ['docking', 'fixedwing', 'missile', 'quadplane', 'quadx',
#  'quadx_track', 'rendezvous', 'rocket', 'satellite', 'transfer']

# GPU-native 5-tuple TensorDict env (defaults: num_envs=1024, backend='gpu'):
env = make("rocket", num_envs=1024, backend="gpu", seed=11, tier="T1")

# Direct RSL-RL VecEnv wrapper (obs, rew, done, extras — 100% on GPU):
rsl_env = make("satellite", num_envs=1024, backend="gpu", seed=11, as_rsl=True)

# Bounded Residual RL around observation-isolated classical GNC (100% on GPU):
res_env = make("docking", num_envs=1024, backend="gpu", seed=11, residual_wrapper=True, residual_rho=0.05, as_rsl=True)
```

## 2. Unified Policy Loading & 4-Axis GPU Evaluation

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

# Deterministic cross-commit regression check (GPU default):
python -m scripts.check_environments results/checks/ref --tasks satellite transfer docking rendezvous --backend gpu
python -m scripts.check_environments results/checks/new --reference results/checks/ref --tasks satellite transfer docking rendezvous --backend gpu
```
