"""实验编排：训练 → 基线 → 评估。

用法:
    python scripts/run_experiment.py                     # 全部阶段
    python scripts/run_experiment.py --phase train       # 只训练
    python scripts/run_experiment.py --phase eval        # 只评估
    python scripts/run_experiment.py --phase baselines   # 只跑基线
    python scripts/run_experiment.py --tasks quadx missile --seeds 11 22

实验矩阵: 3 方法 × 5 种子 × 10 任务 = 150 次训练
    methods:  ppo_scratch | bc_ppo | residual_ppo
    seeds:    11 22 33 44 55
    eval种子: 1011 1022 1033 1044 1055

输出目录: results/5seed/<task>/<method>/seed_<s>/
已存在 run.json 的 run 会自动跳过（可断点续跑）。
日志只记录关键事件（开始/完成/失败），不保存子进程的训练 stdout。
"""

import argparse
import importlib
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# 实验参数（与 run_5seed.py 一致，保证对比公平）
# --------------------------------------------------------------------------- #
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

TASKS = [
    "quadx", "quadx_track", "fixedwing", "quadplane", "rocket",
    "missile", "satellite", "transfer", "docking", "rendezvous",
]
TRAIN_SEEDS = [11, 22, 33, 44, 55]
EVAL_SEEDS = [1011, 1022, 1033, 1044, 1055]
METHODS = [
    "ppo_scratch",
    "flashsac_scratch",
    "bc_ppo",
    "bc_ppo_stable",
    "bc_flashsac",
    "residual_ppo",
    "residual_flashsac",
]
TIER_ALIASES = {
    "T0": "T0_nominal",
    "T1": "T1_realistic_dr",
    "T2": "T2_ood_mismatch",
    "T0_nominal": "T0_nominal",
    "T1_realistic_dr": "T1_realistic_dr",
    "T2_ood_mismatch": "T2_ood_mismatch",
}

BC_RECIPE = dict(steps=512, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)
# Tasks whose expert episode outlasts the shared 512-step BC horizon. Their
# rollouts must cover one full episode (steps=None -> env.max_steps).
# docking (500), satellite (~320) and transfer (166) still fit in 512 steps.
BC_FULL_EPISODE_TASKS = {
    "quadx", "quadx_track", "fixedwing", "quadplane", "rocket", "missile", "rendezvous",
}


def _bc_recipe(task):
    """共享 BC 配方，仅对长回合任务覆盖采集步数。"""
    if task in BC_FULL_EPISODE_TASKS:
        return dict(BC_RECIPE, steps=None)
    return BC_RECIPE


RESIDUAL_RHO = 0.05
BACKEND = "gpu"

OUT_ROOT = _ROOT / "results" / "5seed"
LOG_FILE = OUT_ROOT / "experiment.log"

# 每个任务对应的训练模块（提供 main(**overrides) 入口）
TRAIN_MODULES = {
    "quadx": "environments.multirotor.train_quadx",
    "quadx_track": "environments.multirotor.train_quadx_track",
    "fixedwing": "environments.fixedwing.train_fixedwing",
    "quadplane": "environments.vtol.train_quadplane",
    "rocket": "environments.rocket.train_rocket",
    "missile": "environments.missile.train_missile",
    "satellite": "environments.satellite.attitude_control.train_satellite",
    "transfer": "environments.satellite.orbit_transfer.train_transfer",
    "docking": "environments.satellite.rendezvous_docking.train_docking",
    "rendezvous": "environments.satellite.rendezvous_docking.train_rendezvous",
}


def log(msg):
    """写一行日志到控制台和 experiment.log。"""
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------- #
# 训练阶段
# --------------------------------------------------------------------------- #
def _proc_error(proc):
    """失败原因：优先 stderr 最后一行，其次信号名（段错误时 stderr 往往为空）。"""
    if proc is None:
        return "subprocess failed to start"
    lines = [s for s in (proc.stderr or "").splitlines() if s.strip()]
    if lines:
        return lines[-1]
    if proc.returncode < 0:
        try:
            import signal as _signal
            return f"killed by {_signal.Signals(-proc.returncode).name}"
        except ValueError:
            return f"killed by signal {-proc.returncode}"
    return f"exit code {proc.returncode}"


def _train_one(job, attempts=3):
    """跑一次 (task, method, seed) 训练，子进程隔离防止 Genesis 崩溃传染。

    失败自动重试：Genesis 偶发的中途崩溃（NaN/求解器异常）重跑通常可恢复。
    attempts=3 + 30s 延迟，覆盖间歇性的 26s 段错误（连续两次同点崩溃的概率低）。
    """
    task, method, seed, tier = job if len(job) == 4 else (*job, None)
    base_root = OUT_ROOT / TIER_ALIASES[tier] if tier is not None else OUT_ROOT
    out = base_root / task / method / f"seed_{seed}"

    # 已完成则跳过
    if (out / "run.json").exists():
        return

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # BC 初始化：bc_ppo / bc_ppo_stable 复用同 task+seed 的共享 BC checkpoint；
    # bc_flashsac 直接在 FlashSACRunner 内部做 actor 回归 + replay buffer 注入
    bc_dir = OUT_ROOT / task / "bc_shared" / f"seed_{seed}"
    ckpt = bc_dir / "bc_checkpoint.pt"
    bc_src = "None"
    if method in ("bc_ppo", "bc_ppo_stable"):
        from algorithms.warmstart.bc_warmstart import BC_DEFAULTS, bc_recipe_matches

        recipe = _bc_recipe(task)
        expected = {**BC_DEFAULTS, **recipe}
        if ckpt.exists() and not bc_recipe_matches(str(ckpt), task, expected):
            log(f"STALE {task}/seed_{seed}: BC recipe changed, refitting")
            ckpt.unlink(missing_ok=True)
            (bc_dir / (ckpt.name + ".recipe.json")).unlink(missing_ok=True)
        if not ckpt.exists():
            log(f"BC    {task}/seed_{seed}")
            _run_bc_init(task, seed, bc_dir, ckpt)
        bc_src = (
            "{'steps': %r, 'epochs': %d, 'batch_size': %d, 'lr': %g,"
            " 'fit_critic': %s, 'checkpoint': %r}"
            % (recipe["steps"], recipe["epochs"], recipe["batch_size"],
               recipe["lr"], recipe["fit_critic"], str(ckpt))
        )
    elif method == "bc_flashsac":
        recipe = _bc_recipe(task)
        bc_src = (
            "{'steps': %r, 'epochs': 50, 'batch_size': 2048, 'lr': %g, 'critic_warmup_steps': 100}"
            % (recipe["steps"], recipe["lr"])
        )

    # 写临时 runner 脚本（每次尝试重写），避免 python -c 的引号嵌套问题
    runner = OUT_ROOT / f"_tmp_runner_{task}_{method}_{seed}.py"
    proc = None
    for attempt in range(1, attempts + 1):
        runner.write_text(_runner_template(task, method, seed, str(out), bc_src, tier=tier))
        try:
            proc = subprocess.run(
                [sys.executable, str(runner)], cwd=_ROOT,
                capture_output=True, text=True, timeout=None,
            )
        finally:
            runner.unlink(missing_ok=True)
        if proc.returncode == 0:
            break
        if attempt < attempts:
            err = _proc_error(proc)
            log(f"RETRY {task}/{method}/seed_{seed} (第{attempt}次失败: {err[:100]})")
            time.sleep(30)  # 给 GPU/Genesis 状态一个冷却窗口，降低连续崩溃概率

    elapsed = time.perf_counter() - t0
    if proc is None or proc.returncode != 0:
        err = _proc_error(proc)
        log(f"FAIL  {task}/{method}/seed_{seed} ({elapsed:.0f}s) {err[:150]}")
    else:
        log(f"DONE  {task}/{method}/seed_{seed} ({elapsed:.0f}s)")


def _run_bc_init(task, seed, bc_dir, ckpt):
    """生成共享 BC 初始化 checkpoint（同 task+seed 的 bc_ppo 复用）。"""
    bc_dir.mkdir(parents=True, exist_ok=True)
    # 文件名按 task+seed 唯一：两个 worker 并发时不能写同一个临时脚本
    script = OUT_ROOT / f"_tmp_bc_init_{task}_{seed}.py"
    script.write_text(_bc_init_template(task, seed, str(bc_dir), str(ckpt)))
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=_ROOT,
        capture_output=True, text=True, timeout=3600,
    )
    script.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"BC init failed: {proc.stderr[-500:]}")


def _bc_init_template(task, seed, bc_dir, ckpt):
    """BC 初始化：调用训练模块的 main(updates=0)，只跑 BC 预热并保存 checkpoint。"""
    recipe = _bc_recipe(task)
    return (
        "import sys; sys.path.insert(0, %r)\n"
        "from %s import main\n"
        "main(\n"
        "    seed=%d,\n"
        "    out_dir=%r,\n"
        "    updates=0,\n"
        "    clean=True,\n"
        "    performance=True,\n"
        "    bc_warmstart={\n"
        "        'steps': %r, 'epochs': %d, 'batch_size': %d, 'lr': %g,\n"
        "        'fit_critic': %s, 'save_checkpoint': %r,\n"
        "    },\n"
        ")\n"
        % (
            str(_ROOT), TRAIN_MODULES[task], seed, bc_dir,
            recipe["steps"], recipe["epochs"], recipe["batch_size"],
            recipe["lr"], recipe["fit_critic"], ckpt,
        )
    )


def _runner_template(task, method, seed, out, bc_src, tier=None):
    """生成训练 runner 脚本（子进程隔离，异常写 stderr 便于定位）。"""
    lines = [
        "import sys, traceback",
        "sys.path.insert(0, %r)" % str(_ROOT),
        "from %s import main" % TRAIN_MODULES[task],
        "",
        "overrides = {",
        "    'seed': %d," % seed,
        "    'out_dir': %r," % out,
        "    'bc_warmstart': %s," % bc_src,
        "    'performance': True,",
        "}",
    ]
    if tier is not None:
        canonical_tier = TIER_ALIASES[tier]
        lines += [
            "from environments import ENV_REGISTRY",
            "from environments.common.tiers import tier_env_kwargs",
            "overrides['env_kwargs'] = tier_env_kwargs(%r, %r, ENV_REGISTRY[%r][0])"
            % (task, canonical_tier, task),
        ]
    if method in ("flashsac_scratch", "bc_flashsac", "residual_flashsac"):
        lines += [
            "from configs.tasks import get_task_spec",
            "_spec = get_task_spec(%r)" % task,
            "_sac_envs, _sac_steps = 256, 32",
            "overrides['algo'] = 'flash_sac'",
            "overrides['num_envs'] = _sac_envs",
            "overrides['num_steps_per_env'] = _sac_steps",
            "overrides['updates'] = max(1, int(_spec.flashsac_transitions // (_sac_envs * _sac_steps)))",
        ]
    if method == "bc_ppo_stable":
        # 稳定化 BC->PPO：冻结 BC 观测归一化 + KL 锚定 BC 策略 + 前 10 次更新冻结 actor 预热 critic
        lines += [
            "overrides['freeze_obs_norm'] = True",
            "overrides['kl_anchor_coef'] = 0.05",
            "overrides['bc_anchor'] = {'coef': 0.05}",
            "overrides['actor_freeze_updates'] = 10",
        ]
    elif method in ("residual_ppo", "residual_flashsac"):
        # 残差方法：外包基线控制器，actor 输出层零初始化（未训练时残差恒为 0）
        lines += [
            "from algorithms.baselines.baselines import build_baseline",
            "from algorithms.residual.residual_env import ResidualVecEnv, zero_init_policy_output",
            "",
            "def _wrap(env, _task=%r):" % task,
            "    return ResidualVecEnv(env, build_baseline(_task, env, None),",
            "                         residual_rho=%g, residual_squash='identity', task=_task)" % RESIDUAL_RHO,
            "",
            "overrides['env_wrapper'] = _wrap",
            "overrides['runner_init_hook'] = zero_init_policy_output",
        ]
    lines += [
        "",
        "try:",
        "    main(**overrides)",
        "except BaseException:",
        "    sys.stderr.write(traceback.format_exc())",
        "    sys.stderr.flush()",
        "    raise",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 评估阶段
# --------------------------------------------------------------------------- #
def _eval_one(job):
    """评估一个训练好的 checkpoint 在指定 eval seed 下的表现。"""
    task, method, seed, eval_seed, tier = job if len(job) == 5 else (*job, None)
    base_root = OUT_ROOT / TIER_ALIASES[tier] if tier is not None else OUT_ROOT
    run_dir = base_root / task / method / f"seed_{seed}"
    report = run_dir / f"eval_seed_{eval_seed}.json"
    if report.exists():
        return
    cmd = [
        sys.executable, str(_ROOT / "scripts" / "eval.py"),
        task, "--out", str(run_dir), "--seed", str(eval_seed),
        "--report-name", report.name,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log(f"FAIL  eval {task}/{method}/seed_{seed}@{eval_seed}")


# --------------------------------------------------------------------------- #
# 基线阶段
# --------------------------------------------------------------------------- #
def _baseline_one(job):
    """跑经典控制器基线（default + 2 变体）。"""
    task, variant, eval_seed, tier = job if len(job) == 4 else (*job, None)
    base_root = OUT_ROOT / TIER_ALIASES[tier] if tier is not None else OUT_ROOT
    name = variant or "default"
    out = base_root / task / "baselines" / name / f"seed_{eval_seed}"
    expected = out / (f"baseline_{variant}.json" if variant else "baseline.json")
    if expected.exists() or (out / "baseline.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    # 基线使用与训练相同的环境配置（优先 ppo_scratch/seed_11，回退到任意已有训练 config.json）
    src = base_root / task / "ppo_scratch" / "seed_11" / "config.json"
    if not src.exists():
        cands = sorted((base_root / task).glob("*/*/config.json"))
        src = cands[0] if cands else src
    if src.exists() and not (out / "config.json").exists():
        shutil.copy(src, out / "config.json")
    dr_flag = "off" if (tier is not None and TIER_ALIASES[tier] == "T0_nominal") else "on"
    cmd = [
        sys.executable, str(_ROOT / "scripts" / "baseline_eval.py"),
        task, "--out", str(out), "--seed", str(eval_seed),
        "--domain-randomize", dr_flag,
    ]
    if variant:
        cmd += ["--baseline", variant]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log(f"FAIL  baseline {task}/{name}@{eval_seed}")


def _baseline_variants(task):
    from algorithms.baselines.baselines import BASELINE_VARIANTS, BUILDERS
    default_cls = BUILDERS[task]
    others = [n for n, c in BASELINE_VARIANTS.get(task, {}).items() if c is not default_cls]
    return [None] + sorted(others)[:2]


# --------------------------------------------------------------------------- #
# 进程池
# --------------------------------------------------------------------------- #
def _run_pool(jobs, worker, workers):
    if not jobs:
        return
    # spawn 上下文：每个子进程独立 CUDA 上下文，maxtasksperchild=1 避免状态泄漏
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
        for i, _ in enumerate(pool.imap_unordered(worker, jobs)):
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                log(f"进度 {i + 1}/{len(jobs)}")


def main():
    parser = argparse.ArgumentParser(description="实验编排：训练+基线+评估")
    parser.add_argument("--phase", choices=("train", "eval", "baselines", "all"), default="all")
    parser.add_argument("--tasks", nargs="*", default=TASKS, choices=TASKS)
    parser.add_argument("--seeds", nargs="*", type=int, default=TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=EVAL_SEEDS)
    parser.add_argument("--methods", nargs="*", default=METHODS, choices=METHODS)
    parser.add_argument("--tier", default=None, choices=tuple(TIER_ALIASES.keys()))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    # 2 workers 保持 GPU 利用率在 70-80%，避免 100% 满载
    workers = min(args.workers, 3)

    # --- 训练 ---
    if args.phase in ("train", "all"):
        jobs = [(t, m, s, args.tier) for t in args.tasks for s in args.seeds for m in args.methods]
        log(f"=== 训练阶段: {len(jobs)} runs, {workers} workers ===")
        _run_pool(jobs, _train_one, workers)

    # --- 基线 ---
    if args.phase in ("baselines", "all"):
        jobs = [
            (t, v, es, args.tier)
            for t in args.tasks for v in _baseline_variants(t) for es in args.eval_seeds
        ]
        log(f"=== 基线阶段: {len(jobs)} runs ===")
        _run_pool(jobs, _baseline_one, workers)

    # --- 评估 ---
    if args.phase in ("eval", "all"):
        jobs = [
            (t, m, s, es, args.tier)
            for t in args.tasks for s in args.seeds for m in args.methods for es in args.eval_seeds
        ]
        log(f"=== 评估阶段: {len(jobs)} runs ===")
        _run_pool(jobs, _eval_one, workers)

    log("=== 全部完成 ===")


if __name__ == "__main__":
    main()
