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
仅通过完整性验证的 run 会自动跳过（可断点续跑）。
日志只记录关键事件（开始/完成/失败），不保存子进程的训练 stdout。
"""

import argparse
import math
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# 实验参数（与 run_5seed.py 一致，保证对比公平）
# --------------------------------------------------------------------------- #
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from algorithms.provenance import digest as _sha  # noqa: E402

TASKS = [
    "quadx", "quadx_track", "fixedwing", "quadplane", "rocket",
    "missile", "satellite", "transfer", "docking", "rendezvous",
]
TRAIN_SEEDS = [11, 22, 33, 44, 55]
EVAL_SEEDS = [1011, 1022, 1033, 1044, 1055]
METHODS = ["ppo_scratch", "bc_ppo", "residual_ppo"]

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


EVAL_ENVS = 1024
CONTACT_METRICS = {"touch_speed", "touch_ang_vel", "touch_tilt", "touch_xy_error_m"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_finite(value):
    if isinstance(value, float):
        _require(math.isfinite(value), "non-finite value")
    elif isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item)


def _read(path):
    data = json.loads(path.read_text())
    _require(isinstance(data, dict), f"invalid object in {path}")
    _check_finite(data)
    return data


def _commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()


def _identity(report, seed, config, checkpoint=None):
    _require(report.get("git_dirty") is False and report.get("git_commit") == _commit(),
             "dirty or different code revision")
    _require(report.get("backend") == BACKEND, "backend mismatch")
    _require(report.get("seed") == seed, "seed mismatch")
    _require(report.get("config_hash") == _sha(config), "config hash mismatch")
    if checkpoint is not None:
        _require(checkpoint.stat().st_size and report.get("checkpoint_hash") == _sha(checkpoint),
                 "checkpoint hash mismatch")


def validate_train(out, task, method, seed):
    run = _read(out / "run.json")
    cfg = _read(out / "config.json")
    _identity(run, seed, out / "config.json", out / "checkpoint.pt")
    _require(run.get("task_id") == task and run.get("algo") == "ppo", "task or algorithm mismatch")
    _require(cfg.get("experiment_meta", {}).get("method") == method, "method mismatch")
    _require(bool(cfg.get("bc_warmstart")) == (method == "bc_ppo"), "BC mismatch")
    if method == "bc_ppo":
        bc = cfg["bc_warmstart"]
        _require(bc.get("pairs_collected", 0) > 0 and bc.get("initialization_seconds", 0) > 0
                 and run.get("expert_transitions") == bc["pairs_collected"]
                 and run.get("total_transitions") == run["transitions"] + bc["pairs_collected"]
                 and run.get("total_learning_seconds") == run["train_wall_seconds"] + bc["initialization_seconds"],
                 "missing BC costs or inconsistent totals")
    residual = cfg.get("residual") or {}
    _require(bool(residual.get("controller")) == (method == "residual_ppo"), "residual mismatch")
    for key in ("transitions", "train_wall_seconds", "updates"):
        _require(type(run.get(key)) in (int, float) and run[key] > 0, f"invalid {key}")
    _require(isinstance(cfg.get("env_kwargs"), dict), "missing env_kwargs")
    return run, cfg["env_kwargs"]


def validate_eval(path, task, es, env_kwargs, variant=None, *, policy=False):
    rep = _read(path)
    cfg = path.parent / "config.json"
    _identity(rep, es, cfg, path.parent / "checkpoint.pt" if policy else None)
    _require(rep.get("task") == task and rep.get("env_kwargs") == env_kwargs,
             "task or environment mismatch")
    _require(_read(cfg).get("env_kwargs") == env_kwargs, "config environment mismatch")
    _require(rep.get("profile", "matched") == "matched", "sensitivity study in main matrix")
    scenario = rep.get("scenario_hash")
    _require(isinstance(scenario, str) and len(scenario) == 64
             and all(c in "0123456789abcdef" for c in scenario), "invalid scenario hash")
    _require(isinstance(rep.get("runtime_contract"), dict)
             and rep["runtime_contract"].get("task") == task
             and rep["runtime_contract"].get("seed") == es, "missing runtime contract")
    if policy:
        _require(rep.get("quick") is False, "quick evaluation")
    else:
        _require(rep.get("baseline_variant") == (variant or "default"), "baseline mismatch")
    _require(rep.get("protocol") == "first_episode_per_replica" and rep.get("complete") is True,
             "incomplete cohort or wrong protocol")
    for key in ("num_envs", "episodes_finished", "episodes_expected"):
        _require(type(rep.get(key)) is int and rep[key] == EVAL_ENVS, f"invalid {key}")
    n = rep.get("successes")
    _require(type(n) is int and 0 <= n <= EVAL_ENVS, "invalid success count")
    _require(type(rep.get("success_rate")) in (int, float) and rep["success_rate"] == n / EVAL_ENVS,
             "inconsistent success rate")
    rows = rep.get("episodes")
    _require(isinstance(rows, list) and len(rows) == EVAL_ENVS, "missing episode rows")
    for i, row in enumerate(rows):
        _require(isinstance(row, dict) and row.get("replica") == i and row.get("complete") is True
                 and type(row.get("success")) is bool and type(row.get("episode_return")) in (int, float),
                 f"invalid replica {i}")
    _require(sum(row["success"] for row in rows) == n, "replica count mismatch")
    counts = rep.get("metric_counts")
    _require(isinstance(counts, dict) and counts and
             all(type(v) in (int, float) for v in counts.values()), "invalid metric counts")
    if CONTACT_METRICS.intersection(counts):
        _require(0 <= counts.get("pad_touch_rate", -1) <= EVAL_ENVS, "invalid touch denominator")
    from scripts.first_episode import lower_tail
    tails = rep.get("metric_tails")
    _require(isinstance(tails, dict) and tails.keys() == counts.keys(), "missing metric tails")
    for row in rows:
        values = row.get("metrics")
        _require(isinstance(values, dict), "missing physical measurements")
        if "pad_touch_rate" in counts:
            _require(values.get("pad_touch_rate") in (0, 1), "invalid touch indicator")
        expected_keys = counts.keys() if values.get("pad_touch_rate") else counts.keys() - CONTACT_METRICS
        _require(values.keys() == expected_keys and all(type(v) in (float, int) for v in values.values()),
                 "invalid measurement row")
    for key, total in counts.items():
        series = [row["metrics"][key] for row in rows if key in row["metrics"]]
        _require(sum(series) == total, f"inconsistent sum of {key}")
        expected_tail = dict(n=len(series), lower_mean_05=lower_tail(series),
                             upper_mean_05=-lower_tail([-x for x in series]) if series else None)
        _require(tails[key] == expected_tail, f"inconsistent tails of {key}")
    ordered = sorted(row["episode_return"] for row in rows)
    mass = 0.05 * EVAL_ENVS
    k = int(mass)
    expected = (sum(ordered[:k]) + (mass - k) * ordered[k]) / mass
    _require(rep.get("return_lower_cvar_05") == expected, "invalid return tail")
    return rep


def _cached(path, validator, *args, **kwargs):
    if not path.exists():
        return False
    try:
        validator(*args, **kwargs)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        log(f"STALE {path}: {exc}")
        return False
    return True


def frozen_config(root, task):
    obj = _read(root / "evaluation_config.json")
    _require(obj.get("task") == task and obj.get("git_commit") == _commit()
             and isinstance(obj.get("env_kwargs"), dict) and obj.get("num_envs") == EVAL_ENVS,
             "invalid evaluation configuration")
    variants = obj.get("variants")
    _require(isinstance(variants, list) and len(variants) == 3 and variants[0] is None
             and all(isinstance(v, str) and v.isidentifier() for v in variants[1:])
             and len(set(variants)) == 3, "invalid baseline matrix")
    return obj


def _freeze(task, methods, seeds):
    root = OUT_ROOT / task
    settings = [validate_train(root / m / f"seed_{s}", task, m, s)[1]
                for m in methods for s in seeds]
    _require(all(v == settings[0] for v in settings), f"{task}: training environments differ")
    cfg = dict(task=task, git_commit=_commit(), env_kwargs=settings[0],
               num_envs=EVAL_ENVS, variants=_baseline_variants(task))
    path = root / "evaluation_config.json"
    if path.exists():
        _require(frozen_config(root, task) == cfg, f"{path}: frozen protocol changed, archive old results")
    else:
        with path.open("x") as fp:
            json.dump(cfg, fp, indent=2)
    frozen_config(root, task)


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
    task, method, seed = job
    out = OUT_ROOT / task / method / f"seed_{seed}"

    # 已完成则跳过
    if _cached(out / "run.json", validate_train, out, task, method, seed):
        return

    if out.exists() and any(out.iterdir()):
        # Training with clean=True must not destroy previous evidence.
        archive = out.with_name(f"{out.name}.stale-{time.time_ns()}")
        out.rename(archive)
        log(f"Archived existing outputs in {archive}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Fit once inside the training run so its report includes all expert
    # interactions and fitting time. No external BC cache can bypass validation.
    bc_src = repr(_bc_recipe(task)) if method == "bc_ppo" else "None"

    # 写临时 runner 脚本（每次尝试重写），避免 python -c 的引号嵌套问题
    proc = None
    for attempt in range(1, attempts + 1):
        src = _runner_template(task, method, seed, str(out), bc_src)
        proc = _run_script(src)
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
        raise RuntimeError(f"Training {job} failed: {err}")
    else:
        validate_train(out, task, method, seed)
        log(f"DONE  {task}/{method}/seed_{seed} ({elapsed:.0f}s)")


def _run_script(source, timeout=None):
    with tempfile.TemporaryDirectory(prefix="aerospace-run-") as directory:
        script = Path(directory) / "runner.py"
        script.write_text(source, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(script)], cwd=_ROOT,
            capture_output=True, text=True, timeout=timeout,
        )


def _runner_template(task, method, seed, out, bc_src):
    """生成训练 runner 脚本（子进程隔离，异常写 stderr 便于定位）。"""
    lines = [
        "import sys, traceback",
        "sys.path.insert(0, %r)" % str(_ROOT),
        "from %s import main" % TRAIN_MODULES[task],
        "",
        "overrides = {",
        "    'seed': %d," % seed,
        "    'experiment_meta': {'method': %r}," % method,
        "    'resume': False,",
        "    'clean': True,",
        "    'out_dir': %r," % out,
        "    'bc_warmstart': %s," % bc_src,
        "    'performance': True,",
        "}",
    ]
    if method == "residual_ppo":
        # 残差方法：外包基线控制器，actor 输出层零初始化（未训练时残差恒为 0）
        lines += [
            "from algorithms.baselines.baselines import build_baseline",
            "from algorithms.residual.residual_env import ResidualVecEnv, zero_init_policy_output",
            "",
            "def _wrap(env, _task=%r):" % task,
            "    return ResidualVecEnv(env, build_baseline(_task, env, None),",
            "                         residual_rho=%g, task=_task)" % RESIDUAL_RHO,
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
def _eval_one(job, *, output=None):
    """评估一个训练好的 checkpoint 在指定 eval seed 下的表现。"""
    task, method, seed, eval_seed = job
    run_dir = (output or OUT_ROOT) / task / method / f"seed_{seed}"
    report = run_dir / f"eval_seed_{eval_seed}.json"
    _, env = validate_train(run_dir, task, method, seed)
    _require(env == frozen_config((output or OUT_ROOT) / task, task)["env_kwargs"], "frozen environment mismatch")
    if _cached(report, validate_eval, report, task, eval_seed, env, policy=True):
        return
    cmd = [
        sys.executable, str(_ROOT / "scripts" / "eval.py"),
        task, "--out", str(run_dir), "--seed", str(eval_seed),
        "--report-name", report.name, "--num-envs", str(EVAL_ENVS),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Evaluation {job} failed: {_proc_error(proc)}")
    validate_eval(report, task, eval_seed, env, policy=True)


# --------------------------------------------------------------------------- #
# 基线阶段
# --------------------------------------------------------------------------- #
def _baseline_one(job, *, output=None):
    """跑经典控制器基线（default + 2 变体）。"""
    task, variant, eval_seed = job
    name = variant or "default"
    out = (output or OUT_ROOT) / task / "baselines" / name / f"seed_{eval_seed}"
    expected = out / (f"baseline_{variant}.json" if variant else "baseline.json")
    root = (output or OUT_ROOT) / task
    env = frozen_config(root, task)["env_kwargs"]
    if _cached(expected, validate_eval, expected, task, eval_seed, env, variant):
        return
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "evaluation_config.json", out / "config.json")
    cmd = [
        sys.executable, str(_ROOT / "scripts" / "baseline_eval.py"),
        task, "--out", str(out), "--seed", str(eval_seed),
        "--domain-randomize", "config", "--num-envs", str(EVAL_ENVS),
    ]
    if variant:
        cmd += ["--baseline", variant]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Baseline {job} failed: {_proc_error(proc)}")
    validate_eval(expected, task, eval_seed, env, variant)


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
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for group in (args.tasks, args.methods, args.seeds, args.eval_seeds):
        if not group or len(set(group)) != len(group):
            parser.error("Each selection must be non-empty and unique")
    if set(args.seeds) & set(args.eval_seeds) or args.workers < 1:
        parser.error("Use disjoint train/test seeds and positive workers")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=_ROOT):
        parser.error("Commit or archive working tree changes before a formal experiment")

    for task in args.tasks:
        root = OUT_ROOT / task
        if (root / "evaluation_config.json").exists() or args.phase in ("baselines", "eval"):
            frozen_config(root, task)

    if args.phase in ("train", "all"):
        from scripts.preflight import check
        check(args.tasks, args.methods)

    # 2 workers 保持 GPU 利用率在 70-80%，避免 100% 满载
    workers = min(args.workers, 3)

    # --- 训练 ---
    if args.phase in ("train", "all"):
        jobs = [(t, m, s) for t in args.tasks for s in args.seeds for m in args.methods]
        log(f"=== 训练阶段: {len(jobs)} runs, {workers} workers ===")
        _run_pool(jobs, _train_one, workers)
        for task in args.tasks:
            _freeze(task, args.methods, args.seeds)

    # --- 基线 ---
    if args.phase in ("baselines", "all"):
        jobs = [(t, v, es) for t in args.tasks for v in frozen_config(OUT_ROOT / t, t)["variants"] for es in args.eval_seeds]
        log(f"=== 基线阶段: {len(jobs)} runs ===")
        _run_pool(jobs, _baseline_one, workers)

    # --- 评估 ---
    if args.phase in ("eval", "all"):
        jobs = [
            (t, m, s, es)
            for t in args.tasks for s in args.seeds for m in args.methods for es in args.eval_seeds
        ]
        log(f"=== 评估阶段: {len(jobs)} runs ===")
        _run_pool(jobs, _eval_one, workers)

    log("=== 全部完成 ===")


if __name__ == "__main__":
    main()
