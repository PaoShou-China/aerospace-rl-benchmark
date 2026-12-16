"""Exercise real training entry points without allocating a simulator."""
import importlib
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_experiment as jobs


def check(tasks, methods):
    from algorithms.train_utils import run_training, build_cfg
    from environments import ENV_REGISTRY
    for task in tasks:
        entry = importlib.import_module(jobs.TRAIN_MODULES[task])
        if len(jobs._baseline_variants(task)) != 3:
            raise ValueError(f"{task}: require three distinct baseline arms")
        settings = []
        for method in methods:
            bc = "{'steps': 16}" if method == "bc_ppo" else "None"
            with patch.object(entry, "run_training") as capture:
                exec(jobs._runner_template(task, method, 11, "dry_run", bc), {})
            capture.assert_called_once()
            args, kw = capture.call_args
            bound = inspect.signature(run_training).bind(*args, **kw).arguments
            if (bound["task"] != task or bound["env_cls"] != ENV_REGISTRY[task][0]
                    or kw.get("seed") != 11 or kw.get("out_dir") != "dry_run"
                    or kw.get("experiment_meta", {}).get("method") != method):
                raise ValueError(f"{task}/{method}: runner identity mismatch")
            if bool(kw.get("bc_warmstart")) != (method == "bc_ppo"):
                raise ValueError(f"{task}/{method}: wrong BC state")
            for key in ("env_wrapper", "runner_init_hook"):
                if callable(kw.get(key)) != (method == "residual_ppo"):
                    raise ValueError(f"{task}/{method}: wrong {key}")
            env_kwargs = kw.get("env_kwargs") or {}
            inspect.signature(bound["env_cls"]).bind(num_envs=2, backend="cpu", seed=11, **env_kwargs)
            inspect.signature(build_cfg).bind(**bound.get("algo_overrides", {}))
            settings.append(env_kwargs)
        if any(item != settings[0] for item in settings):
            raise ValueError(f"{task}: environments differ across methods")
        print(f"Verified entry points for {task} ({len(methods)} methods)")


if __name__ == "__main__":
    check(sys.argv[1:] or jobs.TASKS, jobs.METHODS)
