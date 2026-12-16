"""Reproducible identities for training runs and first-episode evaluations."""
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(payload)
    os.replace(f.name, path)


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit=None, git_dirty=True)


def metadata(env, task, seed, backend, start, config, checkpoint=None):
    import torch
    versions = {"python": platform.python_version(), "cuda": torch.version.cuda}
    for package in ("torch", "genesis-world", "rsl-rl-lib", "tensordict", "numpy", "scipy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    if backend == "gpu":
        versions["gpu"] = torch.cuda.get_device_name(env.device)
    if start != revision():
        raise RuntimeError("Source tree changed during run")
    plant = getattr(env, "plant", None)
    hz = getattr(env, "agent_hz", None)
    dt = (1.0 / hz) if hz else getattr(env, "dt", None)
    substeps = getattr(env, "substeps", None)
    physics_dt = getattr(plant, "physics_dt", None)
    if physics_dt is None and dt is not None:
        physics_dt = dt / (substeps or 1)
    contract = dict(task=task, seed=seed, num_envs=env.num_envs,
                    domain_randomize=getattr(env, "_domain_randomize", None) or False,
                    benchmark=env.cfg.get("benchmark"), policy_dt=dt,
                    waypoint_parameters=env.cfg.get("waypoint_parameters"),
                    waypoint_sampling=env.cfg.get("waypoint_sampling"),
                    waypoint_preset=env.cfg.get("waypoint_preset"),
                    physics_dt=physics_dt, aero=env.cfg.get("aero"), wind=env.cfg.get("wind"),
                    substeps=substeps or (round(dt / physics_dt) if dt and physics_dt else None),
                    horizon=getattr(env, "max_steps", None),
                    observation_dtype=str(env.get_observations()["policy"].dtype))
    return dict(**start, task_id=task, seed=seed, backend=backend, versions=versions,
                config_hash=digest(config) if config.exists() else None,
                checkpoint_hash=digest(checkpoint) if checkpoint else None,
                runtime_contract=contract, protocol_version="validation-3")


def initial_hash(env, obs):
    """Fingerprint observed initial states and available hidden reference arrays."""
    import torch
    h = hashlib.sha256()
    for name in ("policy", "targets", "target_pos", "target_quat", "r", "v", "m"):
        x = obs["policy"] if name == "policy" else getattr(env, name, None)
        if torch.is_tensor(x):
            h.update(str((name, x.shape, x.dtype)).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
    # Equal factor dictionaries can have different iteration order and
    # consequently different assignments of RNG draws to physical properties.
    for name, x in sorted((getattr(env, "_dr_scales", None) or {}).items()):
        h.update(str(("dr", name, x.shape, x.dtype)).encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def require_landing_config(cfg):
    """Never reinterpret an unversioned scaled checkpoint as full-scale v1."""
    settings = cfg.get("env_kwargs") or {}
    meta = cfg.get("benchmark") or {}
    if (settings.get("benchmark_version") != "v1" or settings.get("aero") != "realistic"
            or meta.get("version", "v1") != "v1"
            or meta.get("task_id", "RocketLanding-FullScale-v1") != "RocketLanding-FullScale-v1"):
        raise ValueError("Missing or incompatible full-scale v1 landing configuration")
