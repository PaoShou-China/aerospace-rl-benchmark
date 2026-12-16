"""Data boundary for classical baselines and demonstrations in benchmark runs."""
from copy import deepcopy
from types import SimpleNamespace

TASKS = {"quadx", "quadx_track", "fixedwing", "quadplane", "rocket",
         "satellite", "transfer", "docking", "rendezvous"}


def policy_only(obs):
    if not hasattr(obs, "keys"):
        return obs
    if "policy" not in obs.keys():
        raise KeyError("Missing actor observation")
    if hasattr(obs, "select"):  # Preserve TensorDict batch metadata for frozen BC.
        return obs.select("policy")
    return {"policy": obs["policy"]}


def nominal_inputs(env, task=None):
    """Copy public constants once. No state, RNG, plant handles or reset callbacks."""
    cfg = getattr(env, "cfg", {})
    task = task or ("quadx_track" if cfg.get("task") == "quadx_track" else cfg.get("vehicle"))
    if task not in TASKS:
        return env
    design = deepcopy(getattr(env, "controller_design", None) or {})
    public = "device num_envs num_actions agent_hz max_steps".split()
    public += {
        "quadx_track": ["ALT_REF", "REF_OFFSET_XY"],
        "rocket": ["f9_real"],
        "satellite": ["num_gimbals", "rotor_axes_ref", "g_cross_r0"],
        "transfer": ["obs_scale", "criteria", "sma0", "ecc0", "rp_ref", "ra_ref"],
        "docking": ["chaser_nose_offset"],
    }.get(task, [])
    fields = {k: deepcopy(getattr(env, k)) for k in public if hasattr(env, k)}
    if task == "fixedwing":
        fields["plant"] = SimpleNamespace(realistic=getattr(getattr(env, "plant", None),
                                                           "realistic", False))
    for key in ("mass", "f_max", "isp", "g0", "dt", "mu", "sma", "rotor_speed",
                "rotor_h_dyn", "inertia", "action_scale"):
        if key in design:
            fields[key] = design[key]
    return SimpleNamespace(controller_design=design, **fields)
