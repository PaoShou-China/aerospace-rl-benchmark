"""Evaluation and robustness tier presets for AerospaceRL Benchmark.

This module centralizes the three standardized difficulty tiers used across
the ICML benchmark experiments so that every runner (`run_experiment.py`,
`run_tier_robustness.py`, etc.) passes identical environment kwargs:

- ``T0_nominal``:
    Nominal plant (`aero="legacy"` for atmospheric tasks, `domain_randomize=False`,
    zero wind/disturbance overrides). Used for the formal 5-seed main benchmark (E1).
- ``T1_realistic_dr``:
    High-fidelity realistic aerodynamics (`aero="realistic"` where supported)
    combined with per-episode domain randomization (`domain_randomize=True`).
    Used for the atmospheric robustness recovery study (E3).
- ``T2_ood_mismatch``:
    Out-of-distribution stress tier (`aero="realistic"`, `domain_randomize=True`,
    plus wider perturbation scale metadata for OOD evaluation).
"""

from __future__ import annotations

import inspect
from typing import Any

# Atmospheric tasks that expose the `aero` ("legacy" / "realistic") toggle.
AERO_REALISTIC_TASKS = frozenset(
    {"quadx", "quadx_track", "fixedwing", "quadplane", "rocket", "missile"}
)

TIERS: dict[str, dict[str, Any]] = {
    "T0_nominal": {
        "description": "Nominal plant without domain randomization (formal E1 baseline).",
        "aero": "legacy",
        "domain_randomize": False,
        "dr_scale": 1.0,
    },
    "T1_realistic_dr": {
        "description": "Realistic aerodynamics + per-episode domain randomization (E3).",
        "aero": "realistic",
        "domain_randomize": True,
        "dr_scale": 1.0,
    },
    "T2_ood_mismatch": {
        "description": "Realistic aerodynamics + amplified OOD domain randomization.",
        "aero": "realistic",
        "domain_randomize": True,
        "dr_scale": 1.5,
    },
}

VALID_TIERS = tuple(TIERS.keys())


def get_tier_spec(tier: str) -> dict[str, Any]:
    """Return a copy of the tier specification dictionary."""
    if tier not in TIERS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {VALID_TIERS}")
    return dict(TIERS[tier])


def tier_env_kwargs(task: str, tier: str, env_cls: type | None = None) -> dict[str, Any]:
    """Build environment constructor kwargs for `(task, tier)`.

    Only kwargs accepted by `env_cls.__init__` are returned when `env_cls` is
    provided, so callers never fail on tasks that do not expose `aero` or
    `domain_randomize` (for example, `quadx_track` or orbital tasks).
    """
    spec = get_tier_spec(tier)
    dr_on = bool(spec["domain_randomize"])
    dr_scale = float(spec.get("dr_scale", 1.0))
    dr_val: Any = {"__scale__": dr_scale} if (dr_on and dr_scale != 1.0) else dr_on
    kw: dict[str, Any] = {"domain_randomize": dr_val}
    if task in AERO_REALISTIC_TASKS:
        kw["aero"] = str(spec["aero"])

    if env_cls is not None:
        sig = inspect.signature(env_cls.__init__)
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not has_varkw:
            kw = {k: v for k, v in kw.items() if k in sig.parameters}
    return kw
