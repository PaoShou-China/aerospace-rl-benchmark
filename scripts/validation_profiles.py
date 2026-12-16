"""Separate paired sensitivity studies from the frozen training-matched table."""
import json
import math

AIR = {"quadx", "quadplane", "fixedwing", "rocket"}
SPACE = {"satellite", "transfer", "docking", "rendezvous"}
PROFILES = ("matched", "E0", "E1", "E2", "E3", "E4", "E5")


def add_profiles(parser):
    parser.add_argument("--profile", choices=PROFILES, default="matched")
    parser.add_argument("--ood-ranges", help="JSON file of predeclared, disjoint factor ranges for E5")


def apply_profile(task, kwargs, profile, ranges=None):
    if bool(ranges) != (profile == "E5"):
        raise ValueError("Supply --ood-ranges only and always for E5")
    if task == "rocket":
        if profile == "E0" or kwargs.get("benchmark_version", "v1") != "v1" or kwargs.get("aero", "realistic") != "realistic":
            raise ValueError("Only full-scale v1 with realistic aero is available")
        kwargs = dict(kwargs, benchmark_version="v1", aero="realistic")
    if profile == "matched":
        return dict(kwargs)
    if profile not in PROFILES or task not in AIR | SPACE | {"quadx_track"}:
        raise ValueError("No such validation profile for this task")
    air = task in AIR
    if not air and profile in ("E0", "E3", "E4"):
        raise ValueError("This task does not expose selectable airflow models")
    result = dict(kwargs)
    if air:
        if result.get("measured_wind") or result.get("variation", "nominal") != "nominal":
            raise ValueError("Do not mix wind sources or physical variations")
        result.update(aero="legacy" if profile == "E0" else "realistic",
                      steady_wind=None, severity="moderate",
                      dryden=0.3 if profile in ("E3", "E4", "E5") else 0.0)
    if result.get("param_mismatch"):
        raise ValueError("Profile studies require zero static mismatch")
    if profile in ("E0", "E1", "E3"):
        result["domain_randomize"] = False
    else:
        factors = result.get("domain_randomize")
        if not isinstance(factors, dict) or not factors:
            raise ValueError("This study requires explicit nonempty training ranges")
        if profile == "E5":
            shift = json.loads(ranges.read_text())
            if not isinstance(shift, dict) or not shift or not shift.keys() <= factors.keys():
                raise ValueError("Choose at least one known training factor for E5")
            for key, bounds in shift.items():
                if not isinstance(bounds, list) or len(bounds) != 2:
                    raise ValueError("Expected a pair of OOD factors")
                a, b = bounds
                lo, hi = factors[key]
                if not (math.isfinite(a) and math.isfinite(b) and 0 < a <= b and (b < lo or a > hi)):
                    raise ValueError(f"Invalid or overlapping OOD interval for {key}")
            result["domain_randomize"] = {**factors, **shift}
    return result
