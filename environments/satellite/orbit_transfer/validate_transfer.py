"""Independent NumPy convergence and feasibility checks for transfer-v2."""
import json
import numpy as np


def propagate(substeps=30, burn=True, n=128):
    """Propagate n nominal phases, optionally burning near apogee, in SI units."""
    mu, a, e = 3.986004418e14, 1e7, 0.15
    raan, inc, argp = np.pi * np.array([2, 1, 4]) / 3
    co, ci, cw = np.cos([raan, inc, argp])
    so, si, sw = np.sin([raan, inc, argp])
    basis = np.array([[co*cw-so*sw*ci, -co*sw-so*cw*ci],
                      [so*cw+co*sw*ci, -so*sw+co*cw*ci],
                      [sw*si, cw*si]])
    M = np.linspace(-np.pi, np.pi, n, endpoint=False)
    E = M.copy()
    for _ in range(12):
        E -= (E-e*np.sin(E)-M)/(1-e*np.cos(E))
    r = (basis @ np.array([np.cos(E)-e, np.sqrt(1-e*e)*np.sin(E)])).T*a
    v = (basis @ np.array([-np.sin(E), np.sqrt(1-e*e)*np.cos(E)])).T
    v *= np.sqrt(mu/a)/(1-e*np.cos(E))[:, None]
    m = np.full(n, 100.)
    dt = 300./substeps

    def norm(x):
        return np.linalg.norm(x, axis=1)

    def accel(pos, mass, force):
        return -mu*pos/norm(pos)[:, None]**3 + force/mass[:, None]

    for _ in range(166):
        # Reference only. Command inertial prograde thrust above the initial
        # semimajor axis, otherwise coast. No benchmark controller is imported.
        f = .01*v/norm(v)[:, None] if burn else np.zeros_like(v)
        f[norm(r) <= a] = 0
        dm = -dt*np.abs(f).sum(1)/(4000*9.80665)
        for _ in range(substeps):
            a1 = accel(r, m, f)
            v2 = v + dt*.5*a1
            a2 = accel(r+dt*.5*v, m+.5*dm, f)
            v3 = v + dt*.5*a2
            a3 = accel(r+dt*.5*v2, m+.5*dm, f)
            v4 = v + dt*a3
            a4 = accel(r+dt*v3, m+dm, f)
            r += dt/6*(v+2*v2+2*v3+v4)
            v += dt/6*(a1+2*a2+2*a3+a4)
            m += dm
    # Recover apsides independently from energy and angular momentum.
    sma = 1/(2/norm(r)-norm(v)**2/mu)
    ecc = np.sqrt(1-norm(np.cross(r,v))**2/(mu*sma))
    return np.stack([sma*(1-ecc)-a*(1-e), sma*(1+ecc)-a*(1+e), 100-m], axis=1)


def cohort():
    """Smoke-test the current source tree with paired CPU phases."""
    import hashlib
    from pathlib import Path
    import sys
    import torch

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from environments.satellite.orbit_transfer import eval_transfer_qlaw as q
    from algorithms.baselines.baselines import build_baseline

    paths = ["algorithms/baselines/" + x for x in
             ("baselines.py", "variants_space.py", "transfer_budget.py")]
    paths += ["environments/satellite/orbit_transfer/" + x for x in
              ("env.py", "eval_transfer_qlaw.py", "validate_transfer.py")]
    report = {"torch": str(torch.__version__), "seed": 7, "backend": "cpu",
              "sha256": {k: hashlib.sha256((root/k).read_bytes()).hexdigest() for k in paths}}
    q.BACKEND = "cpu"
    for variant in (None, "q_law", "edelbaum", "coast"):
        def factory(env, name=variant):
            if name == "coast":
                return lambda obs: torch.zeros((env.num_envs, 3))
            return build_baseline("transfer", env, name)

        report[variant or "gauss_tangential"] = q._official(factory, seed=7, n=512)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="store_true", help="run CPU controller smoke tests")
    if parser.parse_args().cohort:
        print(json.dumps(cohort(), indent=2, allow_nan=False))
        raise SystemExit(0)
    coast = propagate(burn=False)
    reference = propagate()
    refined = propagate(substeps=60)
    print(json.dumps({
        "columns": ["perigee_raise_m", "signed_apogee_drift_m", "propellant_kg"],
        "coast_max_abs": np.abs(coast).max(0).tolist(),
        "reference_min": reference.min(0).tolist(),
        "reference_max": reference.max(0).tolist(),
        "refinement_max_abs_change": np.abs(reference-refined).max(0).tolist(),
    }, indent=2))
