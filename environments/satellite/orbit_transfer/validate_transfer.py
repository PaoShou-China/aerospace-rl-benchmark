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

    from algorithms.provenance import revision
    paths = ["algorithms/baselines/" + x for x in
             ("baselines.py", "variants_space.py", "transfer_budget.py")]
    paths += ["environments/satellite/orbit_transfer/" + x for x in
              ("env.py", "eval_transfer_qlaw.py", "validate_transfer.py")]
    paths.append("algorithms/controller_inputs.py")
    report = {**revision(), "episodes_per_arm": 512, "domain_randomize": False,
              "transfer_profile": "engineering", "torch": str(torch.__version__), "seed": 7, "backend": "cpu",
              "sha256": {k: hashlib.sha256((root/k).read_bytes()).hexdigest() for k in paths}}
    q.BACKEND = "cpu"
    for variant in (None, "q_law", "edelbaum", "coast"):
        def factory(env, name=variant):
            if name == "coast":
                return lambda obs: torch.zeros((env.num_envs, 3))
            return build_baseline("transfer", env, name)

        report[variant or "gauss_tangential"] = q._official(factory, seed=7, n=512)
    return report



def compare_dop853(profile="engineering", device="cpu"):
    """Propagate identical, piecewise-constant actions through two solvers."""
    from scipy.integrate import solve_ivp
    import torch
    from environments.satellite.orbit_transfer.env import LowThrustTransferEnv

    env = LowThrustTransferEnv(num_envs=3, backend=device, seed=1843,
                               transfer_profile=profile, domain_randomize=False)

    def state():
        return torch.cat((env.r, env.v, env.m[:, None]), dim=1).cpu().numpy().copy()

    reference = state()
    peaks = np.zeros(3)
    for k in range(166):
        # Coast, constant burn, and varying inertial commands in parallel.
        u = np.array([[0, 0, 0], [1, 0, 0],
                      [np.sin(k*.23), np.cos(k*.13), (-1)**k * .2]], dtype=np.float32)
        force = .01 * u.astype(np.float64)

        def rhs(t, flat):
            y = flat.reshape(-1, 7)
            r = y[:, :3]
            gravity = -3.986004418e14*r/np.linalg.norm(r, axis=1, keepdims=True)**3
            accel = gravity + force/y[:, 6:7]
            mass_dot = -np.abs(force).sum(axis=1, keepdims=True)/(4000*9.80665)
            return np.column_stack((y[:, 3:6], accel, mass_dot)).ravel()

        result = solve_ivp(rhs, [0., 300.], reference.ravel(), method="DOP853",
                           rtol=2e-13, atol=np.tile([1e-7]*3+[1e-10]*3+[1e-13], 3))
        if not result.success:
            raise RuntimeError(result.message)
        reference = result.y[:, -1].reshape(-1, 7)
        # The public step resets terminal states, so compare the actual tensor
        # core immediately before auto-reset, including command 166.
        term, trunc, *_ = env._step_core(torch.as_tensor(u, device=env.device))
        if trunc.any() or not (term == (k == 165)).all():
            raise RuntimeError(f"Unexpected episode boundary at {k}")
        diff = state()-reference
        peaks = np.maximum(peaks, [np.linalg.norm(diff[:, :3], axis=1).max(),
                                   np.linalg.norm(diff[:, 3:6], axis=1).max(),
                                   np.abs(diff[:, 6]).max()])
    env.close()
    return dict(zip(("position_m", "velocity_mps", "mass_kg"), map(float, peaks)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="store_true", help="run CPU controller smoke tests")
    parser.add_argument("--dop853", action="store_true", help="compare tensor RK4 to SciPy")
    args = parser.parse_args()
    if args.dop853:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        print(json.dumps({p: compare_dop853(p) for p in ("engineering", "casas_2022_train")},
                         indent=2, allow_nan=False))
        raise SystemExit(0)
    if args.cohort:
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
