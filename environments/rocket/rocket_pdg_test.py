"""Full-scale v1 evaluation using the environment's native reset distribution."""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]  # repo root
sys.path.insert(0, str(_ROOT))  # exposes environments.* and algorithms.*

import torch  # noqa: E402
from scripts.first_episode import FirstEpisodes  # noqa: E402
from algorithms.provenance import initial_hash, metadata, revision, write_json  # noqa: E402

NUM_ENVS = 1024
SEED = 7
BACKEND = "gpu"
DT = 1.0 / 40.0

SCENARIOS = {"A_random": None}


@torch.no_grad()
def run_scenario(name, ic, controller_cls=None):
    from environments.rocket import RocketLandingEnv
    from algorithms.baselines.baselines import RocketPDGBaseline

    controller_cls = controller_cls or RocketPDGBaseline
    start = revision()
    torch.manual_seed(SEED)
    env_kwargs = dict(benchmark_version="v1", variation="nominal", agent_hz=40,
                      aero="realistic", domain_randomize=False, dryden=0.0, steady_wind=None)
    env = RocketLandingEnv(num_envs=NUM_ENVS, backend=BACKEND, seed=SEED, **env_kwargs)
    try:
        report = _collect(env, controller_cls(env), name, ic)
        report.update(metadata(env, "rocket", SEED, BACKEND, start, Path(__file__)))
        report.update(task="rocket", num_envs=NUM_ENVS, benchmark=env.cfg["benchmark"],
                      env_kwargs=env_kwargs, controller=controller_cls.__name__)
        return report
    finally:
        env.close()


def _collect(env, ctrl, name, ic):
    T_MAX, M_DRY, FUEL_FULL, G = ctrl.T_MAX, ctrl.M_DRY, ctrl.FUEL_FULL, ctrl.G
    dev = env.device
    n = env.num_envs

    # Per-replica diagnostics freeze at the first completion.
    peak_load = torch.zeros(n, device=dev, dtype=torch.float64)
    impulse = torch.zeros(n, device=dev, dtype=torch.float64)
    toggles = torch.zeros(n, device=dev, dtype=torch.float64)
    prev_ign = torch.zeros(n, device=dev, dtype=torch.bool)

    if ic is not None:
        raise ValueError("Scaled scripted initial states are not valid for v1")
    obs = env.get_observations()
    initial_fuel = obs["policy"][:, 25].double().clone()
    scenario_hash = initial_hash(env, obs)
    cohort = FirstEpisodes(env)
    diag_first = {k: torch.zeros_like(v) for k, v in ctrl.diag.items()}
    fuel_final = torch.zeros_like(impulse)
    for step in range(env.max_steps):
        act = ctrl.actions(obs)
        obs, _, term, trunc, extras = env.step(act)
        reset_buf = term | trunc
        active = ~cohort.seen
        finished = reset_buf & active
        # The ordinary observation already refers to the next episode at reset.
        o = torch.where(reset_buf[:, None], extras["terminal_observations"]["policy"],
                        obs["policy"]).to(torch.float64)
        thr, fuel = o[:, 26], o[:, 25]
        m = M_DRY + fuel * FUEL_FULL
        load = thr * T_MAX / (m * G)
        peak_load.copy_(torch.where(active, torch.maximum(peak_load, load), peak_load))
        impulse += torch.where(active, thr * T_MAX * DT, torch.zeros_like(impulse))
        ign = o[:, 24] > 0.5
        toggles += (active & ign & ~prev_ign).to(torch.float64)
        prev_ign.copy_(ign)
        fuel_final.copy_(torch.where(finished, fuel, fuel_final))
        for k, counter in ctrl.diag.items():
            diag_first[k].copy_(torch.where(finished, counter, diag_first[k]))
        ctrl.reset_idx(reset_buf)
        cohort.update(env)
        if (step + 1) % 32 == 0 and cohort.finished():
            break

    if not cohort.finished():
        raise RuntimeError("Incomplete landing cohort")
    summary = cohort.report()
    if summary["successes"] != summary["metric_counts"]["ever_stable_2s"]:
        raise RuntimeError("Landing success event disagrees with stability counter")
    diag = {k: float(v.sum()) for k, v in diag_first.items()}
    out = dict(peak_load=peak_load, impulse=impulse, fuel=fuel_final, toggles=toggles)

    def r(x):
        return x.detach().cpu().numpy()

    success = r(cohort.success).astype(bool)
    touched = r(cohort.metrics["pad_touch_rate"]).astype(bool)
    tv = r(cohort.metrics["touch_speed"])
    tw = r(cohort.metrics["touch_ang_vel"])
    tt = r(cohort.metrics["touch_tilt"])
    xy = r(cohort.metrics["touch_xy_error_m"])

    def q(xs, ps):
        xs = sorted(xs)
        return {
            f"p{int(p * 100)}": (xs[min(int(p * len(xs)), len(xs) - 1)] if xs else None) for p in ps
        }

    report = {
        "scenario": name,
        "scenario_hash": scenario_hash,
        "scripted_initial_conditions": ic,
        **summary,
        "fatal_collision_rate": summary["metric_counts"]["fatal_collision_rate"] / n,
        "out_of_bounds_rate": summary["metric_counts"]["out_of_bounds_rate"] / n,
        "timeout_rate": summary["metric_counts"]["timeout_without_stability"] / n,
        "touch_rate": float(touched.mean()),
        "touch_xy_error_m": q(xy[touched].tolist(), (0.1, 0.5, 0.9)),
        "touch_speed": {
            **q(tv[touched].tolist(), (0.1, 0.5, 0.9)),
            "mean": float(tv[touched].mean()) if touched.any() else None,
            "max": float(tv[touched].max()) if touched.any() else None,
        },
        "touch_tilt": {
            "mean": float(tt[touched].mean()) if touched.any() else None,
            "max": float(tt[touched].max()) if touched.any() else None,
        },
        "touch_spin": {
            "mean": float(tw[touched].mean()) if touched.any() else None,
            "max": float(tw[touched].max()) if touched.any() else None,
        },
        "peak_overload_g": {
            "mean": float(out["peak_load"].mean()),
            "max": float(out["peak_load"].max()),
        },
        "fuel_remaining_frac": {"mean": float(out["fuel"].mean()), "min": float(out["fuel"].min())},
        "fuel_used_kg": float((initial_fuel - out["fuel"]).mean() * FUEL_FULL),
        "impulse_Ns": {"mean": float(out["impulse"].mean()), "max": float(out["impulse"].max())},
        "ignition_pulses_per_episode": float(out["toggles"].mean()),
        "fuel_out_episodes": int((out["fuel"] <= 1e-6).sum()),
        "guidance": {
            "solver_failure_rate": "N/A (analytic, no optimizer)",
            "saturation_frac": diag["sat_max"] / max(diag["steps"], 1.0),
            "coast_frac": diag["coast"] / max(diag["steps"], 1.0),
            "infeasible_demand_frac": diag["infeasible"] / max(diag["steps"], 1.0),
            "tgo_floor_frac": diag["floor"] / max(diag["steps"], 1.0),
            "ignition_toggles_total": int(diag["ignitions"]),
        },
    }
    return report


def main():
    reports = []
    for name, ic in SCENARIOS.items():
        rep = run_scenario(name, ic)
        reports.append(rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=2), flush=True)
    out = _ROOT / "results" / "rocket" / "pdg_test_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, reports)
    print(f"\nreport written to {out}")


if __name__ == "__main__":
    main()
