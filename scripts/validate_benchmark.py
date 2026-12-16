"""Produce scoped evidence. A software check is not a physical certification."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.controller_inputs import TASKS
from algorithms.provenance import revision, write_json

CPU = """aero_realism dynamics_cross_validation space_references civil_audit
unit_core space_missions transfer_validation waypoint_audit landing_validation
protocol_matrix rocket_benchmark rocket_measured_wind domain_randomization_broadcast
validation_entrypoints env_contract""".split()
SPACE = "(satellite or transfer or docking or rendezvous)"
SELECT = ("not missile and not atmospheric_controller_design and not rocket_design_mass "
          "and not full_scale_step_reads and (not test_env_contract or " + SPACE + ")")
GENESIS = ["env_contract", "domain_randomization_broadcast", "dynamics_cross_validation",
           "rocket_measured_wind"]
INTEGRATION = ("not missile and ((test_env_contract and not " + SPACE + ") or "
               "atmospheric_controller_design or rocket_design_mass or full_scale_step_reads)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genesis", action="store_true", help="also require rigid-body integration tests")
    parser.add_argument("--out", type=Path, default=ROOT/"results"/"validation.json")
    args = parser.parse_args()
    source = revision()
    evidence = dict(source=source, python=platform.python_version(),
                    packages={k: version(k) for k in ("torch", "numpy", "scipy", "rsl-rl-lib")},
                    checks={}, physical_certification=False,
                    remaining=["independent flight or validated simulation data", "paired CPU/CUDA replay",
                               "external calibration of local thresholds", "custodian holdout"])
    if not args.genesis:
        evidence["remaining"].append("Genesis integration")
    else:
        evidence["packages"]["genesis-world"] = version("genesis-world")
    env = dict(os.environ, OMP_NUM_THREADS="1", ROCKET_INTEGRATION="1" if args.genesis else "0")
    pre = subprocess.run([sys.executable, "scripts/preflight.py", *sorted(TASKS)], cwd=ROOT, env=env)
    checks = evidence["checks"]
    checks["entry_points"] = dict(passed=pre.returncode == 0)
    suites = [("cpu", CPU, SELECT)]
    if args.genesis:
        suites.append(("genesis", GENESIS, INTEGRATION))
    for name, files, selection in suites:
        with tempfile.TemporaryDirectory() as tmp:
            xml = Path(tmp)/"tests.xml"
            cmd = [sys.executable, "-m", "pytest", "-q", "-o", "junit_family=legacy", *[f"tests/test_{f}.py" for f in files],
                   "-k", selection, f"--junitxml={xml}"]
            result = subprocess.run(cmd, cwd=ROOT, env=env)
            cases = ElementTree.parse(xml).findall(".//testcase") if xml.exists() else []
            failed = [node.get("name") for node in cases
                      if any(node.find(tag) is not None for tag in ("failure", "error", "skipped"))]
            checks[name] = dict(passed=result.returncode == 0 and bool(cases) and not failed,
                                selection=selection, incomplete_or_failed=failed,
                                measured_errors={node.get("name"): {
                                    value.get("name"): float(value.get("value"))
                                    for value in node.findall("properties/property")
                                    if value.get("name").startswith("peak_")}
                                    for node in cases if node.findall("properties/property")},
                                cases=[f"{n.get('classname')}.{n.get('name')}" for n in cases])
    evidence["clean_revision"] = bool(source["git_commit"] and not source["git_dirty"] and source == revision())
    ok = all(group["passed"] for group in checks.values())
    evidence["reproducible_checks_passed"] = ok and evidence["clean_revision"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, evidence)
    print("Evidence", args.out, "software checks", ok, "clean revision", evidence["clean_revision"])
    return 0 if evidence["reproducible_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
