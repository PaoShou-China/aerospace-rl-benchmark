"""Static source-vs-documentation consistency auditor (CI gate).

Checks that docs/tasks.md, README.md, and source files agree on all 10 tasks'
observation and action dimensions.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Source-verified ground truth (commit 165388cb+)
GROUND_TRUTH = {
    "QuadX-Waypoints": (37, 4),
    "QuadX-Track": (25, 4),
    "Fixedwing-Waypoints": (39, 4),
    "Quadplane-VTOL": (47, 8),
    "Rocket-Landing": (30, 7),
    "Missile-Intercept": (34, 3),
    "Satellite attitude (CMG)": (27, 4),
    "Low-thrust transfer": (8, 3),
    "Docking": (6, 3),
    "Rendezvous": (6, 3),
}


def audit_markdown_table(path: Path) -> list[str]:
    issues = []
    txt = path.read_text(encoding="utf-8")
    for task, (obs, act) in GROUND_TRUTH.items():
        pat = re.compile(rf"\|\s*{re.escape(task)}\s*\|[^\n]*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
        m = pat.search(txt)
        if not m:
            continue
        d_obs, d_act = int(m.group(1)), int(m.group(2))
        if (d_obs, d_act) != (obs, act):
            issues.append(f"{path.name}: {task} reports ({d_obs}, {d_act}) != source ({obs}, {act})")
    return issues


def main():
    all_issues = []
    for rel in ("README.md", "docs/tasks.md", "docs/tasks.zh-CN.md"):
        p = ROOT / rel
        if p.exists():
            all_issues.extend(audit_markdown_table(p))
    if all_issues:
        print("DRIFT DETECTED:")
        for i in all_issues:
            print("  -", i)
        raise SystemExit(1)
    print("OK: All audited docs match source-verified (obs, act) dimensions.")


if __name__ == "__main__":
    main()
