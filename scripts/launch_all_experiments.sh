#!/usr/bin/env bash
# =============================================================================
# Master launcher for the AerospaceRL Benchmark experiment suite (E1–E5).
#
# Execution order: fastest -> slowest so early tables/plots are ready first:
#   Stage 1 (E5)       : POMDP (6-D) vs MDP (8-D) ablation on docking & rendezvous (~0.5 h)
#   Stage 2 (E1 space) : 5-seed main benchmark on 4 orbital tasks                  (~1.5 h)
#   Stage 3 (E1 atmo)  : 5-seed main benchmark on 6 atmospheric Genesis tasks      (~14 h)
#   Stage 4 (E2)       : Control-quality telemetry & paired trajectory PDFs        (~0.5 h)
#   Stage 5 (E3)       : T1_realistic_dr robustness recovery on 5 atmo tasks       (~8 h)
#   Stage 6 (E4)       : Off-policy (SAC, TD3, FlashSAC) cross-check on 4 tasks    (~4 h)
#
# Every stage is idempotent and resumable (`--resume` enabled by default).
# Pass `--smoke-test` to verify all 5 pipelines end-to-end in < 2 minutes.
# =============================================================================
set -euo pipefail

PYTHON="${PYTHON:-python}"
SMOKE="${1:-}"

if [[ "${SMOKE}" == "--smoke-test" ]]; then
  SMOKE_DIR="${TMPDIR:-/tmp}/smoke_results"
  mkdir -p "${SMOKE_DIR}"
  echo "=== [SMOKE] E5: POMDP vs MDP ablation ==="
  "${PYTHON}" scripts/archive/run_pomdp_ablation.py --smoke-test --out-root "${SMOKE_DIR}/e5" --out "${SMOKE_DIR}/pomdp_ablation.json"
  echo "=== [SMOKE] E2: Control-quality telemetry ==="
  "${PYTHON}" scripts/eval_control_quality.py --smoke-test --out "${SMOKE_DIR}/control_quality.json"
  echo "=== [SMOKE] E3: T1_realistic_dr robustness ==="
  "${PYTHON}" scripts/run_tier_robustness.py --smoke-test --out-root "${SMOKE_DIR}/e3"
  echo "=== [SMOKE] E4: Off-policy (SAC, TD3, FlashSAC) ==="
  "${PYTHON}" scripts/run_offpolicy_crosscheck.py --smoke-test --out-root "${SMOKE_DIR}/e4"
  echo "=== [SMOKE] ALL PASSED ==="
  exit 0
fi

echo "=== Stage 1/6: E5 POMDP vs MDP ablation ==="
"${PYTHON}" scripts/archive/run_pomdp_ablation.py --resume

echo "=== Stage 2/6: E1 Main 5-seed benchmark (4 orbital tasks) ==="
"${PYTHON}" scripts/run_experiment.py --tasks satellite transfer docking rendezvous --methods ppo_scratch bc_ppo bc_ppo_stable residual_ppo

echo "=== Stage 3/6: E1 Main 5-seed benchmark (6 atmospheric tasks) ==="
"${PYTHON}" scripts/run_experiment.py --tasks quadx quadx_track fixedwing quadplane rocket missile --methods ppo_scratch bc_ppo bc_ppo_stable residual_ppo
"${PYTHON}" scripts/aggregate_report.py --root results/5seed --out results/5seed/iqm_summary.json --latex

echo "=== Stage 4/6: E2 Control-quality telemetry & paired trajectory PDFs ==="
"${PYTHON}" scripts/eval_control_quality.py --plot-compare

echo "=== Stage 5/6: E3 T1_realistic_dr robustness recovery ==="
"${PYTHON}" scripts/run_tier_robustness.py --resume

echo "=== Stage 6/6: E4 Off-policy (FlashSAC) cross-check ==="
"${PYTHON}" scripts/run_offpolicy_crosscheck.py --methods flash_sac --resume

echo "=== ALL BENCHMARK EXPERIMENT STAGES COMPLETE ==="
