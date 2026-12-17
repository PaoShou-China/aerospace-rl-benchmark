PYTHON ?= python

.PHONY: help list test lint docs-audit verify smoke

help:
	@echo "AerospaceRL Benchmark — common workflows:"
	@echo "  make list        List all 10 tasks and calibrated budgets"
	@echo "  make test        Run CPU unit, dynamics, DR, and regression test suites"
	@echo "  make lint        Run ruff lint check on core framework modules"
	@echo "  make docs-audit  Verify docs obs/act dimensions match live code"
	@echo "  make verify      Run standalone physics invariant verification"
	@echo "  make smoke       Run fast end-to-end experiment smoke tests"

list:
	$(PYTHON) -m aerospace_rl list

test:
	$(PYTHON) -m pytest -q tests/test_unit_core.py tests/test_dynamics_cross_validation.py tests/test_domain_randomization_broadcast.py tests/test_audit_regressions.py tests/test_full_coverage_audit.py

lint:
	ruff check aerospace_rl configs algorithms/common scripts/eval_common.py scripts/aggregate_report.py scripts/check_environments.py scripts/reproduce_paper.py scripts/export_expert_dataset.py scripts/export_policy.py

docs-audit:
	$(PYTHON) scripts/audit_docs_vs_code.py

verify:
	$(PYTHON) scripts/verify_physics.py --backend cpu

smoke:
	$(PYTHON) scripts/eval_control_quality.py --smoke-test
	$(PYTHON) scripts/run_offpolicy_crosscheck.py --smoke-test
