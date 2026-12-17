.PHONY: up down test integration health seed clean eval load traces load-costs eval-costs release-check prepare-results rollback-demo judge fault-demo clean-smoke audit-tools

COMPOSE := docker compose --project-name mlops-hw-3-base
CONFIG ?= baseline
CONCURRENCY ?= 4
SCENARIO ?= retry
HEALTH_ARGS ?=
JUDGE_MODEL ?= nvidia/nemotron-3-ultra-550b-a55b:free
JUDGE_ARGS ?= --reasoning --max-output-tokens 8192

up:
	CONFIG="$(CONFIG)" $(COMPOSE) up --build -d --wait --wait-timeout 120

down:
	$(COMPOSE) down

health:
	$(COMPOSE) exec -T agent python -m app.health $(HEALTH_ARGS)

seed:
	$(COMPOSE) exec -T domain python -m domain_service.seed
	$(COMPOSE) exec -T agent python -m app.knowledge

clean:
	$(COMPOSE) down --volumes --remove-orphans

prepare-results:
	mkdir -p reports/results

eval: prepare-results
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/reports:/reports" -e CODE_VERSION="$(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)-dirty" agent python -m app.evaluation --config "$(CONFIG)"

load: prepare-results
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/reports:/reports" agent python -m app.load --config "$(CONFIG)" --concurrency "$(CONCURRENCY)"

test:
	python3 tools/validate_data.py
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/tests:/app/tests:ro" -v "$(CURDIR)/tools:/app/tools:ro" agent python -m pytest -q -m "not integration"
	$(MAKE) integration

integration:
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/tests:/app/tests:ro" -v "$(CURDIR)/tools:/app/tools:ro" agent python -m pytest -q -m integration --run-integration

traces:
	python3 tools/export_traces.py

load-costs:
	python3 tools/load_costs.py "$(RESULT)" "$(TRACES)"

eval-costs:
	python3 tools/eval_costs.py "$(RESULT)" "$(TRACES)"

judge:
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/tools:/app/tools:ro" -v "$(CURDIR)/reports:/app/reports" agent python -m tools.judge "$(RESULT)" --model "$(JUDGE_MODEL)" $(JUDGE_ARGS)

release-check: test
	python3 tools/release_check.py

rollback-demo: prepare-results
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/tools:/app/tools:ro" -e OPENROUTER_API_KEY= agent python -m tools.rollback_demo > reports/results/rollback-$$(date -u +%Y%m%dT%H%M%SZ).json

fault-demo:
	@$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/tools:/app/tools:ro" -e OPENROUTER_API_KEY=test-only agent python -m tools.fault_trace_demo "$(SCENARIO)"

clean-smoke:
	python3 tools/check_clean_clone.py

audit-tools:
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/tools:/app/tools:ro" -v "$(CURDIR)/reports:/app/reports" agent python -m tools.audit_tool_traces "$(RESULT)" "$(TRACES)"
