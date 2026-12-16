.PHONY: up down test integration health seed clean eval load traces load-costs eval-costs release-check prepare-results rollback-demo

COMPOSE := docker compose --project-name mlops-hw-3-base
CONFIG ?= baseline
CONCURRENCY ?= 4

up:
	CONFIG="$(CONFIG)" $(COMPOSE) up --build -d

down:
	$(COMPOSE) down

health:
	$(COMPOSE) exec -T postgres psql -U nimbusdesk -d nimbusdesk -v ON_ERROR_STOP=1 -Atc "SELECT 1 / (CASE WHEN EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector') THEN 1 ELSE 0 END) AS pgvector_available"
	$(COMPOSE) exec -T agent python -m app.health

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
	uv run --locked python tools/validate_data.py
	uv run --locked python -m unittest discover -s tests -v
	$(MAKE) integration

integration:
	sh tools/test_integration.sh

traces:
	uv run --locked python tools/export_traces.py

load-costs:
	uv run --locked python tools/load_costs.py "$(RESULT)" "$(TRACES)"

eval-costs:
	uv run --locked python tools/eval_costs.py "$(RESULT)" "$(TRACES)"

release-check: test
	uv run --locked python tools/release_check.py

rollback-demo: prepare-results
	$(COMPOSE) exec -T agent python - < tools/rollback_demo.py > reports/results/rollback-$$(date -u +%Y%m%dT%H%M%SZ).json
