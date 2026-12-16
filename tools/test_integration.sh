#!/bin/sh
set -eu

project=mlops-hw-3-base
test_db="nimbusdesk_test_$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
docker compose --project-name "$project" exec -T postgres createdb -U nimbusdesk "$test_db"
trap 'docker compose --project-name "$project" exec -T postgres dropdb -U nimbusdesk "$test_db"' EXIT
docker compose --project-name "$project" exec -T -e PGDATABASE="$test_db" agent python - < tests/postgres_integration.py
