#!/usr/bin/env bash
# Runs run.py in a separate short-lived container; the serving container is not touched.
set -euo pipefail
cd "$(dirname "$0")/../../.."
key_file=.env.eval
results=eval-results.jsonl
[ -f "$key_file" ] || { echo "Missing $PWD/$key_file" >&2; exit 1; }
set -a; . "./$key_file"; set +a
touch "$results"
before=$(mktemp); trap 'rm -f "$before"' EXIT
cp "$results" "$before"
docker compose -f docker-compose.prod.yml run --rm --no-deps -T \
  -e TAQAREER_EVAL_OPENAI_API_KEY \
  -v "$PWD/backend/evaluation:/app/evaluation:ro" \
  backend python evaluation/live/run.py "$@" < "$before" >> "$results"
