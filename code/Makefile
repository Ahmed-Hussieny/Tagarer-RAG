.PHONY: help dev down reset logs migrate seed verify venv test lint loadtest clean

COMPOSE ?= docker compose -f docker-compose.dev.yml
VENV ?= .venv
# Windows venvs use Scripts/, POSIX venvs use bin/.
ifeq ($(OS),Windows_NT)
PY ?= $(VENV)/Scripts/python
else
PY ?= $(VENV)/bin/python
endif

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

# --- Local stack (docker-compose.dev.yml: postgres, redis, ollama, backend) ---

dev: ## Start the local stack (builds images)
	$(COMPOSE) up -d --build
	@echo "Pull models once: $(COMPOSE) exec ollama ollama pull nomic-embed-text && $(COMPOSE) exec ollama ollama pull qwen2.5:1.5b-instruct"

down: ## Stop the local stack (keep data)
	$(COMPOSE) down

reset: ## Stop the local stack and wipe all data
	$(COMPOSE) down -v

logs: ## Follow backend logs
	$(COMPOSE) logs -f backend

migrate: ## Apply migrations in the running backend container
	$(COMPOSE) exec backend python -m alembic upgrade head

seed: ## Seed the demo user row + sample documents
	$(COMPOSE) exec backend python scripts/seed_demo.py

verify: ## Run the end-to-end product verification against the stack
	$(COMPOSE) exec backend python scripts/verify_demo.py

# --- Checks (run on the host, from an activated or `make venv` environment) ---

venv: ## Create .venv with backend + dev dependencies
	python -m venv $(VENV)
	$(PY) -m pip install -r backend/requirements-dev.txt

test: ## Run the backend test suite
	cd backend && python -m pytest tests/ -q --ignore=tests/test_phase1_acceptance.py

lint: ## Lint the backend (functional gate: F-codes)
	cd backend && python -m ruff check app/ tests/ --select F

loadtest: ## Load test a running stack (needs requirements-dev: locust)
	python -m locust -f locustfile.py --host http://localhost:8000 --headless \
		--users 20 --spawn-rate 5 --run-time 60s

clean: ## Remove local build artifacts
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache
	find backend scripts -name '__pycache__' -type d -prune -exec rm -rf {} +
