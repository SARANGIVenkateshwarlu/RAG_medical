# =============================================================================
# Enterprise Medical RAG - Makefile
# Simple commands for development, testing, and deployment
# =============================================================================

.PHONY: help install dev test lint migrate docker-up docker-down k8s-deploy k8s-destroy ingest clean

# ------------------------------------------------------------------------------
# Default: Show help
# ------------------------------------------------------------------------------
help:
	@echo "Medical RAG - Available Commands"
	@echo "================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install Python dependencies"
	@echo "  make migrate        Run database migrations"
	@echo "  make ingest         Ingest sample medical data"
	@echo ""
	@echo "Development:"
	@echo "  make dev            Start development server (localhost:8080)"
	@echo "  make dev-full       Start all services with Docker Compose"
	@echo "  make lint           Run code quality checks"
	@echo "  make format         Auto-format code"
	@echo ""
	@echo "Testing:"
	@echo "  make test           Run unit tests"
	@echo "  make test-integration  Run integration tests"
	@echo "  make coverage       Run tests with coverage report"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build   Build Docker image"
	@echo "  make docker-up      Start all services (API + DB + Redis + Monitoring)"
	@echo "  make docker-down    Stop all services"
	@echo "  make docker-logs    View API logs"
	@echo ""
	@echo "Kubernetes:"
	@echo "  make k8s-deploy     Deploy to Kubernetes"
	@echo "  make k8s-destroy    Remove from Kubernetes"
	@echo "  make k8s-status     Check K8s pod status"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean          Remove cache files and temp data"
	@echo "  make env            Create .env file from template"
	@echo ""

# ------------------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------------------
env:
	cp .env.example .env
	@echo "Created .env - Please edit it with your API keys"

install:
	pip install -r requirements.txt
	@echo "Dependencies installed"

migrate:
	alembic upgrade head
	@echo "Database migrations complete"

migrate-down:
	alembic downgrade -1

ingest:
	@echo "Ingesting medical documents..."
	python -c "from src.ingestion.document_processor import IngestionPipeline; \
		from src.config.settings import get_settings; \
		p = IngestionPipeline(get_settings().dict()); \
		p.ingest('data/Medical_book.pdf', {'title': 'Medical Reference Book', 'content_type': 'textbook', 'authority_level': 4})"
	@echo "Ingestion complete"

# ------------------------------------------------------------------------------
# Development
# ------------------------------------------------------------------------------
dev:
	uvicorn src.main:app --host 0.0.0.0 --port 8080 --reload --workers 1

dev-full:
	docker-compose -f docker/docker-compose.yml up -d
	@echo "All services starting..."
	@echo "API:       http://localhost:8080"
	@echo "Grafana:   http://localhost:3000  (admin/admin)"
	@echo "Prometheus:http://localhost:9090"
	@echo "Jaeger:    http://localhost:16686"

lint:
	ruff check src/ tests/
	black --check src/ tests/
	mypy src/ --ignore-missing-imports

format:
	ruff check --fix src/ tests/
	black src/ tests/

# ------------------------------------------------------------------------------
# Testing
# ------------------------------------------------------------------------------
test:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

test-e2e:
	pytest tests/e2e/ -v

coverage:
	pytest tests/ --cov=src --cov-report=term-missing --cov-report=html
	@echo "HTML coverage report: htmlcov/index.html"

test-safety:
	python -m pytest tests/unit/test_guardrails.py -v

# ------------------------------------------------------------------------------
# Docker
# ------------------------------------------------------------------------------
docker-build:
	docker build -f docker/Dockerfile -t medical-rag:latest .

docker-up:
	docker-compose -f docker/docker-compose.yml up -d
	@echo "Services starting... wait 30s for health checks"
	@sleep 5
	@docker-compose -f docker/docker-compose.yml ps

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f api

docker-restart:
	docker-compose -f docker/docker-compose.yml restart api

# ------------------------------------------------------------------------------
# Kubernetes
# ------------------------------------------------------------------------------
k8s-deploy:
	kubectl apply -k k8s/base/
	@echo "Waiting for deployment..."
	kubectl rollout status deployment/medical-rag -n medical-rag --timeout=120s
	kubectl get pods -n medical-rag

k8s-destroy:
	kubectl delete -k k8s/base/ --ignore-not-found=true

k8s-status:
	kubectl get pods -n medical-rag
	kubectl get svc -n medical-rag
	kubectl get hpa -n medical-rag

k8s-logs:
	kubectl logs -n medical-rag -l app.kubernetes.io/name=medical-rag --tail=100 -f

# ------------------------------------------------------------------------------
# Monitoring
# ------------------------------------------------------------------------------
grafana:
	open http://localhost:3000 || xdg-open http://localhost:3000

prometheus:
	open http://localhost:9090 || xdg-open http://localhost:9090

jaeger:
	open http://localhost:16686 || xdg-open http://localhost:16686

# ------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------
eval:
	python -m src.evaluation.evaluator --dataset tests/evaluation/golden-dataset-sample.json

# ------------------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------------------
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".coverage" -delete 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info/ .mypy_cache/ 2>/dev/null || true
	@echo "Cleanup complete"
