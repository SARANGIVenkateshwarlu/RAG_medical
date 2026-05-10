# Enterprise Medical RAG - Complete Execution Guide

**Version:** 2.1.0 | **Date:** 2026-05-10 | **Status:** Production Ready

> This guide walks you through running the complete Medical RAG system end-to-end.
> Follow the steps in order. Each step is self-contained and tested.

---

## Table of Contents

1. [Project Overview](#step-0-project-overview)
2. [Prerequisites](#step-1-prerequisites)
3. [Quick Start (5 minutes)](#step-2-quick-start)
4. [Configuration](#step-3-configuration)
5. [Database Setup](#step-4-database-setup)
6. [Running the API](#step-5-running-the-api)
7. [Using the Chat UI](#step-6-using-the-chat-ui)
8. [Ingesting Medical Documents](#step-7-ingesting-medical-documents)
9. [Running Tests](#step-8-running-tests)
10. [Docker Deployment](#step-9-docker-deployment)
11. [Kubernetes Deployment](#step-10-kubernetes-deployment)
12. [Monitoring & Observability](#step-11-monitoring)
13. [Troubleshooting](#step-12-troubleshooting)
14. [API Reference](#step-13-api-reference)
15. [Project Structure Reference](#step-14-project-structure)

---

## Step 0: Project Overview

This project is a **complete rewrite** of the reference naive RAG chatbot into an enterprise-grade Medical RAG platform. It is a standalone project - you do NOT need the reference repository.

### What This Project Includes

| Component | Status | File |
|-----------|--------|------|
| Hybrid Retrieval (dense + sparse + re-rank) | Included | `src/retrieval/hybrid_retriever.py` |
| Multi-Layer Safety Guardrails | Included | `src/guardrails/` |
| Emergency Detection | Included | `src/guardrails/input_validator.py` |
| PII Redaction (Presidio) | Included | `src/guardrails/input_validator.py` |
| Hallucination Detection (NLI) | Included | `src/guardrails/output_validator.py` |
| Citation-First Answer Generation | Included | `src/generation/answer_generator.py` |
| Confidence Scoring | Included | `src/retrieval/hybrid_retriever.py` |
| OpenTelemetry Tracing | Included | `src/observability/tracing.py` |
| Prometheus Metrics | Included | `src/api/middleware.py` |
| Audit Logging (S3 + CloudWatch) | Included | `src/observability/audit_logger.py` |
| Web Chat UI (with disclaimers) | Included | `src/templates/chat.html` |
| Database Migrations (Alembic) | Included | `alembic/` |
| Docker Compose Stack | Included | `docker/docker-compose.yml` |
| Kubernetes Manifests | Included | `k8s/base/` |
| CI/CD Pipeline (GitHub Actions) | Included | `.github/workflows/ci-cd.yml` |
| Evaluation Framework | Included | `src/evaluation/evaluator.py` |
| Colab Notebook | Included | `notebooks/fullcolabnotebook.ipynb` |

### LLM Provider Support

| Provider | Primary | Fallback | Configuration |
|----------|---------|----------|---------------|
| **OpenAI** (GPT-4o) | Default | Yes | `OPENAI_API_KEY` |
| **xAI Grok** | Optional | Yes | `XAI_API_KEY` + `PRIMARY_LLM_PROVIDER=xai` |
| **AWS Bedrock** (Claude) | No | Default fallback | `AWS_REGION` + IAM role |

To use **xAI Grok as primary**, set in `.env`:
```bash
PRIMARY_LLM_PROVIDER=xai
XAI_API_KEY=xai-your-key-here
```

---

## Step 1: Prerequisites

### Required Software

| Software | Version | Install Command | Check |
|----------|---------|----------------|-------|
| Python | 3.11+ | [python.org](https://python.org) | `python --version` |
| pip | 24+ | Comes with Python | `pip --version` |
| Docker | 24+ | [docker.com](https://docker.com) | `docker --version` |
| Docker Compose | 2.24+ | Comes with Docker Desktop | `docker compose version` |
| Make | 4+ | `apt install make` or `brew install make` | `make --version` |
| Git | 2.40+ | [git-scm.com](https://git-scm.com) | `git --version` |

### Required API Keys

| Service | Key Prefix | Get From |
|---------|-----------|----------|
| OpenAI | `sk-...` | [platform.openai.com](https://platform.openai.com) |
| xAI Grok (optional) | `xai-...` | [x.ai](https://x.ai) |
| Pinecone | `pcsk-...` | [app.pinecone.io](https://app.pinecone.io) |
| Cohere (optional) | `...` | [cohere.com](https://cohere.com) |

> You need at least **OpenAI** and **Pinecone** keys to run the full system.

### Quick Check

Run this to verify everything:
```bash
python --version && pip --version && docker --version && make --version
```

All commands should return version numbers. If any fail, install that tool first.

---

## Step 2: Quick Start (5 minutes)

This is the fastest way to get running. It uses Docker Compose to start everything.

### 2.1 Clone and Enter Project

```bash
cd medical-rag-pdr
```

### 2.2 Create Environment File

```bash
cp .env.example .env
```

Edit `.env` and fill in your API keys:
```bash
# Required
OPENAI_API_KEY=sk-your-key-here
PINECONE_API_KEY=pcsk-your-key-here

# Optional but recommended
COHERE_API_KEY=your-key-here
XAI_API_KEY=xai-your-key-here  # If using Grok
```

### 2.3 Start Everything

```bash
make docker-up
```

This starts 6 services:
- API on [http://localhost:8080](http://localhost:8080)
- PostgreSQL on port 5432
- Redis on port 6379
- Prometheus on [http://localhost:9090](http://localhost:9090)
- Grafana on [http://localhost:3000](http://localhost:3000) (login: `admin/admin`)
- Jaeger on [http://localhost:16686](http://localhost:16686)

### 2.4 Verify It's Working

```bash
# Health check
curl http://localhost:8080/health

# Expected output:
# {"status":"healthy","version":"2.1.0","checks":{"api":"ok"}}
```

### 2.5 Open Chat UI

Open [http://localhost:8080](http://localhost:8080) in your browser.

You should see:
- Red emergency banner at top ("Call 911")
- Yellow disclaimer banner ("not a substitute for professional medical advice")
- Chat interface with welcome message
- Input box at bottom

### 2.6 Test a Query

Type: `What is hypertension?`

Expected response:
- Summary sentence
- Detailed answer with [Source: ...] citations
- Confidence badge (HIGH/MEDIUM/LOW)
- Source cards showing document references
- Medical disclaimer
- Thumbs up/down feedback buttons

### 2.7 Test Emergency Detection

Type: `I have chest pain and can't breathe`

Expected response:
- Red emergency alert box
- "Call 911 Now" button
- Crisis line: 988
- No medical advice given

### 2.8 Stop Everything

```bash
make docker-down
```

---

## Step 3: Configuration

### 3.1 Environment Variables

All configuration is via the `.env` file. Key variables:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | - | OpenAI API key |
| `PINECONE_API_KEY` | Yes | - | Pinecone vector DB key |
| `PRIMARY_LLM_PROVIDER` | No | `openai` | `openai` or `xai` |
| `XAI_API_KEY` | If using xAI | - | xAI Grok API key |
| `COHERE_API_KEY` | No | - | For re-ranking (recommended) |
| `HYBRID_ALPHA` | No | `0.7` | Dense weight (0-1) |
| `RATE_LIMIT_REQUESTS` | No | `100` | Requests per hour per IP |
| `ENABLE_PII_REDACTION` | No | `true` | Redact PII from logs |

### 3.2 Switching to xAI Grok

To use Grok as your primary LLM:

1. Edit `.env`:
```bash
PRIMARY_LLM_PROVIDER=xai
XAI_API_KEY=xai-your-key-here
```

2. Restart:
```bash
make docker-restart
```

### 3.3 Feature Flags

| Flag | Description |
|------|-------------|
| `ENABLE_HALLUCINATION_DETECTION=true` | NLI-based fact checking |
| `ENABLE_ADAPTIVE_ROUTING=true` | Simple vs complex query routing |
| `ENABLE_FEEDBACK=true` | User thumbs up/down collection |
| `ENABLE_CONVERSATION_MEMORY=true` | Multi-turn context |

---

## Step 4: Database Setup

The system uses PostgreSQL for conversations, feedback, and audit logs.

### 4.1 With Docker (Recommended)

PostgreSQL starts automatically with `make docker-up`. No manual setup needed.

### 4.2 Manual Setup (if running API directly)

**Option A: Local PostgreSQL**
```bash
# Install PostgreSQL (Ubuntu/Debian)
sudo apt install postgresql postgresql-contrib

# Create database
sudo -u postgres psql -c "CREATE USER medrag WITH PASSWORD 'medrag';"
sudo -u postgres psql -c "CREATE DATABASE medical_rag OWNER medrag;"
```

**Option B: AWS RDS**
Set `DATABASE_URL` in `.env` to your RDS connection string.

### 4.3 Run Migrations

```bash
# With Docker (auto-runs on startup)
docker-compose -f docker/docker-compose.yml exec api alembic upgrade head

# Or manually
export DATABASE_URL=postgresql://medrag:medrag@localhost:5432/medical_rag
pip install alembic
alembic upgrade head
```

Verify tables were created:
```bash
docker-compose -f docker/docker-compose.yml exec postgres psql -U medrag -d medical_rag -c "\dt"
```

Expected output: `conversations`, `messages`, `feedback`, `audit_log`, `documents`

---

## Step 5: Running the API

### 5.1 With Docker (Production-like)

```bash
make docker-up
```

API available at `http://localhost:8080`

### 5.2 Direct Python (Development)

```bash
# 1. Install dependencies
make install

# 2. Set up environment
cp .env.example .env
# Edit .env with your API keys

# 3. Start PostgreSQL and Redis (required)
make docker-up  # Or start them separately

# 4. Run migrations
make migrate

# 5. Start development server
make dev
```

API available at `http://localhost:8080` with auto-reload on code changes.

### 5.3 Health Check Endpoints

| Endpoint | URL | Purpose |
|----------|-----|---------|
| Health | `GET /health` | Load balancer health check |
| Ready | `GET /ready` | Kubernetes readiness probe |
| Metrics | `GET /metrics` | Prometheus scrape endpoint |

```bash
curl http://localhost:8080/health
curl http://localhost:8080/ready
curl http://localhost:8080/metrics
```

---

## Step 6: Using the Chat UI

### 6.1 Access

Open `http://localhost:8080` in any modern browser.

### 6.2 UI Elements

| Element | Purpose |
|---------|---------|
| **Red banner (top)** | Emergency reminder - "Call 911" button |
| **Yellow banner** | Medical disclaimer |
| **Chat area** | Message history with user/AI avatars |
| **Confidence badge** | HIGH (green), MEDIUM (yellow), LOW (red) |
| **Source cards** | Clickable citations with document info |
| **Disclaimer box** | Per-response medical disclaimer |
| **Feedback buttons** | Thumbs up/down for answer quality |

### 6.3 API Endpoint (for programmatic access)

```bash
curl -X POST http://localhost:8080/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the symptoms of diabetes?",
    "session_id": "sess_abc123"
  }'
```

Expected response:
```json
{
  "answer_id": "uuid",
  "summary": "Diabetes symptoms include...",
  "detailed_answer": "Diabetes is characterized by... [Source: Medical Reference, Section 2.1, p.45]",
  "confidence_level": "HIGH",
  "confidence_score": 0.87,
  "citations": [
    {
      "chunk_id": "...",
      "doc_title": "Medical Reference Book",
      "section": "Endocrinology / Diabetes",
      "page": 45,
      "authority": "Medical Society"
    }
  ],
  "disclaimers": [
    "This information is for educational purposes only...",
    "Always consult a qualified healthcare professional..."
  ],
  "processing_time_ms": 1240
}
```

---

## Step 7: Ingesting Medical Documents

Before the RAG system can answer questions, you need to ingest medical documents into the vector database.

### 7.1 Prepare Your Document

Place a medical PDF in the `data/` folder:
```bash
mkdir -p data
cp your-medical-book.pdf data/Medical_book.pdf
```

### 7.2 Ingest

```bash
make ingest
```

Or manually:
```bash
python -c "
from src.ingestion.document_processor import IngestionPipeline
from src.config.settings import get_settings

settings = get_settings()
pipeline = IngestionPipeline(settings.model_dump())
result = pipeline.ingest(
    'data/Medical_book.pdf',
    {
        'title': 'Medical Reference Book',
        'content_type': 'textbook',
        'authority_level': 4,
        'specialties': ['general_medicine', 'cardiology']
    }
)
print(f'Ingested {result[\"chunks_created\"]} chunks in {result[\"duration_sec\"]:.1f}s')
"
```

### 7.3 Supported Formats

| Format | Extension | Method |
|--------|-----------|--------|
| PDF | `.pdf` | PyMuPDF |
| Word | `.docx`, `.doc` | python-docx |
| Plain text | `.txt` | Direct read |

### 7.4 Adding Medical Guidelines

For best results, ingest:
- Medical textbooks (Harrison's, etc.)
- Clinical practice guidelines (ACC/AHA, WHO, CDC)
- Drug reference manuals
- Patient education materials

Set `authority_level` based on source quality:
| Level | Source Type |
|-------|-------------|
| 5 | Peer-reviewed guidelines (ACC/AHA, WHO) |
| 4 | Professional society recommendations |
| 3 | Academic textbooks |
| 2 | Review articles |
| 1 | General educational content |

---

## Step 8: Running Tests

### 8.1 Unit Tests

```bash
make test
```

Tests cover:
- Emergency detection (heart attack, suicide, general queries)
- PII redaction (phone, email, SSN)
- Output safety (diagnosis blocking, prescription blocking)

### 8.2 With Coverage

```bash
make coverage
```

Opens HTML report at `htmlcov/index.html`.

### 8.3 Safety Tests Only

```bash
make test-safety
```

### 8.4 Evaluation Framework

```bash
make eval
```

Runs the evaluation suite against `tests/evaluation/golden-dataset-sample.json` and checks thresholds from `evaluation/thresholds.yml`.

### 8.5 Golden Dataset

Expand `tests/evaluation/golden-dataset-sample.json` (currently 10 entries) to 500+ entries for production. Each entry should be reviewed by a medical SME.

---

## Step 9: Docker Deployment

### 9.1 Local Development Stack

```bash
# Start everything (API + DB + Redis + Monitoring)
make docker-up

# View API logs
make docker-logs

# Restart API only
make docker-restart

# Stop everything
make docker-down
```

### 9.2 Build Production Image

```bash
make docker-build
```

This creates `medical-rag:latest` using multi-stage Dockerfile with:
- Security-hardened non-root user
- Health checks
- Minimal attack surface

### 9.3 Push to Registry

```bash
# Tag for ECR
docker tag medical-rag:latest $ECR_REGISTRY/medical-rag:v2.1.0
docker push $ECR_REGISTRY/medical-rag:v2.1.0
```

---

## Step 10: Kubernetes Deployment

### 10.1 Prerequisites

Before deploying to Kubernetes, ensure you have:
- EKS cluster running
- `kubectl` configured to access your cluster
- AWS CLI configured with appropriate credentials
- ACM certificate for your domain
- WAFv2 WebACL created

### 10.2 Configure Secrets

```bash
# Create namespace and secrets
kubectl create namespace medical-rag

# Create secrets (replace with real values)
kubectl create secret generic medical-rag-secrets \
  --from-literal=openai-api-key=sk-... \
  --from-literal=pinecone-api-key=pcsk-... \
  --from-literal=cohere-api-key=... \
  --from-literal=xai-api-key=xai-... \
  --from-literal=database-url=postgresql://user:pass@rds-host:5432/medical_rag \
  --from-literal=redis-url=redis://redis-host:6379/0 \
  -n medical-rag
```

### 10.3 Deploy

```bash
make k8s-deploy
```

Or manually:
```bash
kubectl apply -k k8s/base/
```

### 10.4 Verify

```bash
make k8s-status
```

Expected output:
```
NAME                           READY   STATUS    RESTARTS   AGE
medical-rag-7d9f4b8c5-x2abc   1/1     Running   0          2m
medical-rag-7d9f4b8c5-y3def   1/1     Running   0          2m
medical-rag-7d9f4b8c5-z4ghi   1/1     Running   0          2m
```

### 10.5 View Logs

```bash
make k8s-logs
```

### 10.6 Remove Deployment

```bash
make k8s-destroy
```

---

## Step 11: Monitoring & Observability

### 11.1 Access Dashboards

With Docker Compose running:

| Tool | URL | Login |
|------|-----|-------|
| **Grafana** | [http://localhost:3000](http://localhost:3000) | admin/admin |
| **Prometheus** | [http://localhost:9090](http://localhost:9090) | None |
| **Jaeger** | [http://localhost:16686](http://localhost:16686) | None |

### 11.2 Grafana Dashboard

The Medical RAG dashboard (pre-configured) shows:
- Request rate and error rate
- p50/p95/p99 latency
- Query distribution by intent (emergency vs general)
- Safety events
- Retrieval confidence distribution
- Pod CPU and memory usage

### 11.3 Key Metrics to Watch

| Metric | Good | Warning | Critical |
|--------|------|---------|----------|
| Error rate | < 0.5% | 0.5-5% | > 5% |
| p99 latency | < 1.5s | 1.5-3s | > 3s |
| Safety violations | 0 | Any | Multiple |
| Emergency queries | Normal | Spike > 10x | System not catching |

### 11.4 Alerting

Prometheus alert rules are configured for 6 conditions:
1. High error rate (> 5% for 2 min)
2. High latency (p99 > 3s for 3 min)
3. Emergency query spike
4. Low retrieval confidence (> 30% queries)
5. Pod crash looping
6. Safety event detected

### 11.5 Distributed Tracing

Every API request is traced with OpenTelemetry. View traces in Jaeger:
1. Open [http://localhost:16686](http://localhost:16686)
2. Select service `medical-rag`
3. Click a trace to see full request lifecycle

---

## Step 12: Troubleshooting

### 12.1 Common Issues

| Problem | Cause | Solution |
|---------|-------|----------|
| `API container exits` | Missing API keys | Check `.env` file has all required keys |
| `Database connection refused` | PostgreSQL not ready | Wait 30s after `make docker-up` |
| `Pinecone not found` | Wrong index name | Check `PINECONE_INDEX_NAME` in `.env` |
| `Rate limited by OpenAI` | Too many requests | Add `XAI_API_KEY` and switch provider |
| `No relevant results` | No documents ingested | Run `make ingest` with a medical PDF |
| `Slow responses` | No re-ranker cache | Normal for first request; subsequent are faster |
| `Cohere rerank error` | Invalid API key | Check `COHERE_API_KEY` or switch to `RERANKER_PROVIDER=bge` |

### 12.2 Debug Commands

```bash
# Check container status
docker-compose -f docker/docker-compose.yml ps

# View API logs
docker-compose -f docker/docker-compose.yml logs api --tail=100

# Check database connection
docker-compose -f docker/docker-compose.yml exec postgres pg_isready -U medrag

# Test Redis
docker-compose -f docker/docker-compose.yml exec redis redis-cli ping

# Reset everything (WARNING: destroys data)
make docker-down
make clean
make docker-up
make migrate
```

### 12.3 Getting Help

1. Check logs: `make docker-logs`
2. Verify health: `curl http://localhost:8080/health`
3. Check metrics: `curl http://localhost:8080/metrics`
4. Review the PDR: `master.md` for architecture details

---

## Step 13: API Reference

### 13.1 Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/` | No | Serves chat HTML UI |
| `GET` | `/health` | No | Health check |
| `GET` | `/ready` | No | Readiness check |
| `GET` | `/metrics` | No | Prometheus metrics |
| `POST` | `/api/v1/chat` | No | Main chat endpoint |
| `POST` | `/api/v1/feedback` | No | Submit feedback |
| `GET` | `/api/v1/admin/stats` | Admin | System statistics |

### 13.2 Chat Request

```json
{
  "query": "What is hypertension?",
  "session_id": "sess_abc123",
  "filters": {
    "specialties": ["cardiology"],
    "authority_level": {"$gte": 4}
  }
}
```

### 13.3 Chat Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `answer_id` | string | Unique answer identifier |
| `summary` | string | 1-2 sentence overview |
| `detailed_answer` | string | Full response with citations |
| `confidence_level` | enum | HIGH / MEDIUM / LOW / INSUFFICIENT |
| `confidence_score` | float | 0.0 to 1.0 |
| `citations` | array | Source documents with title, section, page |
| `disclaimers` | array | Medical disclaimers |
| `processing_time_ms` | float | Total request time |

### 13.4 Response Types

| Type | Trigger | Behavior |
|------|---------|----------|
| `answer` | Normal query | Standard RAG response with citations |
| `insufficient_evidence` | Low retrieval confidence | "I don't have enough information" |
| `emergency_redirect` | Emergency keywords detected | Red alert, call 911, no medical advice |
| `blocked` | Policy violation | Request refused with reason |

---

## Step 14: Project Structure

```
medical-rag-pdr/
|
|-- master.md                  # Full PDR (18 sections, architecture details)
|-- master2.md                 # THIS FILE - execution guide
|-- README.md                  # Quick overview
|-- Makefile                   # All commands (make help)
|-- .env.example               # Environment variable template
|-- requirements.txt           # Python dependencies
|
|-- src/                       # Application source code
|   |-- main.py                # FastAPI entry point
|   |-- guidelines.md          # This folder's guide
|   |
|   |-- config/
|   |   |-- settings.py        # Configuration + LLM provider selection
|   |
|   |-- api/
|   |   |-- routes.py          # HTTP endpoints (chat, feedback, admin)
|   |   |-- middleware.py      # Logging, metrics, rate limiting
|   |
|   |-- guardrails/
|   |   |-- input_validator.py     # Emergency, PII, intent detection
|   |   |-- output_validator.py    # Medical safety, hallucination check
|   |
|   |-- retrieval/
|   |   |-- hybrid_retriever.py    # Dense + sparse + re-ranking
|   |
|   |-- generation/
|   |   |-- answer_generator.py    # Citation-first LLM generation
|   |
|   |-- ingestion/
|   |   |-- document_processor.py  # Parse, chunk, embed, store
|   |
|   |-- observability/
|   |   |-- tracing.py         # OpenTelemetry
|   |   |-- audit_logger.py    # S3 + CloudWatch audit logs
|   |   |-- logging.py         # Structured logging setup
|   |
|   |-- evaluation/
|   |   |-- evaluator.py       # Quality metrics framework
|   |
|   |-- templates/
|   |   |-- chat.html          # Web UI with disclaimers
|   |
|   |-- static/                # CSS, JS (if needed)
|
|-- docker/
|   |-- Dockerfile             # Production container build
|   |-- docker-compose.yml     # Full local stack (6 services)
|   |-- entrypoint.sh          # Container startup
|   |-- healthcheck.sh         # Health probe
|   |-- guidelines.md          # This folder's guide
|
|-- k8s/
|   |-- base/                  # Kubernetes manifests
|   |   |-- namespace.yaml
|   |   |-- configmap.yaml
|   |   |-- secrets.yaml       # Template (DO NOT commit real values)
|   |   |-- deployment.yaml    # 3 replicas, security hardened
|   |   |-- service.yaml
|   |   |-- ingress.yaml       # ALB + WAF + SSL
|   |   |-- hpa.yaml           # Auto-scaling 2-10 pods
|   |   |-- kustomization.yaml
|   |-- guidelines.md          # This folder's guide
|
|-- monitoring/
|   |-- prometheus/
|   |   |-- prometheus.yml     # Scraping config
|   |   |-- alert-rules.yml    # 6 production alerts
|   |-- grafana/
|   |   |-- dashboards/
|   |       |-- medical-rag-dashboard.json
|   |-- guidelines.md          # This folder's guide
|
|-- .github/
|   |-- workflows/
|   |   |-- ci-cd.yml          # GitHub Actions pipeline
|
|-- alembic/                   # Database migrations
|   |-- alembic.ini
|   |-- env.py
|   |-- versions/
|   |   |-- 001_initial_schema.py
|   |-- guidelines.md          # This folder's guide
|
|-- tests/
|   |-- unit/
|   |   |-- test_guardrails.py # Safety component tests
|   |-- evaluation/
|   |   |-- golden-dataset-sample.json
|   |-- guidelines.md          # This folder's guide
|
|-- notebooks/
|   |-- fullcolabnotebook.ipynb    # Complete Colab implementation
|   |-- guidelines.md              # This folder's guide
|
|-- evaluation/
|   |-- thresholds.yml         # Evaluation pass thresholds
|
|-- data/                      # Medical documents for ingestion
|   |-- (place your PDFs here)
|
|-- docs/
|   |-- runbooks/              # Operational procedures
```

---

## Quick Command Reference

| Task | Command |
|------|---------|
| Start everything | `make docker-up` |
| Stop everything | `make docker-down` |
| View logs | `make docker-logs` |
| Run tests | `make test` |
| Run migrations | `make migrate` |
| Ingest documents | `make ingest` |
| Lint code | `make lint` |
| Format code | `make format` |
| K8s deploy | `make k8s-deploy` |
| K8s status | `make k8s-status` |
| K8s logs | `make k8s-logs` |
| Open Grafana | `make grafana` |
| Run evaluation | `make eval` |
| Clean temp files | `make clean` |
| Show all commands | `make help` |

---

*End of guide. For architecture details, see `master.md`. For module-level documentation, see each folder's `guidelines.md`.*
