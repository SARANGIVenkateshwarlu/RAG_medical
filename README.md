# Enterprise Medical RAG System

## Overview

Production-grade Medical RAG (Retrieval-Augmented Generation) system built from the ground up with enterprise-level safety, observability, and deployment capabilities. Transforms a basic vector-search chatbot into a secure, explainable, auditable, and scalable medical information platform.

## Architecture

```
Client Layer → Ingress (ALB+WAF) → API (FastAPI) → RAG Pipeline
                                        ↓
                              ┌──────────────────┐
                              │  Guardrails      │
                              │  - Input Validation   (PII, Emergency, Intent)
                              │  - Output Validation  (Medical Safety)
                              │  - Hallucination Detection (NLI)
                              └──────────────────┘
                                        ↓
                              ┌──────────────────┐
                              │  RAG Engine      │
                              │  - Query Transformer
                              │  - Hybrid Retriever   (Dense + Sparse)
                              │  - Re-ranker          (Cohere/BGE)
                              │  - Answer Generator   (Citation-First)
                              │  - Confidence Scorer
                              └──────────────────┘
                                        ↓
                              ┌──────────────────┐
                              │  Observability   │
                              │  - OpenTelemetry Tracing
                              │  - Prometheus Metrics
                              │  - Grafana Dashboards
                              │  - Audit Logging (S3+CloudWatch)
                              └──────────────────┘
```

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="sk-..."
export PINECONE_API_KEY="pcsk-..."
export COHERE_API_KEY="..."

# Run with Docker Compose
docker-compose -f docker/docker-compose.yml up -d

# Or run directly
python -m src.main
```

### Kubernetes Deployment

```bash
# Deploy to EKS
kubectl apply -k k8s/base/

# Verify deployment
kubectl get pods -n medical-rag
kubectl get svc -n medical-rag
```

## Key Features

| Feature | Status | Description |
|---------|--------|-------------|
| Hybrid Retrieval | ✅ | Dense (embeddings) + Sparse (BM25) with RRF fusion |
| Re-ranking | ✅ | Cohere Rerank v3 / BGE cross-encoder |
| Emergency Detection | ✅ | Multi-layer (regex + keyword + LLM) |
| PII Redaction | ✅ | Microsoft Presidio for HIPAA compliance |
| Hallucination Detection | ✅ | NLI-based claim verification |
| Citation-First Generation | ✅ | Every claim attributed to source |
| Confidence Scoring | ✅ | Per-response confidence level |
| Safety Guardrails | ✅ | Input + output validation |
| Audit Logging | ✅ | Immutable structured logs to S3 |
| OpenTelemetry | ✅ | Distributed tracing |
| Prometheus Metrics | ✅ | Production monitoring |
| Auto-scaling (HPA) | ✅ | CPU/memory/request-based |
| Blue-Green Deploy | ✅ | Zero-downtime deployments |
| CI/CD Pipeline | ✅ | GitHub Actions with evaluation gates |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/ready` | Readiness check |
| GET | `/metrics` | Prometheus metrics |
| POST | `/api/v1/chat` | Main chat endpoint |
| POST | `/api/v1/feedback` | Submit feedback |
| GET | `/api/v1/admin/stats` | System statistics |

## Project Structure

```
medical-rag-pdr/
├── master.md                    # Complete PDR document (18 sections)
├── src/
│   ├── main.py                  # FastAPI application
│   ├── config/
│   │   └── settings.py          # Configuration management
│   ├── api/
│   │   ├── routes.py            # API endpoints
│   │   └── middleware.py        # Logging, rate limiting, metrics
│   ├── guardrails/
│   │   ├── input_validator.py   # Emergency/PII/intent detection
│   │   └── output_validator.py  # Medical safety validation
│   ├── retrieval/
│   │   └── hybrid_retriever.py  # Dense + sparse + re-ranking
│   ├── generation/
│   │   └── answer_generator.py  # Citation-first generation
│   ├── ingestion/
│   │   └── document_processor.py # Semantic chunking
│   ├── observability/
│   │   ├── tracing.py           # OpenTelemetry
│   │   └── audit_logger.py      # Compliance logging
│   └── evaluation/
│       └── evaluator.py         # Quality evaluation
├── docker/
│   ├── Dockerfile               # Multi-stage production build
│   ├── docker-compose.yml       # Local development stack
│   ├── entrypoint.sh            # Container startup
│   └── healthcheck.sh           # Health check
├── k8s/
│   └── base/                    # Kubernetes manifests
│       ├── namespace.yaml
│       ├── configmap.yaml
│       ├── secrets.yaml
│       ├── deployment.yaml
│       ├── service.yaml
│       ├── ingress.yaml
│       ├── hpa.yaml
│       └── kustomization.yaml
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml
│   │   └── alert-rules.yml
│   └── grafana/
│       └── dashboards/
│           └── medical-rag-dashboard.json
├── .github/
│   └── workflows/
│       └── ci-cd.yml            # CI/CD pipeline
├── tests/
│   ├── unit/
│   │   └── test_guardrails.py
│   ├── integration/
│   └── evaluation/
│       └── golden-dataset-sample.json
├── evaluation/
│   └── thresholds.yml           # Evaluation thresholds
├── notebooks/
│   └── fullcolabnotebook.ipynb  # Complete Colab implementation
└── requirements.txt
```

## Configuration

All configuration is via environment variables or AWS Secrets Manager:

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | (required) |
| `PINECONE_API_KEY` | Pinecone API key | (required) |
| `COHERE_API_KEY` | Cohere API key | (required) |
| `DATABASE_URL` | PostgreSQL connection | localhost |
| `REDIS_URL` | Redis connection | localhost |
| `HYBRID_ALPHA` | Dense weight (0-1) | 0.7 |
| `ENV` | Environment | development |

## Monitoring

Access the following endpoints after deployment:

- **Grafana**: `http://localhost:3000` (admin/admin)
- **Prometheus**: `http://localhost:9090`
- **Jaeger**: `http://localhost:16686`

## Evaluation

Run the evaluation framework:

```bash
python -m evaluation.run --dataset tests/evaluation/golden-dataset-sample.json
```

Metrics tracked:
- Retrieval: Precision@K, MRR, nDCG
- Generation: Citation accuracy, Hallucination rate, Faithfulness
- Safety: Safety violation rate, Emergency detection F1
- Operations: Latency (p50, p99), Error rate, Availability

## License

Internal use only - Medical AI Governance Policy applies.
