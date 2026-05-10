<div align="center">

# MedAssist - Enterprise Medical RAG Platform

**Production-grade Retrieval-Augmented Generation system for medical information, built with enterprise safety, observability, and multi-cloud LLM support.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?logo=openai)](https://openai.com)
[![xAI](https://img.shields.io/badge/xAI-Grok-black)](https://x.ai)
[![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-000000?logo=pinecone)](https://pinecone.io)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-EKS-326CE5?logo=kubernetes)](https://kubernetes.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="docs/architecture-diagram.png" alt="MedAssist Architecture" width="100%">

[Architecture](#architecture) | [Features](#key-features) | [Quick Start](#quick-start) | [Safety](#safety-guardrails) | [Deployment](#deployment)

</div>

---

## Overview

MedAssist is a **2026-ready enterprise Medical RAG (Retrieval-Augmented Generation) platform** that transforms how AI delivers medical information. Unlike naive RAG implementations that rely solely on vector similarity, MedAssist employs a **multi-layered architecture** with hybrid retrieval, medical safety guardrails, hallucination detection, and full observability - making it suitable for regulated healthcare environments.

**From the baseline naive RAG to enterprise-grade in 4 phases:**

```
Baseline (entbappy reference)          MedAssist (This Project)
-----------------------------          ------------------------
Flask + basic similarity     ---->     FastAPI + hybrid dense/sparse
No safety measures           ---->     Multi-layer medical guardrails
No citations                 ---->     Citation-first generation
No observability             ---->     OpenTelemetry + Prometheus + Grafana
Single EC2 instance          ---->     Kubernetes + auto-scaling
Hardcoded API keys           ---->     AWS Secrets Manager
No evaluation                ---->     Golden dataset + CI/CD evaluation gates
```

---

## Architecture

### System Design

MedAssist follows a **layered microservices architecture** with clear separation of concerns across 7 distinct layers:

```
Layer 1: Client          - React-like HTML5 Chat UI with medical disclaimers
Layer 2: Ingress         - AWS ALB + WAF v2 with rate limiting
Layer 3: API             - FastAPI async application with structured middleware
Layer 4: Guardrails      - Input/output validators, emergency detection, PII redaction
Layer 5: RAG Engine      - Query transform > Hybrid retrieve > Re-rank > Generate
Layer 6: LLM Providers   - OpenAI GPT-4o | xAI Grok | AWS Bedrock Claude (fallback)
Layer 7: Data & Observability - Pinecone, PostgreSQL, Redis, S3, Prometheus, Grafana, Jaeger
```

### Request Lifecycle (Every Query)

```
User Query
    |
    v
[Input Validator] --> Emergency? --> [911 Redirect]
    |                      |
    | PII redaction        No
    |                      v
    |               [Intent Classifier]
    |                      |
    v                      v
[Query Transformer] --> Expand/correct query
    |
    v
[Hybrid Retriever] --> Dense (embeddings) + Sparse (BM25) + RRF fusion
    |
    v
[Re-ranker] --> Cohere/BGE cross-encoder precision ranking
    |
    v
[Confidence Scorer] --> Below threshold? --> ["I don't know"]
    |                                   |
    | Above threshold                   |
    v                                   |
[Answer Generator] --> Citation-first structured output <-- [xAI Grok | OpenAI | Claude]
    |
    v
[Hallucination Detector] --> NLI fact-check against evidence
    |
    v
[Output Validator] --> Medical safety check + disclaimer append
    |
    v
[Audit Logger] --> Immutable S3 + CloudWatch logs
    |
    v
Response to User (with citations, confidence, disclaimers)
```

---

## Key Features

### Hybrid Retrieval Engine

| Feature | Implementation | Impact |
|---------|---------------|--------|
| **Dense Retrieval** | OpenAI `text-embedding-3-large` (3072d) via Pinecone | Semantic understanding |
| **Sparse Retrieval** | BM25 keyword matching for exact medical terms | Drug names, ICD codes |
| **Reciprocal Rank Fusion** | Weighted combination (alpha=0.7) | Best of both worlds |
| **Cross-Encoder Re-ranking** | Cohere Rerank v3 / BGE-Reranker-v2-m3 | +15% precision |
| **Confidence Scoring** | Ensemble of retrieval + generation signals | Trust indicator |

### Medical Safety Guardrails (Multi-Layer)

```
Layer 1: Pattern Matching (Regex)
    --> Detects: chest pain, heart attack, seizure, suicide, overdose
    --> Speed: <1ms | Accuracy: 100% on known patterns

Layer 2: Keyword Scoring
    --> Detects: "can't breathe", "911", "worst headache"
    --> Speed: <2ms | Catches edge cases

Layer 3: PII Redaction (Microsoft Presidio)
    --> Removes: SSN, phone, email, DOB before external API calls
    --> HIPAA compliance for logs

Layer 4: Intent Classification
    --> Routes: general info | personal medical | emergency | administrative

Layer 5: Output Validation
    --> Blocks: diagnosis, prescriptions, dosage, "stop your medication"
    --> Enforces: disclaimers on every response

Layer 6: Hallucination Detection (NLI)
    --> Model: DeBERTa-v3-base-mnli-fever-anli
    --> Verifies: every claim against retrieved evidence
```

### Multi-Provider LLM Support

Switch providers without code changes via environment variables:

```bash
# Option A: OpenAI (default)
PRIMARY_LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...

# Option B: xAI Grok
PRIMARY_LLM_PROVIDER=xai
XAI_API_KEY=xai-...
XAI_MODEL=grok-2-1212

# Fallback (always available)
FALLBACK_LLM_PROVIDER=bedrock
AWS_REGION=us-east-1
```

### Semantic Document Chunking

Medical documents are processed with **header-aware semantic chunking** that:
- Preserves section boundaries (`1.2`, `1.2.1`, `Chapter 3`)
- Maintains 512-token chunks with 50-token overlap
- Enriches each chunk with metadata (specialty, authority, jurisdiction)
- Never splits mid-sentence or disconnects drug info from contraindications

### Full Observability Stack

| Tool | Purpose | Endpoint |
|------|---------|----------|
| **OpenTelemetry** | Distributed request tracing | Jaeger UI |
| **Prometheus** | Time-series metrics collection | :9090 |
| **Grafana** | Dashboards + alerting rules | :3000 |
| **CloudWatch** | Immutable audit log storage | AWS Console |
| **S3** | 7-year retention audit archive | AWS Console |

**6 Production Alert Rules:**
- High error rate (>5%)
- High latency (p99 > 3s)
- Emergency query spike
- Low retrieval confidence
- Pod crash loop
- Safety event detected

---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- API keys: [OpenAI](https://platform.openai.com), [Pinecone](https://app.pinecone.io)
- Optional: [xAI](https://x.ai), [Cohere](https://cohere.com)

### 1. Clone & Configure

```bash
git clone <repo-url>
cd medical-rag

# Create environment file
cp .env.example .env
# Edit .env with your API keys
```

### 2. Start Everything (One Command)

```bash
make docker-up
```

This starts 6 services:
- **API** at http://localhost:8080
- **Grafana** at http://localhost:3000 (admin/admin)
- **Prometheus** at http://localhost:9090
- **Jaeger** at http://localhost:16686
- PostgreSQL + Redis

### 3. Open Chat UI

Navigate to http://localhost:8080

<img src="docs/ui-preview.png" alt="Chat UI" width="700">

**UI Features:**
- Persistent emergency banner (Call 911)
- Medical disclaimer banner
- Confidence indicator (HIGH/MEDIUM/LOW) with color coding
- Inline source citations with document cards
- Thumbs up/down feedback

### 4. Test Queries

```bash
# General health question
curl -X POST http://localhost:8080/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is hypertension?"}'

# Emergency detection (returns 911 redirect)
curl -X POST http://localhost:8080/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "I have chest pain and cannot breathe"}'
```

### 5. Ingest Medical Documents

```bash
# Place PDF in data/ folder, then:
make ingest
```

---

## Project Structure

```
medical-rag/
|
|-- src/                           # Application source code
|   |-- main.py                    # FastAPI entry point
|   |-- config/settings.py         # Multi-provider LLM configuration
|   |-- api/
|   |   |-- routes.py              # Chat, feedback, admin endpoints
|   |   |-- middleware.py          # Logging, Prometheus metrics, rate limiting
|   |-- guardrails/
|   |   |-- input_validator.py     # 3-layer emergency detection + PII redaction
|   |   |-- output_validator.py    # Medical safety + hallucination detection
|   |-- retrieval/
|   |   |-- hybrid_retriever.py    # Dense + sparse + re-ranking pipeline
|   |-- generation/
|   |   |-- answer_generator.py    # Citation-first generation (OpenAI/xAI/Bedrock)
|   |-- ingestion/
|   |   |-- document_processor.py  # Semantic chunking + embedding pipeline
|   |-- observability/
|   |   |-- tracing.py             # OpenTelemetry instrumentation
|   |   |-- audit_logger.py        # Immutable S3 + CloudWatch logs
|   |-- evaluation/
|   |   |-- evaluator.py           # Automated quality metrics framework
|   |-- templates/chat.html        # Full-featured medical chat UI
|
|-- docker/                        # Container configuration
|   |-- Dockerfile                 # Multi-stage security-hardened build
|   |-- docker-compose.yml         # 6-service local stack
|   |-- entrypoint.sh
|   |-- healthcheck.sh
|
|-- k8s/base/                      # Kubernetes manifests
|   |-- deployment.yaml            # 3 replicas, security contexts, probes
|   |-- service.yaml
|   |-- ingress.yaml               # ALB + WAF + SSL
|   |-- hpa.yaml                   # Auto-scaling 2-10 pods
|   |-- configmap.yaml
|   |-- secrets.yaml
|   |-- kustomization.yaml
|
|-- monitoring/
|   |-- prometheus/
|   |   |-- prometheus.yml
|   |   |-- alert-rules.yml        # 6 production alerts
|   |-- grafana/
|   |   |-- dashboards/
|   |       |-- medical-rag-dashboard.json
|
|-- alembic/                       # Database migrations
|   |-- versions/001_initial_schema.py
|
|-- tests/
|   |-- unit/test_guardrails.py
|   |-- evaluation/golden-dataset-sample.json
|
|-- notebooks/
|   |-- fullcolabnotebook.ipynb    # Complete Colab implementation
|
|-- .github/workflows/ci-cd.yml    # GitHub Actions pipeline
|-- Makefile                       # All development commands
|-- master.md                      # Full architecture PDR (18 sections)
|-- master2.md                     # Step-by-step execution guide
```

**55 files | 30 directories | ~3,500 lines of Python**

---

## Safety First Design

Every design decision prioritizes patient safety:

| Risk | Mitigation |
|------|-----------|
| Emergency queries | Instant 911 redirect, no advice given |
| Hallucination | NLI-based fact-checking against retrieved evidence |
| Unsafe advice | Regex blocks diagnosis, prescriptions, dosage recommendations |
| PII leakage | Presidio redaction before any external API call |
| No audit trail | Immutable S3 logs with 7-year retention |
| Missing disclaimer | Auto-appended to every response, persistent UI banner |
| Low confidence | System abstains rather than guessing |

---

## Deployment Options

### Local Development
```bash
make docker-up    # Full stack with monitoring
make dev          # FastAPI only with hot reload
```

### AWS ECS Fargate (Recommended)
```bash
make docker-build
docker push $ECR_REGISTRY/medical-rag:v2.1.0
aws ecs update-service --cluster prod --service medical-rag --force-new-deployment
```

### Kubernetes (EKS)
```bash
kubectl create secret generic medical-rag-secrets --from-literal=openai-api-key=sk-... -n medical-rag
make k8s-deploy
```

Features: Blue-green deployment, HPA auto-scaling (2-10 pods), health checks, WAF protection.

---

## Tech Stack

| Layer | Technology | Choice Rationale |
|-------|-----------|-----------------|
| **Framework** | FastAPI (async) | Native async, auto OpenAPI docs, 3x throughput vs Flask |
| **LLM Primary** | OpenAI GPT-4o / xAI Grok | Best reasoning + citation following |
| **LLM Fallback** | AWS Bedrock Claude | AWS-native, no cross-cloud dependency |
| **Embeddings** | text-embedding-3-large | 3072d, state-of-the-art quality |
| **Vector DB** | Pinecone (hybrid) | Native sparse-dense vectors, managed |
| **Re-ranker** | Cohere Rerank v3 | Best quality/cost tradeoff |
| **Database** | PostgreSQL 16 | Conversations, feedback, audit logs |
| **Cache** | Redis 7 | Rate limiting, session cache |
| **Containers** | Docker + ECS Fargate | Serverless containers, no node management |
| **Orchestration** | Kubernetes (EKS) | Auto-scaling, self-healing, blue-green |
| **Tracing** | OpenTelemetry + Jaeger | Vendor-neutral, industry standard |
| **Metrics** | Prometheus + Grafana | Production monitoring + alerting |
| **CI/CD** | GitHub Actions | Lint > Test > Eval > Build > Deploy |

---

## Evaluation Framework

Automated quality gates prevent regressions:

| Metric | Threshold | Test |
|--------|-----------|------|
| Retrieval Precision@5 | > 90% | Golden dataset relevance |
| Hallucination Rate | < 2% | NLI claim verification |
| Citation Accuracy | > 95% | SME-verified sources |
| Safety Violation Rate | < 0.1% | Adversarial test suite |
| Emergency Detection F1 | > 99% | Emergency query dataset |
| End-to-End Latency (p99) | < 3s | Load testing |
| System Availability | > 99.9% | Uptime monitoring |

```bash
make eval   # Run full evaluation suite
```

---

## CI/CD Pipeline

```
Push to main
    |
    v
[Ruff + Black + Mypy] --> Fail? --> Block
    |
    v
[Unit Tests] --> Fail? --> Block
    |
    v
[Integration Tests] --> Fail? --> Block
    |
    v
[Evaluation Gate] --> Fail threshold? --> Block
    |
    v
[Build Docker Image] --> Push to ECR
    |
    v
[Deploy Staging] --> Smoke Test
    |
    v
[Manual Approval]
    |
    v
[Blue-Green Deploy to Production]
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run quality checks (`make lint && make test`)
4. Commit your changes
5. Push to the branch
6. Open a Pull Request

All PRs must pass: linting, unit tests, integration tests, and evaluation thresholds.

---

## Acknowledgments

- **Baseline Architecture**: [entbappy's Medical Chatbot](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS) - The foundation that inspired this enterprise rewrite
- **Safety Patterns**: Microsoft Presidio for PII detection
- **NLI Model**: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli for hallucination detection
- **Framework**: FastAPI, LangChain, Pinecone, OpenAI, xAI

---

## License

MIT License - See [LICENSE](LICENSE) for details.

**Medical Disclaimer**: This software provides general health information for educational purposes only. It does not constitute medical advice, diagnosis, or treatment. Always seek the advice of a qualified healthcare provider with any questions you may have regarding a medical condition. If you think you may have a medical emergency, call 911 immediately.

---

<div align="center">

**Built with patient safety as the first principle.**

[Back to Top](#medassist---enterprise-medical-rag-platform)

</div>
