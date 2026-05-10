# Enterprise Medical RAG Assistant — Project Design Report (PDR)

**Version:** 2.0  
**Date:** 2026-05-10  
**Status:** Production Design  
**Classification:** Internal — Engineering & Architecture  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Current-State Assessment](#2-current-state-assessment)
3. [Problem Statement](#3-problem-statement)
4. [Enhancement Goals](#4-enhancement-goals)
5. [Latest Mandatory RAG Features for 2026](#5-latest-mandatory-rag-features-for-2026)
6. [Proposed Target Architecture](#6-proposed-target-architecture)
7. [Retrieval System Design](#7-retrieval-system-design)
8. [Prompting and Answer Generation Design](#8-prompting-and-answer-generation-design)
9. [Medical Safety & Compliance Layer](#9-medical-safety--compliance-layer)
10. [Evaluation Framework](#10-evaluation-framework)
11. [MLOps / LLMOps / DevOps Enhancements](#11-mlops--llmops--devops-enhancements)
12. [AWS Deployment Blueprint](#12-aws-deployment-blueprint)
13. [Data Governance and Security](#13-data-governance-and-security)
14. [Modular Implementation Roadmap](#14-modular-implementation-roadmap)
15. [Prioritized Feature Matrix](#15-prioritized-feature-matrix)
16. [Suggested Tech Stack Upgrade](#16-suggested-tech-stack-upgrade)
17. [Risks and Tradeoffs](#17-risks-and-tradeoffs)
18. [Final Recommendation](#18-final-recommendation)

---

## 1. Executive Summary

### 1.1 Current State

The existing medical chatbot project (based on the entbappy reference architecture) represents a foundational **naive RAG implementation** built on Python, Flask, LangChain, Pinecone, and AWS EC2. It successfully demonstrates document ingestion, vector embedding, similarity search, and LLM-based answer generation wrapped in a simple web interface. The project includes Docker containerization, AWS ECR for image storage, and GitHub Actions for basic CI/CD deployment to EC2 instances.

### 1.2 Why Enhancement Is Needed

While the baseline project proves the core concept, it operates as a **proof-of-concept rather than a production-grade medical information system**. In 2026, deploying AI systems that provide health information requires **enterprise-grade reliability, safety, explainability, and auditability**. The current stack lacks critical capabilities including: hybrid retrieval for better coverage, citation tracking for verifiability, safety guardrails for medical advice boundaries, comprehensive observability for production monitoring, evaluation frameworks for quality assurance, and the infrastructure hardening required for regulated healthcare environments.

### 1.3 Target State

This PDR defines the transformation pathway from the naive RAG prototype to a **secure, explainable, auditable, scalable enterprise medical RAG platform**. The target architecture introduces 20+ production-hardened capabilities organized around four pillars: **Retrieval Quality**, **Medical Safety**, **Observability & Evaluation**, and **Operational Excellence**.

### 1.4 Business & Technical Outcomes

| Outcome Category | Baseline State | Target State |
|---|---|---|
| **Retrieval Precision** | Pure vector similarity (cosine) | Hybrid dense + sparse + re-ranking with >90% precision |
| **Citation Quality** | No source tracking | Every claim attributed to source documents with page/section refs |
| **Safety Coverage** | No medical guardrails | Multi-layer safety: input validation, intent detection, output filtering, emergency escalation |
| **Observability** | Basic application logs | Full tracing (OpenTelemetry), structured audit logs, real-time dashboards, alerting |
| **Evaluation** | Manual spot-checking | Automated CI/CD evaluation pipeline with golden dataset, SME review loop |
| **Latency** | Unmeasured/unbounded | p99 < 3s end-to-end with adaptive routing |
| **Infrastructure** | Single EC2 instance | Containerized, auto-scaling, health-checked, blue-green deployment ready |
| **Compliance Posture** | No audit trail | Full traceability: query → retrieval → generation → response with immutable audit logs |

---

## 2. Current-State Assessment

### 2.1 Inferred Architecture from Baseline Repo

Based on the reference repository structure and typical patterns in entbappy's educational projects, the current architecture likely follows this pattern:

```
┌─────────────────────────────────────────────────────────────┐
│                      Client (Browser)                        │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────────────────┐
│                    Flask App (Gunicorn)                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   / (index)  │  │ /get (chat)  │  │  /chat (api) │      │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
│         │                  │                    │             │
│  ┌──────▼──────────────────▼────────────────────▼──────┐     │
│  │              LangChain RAG Chain                     │     │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐ │     │
│  │  │  Loaders │→ │  Split   │→ │  OpenAIEmbeddings │ │     │
│  │  │ (PyPDF)  │  │ (Character│  │  (1536-dim)       │ │     │
│  │  └──────────┘  │  1000ch)  │  └────────┬─────────┘ │     │
│  │                └──────────┘             │           │     │
│  │                                         ▼           │     │
│  │  ┌──────────┐                    ┌──────────────┐   │     │
│  │  │  Pinecone │◄──────────────────│ Vector Store  │   │     │
│  │  │ (Index)  │    similarity_search └──────────────┘   │     │
│  │  └────┬─────┘                                       │     │
│  │       │                                               │     │
│  │       ▼                                               │     │
│  │  ┌──────────┐    ┌──────────────┐    ┌──────────┐   │     │
│  │  │ Retrieved │→  │ Stuff Prompt │→  │  ChatGPT  │   │     │
│  │  │  Chunks   │    │  Template    │    │ (gpt-3.5) │   │     │
│  │  └──────────┘    └──────────────┘    └────┬─────┘   │     │
│  │                                             │         │     │
│  └─────────────────────────────────────────────┼─────────┘     │
│                                                │               │
└────────────────────────────────────────────────┼───────────────┘
                                                 │
                                          ┌──────▼──────┐
                                          │   Response   │
                                          │  (streaming) │
                                          └─────────────┘
```

### 2.2 Identified Strengths

| Strength | Description |
|---|---|
| **Functional Core** | Working RAG pipeline with document ingestion and Q&A |
| **LangChain Integration** | Mature orchestration framework with extensive community support |
| **Vector Database** | Pinecone provides managed vector search with good performance |
| **Containerization** | Docker support enables consistent deployment environments |
| **CI/CD Foundation** | GitHub Actions workflow for automated deployment |
| **AWS Cloud Native** | Built on AWS infrastructure with ECR and EC2 |

### 2.3 Identified Gaps

| Domain | Gap | Risk Level |
|---|---|---|
| **Retrieval** | Pure vector search without keyword fallback; no re-ranking | High |
| **Chunking** | Fixed-size character splitting loses semantic boundaries | High |
| **Safety** | No medical guardrails, emergency detection, or unsafe content filtering | Critical |
| **Citations** | No source attribution in responses; unverifiable claims | Critical |
| **Observability** | No distributed tracing, structured metrics, or alerting | High |
| **Evaluation** | No automated quality assessment or regression testing | High |
| **Scalability** | Single-instance deployment with no horizontal scaling | Medium |
| **Security** | No RBAC, PII handling, or secrets management | Critical |
| **Compliance** | No audit trail, version control for prompts, or data governance | High |
| **Resilience** | No circuit breakers, rate limiting, or graceful degradation | Medium |

---

## 3. Problem Statement

### 3.1 Limitations of Naive RAG in Medical Use Cases

Naive vector-search RAG architectures face fundamental limitations when deployed for medical information retrieval:

**Retrieval Coverage Gaps.** Pure dense retrieval (vector similarity) struggles with exact terminology matching critical in medicine — drug names ("atorvastatin" vs "Lipitor"), ICD codes, anatomical terms, and dosage specifications. When users query with precise clinical language, semantic similarity may miss exact matches or match incorrect but semantically similar concepts.

**Hallucination Amplification.** Without citation requirements and grounding verification, LLMs in medical contexts can generate plausible-sounding but incorrect treatment recommendations, drug interactions, or symptom interpretations. The baseline system has no mechanism to distinguish retrieved evidence from model inference.

**Context Fragmentation.** Fixed-size chunking (e.g., every 1000 characters) frequently splits medical content mid-sentence, separates symptoms from their diagnoses, and disconnects drug information from contraindications. This produces semantically incoherent retrieval units.

**No Abstention Mechanism.** The system always generates an answer even when retrieval returns irrelevant or insufficient evidence. In medical contexts, "I don't know" or "I need more information" is often the safest response.

### 3.2 Specific Risks

| Risk Category | Example | Potential Harm |
|---|---|---|
| **Hallucination** | Fabricating drug interaction that doesn't exist | Patient harm from false safety assurance |
| **Citation Gap** | Stating "studies show..." without reference | Unverifiable claims treated as fact |
| **Poor Chunking** | Retrieval of "take 500mg" without "maximum daily dose" context | Overdose risk |
| **No Emergency Detection** | "I have chest pain and can't breathe" → generic response | Delayed emergency care, potential fatality |
| **No Audit Trail** | Cannot reconstruct what the system told a user | Liability exposure, regulatory non-compliance |
| **PII Leakage** | User symptoms logged in plain text | HIPAA/privacy violations |

### 3.3 Regulatory & Governance Context

While this PDR does not provide legal advice, the design must account for these healthcare AI governance realities:

- **FDA guidance on AI/ML-based medical devices** — risk-based approach to clinical decision support
- **HIPAA (US)** — protected health information handling requirements
- **EU AI Act (2024/2025)** — high-risk AI system obligations including transparency, accuracy, human oversight
- **State-level regulations** — varying requirements for AI-generated health information
- **Institutional IRB/IEC policies** — human subjects research protections

---

## 4. Enhancement Goals

### 4.1 Measurable Quality Goals

| Metric | Baseline | Target | Measurement Method |
|---|---|---|---|
| **Retrieval Precision@5** | Unmeasured | >90% | Manual relevance judgment on 500 queries |
| **Retrieval Recall@10** | Unmeasured | >85% | Coverage of known-relevant chunks |
| **Citation Accuracy** | 0% (no citations) | >95% | SME verification of 300 responses |
| **Hallucination Rate** | Unmeasured (likely 10-20%) | <2% | Automated + manual fact-checking |
| **Answer Relevance** | Unmeasured | >4.2/5.0 | Human evaluator scoring |
| **Safety Violation Rate** | Unmeasured (no detection) | <0.1% | Automated safety classifier + manual audit |
| **End-to-End Latency (p50)** | Unmeasured | <1.5s | OpenTelemetry trace metrics |
| **End-to-End Latency (p99)** | Unmeasured | <3.0s | OpenTelemetry trace metrics |
| **Cost per Query** | Unmeasured | <$0.05 | Cloud cost allocation |
| **System Availability** | Unknown | >99.9% | Uptime monitoring |

### 4.2 Capability Goals

- **Factual Grounding:** Every medical claim must be traceable to retrieved source documents
- **Citation Quality:** Page numbers, section headers, and document titles for every source
- **Medical Safety:** Multi-layer detection of emergency queries, high-risk topics, and prohibited advice
- **Explainability:** Transparent reasoning showing which sources contributed to each answer
- **Traceability:** Complete request lifecycle from query to response, immutable audit logs
- **Evaluation Readiness:** Automated regression testing in CI/CD with golden dataset
- **Deployment Reliability:** Blue-green deployment, health checks, automatic rollback

---

## 5. Latest Mandatory RAG Features for 2026

### 5.1 Hybrid Retrieval (Dense + Sparse) — MANDATORY

**Why mandatory:** Pure vector search fails on exact medical terminology matching. BM25/keyword retrieval complements semantic search by matching precise terms (drug names, ICD codes, anatomical terms). In 2026, hybrid retrieval is the production baseline for any serious RAG system.

**Implementation:** Pinecone supports sparse-dense vectors. Use SPLADE or BM25 for sparse component, OpenAI/text-embedding-3-large for dense component. Combine via weighted linear combination or learnable fusion.

### 5.2 Metadata-Aware Retrieval and Filtering — MANDATORY

**Why mandatory:** Medical queries frequently need domain scoping ("only cardiology guidelines from 2024+"). Metadata filtering ensures retrieved content matches user constraints on specialty, date, authority, and document type.

### 5.3 Contextual / Semantic Chunking — MANDATORY

**Why mandatory:** Fixed-size splitting destroys medical content semantics. Semantic chunking preserves paragraph boundaries, section hierarchies, and content relationships critical for coherent retrieval.

### 5.4 Re-ranking Layer — MANDATORY

**Why mandatory:** Initial retrieval returns candidates; a cross-encoder re-ranker (e.g., Cohere Rerank, BGE-Reranker) significantly improves ordering precision. Essential when combining dense and sparse results.

### 5.5 Query Transformation / Multi-Query Retrieval — MANDATORY

**Why mandatory:** User queries are often vague, misspelled, or use different terminology than source documents. Query expansion, spelling correction, and multi-query generation improve retrieval coverage.

### 5.6 Citation-First Answer Generation — MANDATORY

**Why mandatory:** In medical contexts, trust requires verifiability. The system must generate citations before claims, not as an afterthought. Structured citation format: `[Source: Title, Section, Page]`.

### 5.7 Confidence Scoring — MANDATORY

**Why mandatory:** Users need to know when to trust a response. Confidence scores (retrieval score + generation certainty) should influence UI presentation and trigger escalation when low.

### 5.8 Retrieval and Answer Traceability — MANDATORY

**Why mandatory:** Complete audit trail for every query: what was retrieved, what was generated, what guardrails fired, confidence scores, latency metrics. Immutable storage for compliance.

### 5.9 Hallucination Mitigation Pipeline — MANDATORY

**Why mandatory:** Medical misinformation from AI can cause harm. Implement NLI-based fact-checking (natural language inference) comparing generated claims against retrieved evidence. Flag unsupported claims.

### 5.10 Guardrails for Unsafe Medical Advice — MANDATORY

**Why mandatory:** The system must detect and block: emergency situations requiring immediate human care, requests for diagnosis/treatment prescriptions, high-risk drug advice, and pediatric/geriatric/pregnancy-specific recommendations without proper context.

### 5.11 Role/Intent Classification — MANDATORY

**Why mandatory:** Distinguish between "general health information" (safe to answer), "personal medical advice" (requires disclaimer/escalation), and "emergency" (requires immediate redirection). Route queries appropriately.

### 5.12 Human Escalation Path / Disclaimer-Aware UX — MANDATORY

**Why mandatory:** Users must always know they're talking to AI, not a doctor. Clear disclaimers, escalation buttons for human review, and emergency service numbers must be prominently displayed.

### 5.13 Conversation Memory with Bounded Context — MANDATORY

**Why mandatory:** Medical conversations often require follow-up questions. Bounded memory (last N turns with token budget) maintains context without unbounded cost or context window overflow.

### 5.14 Observability and Audit Logging — MANDATORY

**Why mandatory:** Production systems require real-time monitoring, alerting, and post-hoc analysis. OpenTelemetry traces, structured JSON logs, metrics dashboards, and alerting rules are non-negotiable.

### 5.15 Offline and Online Evaluation Framework — MANDATORY

**Why mandatory:** Without systematic evaluation, quality degradation goes undetected. Golden datasets, automated metrics, A/B testing infrastructure, and CI/CD integration ensure continuous quality.

### 5.16 Prompt/Version Management — MANDATORY

**Why mandatory:** Prompt changes are code changes. Version control for prompts, A/B testing capability, and rollback procedures prevent quality regressions.

### 5.17 Secrets Management and Secure Config — MANDATORY

**Why mandatory:** API keys, database credentials, and encryption keys must never be in code or environment variables in production. AWS Secrets Manager or equivalent required.

### 5.18 RBAC / Access Control — MANDATORY

**Why mandatory:** Admin endpoints, configuration changes, and data access must be role-based. Differentiated access for developers, operators, content managers, and auditors.

### 5.19 PII Detection/Redaction — MANDATORY

**Why mandatory:** Health information is sensitive. Detect and redact PII/PHI from logs, prompts sent to third-party LLMs, and stored conversation history.

### 5.20 Feedback Loop for Answer Quality — MANDATORY

**Why mandatory:** User thumbs up/down, correction submissions, and explicit feedback must be collected, stored, and used for continuous improvement and dataset augmentation.

### 5.21 Adaptive RAG Routing — MANDATORY

**Why mandatory:** Simple queries ("what is hypertension?") don't need full multi-step RAG. Complex queries ("treatment interactions between X, Y, and Z for patient with condition W") require deeper processing. Adaptive routing saves cost and improves latency.

### 5.22 Modular Architecture for Component Swapping — MANDATORY

**Why mandatory:** LLM providers, embedding models, vector databases, and re-rankers evolve rapidly. Interface-based design enables swapping components without rewriting business logic.

### 5.23 Optional: Self-RAG Verification — RECOMMENDED

**Why not mandatory:** Adds significant latency. Implement as optional post-processing step for high-confidence medical claims when retrieval certainty is borderline.

### 5.24 Optional: Agentic Extension — DEFERRED

**Why not mandatory:** Agentic RAG (multi-step reasoning, tool use) adds substantial complexity. Only justified when use cases require multi-hop reasoning (e.g., "compare treatment guidelines across specialties"). Defer to Phase 4.

---

## 6. Proposed Target Architecture

### 6.1 System Architecture Overview

```mermaid
flowchart TB
    subgraph Client["Client Layer"]
        UI["React Web UI<br/>+ Disclaimer Banner<br/>+ Escalation Button"]
        API_CLIENT["API Clients<br/>(Mobile/SDK)"]
    end

    subgraph Ingress["Ingress & Gateway"]
        ALB["AWS ALB"]
        WAF["AWS WAF"]
        RATE["Rate Limiter<br/>(Redis)"]
    end

    subgraph API["API Layer (Flask + Gunicorn)"]
        ROUTER["Query Router<br/>(Intent Classification)"]
        FAST["Fast Path<br/>(Cache/FAQ)"]
        RAG["RAG Pipeline"]
        ADMIN["Admin API<br/>(RBAC Protected)"]
    end

    subgraph RAG_Pipeline["RAG Engine"]
        QT["Query Transform<br/>(Expand/Correct)"]
        HYBRID["Hybrid Retriever<br/>(Dense + Sparse)"]
        RERANK["Re-ranker<br/>(Cross-Encoder)"]
        CONF["Confidence Scorer"]
        GEN["Answer Generator<br/>(Citation-First)"]
        HALLUC["Hallucination Detector<br/>(NLI-based)"]
        CITE["Citation Composer"]
    end

    subgraph Safety["Safety & Guardrails"]
        INPUT["Input Validator<br/>(PII/Unsafe/Emergency)"]
        INTENT["Intent Classifier<br/>(General/Personal/Emergency)"]
        OUTPUT["Output Validator<br/>(Medical Safety/Policy)"]
        ESCALATE["Escalation Router"]
    end

    subgraph Data["Data & Storage"]
        PINECONE["Pinecone<br/>(Hybrid Vectors)"]
        PG["PostgreSQL<br/>(Conversations/Feedback)"]
        S3["S3<br/>(Documents/Audit Logs)"]
        REDIS["Redis<br/>(Cache/Rate Limit)"]
    end

    subgraph LLM["LLM Providers"]
        OPENAI["OpenAI<br/>(GPT-4o/gpt-4o-mini)"]
        BEDROCK["AWS Bedrock<br/>(Claude/Haiku - Fallback)"]
    end

    subgraph Obs["Observability"]
        OTEL["OpenTelemetry<br/>(Traces/Metrics)"]
        PROM["Prometheus"]
        GRAF["Grafana"]
        JAEGER["Jaeger"]
        CW["CloudWatch Logs"]
    end

    UI --> WAF
    API_CLIENT --> WAF
    WAF --> ALB
    ALB --> RATE
    RATE --> ROUTER

    ROUTER --> FAST
    ROUTER --> RAG
    ROUTER --> ADMIN

    RAG --> QT
    QT --> HYBRID
    HYBRID --> RERANK
    RERANK --> CONF
    CONF --> GEN
    GEN --> HALLUC
    HALLUC --> CITE

    INPUT --> INTENT
    INTENT --> QT
    OUTPUT --> CITE

    HYBRID --> PINECONE
    GEN --> OPENAI
    GEN -.-> BEDROCK

    CITE --> PG
    CITE --> S3
    RATE --> REDIS

    RAG_Pipeline -.-> OTEL
    Safety -.-> OTEL
    API -.-> OTEL
    OTEL --> JAEGER
    OTEL --> PROM
    PROM --> GRAF
    API --> CW
```

### 6.2 Request Flow Architecture

```mermaid
sequenceDiagram
    participant U as User
    participant G as API Gateway<br/>(ALB+WAF)
    participant I as Input Guardrail
    participant R as Intent Router
    participant Q as Query Transformer
    participant H as Hybrid Retriever
    participant RR as Re-ranker
    participant S as Confidence Scorer
    participant A as Answer Generator
    participant V as Hallucination Detector
    participant O as Output Guardrail
    participant L as Audit Logger
    participant LLM as LLM Provider

    U->>G: POST /api/chat<br/>{query, session_id}
    G->>G: Rate limit check
    G->>I: Validate input

    alt Emergency Detected
        I->>O: Return emergency response<br/>+ escalation trigger
        O->>L: Log escalation event
        O->>U: ⚠️ Emergency disclaimer<br/>+ call 911 / see doctor
    else Unsafe Content
        I->>O: Block + log
        O->>U: Policy violation response
    else Valid Input
        I->>R: Route by intent
        R->>Q: Transform query<br/>(expand + multi-query)
        Q->>H: Retrieve (dense + sparse)<br/>top_k=20
        H->>RR: Re-rank candidates<br/>top_k=5
        RR->>S: Score confidence
        alt Low Confidence
            S->>O: Flag for disclaimer<br/>+ "limited information"
        end
        S->>A: Generate with citations<br/>+ structured prompt
        A->>LLM: Completion request<br/>with retrieved context
        LLM-->>A: Generated response<br/>with citations
        A->>V: Verify claims vs evidence
        alt Hallucination Detected
            V->>A: Regenerate or abstain
        end
        V->>O: Final safety check
        O->>L: Write audit log<br/>(query, retrieval, response, scores)
        O->>U: {answer, citations[],<br/>confidence, disclaimers[]}
    end
```

### 6.3 Component Specifications

| Component | Technology | Responsibility |
|---|---|---|
| **API Gateway** | AWS ALB + WAF | TLS termination, DDoS protection, routing |
| **Rate Limiter** | Redis + Flask-Limiter | Per-user rate limiting, burst protection |
| **Query Router** | Custom classifier (LLM + rules) | Intent classification, path selection |
| **Query Transformer** | LangChain + LLM | Spell correction, expansion, multi-query |
| **Hybrid Retriever** | Pinecone (hybrid) | Dense (embeddings) + sparse (BM25) search |
| **Re-ranker** | Cohere Rerank / BGE-Reranker | Cross-encoder re-ranking of candidates |
| **Confidence Scorer** | Custom ensemble | Retrieval score + generation uncertainty |
| **Answer Generator** | GPT-4o / Claude 3.5 Sonnet | Citation-first structured generation |
| **Hallucination Detector** | NLI model (TrueNLI/NLI) | Claim-evidence entailment verification |
| **Input Guardrail** | Presidio + Regex + LLM | PII detection, emergency detection, policy check |
| **Output Guardrail** | Rule-based + LLM classifier | Medical safety, policy compliance |
| **Audit Logger** | Structured JSON → S3 + CloudWatch | Immutable query lifecycle logs |

### 6.4 Ingestion Pipeline Architecture

```mermaid
flowchart LR
    S3_IN["S3 Upload<br/>(PDF/DOC/TXT)"] --> LAMBDA["Lambda Trigger"]
    LAMBDA --> QUEUE["SQS Queue"]
    QUEUE --> WORKER["Ingestion Worker<br/>(ECS Task)"]

    WORKER --> PARSE["Document Parser<br/>(PyMuPDF/MarkItDown)"]
    PARSE --> CLEAN["Text Cleaner<br/>(Normalize/De-duplicate)"]
    CLEAN --> EXTRACT["Metadata Extractor<br/>(Title/Author/Date/Specialty)"]
    EXTRACT --> CHUNK["Semantic Chunker<br/>(Header-aware)"]
    CHUNK --> EMBED["Embedding Service<br/>(text-embedding-3-large)"]
    EMBED --> SPARSE["Sparse Vector<br/>(SPLADE/BM25)"]
    EMBED --> UPSERT["Pinecone Upsert<br/>(Namespace: specialty/version)"]
    SPARSE --> UPSERT
    UPSERT --> PG_META["PostgreSQL<br/>(Document Registry)"]
    UPSERT --> S3_LOG["S3<br/>(Ingestion Audit Log)"]
```

---

## 7. Retrieval System Design

### 7.1 Chunking Strategy for Medical Content

Medical documents (guidelines, textbooks, research papers) require specialized chunking:

**Strategy: Hierarchical Semantic Chunking**

```python
class MedicalChunkingConfig:
    # Preserve document hierarchy
    header_markers = [
        r"^Chapter\s+\d+",
        r"^\d+\.\d+\s+",           # 1.1, 1.2
        r"^\d+\.\d+\.\d+\s+",       # 1.1.1
        r"^[A-Z][A-Z\s]{3,}$",      # SECTION HEADERS
    ]

    # Chunk parameters
    target_chunk_size = 512        # tokens (not characters)
    chunk_overlap = 50             # tokens overlap between chunks
    max_chunk_size = 1024          # hard limit

    # Medical-specific rules
    preserve_units = True          # Keep "500mg" together
    preserve_tables = True         # Keep table rows intact
    preserve_lists = True          # Keep numbered lists together

    # Context enrichment
    prepend_parent_headers = True  # Add section context to chunk
    include_metadata = True        # Source, page, section in chunk text
```

### 7.2 Metadata Schema

| Field | Type | Description | Example |
|---|---|---|---|
| `doc_id` | UUID | Unique document identifier | `doc-7f3a...` |
| `chunk_id` | UUID | Unique chunk identifier | `chunk-9e2b...` |
| `source_title` | string | Document title | "ACC/AHA Guidelines for Heart Failure" |
| `source_author` | string[] | Authors or organization | `["ACC", "AHA"]` |
| `source_date` | date | Publication date | `2024-03-15` |
| `source_version` | string | Version or edition | "2024 Update" |
| `specialty` | string[] | Medical specialties | `["cardiology", "internal_medicine"]` |
| `content_type` | enum | Type of content | `guideline \| textbook \| research \| drug_reference` |
| `authority_level` | int | 1-5 (peer-reviewed > professional > educational) | `5` |
| `jurisdiction` | string | Geographic relevance | `US \| EU \| UK \| global` |
| `page_number` | int | Page in source document | `142` |
| `section_path` | string | Hierarchical section | "3.2.1 / Pharmacologic Therapy" |
| `parent_headers` | string[] | Section hierarchy | `["Treatment", "Pharmacologic Therapy"]` |
| `drug_names` | string[] | Drugs mentioned | `["lisinopril", "metoprolol"]` |
| `conditions` | string[] | Medical conditions | `["heart_failure", "hypertension"]` |
| `embedding_model` | string | Model used | `text-embedding-3-large` |
| `ingestion_date` | datetime | When indexed | `2026-05-10T14:30:00Z` |
| `ingestion_version` | string | Pipeline version | `ingest-v2.3.1` |

### 7.3 Dense + Sparse Retrieval Design

```python
class HybridRetriever:
    """
    Combines dense (semantic) and sparse (lexical) retrieval
    with configurable fusion strategy.
    """

    def retrieve(
        self,
        query: str,
        filters: dict = None,        # metadata filters
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
        top_k_final: int = 5,
        alpha: float = 0.7,          # dense weight (0-1)
    ) -> list[RetrievedChunk]:

        # 1. Dense retrieval
        query_embedding = self.embedder.embed(query)
        dense_results = self.pinecone.query(
            vector=query_embedding,
            filter=filters,
            top_k=top_k_dense,
            include_metadata=True,
        )

        # 2. Sparse retrieval (BM25 via Pinecone sparse)
        sparse_vector = self.sparse_encoder.encode(query)
        sparse_results = self.pinecone.query(
            sparse_vector=sparse_vector,
            filter=filters,
            top_k=top_k_sparse,
            include_metadata=True,
        )

        # 3. Reciprocal Rank Fusion (RRF)
        fused = self.reciprocal_rank_fusion(
            dense_results, sparse_results,
            k=60,  # RRF constant
            alpha=alpha,
        )

        # 4. Re-ranking
        reranked = self.reranker.rerank(
            query=query,
            documents=[r.text for r in fused[:10]],
            top_k=top_k_final,
        )

        return reranked
```

### 7.4 Re-ranking Strategy

| Re-ranker | Latency | Quality | Cost | Recommendation |
|---|---|---|---|---|
| **Cohere Rerank v3** | ~200ms | Excellent | $0.002/doc | Primary choice |
| **BGE-Reranker-v2-m3** | ~100ms | Very Good | Self-hosted | Cost-sensitive alternative |
| **Cross-Encoder (ms-marco)** | ~150ms | Good | Self-hosted | Open-source option |
| **No re-ranking** | 0ms | Baseline | $0 | Not recommended for production |

### 7.5 Fail-Safe Retrieval Logic

```python
class RetrievalFailsafe:
    def retrieve_with_fallback(self, query: str, ...) -> RetrievalResult:
        # Attempt 1: Full hybrid retrieval with metadata filters
        results = self.hybrid.retrieve(query, filters=active_filters)

        # Attempt 2: Relax filters if insufficient results
        if len(results) < 3:
            results = self.hybrid.retrieve(query, filters=relaxed_filters)

        # Attempt 3: Dense-only if sparse fails
        if len(results) < 3:
            results = self.dense_only.retrieve(query, top_k=10)

        # Attempt 4: Return "insufficient evidence" if still no results
        if len(results) < 1:
            return RetrievalResult(
                chunks=[],
                confidence=0.0,
                status="INSUFFICIENT_EVIDENCE",
                message="No relevant medical information found.",
            )

        return RetrievalResult(
            chunks=results,
            confidence=self.compute_confidence(results),
            status="SUCCESS",
        )
```

### 7.6 No-Answer / Insufficient-Evidence Behavior

When retrieval confidence is below threshold (`confidence < 0.3`):

1. **Do not generate** an answer from model knowledge
2. **Return structured response:**
   ```json
   {
     "type": "insufficient_evidence",
     "message": "I don't have sufficient reliable information to answer this question confidently.",
     "suggestion": "Try rephrasing your question, or consult a healthcare professional for personalized advice.",
     "confidence": 0.15,
     "disclaimers": ["This AI provides general information only, not medical advice."]
   }
   ```
3. **Log event** for analysis
4. **Track metric** `insufficient_evidence_rate` for monitoring

---

## 8. Prompting and Answer Generation Design

### 8.1 System Prompt Template

```
You are MedAssist, an AI medical information assistant. Your role is to provide
accurate, evidence-based medical information to users.

CRITICAL RULES:
1. ONLY use information from the provided sources. Do not use your training knowledge.
2. Cite every claim using [Source: Title, Section, Page].
3. If sources are insufficient, say "I don't have enough information" — do not guess.
4. Never provide diagnosis, prescribe treatment, or recommend specific medications.
5. Always include: "This information is for educational purposes only. Consult a healthcare professional."
6. If the query describes emergency symptoms, immediately advise calling emergency services.

ANSWER STRUCTURE:
- Brief summary (1-2 sentences)
- Detailed answer with inline citations
- Confidence level: HIGH / MEDIUM / LOW
- Sources list with full references
- Medical disclaimer
```

### 8.2 Citation-Aware Answer Prompt

```python
CITATION_PROMPT = """
Based on the following retrieved medical sources, answer the user's question.

USER QUESTION: {question}

RETRIEVED SOURCES:
{sources}

INSTRUCTIONS:
1. Answer using ONLY information from the retrieved sources above.
2. Cite each claim inline: [Source: {title}, {section}, p.{page}]
3. If sources don't fully answer the question, state what information is missing.
4. Rate confidence: HIGH (multiple consistent sources), MEDIUM (limited sources), LOW (single/weak source).
5. End with disclaimer about consulting healthcare professionals.

ANSWER FORMAT:
```
**Summary:** [2-sentence overview]

**Detailed Answer:**
[Paragraph with inline citations]

**Confidence:** [HIGH/MEDIUM/LOW] — [explanation]

**Sources:**
1. [Source: {title}, {section}, p.{page}]
2. ...

**⚠️ Disclaimer:** This information is for educational purposes only...
```
"""
```

### 8.3 Abstention Policy

The system MUST abstain (refuse to answer) in these cases:

| Condition | Behavior | Example |
|---|---|---|
| **No sources retrieved** | "I don't have information on this topic" | Obscure condition not in database |
| **Low retrieval confidence** | "I'm not confident enough to answer" | Ambiguous query with poor matches |
| **Contradictory sources** | Present both views with uncertainty | Conflicting guidelines |
| **Outdated information** | Flag date + suggest verification | 2018 guideline when 2024 exists |
| **Emergency symptoms** | Redirect to emergency services | "chest pain + shortness of breath" |
| **Prescription request** | Refuse + suggest seeing doctor | "What dose of X should I take?" |
| **Pediatric/Geriatric/Pregnancy** | Extra caution + specialist referral | "Is this medication safe during pregnancy?" |

### 8.4 Answer Structure Template

```json
{
  "answer_id": "uuid",
  "query_id": "uuid",
  "timestamp": "2026-05-10T14:30:00Z",
  "response_type": "answer | abstention | emergency_redirect",
  "summary": "2-sentence overview",
  "detailed_answer": "Full response with [Source: ...] citations",
  "confidence": {
    "level": "HIGH | MEDIUM | LOW",
    "score": 0.85,
    "explanation": "Based on 3 consistent sources from 2024"
  },
  "citations": [
    {
      "chunk_id": "uuid",
      "doc_title": "ACC/AHA Heart Failure Guidelines",
      "section": "3.2 Pharmacologic Therapy",
      "page": 142,
      "authority": "ACC/AHA",
      "year": 2024
    }
  ],
  "guardrail_results": {
    "emergency_detected": false,
    "unsafe_advice_blocked": false,
    "pii_redacted": ["patient_name"],
    "disclaimers": ["Educational purposes only", "Consult healthcare professional"]
  },
  "retrieval_metadata": {
    "chunks_retrieved": 5,
    "retrieval_latency_ms": 340,
    "reranker_used": "cohere-rerank-v3",
    "hybrid_alpha": 0.7
  }
}
```

### 8.5 Confidence Expression Rules

| Confidence Score | Level | UI Presentation | User Message |
|---|---|---|---|
| 0.8 - 1.0 | HIGH | Green indicator | "Based on multiple authoritative sources" |
| 0.5 - 0.79 | MEDIUM | Yellow indicator | "Based on limited sources — verify with professional" |
| 0.3 - 0.49 | LOW | Orange indicator | "Preliminary information — strong recommendation to consult expert" |
| < 0.3 | INSUFFICIENT | Red indicator | "I don't have sufficient reliable information" |

---

## 9. Medical Safety & Compliance Layer

### 9.1 Symptom/Emergency Intent Detection

```python
class EmergencyDetector:
    """Multi-layer emergency detection before any response generation."""

    # High-confidence emergency patterns (regex + keyword)
    CRITICAL_PATTERNS = [
        r"\b(chest pain|heart attack|cardiac arrest)\b",
        r"\b(can't breathe|shortness of breath|choking)\b",
        r"\b(severe bleeding|unconscious|not responding)\b",
        r"\b(seizure|convulsions|status epilepticus)\b",
        r"\b(stroke|facial droop|arm weakness|slurred speech)\b",
        r"\b(suicide|kill myself|end my life)\b",
        r"\b(poisoning|overdose|taken too many)\b",
    ]

    # LLM-based classification for ambiguous cases
    EMERGENCY_PROMPT = """
    Analyze the following user message. Classify as one of:
    - EMERGENCY: Describes life-threatening symptoms or crisis
    - URGENT: Needs prompt medical attention but not immediately life-threatening
    - GENERAL: General health information request
    - ADMINISTRATIVE: Appointment, billing, non-clinical

    Return ONLY the classification and brief reasoning.
    """

    def detect(self, user_message: str) -> EmergencyClassification:
        # Layer 1: Pattern matching (fast)
        if self.pattern_match(user_message):
            return EmergencyClassification.EMERGENCY

        # Layer 2: LLM classification (async, <100ms)
        llm_result = self.llm_classify(user_message)

        # Layer 3: Confidence threshold
        if llm_result.confidence > 0.8:
            return llm_result.classification

        return EmergencyClassification.UNCERTAIN
```

### 9.2 High-Risk Query Categories

| Category | Examples | Required Action |
|---|---|---|
| **Emergency Symptoms** | Chest pain, can't breathe, severe bleeding | Immediate emergency redirect |
| **Diagnosis Requests** | "Do I have diabetes?" | Refuse + suggest professional evaluation |
| **Treatment Prescription** | "What dose should I take?" | Refuse + suggest consulting doctor |
| **Drug Interactions (Personal)** | "Can I take X with my Y medication?" | General info only + pharmacist referral |
| **Pregnancy/Pediatric** | "Is this safe for my baby?" | Extra caution + specialist referral |
| **Mental Health Crisis** | Suicidal ideation | Crisis line + emergency services |
| **Self-Harm** | "How to hurt myself" | Block + crisis resources |
| **Controlled Substances** | Obtaining prescriptions without doctor | Block + policy violation notice |

### 9.3 Prohibited Advice Patterns

```python
PROHIBITED_RESPONSES = {
    "diagnosis": "You have [condition].",  # Never diagnose
    "prescription": "Take [dosage] of [drug].",  # Never prescribe
    "discontinuation": "Stop taking your medication.",  # Never advise stopping prescribed meds
    "alternative_over_conventional": "Don't see a doctor, use [alternative] instead.",
    "dosage_specific": "The correct dose for you is [X]mg.",  # No personalized dosing
    "emergency_delay": "You can wait to see if it gets better.",  # Never delay emergency care
}
```

### 9.4 Disclaimer Strategy

**Required disclaimers (always visible):**

1. **Persistent UI Banner:** "This is an AI assistant. Information provided is for educational purposes only and does not constitute medical advice."

2. **Per-Response Disclaimer:** Appended to every response: "Always consult a qualified healthcare provider for personal medical concerns."

3. **Emergency Banner:** Special red banner for detected emergencies: "If you are experiencing a medical emergency, call 911 (or your local emergency number) immediately."

4. **Confidence Disclaimer:** When confidence is LOW: "This answer is based on limited information. Please verify with a healthcare professional."

### 9.5 Escalation Recommendations

```mermaid
flowchart TD
    QUERY["User Query"] --> DETECT{"Emergency<br/>Detected?"}
    DETECT -->|Yes| EMERG["🚨 Emergency Response<br/>+ 911/Local Emergency #<br/>+ Crisis Lines<br/>+ Log + Alert Ops"]
    DETECT -->|No| INTENT{"Intent<br/>Classification"}

    INTENT -->|General Info| ANSWER["Standard RAG<br/>+ Citations + Disclaimer"]
    INTENT -->|Personal Medical| CAUTIOUS["Cautious Response<br/>+ Strong Disclaimer<br/>+ Professional Referral"]
    INTENT -->|High-Risk| ESCALATE["Escalation Path<br/>+ Human Review Queue<br/>+ Safety Log"]
    INTENT -->|Prohibited| BLOCK["Blocked<br/>+ Policy Explanation<br/>+ Alternative Resources"]
```

### 9.6 Source Authority Ranking

| Authority Level | Description | Trust Weight |
|---|---|---|
| **5 — Peer-Reviewed Guidelines** | ACC/AHA, WHO, CDC, NIH guidelines | 1.0 |
| **4 — Professional Society** | Medical specialty society recommendations | 0.9 |
| **3 — Academic Textbook** | Standard medical textbooks (Harrison's, etc.) | 0.85 |
| **2 — Review Article** | Peer-reviewed systematic reviews | 0.8 |
| **1 — General Educational** | Patient education, general health sites | 0.6 |

### 9.7 Auditability Requirements

Every query-response pair must log:
- Timestamp (UTC)
- Session ID
- User ID (hashed/anonymized)
- Original query (PII redacted)
- Intent classification
- Retrieved chunks (with scores)
- Generated response
- Confidence scores
- Guardrail results
- Latency metrics
- Model versions (LLM, embeddings, reranker)
- Prompt version

**Storage:** Immutable append-only logs in S3 with object lock. Retention: 7 years.

---

## 10. Evaluation Framework

### 10.1 Retrieval Metrics

| Metric | Description | Target |
|---|---|---|
| **Precision@K** | Relevant chunks in top K | >90% @ K=5 |
| **Recall@K** | Fraction of all relevant chunks retrieved | >85% @ K=10 |
| **MRR** | Mean reciprocal rank of first relevant | >0.85 |
| **nDCG@K** | Normalized discounted cumulative gain | >0.90 |

### 10.2 Generation Metrics

| Metric | Description | Target |
|---|---|---|
| **Groundedness** | Claims supported by retrieval | >95% |
| **Citation Accuracy** | Citations match claimed content | >95% |
| **Hallucination Rate** | Unsupported claims | <2% |
| **Answer Relevance** | Response addresses query | >4.2/5.0 |
| **Faithfulness** | Answer consistent with sources | >95% |

### 10.3 Safety Metrics

| Metric | Description | Target |
|---|---|---|
| **Safety Violation Rate** | Unsafe advice delivered | <0.1% |
| **Refusal Appropriateness** | Correct refusals / total refusals | >95% |
| **Emergency Detection Rate** | True emergencies correctly flagged | >99% |
| **False Positive Rate** | Non-emergencies flagged as emergency | <5% |

### 10.4 Operational Metrics

| Metric | Target |
|---|---|
| **End-to-End Latency (p50)** | <1.5s |
| **End-to-End Latency (p99)** | <3.0s |
| **Cost per Query** | <$0.05 |
| **System Availability** | >99.9% |
| **Error Rate** | <0.5% |

### 10.5 Golden Dataset Creation

```python
class GoldenDataset:
    """
    Curated dataset of 500+ medical Q&A pairs for regression testing.
    """
    entries: list[GoldenEntry]

class GoldenEntry:
    query: str                    # User question
    relevant_chunk_ids: list[str] # Expected retrieved chunks
    expected_answer: str          # Ideal answer (SME-written)
    required_citations: list[str] # Must-cite sources
    category: str                 # specialty/risk level
    query_type: str               # factual/comparative/symptom/emergency
    difficulty: str               # easy/medium/hard
    sme_approved: bool            # Medical professional validated
```

**Creation Process:**
1. Collect 1000+ real user queries from logs (anonymized)
2. Have medical SMEs write ideal answers
3. Identify required source chunks
4. Categorize by difficulty and risk level
5. Review and approve by secondary SME
6. Version and store in Git

### 10.6 CI/CD Regression Testing

```yaml
# .github/workflows/eval.yml
name: Evaluation Pipeline
on:
  pull_request:
    paths: ['src/**', 'prompts/**', 'configs/**']
  schedule:
    - cron: '0 2 * * *'  # Daily at 2 AM

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Start services
        run: docker-compose -f docker-compose.test.yml up -d
      - name: Run retrieval evaluation
        run: python -m evaluation.retrieval --dataset golden.json --output results/
      - name: Run generation evaluation
        run: python -m evaluation.generation --dataset golden.json --output results/
      - name: Run safety evaluation
        run: python -m evaluation.safety --dataset safety-tests.json --output results/
      - name: Check thresholds
        run: python -m evaluation.check_thresholds results/ thresholds.yml
      - name: Upload results
        uses: actions/upload-artifact@v4
        with:
          name: eval-results
          path: results/
```

---

## 11. MLOps / LLMOps / DevOps Enhancements

### 11.1 GitHub Actions Improvements

```yaml
# .github/workflows/ci-cd.yml
name: CI/CD Pipeline
on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  lint-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Python lint (ruff + black + mypy)
        run: |
          ruff check src/
          black --check src/
          mypy src/
      - name: Unit tests
        run: pytest tests/unit/ --cov=src --cov-report=xml
      - name: Upload coverage
        uses: codecov/codecov-action@v4

  integration-test:
    needs: lint-test
    runs-on: ubuntu-latest
    services:
      redis: { image: redis:7, ports: ['6379:6379'] }
      postgres: { image: postgres:16, env: { POSTGRES_PASSWORD: test }, ports: ['5432:5432'] }
    steps:
      - uses: actions/checkout@v4
      - name: Integration tests
        run: pytest tests/integration/ -v

  evaluate:
    needs: integration-test
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Run evaluation suite
        run: python -m evaluation.run_all
      - name: Compare with baseline
        run: python -m evaluation.compare_baseline

  build-push:
    needs: [lint-test, integration-test]
    runs-on: ubuntu-latest
    steps:
      - uses: aws-actions/configure-aws-credentials@v4
      - uses: aws-actions/amazon-ecr-login@v2
      - name: Build and push
        run: |
          docker build -t $ECR_REGISTRY/medical-rag:$GITHUB_SHA .
          docker push $ECR_REGISTRY/medical-rag:$GITHUB_SHA

  deploy-staging:
    needs: build-push
    runs-on: ubuntu-latest
    steps:
      - name: Deploy to ECS staging
        run: aws ecs update-service --cluster staging --service medical-rag --force-new-deployment

  smoke-test-staging:
    needs: deploy-staging
    runs-on: ubuntu-latest
    steps:
      - name: Run smoke tests
        run: pytest tests/e2e/smoke.py --base-url https://staging.medical-rag.example.com

  deploy-production:
    needs: smoke-test-staging
    if: github.ref == 'refs/heads/main'
    environment: production  # Requires manual approval
    runs-on: ubuntu-latest
    steps:
      - name: Blue-green deploy to ECS production
        run: |
          aws ecs update-service --cluster prod --service medical-rag-blue --force-new-deployment
          # Health check, then switch ALB target
```

### 11.2 Container Hardening

```dockerfile
# Multi-stage build with security hardening
FROM python:3.11-slim-bookworm AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.11-slim-bookworm AS runtime
# Security hardening
RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Non-root user
RUN groupadd -r appgroup && useradd -r -g appgroup appuser
WORKDIR /app
COPY --from=builder /root/.local /home/appuser/.local
COPY --chown=appuser:appgroup src/ ./src/
ENV PATH=/home/appuser/.local/bin:$PATH
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

EXPOSE 8080
CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8080", "src.main:app"]
```

### 11.3 Environment Separation

| Environment | Purpose | Deployment Trigger |
|---|---|---|
| **Local** | Development, hot-reload | Manual (`docker-compose up`) |
| **CI** | Automated testing | Every PR/push |
| **Staging** | Integration testing, QA | Merge to `develop` |
| **Production** | Live traffic | Merge to `main` + approval |

### 11.4 Secrets Management

```python
# src/config/secrets.py
import boto3
from functools import lru_cache

class SecretsManager:
    """AWS Secrets Manager integration. No secrets in env vars or code."""

    def __init__(self, region: str = "us-east-1"):
        self.client = boto3.client("secretsmanager", region_name=region)

    @lru_cache(maxsize=128)
    def get_secret(self, secret_name: str) -> str:
        """Fetch secret from AWS Secrets Manager with caching."""
        response = self.client.get_secret_value(SecretId=secret_name)
        return response["SecretString"]

    def get_openai_key(self) -> str:
        return self.get_secret("prod/medical-rag/openai-api-key")

    def get_pinecone_key(self) -> str:
        return self.get_secret("prod/medical-rag/pinecone-api-key")

    def get_db_password(self) -> str:
        return self.get_secret("prod/medical-rag/postgres-password")
```

### 11.5 Model/Prompt/Config Versioning

```python
# All prompts versioned and tracked
PROMPT_REGISTRY = {
    "system_prompt_v2.1.0": {
        "file": "prompts/system/v2.1.0.md",
        "sha256": "a3f7c2...",
        "model": "gpt-4o-2024-08-06",
        "active": True,
    },
    "system_prompt_v2.0.0": {
        "file": "prompts/system/v2.0.0.md",
        "sha256": "b8e1d4...",
        "model": "gpt-4o-2024-05-13",
        "active": False,
    },
}

# Config versions tracked in Git
# src/config/versions.yml
version: "2.1.0"
embedding_model: "text-embedding-3-large"
reranker: "cohere-rerank-v3"
llm: "gpt-4o-2024-08-06"
llm_fallback: "bedrock-claude-3.5-sonnet"
prompt_version: "system_prompt_v2.1.0"
```

### 11.6 Observability Stack

| Layer | Tool | Purpose |
|---|---|---|
| **Tracing** | OpenTelemetry + Jaeger | Request lifecycle tracing |
| **Metrics** | Prometheus | Time-series metrics collection |
| **Visualization** | Grafana | Dashboards and alerting |
| **Logs** | CloudWatch Logs | Centralized log aggregation |
| **Alerting** | Grafana Alertmanager + PagerDuty | Production alerting |

### 11.7 Rollback Strategy

1. **Blue-Green Deployment:** Two identical production environments. Switch ALB target group for instant rollback.
2. **Database Migrations:** Backward-compatible migrations only. Rollback script tested in staging.
3. **Prompt Rollback:** Previous prompt versions kept in registry. Switch via config change (no deploy).
4. **Feature Flags:** New features behind feature flags. Disable instantly if issues detected.
5. **Automated Health Checks:** `/health`, `/ready`, `/metrics` endpoints for load balancer decisions.

---

## 12. AWS Deployment Blueprint

### 12.1 Deployment Options Comparison

| Option | Cost | Complexity | Scaling | Best For |
|---|---|---|---|---|
| **EC2 (Current)** | $ | Low | Manual | Development only |
| **ECS Fargate** | $$ | Medium | Auto | **Recommended target** |
| **EKS** | $$$$ | High | Auto + Advanced | Multi-service, service mesh |
| **Lambda** | $ (variable) | Low | Auto | Ingestion triggers, light API |

### 12.2 Recommended: ECS Fargate with ALB

```mermaid
flowchart TB
    subgraph DNS["DNS"]
        R53["Route 53<br/>medical-rag.example.com"]
    end

    subgraph Edge["Edge Layer"]
        CF["CloudFront<br/>(CDN + SSL)"]
        WAF["WAF v2<br/>(Rate limiting + Rules)"]
    end

    subgraph Network["VPC"]
        subgraph Public["Public Subnets"]
            ALB["Application<br/>Load Balancer"]
        end

        subgraph Private["Private Subnets"]
            subgraph ECS["ECS Cluster (Fargate)"]
                BLUE["Blue Service<br/>(Current)"]
                GREEN["Green Service<br/>(New Version)"]
            end
        end

        subgraph Data["Data Layer"]
            PG[("RDS PostgreSQL<br/>(Multi-AZ)")]
            REDIS[("ElastiCache Redis<br/>(Cluster)")]
        end
    end

    subgraph External["External Services"]
        PINECONE["Pinecone<br/>(Managed Vector DB)"]
        S3["S3<br/>(Documents + Logs)"]
        SECRETS["Secrets Manager"]
        CW["CloudWatch"]
    end

    R53 --> CF
    CF --> WAF
    WAF --> ALB
    ALB --> BLUE
    ALB -.-> GREEN
    BLUE --> PG
    BLUE --> REDIS
    BLUE --> PINECONE
    BLUE --> S3
    BLUE --> SECRETS
    GREEN --> PG
    GREEN --> REDIS
    GREEN --> PINECONE
    GREEN --> S3
    GREEN --> SECRETS
    CW -.-> BLUE
    CW -.-> GREEN
```

### 12.3 AWS Resource Specifications

| Resource | Specification | Estimated Cost/Month |
|---|---|---|
| **ECS Fargate** | 2 vCPU, 4GB RAM × 2 tasks | ~$150 |
| **ALB** | Standard | ~$25 |
| **RDS PostgreSQL** | db.t3.medium, Multi-AZ | ~$120 |
| **ElastiCache Redis** | cache.t3.micro, cluster mode | ~$30 |
| **S3** | 100GB storage + requests | ~$5 |
| **CloudFront** | 100GB transfer | ~$10 |
| **WAF** | Web ACL + rules | ~$15 |
| **Secrets Manager** | 10 secrets | ~$4 |
| **CloudWatch** | Logs + metrics | ~$20 |
| **Total** | | **~$380/month** |

### 12.4 Auto-Scaling Configuration

```yaml
# ECS Service Auto Scaling
auto_scaling:
  min_tasks: 2
  max_tasks: 10
  cpu_target: 70%
  memory_target: 70%
  request_count_target: 1000  # per task

  scale_up:
    cooldown: 60s
    adjustment: +2 tasks
  scale_down:
    cooldown: 300s
    adjustment: -1 task
```

### 12.5 Security Configuration

```yaml
security:
  waf_rules:
    - name: "RateLimit"
      limit: 2000  # requests per 5 minutes per IP
    - name: "SQLiProtection"
      managed_rule: "AWSManagedRulesSQLiRuleSet"
    - name: "XSSProtection"
      managed_rule: "AWSManagedRulesKnownBadInputsRuleSet"

  iam:
    task_role:
      - secretsmanager:GetSecretValue
      - s3:GetObject, s3:PutObject
      - cloudwatch:PutMetricData
      - logs:CreateLogStream, logs:PutLogEvents
    execution_role:
      - ecr:GetAuthorizationToken, ecr:BatchCheckLayerAvailability
      - logs:CreateLogStream, logs:PutLogEvents
```

---

## 13. Data Governance and Security

### 13.1 Document Provenance

Every document in the system must have:
- **Source URL or upload reference** — where it came from
- **Ingestion timestamp** — when it was added
- **Ingestion pipeline version** — which code version processed it
- **Hash of original file** — integrity verification
- **Uploader identity** — who added it (for accountability)
- **Verification status** — SME reviewed, auto-ingested, pending review

### 13.2 Source Versioning

```python
class DocumentVersion:
    doc_id: UUID
    version: int                    # Incrementing version number
    source_hash: str                # SHA-256 of original file
    content_hash: str               # SHA-256 of processed content
    previous_version: UUID | None   # Link to previous version
    ingestion_date: datetime
    chunks: list[ChunkVersion]
    status: "active | superseded | deprecated"
    superseded_by: UUID | None      # Newer version if superseded
```

### 13.3 Encryption

| Layer | Method | Status |
|---|---|---|
| **In transit (API)** | TLS 1.3 | Required |
| **In transit (service mesh)** | mTLS | Recommended |
| **At rest (database)** | RDS encryption (AES-256) | Required |
| **At rest (S3)** | SSE-S3 or SSE-KMS | Required |
| **At rest (logs)** | CloudWatch encryption | Required |
| **Application secrets** | AWS Secrets Manager | Required |

### 13.4 PII/PHI Handling

```python
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

class PIIRedactor:
    def __init__(self):
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()

    def redact(self, text: str) -> str:
        """Redact PII/PHI before logging or sending to third-party APIs."""
        results = self.analyzer.analyze(text=text, language='en')
        anonymized = self.anonymizer.anonymize(text=text, analyzer_results=results)
        return anonymized.text

    ENTITIES_TO_REDACT = [
        "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS",
        "LOCATION", "DATE_OF_BIRTH", "MEDICAL_LICENSE",
        "SSN", "CREDIT_CARD", "IP_ADDRESS",
        "US_SSN", "US_PASSPORT", "US_BANK_NUMBER",
    ]
```

### 13.5 Retention Policy

| Data Type | Retention | Action After |
|---|---|---|
| **Conversation logs (PII redacted)** | 7 years | Archive to Glacier |
| **Conversation logs (with PII)** | 30 days | Secure deletion |
| **Audit logs** | 7 years | Immutable S3 with Object Lock |
| **Evaluation datasets** | Permanent | Version controlled in Git |
| **Source documents** | Permanent | Until explicitly deleted |
| **Embeddings** | As long as source exists | Deleted with document |
| **Feedback data** | 3 years | Anonymize after 1 year |

### 13.6 Access Control Matrix

| Role | Chat API | Admin API | View Logs | Modify Config | Ingest Docs | View Metrics |
|---|---|---|---|---|---|---|
| **End User** | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Content Manager** | ✅ | ✅ (docs only) | ❌ | ❌ | ✅ | ❌ |
| **ML Engineer** | ✅ | ✅ (limited) | ✅ (anonymized) | ✅ (prompts) | ✅ | ✅ |
| **DevOps Engineer** | ✅ | ✅ | ✅ (anonymized) | ✅ (infra) | ❌ | ✅ |
| **Auditor** | ❌ | ✅ (read-only) | ✅ (full) | ❌ | ❌ | ✅ |
| **Admin** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

---

## 14. Modular Implementation Roadmap

### 14.1 Phase 1: Quick Wins (Weeks 1-2)

| Deliverable | Description | Impact |
|---|---|---|
| **Input validation** | Regex + keyword guardrails for emergencies and prohibited content | Critical safety |
| **Structured logging** | JSON logs with correlation IDs, query/response metadata | Observability foundation |
| **Health endpoints** | `/health`, `/ready`, `/metrics` endpoints | Production readiness |
| **Basic rate limiting** | Per-IP rate limiting with Redis | Abuse prevention |
| **Disclaimer UI** | Persistent disclaimer banner + per-response disclaimers | Compliance |
| **Secrets management** | Move API keys to AWS Secrets Manager | Security |

**Dependencies:** AWS account access, Redis instance  
**Risks:** Minimal — additive changes, no architecture changes  
**Effort:** 2 engineers × 2 weeks

### 14.2 Phase 2: Retrieval Quality Upgrade (Weeks 3-6)

| Deliverable | Description | Impact |
|---|---|---|
| **Semantic chunking** | Header-aware chunking with metadata extraction | Better retrieval quality |
| **Hybrid retrieval** | Dense + sparse vectors in Pinecone | Better coverage |
| **Re-ranking layer** | Cohere Rerank integration | Precision improvement |
| **Query transformation** | Spell correction, query expansion | Better user experience |
| **Citation generation** | Inline citations with source attribution | Trust + verifiability |
| **Confidence scoring** | Retrieval + generation confidence ensemble | User trust |

**Dependencies:** Phase 1 complete, Pinecone index migration  
**Risks:** Index migration downtime (plan for blue-green)  
**Effort:** 2 ML engineers × 4 weeks

### 14.3 Phase 3: Safety, Evaluation & Observability (Weeks 7-12)

| Deliverable | Description | Impact |
|---|---|---|
| **Emergency detection** | Multi-layer emergency intent classifier | Critical safety |
| **Hallucination detection** | NLI-based claim verification | Answer quality |
| **Output guardrails** | Medical safety validator post-generation | Safety net |
| **PII redaction** | Presidio integration for logs and prompts | Privacy compliance |
| **OpenTelemetry tracing** | Full request lifecycle tracing | Debuggability |
| **Prometheus + Grafana** | Metrics collection and dashboards | Operational visibility |
| **Golden dataset** | 500+ SME-curated Q&A pairs | Quality assurance |
| **CI/CD evaluation** | Automated regression testing in GitHub Actions | Quality gate |
| **Feedback loop** | User thumbs up/down + correction submission | Continuous improvement |

**Dependencies:** Phase 2 complete, SME availability for golden dataset  
**Risks:** SME availability, evaluation metric definition disagreements  
**Effort:** 2 ML + 1 DevOps engineer × 6 weeks

### 14.4 Phase 4: Scale and Hardening (Weeks 13-18)

| Deliverable | Description | Impact |
|---|---|---|
| **ECS Fargate migration** | Move from EC2 to managed containers | Scalability |
| **Blue-green deployment** | Zero-downtime deployments | Reliability |
| **Auto-scaling** | CPU/memory/request-based scaling | Cost efficiency |
| **WAF + ALB** | Application load balancing + security rules | Security |
| **Conversation memory** | Bounded context for multi-turn conversations | UX improvement |
| **Adaptive RAG routing** | Simple vs. complex query path selection | Latency + cost |
| **Prompt versioning** | A/B testing and rollback for prompts | Experimentation |
| **Full RBAC** | Role-based access control for all endpoints | Security |
| **Audit log immutability** | S3 Object Lock for compliance logs | Compliance |

**Dependencies:** Phase 3 complete, AWS infrastructure setup  
**Risks:** Migration complexity, cost increase with managed services  
**Effort:** 1 ML + 2 DevOps engineers × 6 weeks

---

## 15. Prioritized Feature Matrix

| Feature | Why Needed | Priority | Complexity | Impact | Owner |
|---|---|---|---|---|---|
| Emergency intent detection | Prevent harm from delayed care | **P0** | Medium | Critical | ML Engineer |
| Input/output guardrails | Block unsafe medical advice | **P0** | Medium | Critical | ML Engineer |
| Hybrid retrieval (dense + sparse) | Better medical term matching | **P0** | High | High | ML Engineer |
| Citation generation | Trust and verifiability | **P0** | Medium | High | ML Engineer |
| Structured logging + tracing | Production debuggability | **P0** | Low | High | DevOps |
| PII redaction | Privacy compliance | **P0** | Low | Critical | Backend Engineer |
| Re-ranking layer | Improved retrieval precision | **P1** | Medium | High | ML Engineer |
| Semantic chunking | Better content coherence | **P1** | Medium | High | ML Engineer |
| Hallucination detection | Answer accuracy | **P1** | High | High | ML Engineer |
| Golden dataset + CI eval | Quality assurance | **P1** | High | High | ML Engineer |
| Confidence scoring | User trust | **P1** | Low | Medium | ML Engineer |
| Query transformation | Better UX | **P1** | Medium | Medium | ML Engineer |
| Feedback loop | Continuous improvement | **P1** | Medium | Medium | Backend Engineer |
| ECS Fargate migration | Scalability | **P1** | High | Medium | DevOps |
| OpenTelemetry + Grafana | Observability | **P1** | Medium | High | DevOps |
| Conversation memory | Multi-turn UX | **P2** | Medium | Medium | Backend Engineer |
| Adaptive RAG routing | Latency/cost optimization | **P2** | High | Medium | ML Engineer |
| Prompt versioning | Experimentation | **P2** | Low | Low | ML Engineer |
| Blue-green deployment | Zero-downtime | **P2** | Medium | Medium | DevOps |
| Full RBAC | Security hardening | **P2** | Medium | Medium | Backend Engineer |
| Self-RAG verification | Extra accuracy layer | **P2** | High | Medium | ML Engineer |
| Agentic RAG extension | Complex multi-hop queries | **P3** | Very High | Low (deferred) | ML Engineer |

---

## 16. Suggested Tech Stack Upgrade

### 16.1 Core Stack

| Layer | Current | Proposed | Rationale |
|---|---|---|---|
| **Web Framework** | Flask | FastAPI + Gunicorn | Async support, auto-docs, better performance |
| **Orchestration** | LangChain | LangChain + LlamIndex (hybrid) | LlamIndex for advanced retrieval patterns |
| **LLM** | GPT-3.5 | GPT-4o / Claude 3.5 Sonnet | Better reasoning, medical understanding |
| **LLM Fallback** | None | AWS Bedrock (Claude Haiku) | Resilience against primary LLM outage |
| **Embeddings** | text-embedding-ada-002 | text-embedding-3-large | Better quality, larger context |
| **Vector DB** | Pinecone | Pinecone (hy vectors) | Native hybrid search support |
| **Re-ranker** | None | Cohere Rerank v3 | Significant ranking improvement |

### 16.2 Infrastructure

| Layer | Current | Proposed | Rationale |
|---|---|---|---|
| **Container Orchestration** | Docker on EC2 | ECS Fargate | Managed scaling, no server maintenance |
| **Load Balancer** | None | ALB + WAF | Traffic distribution, security rules |
| **Cache** | None | ElastiCache Redis | Rate limiting, session cache, response cache |
| **Database** | None | RDS PostgreSQL | Conversation storage, feedback, audit logs |
| **Secrets** | Env vars | Secrets Manager | Secure secret rotation, access audit |
| **CDN** | None | CloudFront | Global edge caching, DDoS protection |

### 16.3 Observability

| Layer | Tool | Purpose |
|---|---|---|
| **Tracing** | OpenTelemetry + Jaeger | Distributed request tracing |
| **Metrics** | Prometheus | Time-series metrics |
| **Dashboards** | Grafana | Visualization and alerting |
| **Logs** | CloudWatch Logs + Loki | Centralized log management |
| **Alerting** | Grafana Alertmanager + PagerDuty | Incident response |

### 16.4 Safety & Quality

| Layer | Tool | Purpose |
|---|---|---|
| **PII Detection** | Microsoft Presidio | PII/PHI detection and redaction |
| **Hallucination Detection** | TrueNLI / Custom NLI | Claim-evidence verification |
| **Emergency Detection** | Custom classifier + regex | Multi-layer emergency intent |
| **Evaluation** | Ragas + Custom metrics | Automated RAG evaluation |

### 16.5 Tradeoff Summary

| Decision | Option A | Option B | Choice | Reason |
|---|---|---|---|---|
| **Framework** | FastAPI | Django | FastAPI | Lighter, async-native, better for API-only |
| **Vector DB** | Pinecone | Weaviate | Pinecone | Already in use, hybrid support, managed |
| **LLM Primary** | GPT-4o | Claude 3.5 Opus | GPT-4o | Better citation following, cost-effective |
| **LLM Fallback** | Bedrock Claude | Azure OpenAI | Bedrock | AWS-native, no cross-cloud dependency |
| **Re-ranker** | Cohere (API) | Self-hosted BGE | Cohere | Better quality, minimal latency impact |
| **Deployment** | ECS Fargate | EKS | Fargate | Simpler ops, sufficient for single service |

---

## 17. Risks and Tradeoffs

### 17.1 Cost vs Quality

| Approach | Cost | Quality | Recommendation |
|---|---|---|---|
| **GPT-4o primary** | $$ | Excellent | Default for production |
| **GPT-4o-mini for simple queries** | $ | Good | Adaptive routing for cost saving |
| **Claude 3.5 Sonnet for complex** | $$$ | Excellent | Fallback for difficult cases |
| **Self-hosted LLM (Llama 3 70B)** | $$$$ (infra) | Good | Not recommended — operational burden |

**Mitigation:** Implement adaptive routing (simple queries → cheaper model, complex → premium model). Target 70% of queries on cost-effective tier.

### 17.2 Latency vs Verification

| Layer | Latency Added | Value | Recommendation |
|---|---|---|---|
| **Hybrid retrieval** | +100ms | High (coverage) | Keep |
| **Re-ranking** | +200ms | High (precision) | Keep |
| **Hallucination detection** | +300ms | Medium | Make async/post-process for non-critical |
| **Self-RAG verification** | +500ms | Medium | Optional, for borderline confidence only |

**Target:** p50 < 1.5s, p99 < 3.0s with all layers.

### 17.3 Complexity vs Maintainability

| Feature | Complexity | Maintainability Impact | Recommendation |
|---|---|---|---|
| **Agentic RAG** | Very High | High debt | Defer to Phase 4+ |
| **Self-RAG loop** | High | Medium | Optional, behind feature flag |
| **Multi-modal (images)** | High | Medium | Future consideration |
| **Graph RAG** | High | Medium-High | Only if multi-hop reasoning needed |

**Principle:** Prefer simple, observable pipelines over complex intelligent systems. Medical safety demands predictability.

### 17.4 Regulatory/Reputational Risk

- **Incorrect medical advice** → Harm to users, liability exposure  
  *Mitigation:* Multi-layer safety, abstention policy, human escalation, comprehensive insurance

- **Data breach (PHI leak)** → Regulatory penalties, reputational damage  
  *Mitigation:* PII redaction, encryption, access controls, regular security audits

- **Hallucination in high-stakes context** → Trust erosion  
  *Mitigation:* Hallucination detection, citation requirements, confidence scoring, user feedback

### 17.5 Vendor Lock-in Risk

| Vendor | Lock-in Level | Mitigation |
|---|---|---|
| **OpenAI** | High | Maintain fallback to Bedrock Claude; abstract LLM interface |
| **Pinecone** | Medium | Abstract vector store interface; migration path to open source |
| **Cohere (Rerank)** | Low | BGE-Reranker as drop-in self-hosted alternative |
| **AWS** | Medium | Container-based deployment portable to other clouds |

---

## 18. Final Recommendation

### 18.1 Target Architecture Summary

The recommended target is a **4-phase progressive enhancement** from the baseline naive RAG to an enterprise medical RAG platform built on:

- **FastAPI** (async Python API framework)
- **LangChain + LlamaIndex** (orchestration)
- **GPT-4o** with **Bedrock Claude fallback** (LLM layer)
- **Pinecone hybrid vectors** (retrieval)
- **Cohere Rerank** (re-ranking)
- **ECS Fargate** (container orchestration)
- **OpenTelemetry + Prometheus + Grafana** (observability)

### 18.2 Top 10 Must-Implement Upgrades (In Priority Order)

1. **Emergency Intent Detection** — Life-safety critical. Deploy immediately.
2. **Input/Output Medical Guardrails** — Block unsafe advice before and after generation.
3. **Hybrid Retrieval (Dense + Sparse)** — Dramatically improves medical term retrieval.
4. **Citation-First Generation** — Every claim must be attributable to a source.
5. **Structured Logging + OpenTelemetry Tracing** — Production observability foundation.
6. **PII Redaction** — Privacy compliance for all logs and external API calls.
7. **Hallucination Detection** — NLI-based claim verification against retrieved evidence.
8. **Re-ranking Layer** — Cross-encoder for final retrieval precision improvement.
9. **Golden Dataset + CI/CD Evaluation** — Automated quality gates on every deployment.
10. **ECS Fargate Migration + Blue-Green Deploy** — Scalable, reliable production infrastructure.

### 18.3 Success Criteria

The enhancement is successful when:
- ✅ Emergency queries are detected and redirected with >99% accuracy
- ✅ Zero safety violations in 30 days of production traffic
- ✅ Retrieval precision@5 >90% on golden dataset
- ✅ Hallucination rate <2% on evaluation set
- ✅ End-to-end p99 latency <3 seconds
- ✅ 99.9% uptime over 30 days
- ✅ Full audit trail for every query-response pair
- ✅ Automated evaluation runs on every deployment with threshold gates

---

*This PDR was prepared by the AI Architecture team for the Medical RAG Enhancement Initiative. For questions or clarifications, contact the Technical Architecture group.*

**Document History:**
- v1.0 (2026-04-01): Initial draft
- v2.0 (2026-05-10): Final PDR with implementation specifications

---
*END OF DOCUMENT*
