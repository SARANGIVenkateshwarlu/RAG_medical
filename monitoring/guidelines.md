# monitoring/ - Observability Stack

## Components

| Tool | Port | Purpose | Config |
|------|------|---------|--------|
| **Prometheus** | 9090 | Metrics collection | `prometheus/prometheus.yml` |
| **Grafana** | 3000 | Dashboards & alerting | `grafana/dashboards/*.json` |
| **Jaeger** | 16686 | Distributed tracing | Via Docker Compose |

## Key Metrics

| Metric | Alert Threshold | Description |
|--------|----------------|-------------|
| `medical_rag_requests_total` | - | Total API requests |
| `medical_rag_request_duration_seconds` | p99 > 3s | Request latency |
| `medical_rag_active_requests` | - | In-flight requests |
| `medical_rag_query_type_total` | Spike > 10/min | Query type distribution |
| `medical_rag_safety_events_total` | Any event | Safety violations |
| `medical_rag_retrieval_confidence` | < 0.3 rate > 30% | Retrieval quality |

## Alert Rules (6 rules configured)

1. **MedicalRagHighErrorRate** - Error rate > 5% for 2min (Critical)
2. **MedicalRagHighLatency** - p99 latency > 3s for 3min (Warning)
3. **MedicalRagEmergencySpike** - >10 emergency queries/min (Warning)
4. **MedicalRagLowConfidence** - >30% queries with confidence < 0.3 (Warning)
5. **MedicalRagPodCrashLoop** - Any pod restarting (Critical)
6. **MedicalRagSafetyEvent** - Any safety event (Critical)

## Access

```bash
make grafana     # Open Grafana
make prometheus  # Open Prometheus
make jaeger      # Open Jaeger
```
