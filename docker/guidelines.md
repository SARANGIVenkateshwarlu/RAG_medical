# docker/ - Container Configuration

## Files

| File | Purpose |
|------|---------|
| `Dockerfile` | Multi-stage production build (builder + runtime) |
| `docker-compose.yml` | Full local stack: API, PostgreSQL, Redis, Prometheus, Grafana, Jaeger |
| `entrypoint.sh` | Container startup script (waits for DB/Redis, runs migrations) |
| `healthcheck.sh` | Docker/K8s health check (calls /health endpoint) |

## Usage

```bash
# Build image
make docker-build

# Start everything locally
make docker-up

# View logs
make docker-logs

# Stop everything
make docker-down
```

## Services in docker-compose.yml

| Service | Port | Purpose |
|---------|------|---------|
| api | 8080 | Main FastAPI application |
| postgres | 5432 | Conversations, feedback, audit logs |
| redis | 6379 | Rate limiting, caching |
| prometheus | 9090 | Metrics collection |
| grafana | 3000 | Dashboards (admin/admin) |
| jaeger | 16686 | Distributed tracing |
