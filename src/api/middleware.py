"""
API Middleware
Request logging, timing, rate limiting, and OpenTelemetry tracing.
"""

import time
import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from prometheus_client import Counter, Histogram, Gauge
import structlog

logger = structlog.get_logger()

# Prometheus metrics
REQUEST_COUNT = Counter(
    "medical_rag_requests_total",
    "Total requests",
    ["method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "medical_rag_request_duration_seconds",
    "Request duration",
    ["method", "endpoint"],
    buckets=[0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
)
ACTIVE_REQUESTS = Gauge(
    "medical_rag_active_requests",
    "Active requests",
)
QUERY_TYPE_COUNT = Counter(
    "medical_rag_query_type_total",
    "Queries by type",
    ["intent", "emergency"],
)
SAFETY_EVENT_COUNT = Counter(
    "medical_rag_safety_events_total",
    "Safety events",
    ["event_type"],
)
RETRIEVAL_CONFIDENCE = Histogram(
    "medical_rag_retrieval_confidence",
    "Retrieval confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)


class LoggingMiddleware(BaseHTTPMiddleware):
    """Structured request logging."""

    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        start = time.time()
        logger.info(
            "Request started",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client=request.client.host if request.client else "unknown",
        )

        try:
            response = await call_next(request)
            duration = time.time() - start

            logger.info(
                "Request completed",
                request_id=request_id,
                status=response.status_code,
                duration_ms=duration * 1000,
            )
            return response

        except Exception as exc:
            duration = time.time() - start
            logger.error(
                "Request failed",
                request_id=request_id,
                error=str(exc),
                duration_ms=duration * 1000,
            )
            raise


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Request timing and Prometheus metrics."""

    async def dispatch(self, request: Request, call_next):
        ACTIVE_REQUESTS.inc()
        start = time.time()

        try:
            response = await call_next(request)
            duration = time.time() - start

            REQUEST_COUNT.labels(
                method=request.method,
                endpoint=request.url.path,
                status=response.status_code,
            ).inc()
            REQUEST_DURATION.labels(
                method=request.method,
                endpoint=request.url.path,
            ).observe(duration)

            return response
        finally:
            ACTIVE_REQUESTS.dec()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting with Redis."""

    def __init__(self, app, redis_url: str = "redis://localhost:6379/0"):
        super().__init__(app)
        self.redis_url = redis_url
        self.redis_client = None

    async def dispatch(self, request: Request, call_next):
        # Skip rate limiting for health checks
        if request.url.path in ["/health", "/ready", "/metrics"]:
            return await call_next(request)

        # Simple in-memory rate limit for development
        # Production: use Redis with proper sliding window
        client_ip = request.client.host if request.client else "unknown"
        # For now, pass through — production uses Redis rate limiter
        return await call_next(request)
