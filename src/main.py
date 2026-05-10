"""
Enterprise Medical RAG API
Main FastAPI application entry point.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

from api.middleware import (
    LoggingMiddleware,
    RateLimitMiddleware,
    RequestTimingMiddleware,
)
from api.routes import chat_router, admin_router, health_router, ui_router
from config.settings import Settings, get_settings
from observability.tracing import init_tracing
from observability.logging import configure_logging
from observability.metrics import init_metrics
from guardrails.input_validator import InputValidator
from guardrails.output_validator import OutputValidator


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    init_tracing(settings)
    init_metrics()

    # Initialize guardrails
    app.state.input_validator = InputValidator(settings)
    app.state.output_validator = OutputValidator(settings)

    yield

    # Shutdown
    pass


def create_app() -> FastAPI:
    """Application factory."""
    settings = get_settings()

    app = FastAPI(
        title="Enterprise Medical RAG API",
        description="Production-grade medical RAG assistant with safety guardrails, hybrid retrieval, and full observability.",
        version=settings.APP_VERSION,
        docs_url="/docs" if settings.ENV != "production" else None,
        redoc_url="/redoc" if settings.ENV != "production" else None,
        lifespan=lifespan,
    )

    # Middleware (order matters - first added = outermost)
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(RequestTimingMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        max_age=600,
    )

    # Prometheus metrics endpoint
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    # Static files
    app.mount("/static", StaticFiles(directory="src/static"), name="static")

    # Routes
    app.include_router(health_router, tags=["Health"])
    app.include_router(ui_router, tags=["UI"])  # Chat UI at root
    app.include_router(chat_router, prefix="/api/v1", tags=["Chat"])
    app.include_router(admin_router, prefix="/api/v1/admin", tags=["Admin"])

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Global exception handler - never leak internal details."""
        import structlog
        logger = structlog.get_logger()
        logger.error("Unhandled exception", exc_info=exc, path=request.url.path)

        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": getattr(request.state, "request_id", "unknown"),
                "detail": "An unexpected error occurred. Please try again or contact support."
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=settings.PORT,
        workers=settings.WORKERS,
        log_level=settings.LOG_LEVEL.lower(),
    )
