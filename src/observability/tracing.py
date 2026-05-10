"""
OpenTelemetry Tracing Configuration
Distributed tracing for full request lifecycle visibility.
"""

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

import structlog

logger = structlog.get_logger()


def init_tracing(settings):
    """Initialize OpenTelemetry tracing."""
    try:
        resource = Resource(attributes={
            SERVICE_NAME: settings.OTEL_SERVICE_NAME,
            SERVICE_VERSION: settings.APP_VERSION,
            "deployment.environment": settings.ENV,
        })

        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)

        # OTLP exporter
        if settings.OTEL_EXPORTER_OTLP_ENDPOINT:
            otlp_exporter = OTLPSpanExporter(
                endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT,
            )
            span_processor = BatchSpanProcessor(otlp_exporter)
            provider.add_span_processor(span_processor)
            logger.info("OTLP tracing initialized", endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT)

        # Console exporter for development
        if settings.ENV == "development":
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
            console_exporter = ConsoleSpanExporter()
            provider.add_span_processor(SimpleSpanProcessor(console_exporter))

        logger.info("Tracing initialized")

    except Exception as e:
        logger.error("Tracing initialization failed", error=str(e))


def instrument_app(app):
    """Instrument FastAPI app with OpenTelemetry."""
    try:
        FastAPIInstrumentor.instrument_app(app)
        logger.info("FastAPI instrumented")
    except Exception as e:
        logger.error("FastAPI instrumentation failed", error=str(e))


def get_tracer(name: str = "medical-rag"):
    """Get tracer instance."""
    return trace.get_tracer(name)
