"""Tracing via OpenTelemetry, with Logfire as an optional backend.

PydanticAI emits OTel spans natively (one per agent run, model request, and
tool call); we only have to install a tracer provider and switch
instrumentation on. ``TRACING_ENABLED=true`` exports OTLP to any collector
(Jaeger, Grafana Tempo, Datadog, ...); setting ``LOGFIRE_ENABLED=true`` as
well routes through Logfire instead.

Imports of the OTel SDK and logfire are function-local on purpose: both are
optional dependencies, and a missing one must degrade to a log line, never
an ImportError at module import time.
"""

from __future__ import annotations

from src.convfinqa.config import Settings
from src.convfinqa.observability.logging import get_logger

logger = get_logger(__name__)


def configure_tracing(settings: Settings) -> bool:
    """Install tracing per settings. Returns True when instrumentation is active."""
    if not settings.tracing_enabled:
        return False
    if settings.logfire_enabled:
        return _configure_logfire()
    return _configure_otel(settings)


def _configure_otel(settings: Settings) -> bool:
    """Plain OTel: OTLP/HTTP exporter + PydanticAI's built-in instrumentation."""
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning(
            "tracing_enabled=true but the OTel SDK is not installed; "
            "run: uv add opentelemetry-sdk opentelemetry-exporter-otlp-proto-http"
        )
        return False

    # Endpoint precedence: explicit setting, else the standard
    # OTEL_EXPORTER_OTLP_* environment variables (default localhost:4318).
    exporter = (
        OTLPSpanExporter(endpoint=settings.otel_endpoint)
        if settings.otel_endpoint
        else OTLPSpanExporter()
    )
    provider = TracerProvider(resource=Resource.create({"service.name": "convfinqa"}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    from pydantic_ai import Agent

    Agent.instrument_all()
    logger.info("tracing enabled (OTLP -> %s)", settings.otel_endpoint or "OTEL_* env defaults")
    return True


def _configure_logfire() -> bool:
    """Logfire backend (itself OTel under the hood)."""
    try:
        import logfire
    except ImportError:
        logger.warning("logfire_enabled=true but logfire is not installed; run: uv add logfire")
        return False
    logfire.configure()
    logfire.instrument_pydantic_ai()
    logger.info("tracing enabled (logfire)")
    return True
