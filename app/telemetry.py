import os
import json
import re

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def snapshot(value):
    text = json.dumps(value, ensure_ascii=False)
    for name, secret in os.environ.items():
        if secret and (name.startswith("TOKEN_") or name in ("OPENROUTER_API_KEY", "PGPASSWORD")):
            text = text.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)Bearer\s+[^\s\"\\]+", "Bearer [REDACTED]", text)


def configure():
    provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk-agent"}))
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://jaeger:4318/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    return provider
