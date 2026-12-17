import os
from dotenv import load_dotenv
from phoenix.otel import register
from openinference.instrumentation.litellm import LiteLLMInstrumentor

load_dotenv()

def init_telemetry(project_name: str = "ai-stack-core"):
    """Registers OpenTelemetry with Arize Phoenix and auto-instruments LiteLLM."""
    endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces")
    tracer_provider = register(
        project_name=project_name,
        endpoint=endpoint,
        auto_instrument=False,
    )
    LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)
    print(f"🔭 Telemetry active -> Project: '{project_name}' | UI: http://localhost:6006")
    return tracer_provider
