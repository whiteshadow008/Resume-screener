"""
Prometheus Metrics & Monitoring — Step 14
Exposes /metrics endpoint for Grafana/Prometheus scraping.
Tracks: resume processing latency, queue backlog, LLM usage, search latency.
"""
import os
import time
import logging
from functools import wraps

logger = logging.getLogger("monitoring")

# ---------------------------------------------------------------------------
# Try to import prometheus_client; gracefully degrade if not installed
# ---------------------------------------------------------------------------
try:
    from prometheus_client import (
        Counter, Histogram, Gauge, Summary,
        generate_latest, CONTENT_TYPE_LATEST, CollectorRegistry,
        multiprocess, REGISTRY,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning("[Monitoring] prometheus_client not installed. /metrics will return empty.")

if PROMETHEUS_AVAILABLE:
    # ---------------------------------------------------------------------------
    # Metric definitions
    # ---------------------------------------------------------------------------

    # Pipeline throughput
    RESUMES_PROCESSED = Counter(
        "resumes_processed_total",
        "Total number of resumes processed",
        ["status"],   # "success", "failed"
    )

    # Per-phase latency
    PHASE_LATENCY = Histogram(
        "pipeline_phase_duration_seconds",
        "Duration of each pipeline phase",
        ["phase"],
        buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
    )

    # LLM API usage
    LLM_CALLS = Counter(
        "llm_api_calls_total",
        "Total LLM API calls made",
        ["model", "type"],   # type: "single", "batch"
    )
    LLM_TOKENS = Counter(
        "llm_tokens_used_total",
        "Total tokens consumed (estimate)",
        ["model"],
    )

    # Search performance
    SEARCH_LATENCY = Histogram(
        "talent_search_duration_seconds",
        "Latency of talent knowledge base searches",
        ["search_type"],   # "vector", "keyword", "hybrid"
        buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0],
    )

    # Queue depth (Celery)
    QUEUE_DEPTH = Gauge(
        "celery_queue_depth",
        "Number of pending tasks in each queue",
        ["queue"],
    )

    # Active students in DB
    STUDENTS_TOTAL = Gauge(
        "students_total",
        "Total student profiles in the database",
    )

    # GitHub API calls
    GITHUB_API_CALLS = Counter(
        "github_api_calls_total",
        "Total GitHub API calls",
        ["method", "cache_hit"],   # method: "graphql", "rest"; cache_hit: "true", "false"
    )

    # HTTP request latency (for FastAPI)
    HTTP_REQUEST_LATENCY = Histogram(
        "http_request_duration_seconds",
        "HTTP request latency",
        ["method", "endpoint", "status_code"],
        buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    )


# ---------------------------------------------------------------------------
# Decorator helpers
# ---------------------------------------------------------------------------

def track_phase(phase_name: str):
    """Decorator: records phase duration and success/failure."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start
                if PROMETHEUS_AVAILABLE:
                    PHASE_LATENCY.labels(phase=phase_name).observe(duration)
                    RESUMES_PROCESSED.labels(status="success").inc()
                return result
            except Exception as e:
                duration = time.time() - start
                if PROMETHEUS_AVAILABLE:
                    PHASE_LATENCY.labels(phase=phase_name).observe(duration)
                    RESUMES_PROCESSED.labels(status="failed").inc()
                raise
        return wrapper
    return decorator


def track_search(search_type: str = "hybrid"):
    """Decorator: records search latency."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            duration = time.time() - start
            if PROMETHEUS_AVAILABLE:
                SEARCH_LATENCY.labels(search_type=search_type).observe(duration)
            return result
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Queue depth probe (for Celery + Redis)
# ---------------------------------------------------------------------------

def update_queue_depths():
    """Poll Redis for Celery queue lengths. Call periodically."""
    if not PROMETHEUS_AVAILABLE:
        return
    try:
        import redis as redis_lib
        r = redis_lib.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
        queues = ["ingestion", "parsing", "enrichment", "analysis", "scoring", "embedding"]
        for q in queues:
            depth = r.llen(q)
            QUEUE_DEPTH.labels(queue=q).set(depth)
    except Exception as e:
        logger.debug(f"[Monitoring] Queue depth probe failed: {e}")


# ---------------------------------------------------------------------------
# FastAPI middleware for HTTP metrics
# ---------------------------------------------------------------------------

class PrometheusMiddleware:
    """ASGI middleware to track HTTP request latency."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.time()
        method   = scope.get("method", "GET")
        path     = scope.get("path", "/")
        status_code_holder = [200]

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status_code_holder[0] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.time() - start
            if PROMETHEUS_AVAILABLE:
                # Normalise path to avoid cardinality explosion
                path_label = _normalise_path(path)
                HTTP_REQUEST_LATENCY.labels(
                    method=method,
                    endpoint=path_label,
                    status_code=str(status_code_holder[0]),
                ).observe(duration)


def _normalise_path(path: str) -> str:
    """Replace dynamic segments like /students/42 → /students/{id}"""
    import re
    path = re.sub(r"/\d+", "/{id}", path)
    return path


# ---------------------------------------------------------------------------
# Metrics endpoint handler (for FastAPI)
# ---------------------------------------------------------------------------

def get_metrics_response():
    """Returns Prometheus metrics in text format."""
    if not PROMETHEUS_AVAILABLE:
        return "# prometheus_client not installed\n", "text/plain"

    update_queue_depths()
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
