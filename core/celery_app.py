"""
Celery Application Configuration — Step 2
Queue-based async processing pipeline using Redis as broker + result backend.
"""
import os
from celery import Celery
from kombu import Queue, Exchange

# ---------------------------------------------------------------------------
# Redis connection
# ---------------------------------------------------------------------------
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", REDIS_URL)

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
celery_app = Celery(
    "talent_pipeline",
    broker=REDIS_URL,
    backend=CELERY_RESULT_BACKEND,
    include=["core.tasks"],
)

# ---------------------------------------------------------------------------
# Queue topology
# ---------------------------------------------------------------------------
default_exchange = Exchange("default", type="direct")
priority_exchange = Exchange("priority", type="direct")

celery_app.conf.task_queues = (
    Queue("ingestion",   default_exchange,  routing_key="ingestion"),
    Queue("parsing",     default_exchange,  routing_key="parsing"),
    Queue("enrichment",  default_exchange,  routing_key="enrichment"),
    Queue("analysis",    default_exchange,  routing_key="analysis"),
    Queue("scoring",     default_exchange,  routing_key="scoring"),
    Queue("embedding",   default_exchange,  routing_key="embedding"),
    Queue("priority",    priority_exchange, routing_key="priority"),
)

celery_app.conf.task_default_queue       = "ingestion"
celery_app.conf.task_default_exchange    = "default"
celery_app.conf.task_default_routing_key = "ingestion"

# ---------------------------------------------------------------------------
# Task routing — each phase → dedicated queue
# ---------------------------------------------------------------------------
celery_app.conf.task_routes = {
    "core.tasks.ingest_resume":       {"queue": "ingestion"},
    "core.tasks.parse_resume":        {"queue": "parsing"},
    "core.tasks.enrich_profile":      {"queue": "enrichment"},
    "core.tasks.analyze_skills":      {"queue": "analysis"},
    "core.tasks.score_candidate":     {"queue": "scoring"},
    "core.tasks.generate_embeddings": {"queue": "embedding"},
    "core.tasks.batch_parse_resumes": {"queue": "parsing"},
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
celery_app.conf.update(
    # Serialization
    task_serializer            = "json",
    accept_content             = ["json"],
    result_serializer          = "json",

    # Reliability
    task_acks_late             = True,       # Ack only after task finishes
    task_reject_on_worker_lost = True,       # Re-queue on worker crash
    worker_prefetch_multiplier = 1,          # Fair dispatch

    # Retry defaults
    task_max_retries           = 3,
    task_default_retry_delay   = 5,          # seconds

    # Result TTL
    result_expires             = 86400,      # 24 hours

    # Monitoring
    worker_send_task_events    = True,
    task_send_sent_event       = True,

    # Rate limiting
    task_annotations           = {
        "core.tasks.parse_resume":    {"rate_limit": "30/m"},  # Respect Groq limit
        "core.tasks.enrich_profile":  {"rate_limit": "60/m"},  # GitHub API
    },

    # Timezone
    timezone                   = "UTC",
    enable_utc                 = True,
)
