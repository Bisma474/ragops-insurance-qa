"""Prometheus metrics shared across RAGOps microservices."""

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "rag_http_requests_total",
    "Total HTTP requests processed",
    ["service", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "End-to-end request latency in seconds",
    ["service", "endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds",
    "Per-stage processing latency in seconds",
    ["service", "stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0),
)

LLM_TOKENS = Counter(
    "rag_llm_tokens_total",
    "Total LLM input and output tokens consumed",
    ["model", "direction"],
)

LLM_COST_USD = Counter(
    "rag_llm_estimated_cost_usd_total",
    "Estimated cumulative LLM API cost in USD",
    ["model"],
)

LLM_ERRORS = Counter(
    "rag_llm_errors_total",
    "Total LLM API errors by type",
    ["model", "error_type"],
)

INGESTION_DOCS = Counter(
    "rag_ingestion_documents_total",
    "Total documents processed by ingestion",
    ["status"],
)

INGESTION_CHUNKS = Counter(
    "rag_ingestion_chunks_total",
    "Total chunks indexed by ingestion",
    ["document_id"],
)

QDRANT_VECTORS = Gauge(
    "rag_qdrant_vectors_count",
    "Current vector count in the target Qdrant collection",
    ["collection"],
)
