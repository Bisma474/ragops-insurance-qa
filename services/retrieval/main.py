"""Stateless Retrieval Service querying the distributed Qdrant cluster."""

import os
import time
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from shared.logging_utils import configure_logging, get_replica_id
from shared.metrics import QDRANT_VECTORS, REQUEST_COUNT, REQUEST_LATENCY
from shared.schemas import HealthResponse, RetrieveRequest, RetrieveResponse, RetrievedChunk

SERVICE_NAME = "retrieval"
REPLICA_ID = get_replica_id()
logger = configure_logging(SERVICE_NAME)

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant-lb")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "insurance_policies_bge_small_v1")

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10.0)
app = FastAPI(title="RAGOps Retrieval Service", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    try:
        collections = client.get_collections()
        names = [c.name for c in collections.collections]
        if COLLECTION_NAME in names:
            info = client.get_collection(COLLECTION_NAME)
            QDRANT_VECTORS.labels(collection=COLLECTION_NAME).set(info.points_count or 0)
        return HealthResponse(status="ok", service=SERVICE_NAME, replica_id=REPLICA_ID)
    except Exception as exc:
        logger.warning("Qdrant healthcheck failed", extra={"error": str(exc)})
        return HealthResponse(status="degraded", service=SERVICE_NAME, replica_id=REPLICA_ID)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest, request: Request) -> RetrieveResponse:
    request_id = request.headers.get("X-Request-ID", "unknown")
    t0 = time.perf_counter()

    must_conditions = []
    if req.document_type:
        must_conditions.append(
            FieldCondition(key="document_type", match=MatchValue(value=req.document_type))
        )
    if req.product_type:
        must_conditions.append(
            FieldCondition(key="product_type", match=MatchValue(value=req.product_type))
        )
    query_filter = Filter(must=must_conditions) if must_conditions else None

    try:
        hits = client.query_points(
            collection_name=COLLECTION_NAME,
            query=req.query_embedding,
            query_filter=query_filter,
            limit=req.top_k,
            with_payload=True,
        ).points
    except Exception as exc:
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/retrieve", status="503").inc()
        logger.error("Qdrant query failed", extra={"request_id": request_id, "error": str(exc)})
        raise HTTPException(status_code=503, detail=f"Qdrant retrieval failed: {exc}") from exc

    chunks = [
        RetrievedChunk(
            chunk_id=str(hit.payload.get("chunk_id", hit.id)),
            score=float(hit.score),
            text=hit.payload.get("text", ""),
            document_id=hit.payload.get("document_id", "unknown"),
            document_title=hit.payload.get("document_title", "unknown"),
            document_type=hit.payload.get("document_type", "policy_wording"),
            product_type=hit.payload.get("product_type", "unknown"),
            page_number=int(hit.payload.get("page_number", 0)),
            section_title=hit.payload.get("section_title", "General"),
            clause_number=hit.payload.get("clause_number"),
            document_version=hit.payload.get("document_version", "v1"),
            source_url=hit.payload.get("source_url"),
        )
        for hit in hits
        if hit.payload
    ]

    elapsed_s = time.perf_counter() - t0
    elapsed_ms = round(elapsed_s * 1000, 2)
    REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/retrieve", status="200").inc()
    REQUEST_LATENCY.labels(service=SERVICE_NAME, endpoint="/retrieve").observe(elapsed_s)
    logger.info(
        "Retrieved context chunks",
        extra={
            "request_id": request_id,
            "processing_ms": elapsed_ms,
            "retrieved_doc_ids": [c.document_id for c in chunks],
        },
    )
    return RetrieveResponse(chunks=chunks, replica_id=REPLICA_ID, latency_ms=elapsed_ms)
