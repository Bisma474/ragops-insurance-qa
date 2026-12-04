"""Stateless Embedding Service using SentenceTransformers (default: BAAI/bge-small-en-v1.5)."""

import os
import time
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sentence_transformers import SentenceTransformer

from shared.logging_utils import configure_logging, get_replica_id
from shared.metrics import REQUEST_COUNT, REQUEST_LATENCY
from shared.schemas import EmbedRequest, EmbedResponse, HealthResponse

SERVICE_NAME = "embedding"
REPLICA_ID = get_replica_id()
logger = configure_logging(SERVICE_NAME)

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model: SentenceTransformer | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _model
    threads = int(os.getenv("TORCH_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    logger.info(f"Loading embedding model {MODEL_NAME} (torch_threads={threads})")
    _model = SentenceTransformer(MODEL_NAME, device="cpu")
    yield


app = FastAPI(title="RAGOps Embedding Service", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    status = "ok" if _model is not None else "degraded"
    return HealthResponse(
        status=status,
        service=SERVICE_NAME,
        replica_id=REPLICA_ID,
        details={"model": MODEL_NAME},
    )


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest, request: Request) -> EmbedResponse:
    assert _model is not None, "Embedding model not initialized"
    request_id = request.headers.get("X-Request-ID", "unknown")
    t0 = time.perf_counter()

    texts = req.texts
    if req.is_query and "bge-" in MODEL_NAME.lower():
        texts = [f"{BGE_QUERY_PREFIX}{t}" for t in texts]

    vectors = _model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    elapsed_s = time.perf_counter() - t0
    elapsed_ms = round(elapsed_s * 1000, 2)

    REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/embed", status="200").inc()
    REQUEST_LATENCY.labels(service=SERVICE_NAME, endpoint="/embed").observe(elapsed_s)
    logger.info(
        "Generated embeddings",
        extra={"request_id": request_id, "processing_ms": elapsed_ms},
    )

    return EmbedResponse(
        model=MODEL_NAME,
        dimension=EMBEDDING_DIM,
        embeddings=vectors.tolist(),
        replica_id=REPLICA_ID,
        latency_ms=elapsed_ms,
    )
