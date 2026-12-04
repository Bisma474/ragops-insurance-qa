"""Online Query Orchestrator API: embed -> retrieve -> generate with retries & metrics."""

import os
import time
import uuid
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from shared.logging_utils import configure_logging, get_replica_id
from shared.metrics import REQUEST_COUNT, REQUEST_LATENCY, STAGE_LATENCY
from shared.schemas import (
    EmbedRequest,
    EmbedResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)

SERVICE_NAME = "query-api"
REPLICA_ID = get_replica_id()
logger = configure_logging(SERVICE_NAME)

EMBEDDING_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://nginx-gateway:8080/internal/embedding")
RETRIEVAL_URL = os.getenv("RETRIEVAL_SERVICE_URL", "http://nginx-gateway:8080/internal/retrieval")
GENERATION_URL = os.getenv("GENERATION_SERVICE_URL", "http://nginx-gateway:8080/internal/generation")
TIMEOUT_S = float(os.getenv("SERVICE_TIMEOUT_SECONDS", "15"))
MAX_RETRIES = int(os.getenv("SERVICE_MAX_RETRIES", "2"))

app = FastAPI(title="RAGOps Query API", version="0.1.0")


async def _post_with_retry(
    client: httpx.AsyncClient, url: str, payload: dict, request_id: str
) -> httpx.Response:
    """Execute bounded retries for transient downstream failures."""
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = await client.post(
                url,
                json=payload,
                headers={"X-Request-ID": request_id},
                timeout=TIMEOUT_S,
            )
            if resp.status_code < 500:
                return resp
            last_exc = HTTPException(status_code=resp.status_code, detail=resp.text)
        except httpx.RequestError as exc:
            last_exc = exc
        if attempt < MAX_RETRIES:
            continue
    raise HTTPException(
        status_code=503,
        detail=f"Downstream service unavailable: {type(last_exc).__name__}: {last_exc}",
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME, replica_id=REPLICA_ID)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, request: Request) -> QueryResponse:
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t_start = time.perf_counter()
    status_label = "200"

    try:
        async with httpx.AsyncClient() as client:
            # 1. Embed query
            t0 = time.perf_counter()
            emb_resp = await _post_with_retry(
                client,
                f"{EMBEDDING_URL}/embed",
                EmbedRequest(texts=[req.question], is_query=True).model_dump(),
                request_id,
            )
            emb_resp.raise_for_status()
            emb_data = EmbedResponse(**emb_resp.json())
            embed_ms = (time.perf_counter() - t0) * 1000
            STAGE_LATENCY.labels(service=SERVICE_NAME, stage="embedding").observe(embed_ms / 1000)

            # 2. Retrieve from Qdrant
            t1 = time.perf_counter()
            ret_resp = await _post_with_retry(
                client,
                f"{RETRIEVAL_URL}/retrieve",
                RetrieveRequest(
                    query_embedding=emb_data.embeddings[0],
                    top_k=req.top_k,
                    document_type=req.document_type,
                    product_type=req.product_type,
                ).model_dump(),
                request_id,
            )
            ret_resp.raise_for_status()
            ret_data = RetrieveResponse(**ret_resp.json())
            retrieve_ms = (time.perf_counter() - t1) * 1000
            STAGE_LATENCY.labels(service=SERVICE_NAME, stage="retrieval").observe(retrieve_ms / 1000)

            # 3. Generate grounded answer
            t2 = time.perf_counter()
            gen_resp = await _post_with_retry(
                client,
                f"{GENERATION_URL}/generate",
                GenerateRequest(
                    question=req.question,
                    chunks=ret_data.chunks,
                    simulate=req.simulate_llm,
                ).model_dump(),
                request_id,
            )
            gen_resp.raise_for_status()
            gen_data = GenerateResponse(**gen_resp.json())
            gen_ms = (time.perf_counter() - t2) * 1000
            STAGE_LATENCY.labels(service=SERVICE_NAME, stage="generation").observe(gen_ms / 1000)

        total_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "Query processed",
            extra={
                "request_id": request_id,
                "processing_ms": round(total_ms, 2),
                "retrieved_doc_ids": [c.document_id for c in ret_data.chunks],
            },
        )
        return QueryResponse(
            request_id=request_id,
            question=req.question,
            answer=gen_data.answer,
            abstained=gen_data.abstained,
            citations=gen_data.citations,
            retrieved_chunks=ret_data.chunks,
            timings_ms={
                "total": round(total_ms, 2),
                "embedding": round(embed_ms, 2),
                "retrieval": round(retrieve_ms, 2),
                "generation": round(gen_ms, 2),
            },
            replica_ids={
                "query_api": REPLICA_ID,
                "embedding": emb_data.replica_id,
                "retrieval": ret_data.replica_id,
                "generation": gen_data.replica_id,
            },
            tokens={
                "input": gen_data.input_tokens,
                "output": gen_data.output_tokens,
            },
            estimated_cost_usd=gen_data.estimated_cost_usd,
        )
    except HTTPException as exc:
        status_label = str(exc.status_code)
        logger.error("Query failed", extra={"request_id": request_id, "error": str(exc.detail)})
        raise
    except Exception as exc:
        status_label = "500"
        logger.exception("Unhandled query failure", extra={"request_id": request_id, "error": str(exc)})
        raise HTTPException(status_code=500, detail="Internal query processing error") from exc
    finally:
        elapsed = time.perf_counter() - t_start
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/query", status=status_label).inc()
        REQUEST_LATENCY.labels(service=SERVICE_NAME, endpoint="/query").observe(elapsed)
