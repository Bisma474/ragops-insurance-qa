"""Stateless Generation Service: OpenAI-compatible client (Groq), abstention, backend citations & retries."""

import asyncio
import json
import os
import time
from fastapi import FastAPI, HTTPException, Request, Response
from openai import APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from shared.logging_utils import configure_logging, get_replica_id
from shared.metrics import LLM_COST_USD, LLM_ERRORS, LLM_TOKENS, REQUEST_COUNT, REQUEST_LATENCY
from shared.schemas import Citation, GenerateRequest, GenerateResponse, HealthResponse, RetrievedChunk

SERVICE_NAME = "generation"
REPLICA_ID = get_replica_id()
logger = configure_logging(SERVICE_NAME)

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
MAX_CONCURRENCY = int(os.getenv("MAX_LLM_CONCURRENCY", "1"))
SIMULATE_LLM_DEFAULT = os.getenv("SIMULATE_LLM", "false").lower() == "true"
ABSTENTION_THRESHOLD = float(os.getenv("ABSTENTION_SCORE_THRESHOLD", "0.35"))

# Estimated blended USD per 1M tokens (override per model in technical report)
COST_PER_1M_INPUT = float(os.getenv("LLM_COST_INPUT_PER_1M", "0.15"))
COST_PER_1M_OUTPUT = float(os.getenv("LLM_COST_OUTPUT_PER_1M", "0.75"))

_semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
_client = AsyncOpenAI(api_key=LLM_API_KEY or "missing-key", base_url=LLM_BASE_URL, timeout=LLM_TIMEOUT_S)

SYSTEM_PROMPT = """You are an insurance policy assistant for UBL Insurers.
Answer ONLY using the provided policy context chunks.
If the context does not contain enough evidence to answer the question, abstain cleanly.
Return valid JSON matching this schema:
{
  "abstained": boolean,
  "answer": string,
  "cited_chunk_ids": [string]
}"""

app = FastAPI(title="RAGOps Generation Service", version="0.1.0")


def _resolve_citations(cited_ids: list[str], chunks: list[RetrievedChunk]) -> list[Citation]:
    """Resolve chunk_ids returned by the LLM against actual retrieved metadata."""
    chunk_map = {c.chunk_id: c for c in chunks}
    citations: list[Citation] = []
    for cid in cited_ids:
        chunk = chunk_map.get(cid)
        if chunk:
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                )
            )
    return citations


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        replica_id=REPLICA_ID,
        details={"model": LLM_MODEL, "simulate_default": str(SIMULATE_LLM_DEFAULT)},
    )


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest, request: Request) -> GenerateResponse:
    request_id = request.headers.get("X-Request-ID", "unknown")
    t0 = time.perf_counter()
    simulate = SIMULATE_LLM_DEFAULT if req.simulate is None else req.simulate

    # Early deterministic abstention when retrieval returns no relevant evidence
    if not req.chunks or max(c.score for c in req.chunks) < ABSTENTION_THRESHOLD:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/generate", status="200").inc()
        return GenerateResponse(
            answer="Insufficient policy evidence found to answer this question reliably.",
            abstained=True,
            citations=[],
            model=LLM_MODEL,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            replica_id=REPLICA_ID,
            latency_ms=elapsed_ms,
        )

    if simulate:
        await asyncio.sleep(0.05)
        top_chunk = req.chunks[0]
        elapsed_s = time.perf_counter() - t0
        elapsed_ms = round(elapsed_s * 1000, 2)
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/generate", status="200").inc()
        REQUEST_LATENCY.labels(service=SERVICE_NAME, endpoint="/generate").observe(elapsed_s)
        return GenerateResponse(
            answer=f"[SIMULATED_LLM] Grounded on {top_chunk.document_title} p.{top_chunk.page_number}.",
            abstained=False,
            citations=_resolve_citations([top_chunk.chunk_id], req.chunks),
            model="simulated-llm",
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            replica_id=REPLICA_ID,
            latency_ms=elapsed_ms,
        )

    context_block = "\n\n".join(
        f"[chunk_id={c.chunk_id} | doc={c.document_title} | page={c.page_number} | section={c.section_title}]\n{c.text}"
        for c in req.chunks
    )
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {req.question}"

    last_error: Exception | None = None
    async with _semaphore:
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                completion = await _client.chat.completions.create(
                    model=LLM_MODEL,
                    temperature=LLM_TEMPERATURE,
                    max_tokens=LLM_MAX_TOKENS,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                raw = completion.choices[0].message.content or "{}"
                parsed = json.loads(raw)
                usage = completion.usage
                in_tok = int(usage.prompt_tokens) if usage else 0
                out_tok = int(usage.completion_tokens) if usage else 0
                cost = (in_tok / 1_000_000) * COST_PER_1M_INPUT + (out_tok / 1_000_000) * COST_PER_1M_OUTPUT

                LLM_TOKENS.labels(model=LLM_MODEL, direction="input").inc(in_tok)
                LLM_TOKENS.labels(model=LLM_MODEL, direction="output").inc(out_tok)
                LLM_COST_USD.labels(model=LLM_MODEL).inc(cost)

                abstained = bool(parsed.get("abstained", False))
                citations = [] if abstained else _resolve_citations(parsed.get("cited_chunk_ids", []), req.chunks)

                elapsed_s = time.perf_counter() - t0
                elapsed_ms = round(elapsed_s * 1000, 2)
                REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/generate", status="200").inc()
                REQUEST_LATENCY.labels(service=SERVICE_NAME, endpoint="/generate").observe(elapsed_s)
                return GenerateResponse(
                    answer=parsed.get("answer", ""),
                    abstained=abstained,
                    citations=citations,
                    model=LLM_MODEL,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    estimated_cost_usd=round(cost, 6),
                    replica_id=REPLICA_ID,
                    latency_ms=elapsed_ms,
                )
            except RateLimitError as exc:
                last_error = exc
                LLM_ERRORS.labels(model=LLM_MODEL, error_type="rate_limit").inc()
                retry_after = float(exc.response.headers.get("retry-after", "2")) if exc.response else 2.0
                if attempt < LLM_MAX_RETRIES:
                    await asyncio.sleep(min(retry_after, 10.0))
                    continue
            except (APITimeoutError, APIStatusError, json.JSONDecodeError) as exc:
                last_error = exc
                LLM_ERRORS.labels(model=LLM_MODEL, error_type=type(exc).__name__).inc()
                if attempt < LLM_MAX_RETRIES:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue

    REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/generate", status="503").inc()
    logger.error("LLM generation failed after retries", extra={"request_id": request_id, "error": str(last_error)})
    raise HTTPException(status_code=503, detail=f"LLM provider unavailable: {last_error}")
