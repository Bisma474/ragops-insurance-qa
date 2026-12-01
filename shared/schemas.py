"""Locked REST contracts shared across query-api, embedding, retrieval, generation, and ingestion."""

from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    replica_id: str
    details: dict[str, str] = Field(default_factory=dict)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    is_query: bool = False


class EmbedResponse(BaseModel):
    model: str
    dimension: int
    embeddings: list[list[float]]
    replica_id: str
    latency_ms: float


class RetrieveRequest(BaseModel):
    query_embedding: list[float]
    top_k: int = Field(default=5, ge=1, le=20)
    document_type: str | None = None
    product_type: str | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    score: float
    text: str
    document_id: str
    document_title: str
    document_type: str
    product_type: str
    page_number: int
    section_title: str
    clause_number: str | None = None
    document_version: str = "v1"
    source_url: str | None = None


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]
    replica_id: str
    latency_ms: float


class GenerateRequest(BaseModel):
    question: str
    chunks: list[RetrievedChunk]
    simulate: bool | None = None


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    page_number: int
    section_title: str


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[Citation]
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    replica_id: str
    latency_ms: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_type: str | None = None
    product_type: str | None = None
    simulate_llm: bool | None = None


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    timings_ms: dict[str, float]
    replica_ids: dict[str, str]
    tokens: dict[str, int]
    estimated_cost_usd: float
