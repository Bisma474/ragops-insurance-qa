"""Offline Ingestion Service: PDF parsing (PyMuPDF + pdfplumber), SHA-256 deduplication, token-offset chunking, and Qdrant upsert."""

import hashlib
import io
import os
import re
import shutil
import time
import uuid

import fitz  # PyMuPDF
import httpx
import pdfplumber
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from transformers import AutoTokenizer

from shared.logging_utils import configure_logging, get_replica_id
from shared.metrics import INGESTION_CHUNKS, INGESTION_DOCS, QDRANT_VECTORS, REQUEST_COUNT
from shared.schemas import HealthResponse

SERVICE_NAME = "ingestion"
REPLICA_ID = get_replica_id()
logger = configure_logging(SERVICE_NAME)

QDRANT_HOST = os.getenv("QDRANT_HOST", "nginx-gateway")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "insurance_policies_bge_small_v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
EMBEDDING_MAX_SEQ_LEN = int(os.getenv("EMBEDDING_MAX_SEQ_LEN", "512"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
SHARD_NUMBER = int(os.getenv("QDRANT_SHARD_NUMBER", "3"))
REPLICATION_FACTOR = int(os.getenv("QDRANT_REPLICATION_FACTOR", "2"))
EMBEDDING_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://nginx-gateway:8080/internal/embedding")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP_PCT = int(os.getenv("CHUNK_OVERLAP_PCT", "10"))

_tokenizer = None
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30.0)
app = FastAPI(title="RAGOps Ingestion Service", version="0.2.0")

COMMON_HEADERS = {
    "UBL INSURERS",
    "LIMITED",
    "UBL INSURERS LIMITED",
}


def _get_tokenizer():
    """Lazily load the configured embedding tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    return _tokenizer


def _extract_section_metadata(text: str) -> dict[str, str | None]:
    """Detect section headings and clause numbers in a text block."""
    section_title: str | None = None
    clause_number: str | None = None

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines:
        section_match = re.search(r"(SECTION\s+\d+(?:\.\d+)*.*|CLAUSE\s+\d+(?:\.\d+)*.*)", line, re.IGNORECASE)
        if section_match:
            section_title = section_match.group(1).strip()
            number_match = re.search(r"(\d+(?:\.\d+)*)", section_title)
            if number_match:
                clause_number = number_match.group(1)
            break

        clause_match = re.match(r"^(\d+(?:\.\d+)*)\.?\s+([A-Za-z].+)", line)
        if clause_match:
            clause_number = clause_match.group(1)
            section_title = clause_match.group(2).strip()
            break

        if (
            len(line.split()) <= 8
            and line.upper() == line
            and any(char.isalpha() for char in line)
            and line.upper() not in COMMON_HEADERS
        ):
            section_title = line
            break

    return {"section_title": section_title, "clause_number": clause_number}


def ensure_collection() -> None:
    """Create the distributed Qdrant collection with sharding & replication if missing."""
    existing = {c.name for c in qdrant.get_collections().collections}
    if COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            shard_number=SHARD_NUMBER,
            replication_factor=REPLICATION_FACTOR,
        )


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_page_text(page: fitz.Page) -> str:
    """Extract text via PyMuPDF with optional guarded OCR fallback."""
    text = page.get_text("text").strip()
    if text:
        return text

    if not shutil.which("tesseract"):
        logger.warning("Scanned page encountered but tesseract binary is not installed; skipping OCR")
        return ""

    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        logger.warning("Scanned page encountered but pytesseract/Pillow are not installed; skipping OCR")
        return ""

    pix = page.get_pixmap(dpi=300)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return pytesseract.image_to_string(img)


def _extract_page_tables(plumber_page) -> list[str]:
    """Serialize extracted pdfplumber tables into readable Markdown blocks."""
    formatted_tables: list[str] = []
    try:
        raw_tables = plumber_page.extract_tables() or []
    except Exception as exc:
        logger.warning("pdfplumber table extraction failed; continuing with PyMuPDF text", extra={"error": str(exc)})
        return []
    for raw_table in raw_tables:
        cleaned_rows = [
            [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
            for row in raw_table
            if row and any((cell or "").strip() for cell in row)
        ]
        if len(cleaned_rows) < 2:
            continue
        col_count = max(len(r) for r in cleaned_rows)
        padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        header = "| " + " | ".join(padded[0]) + " |"
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
        formatted_tables.append("\n".join([header, separator, *body]))
    return formatted_tables


def _chunk_tokens(
    text: str,
    chunk_size: int = 512,
    overlap_pct: int = 10,
    max_seq_len: int = EMBEDDING_MAX_SEQ_LEN,
) -> list[str]:
    """Token-bounded chunking using offset mapping so original casing and formatting stay intact."""
    if not text or not text.strip():
        return []

    tokenizer = _get_tokenizer()
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = [pair for pair in encoded["offset_mapping"] if pair[1] > pair[0]]
    if not offsets:
        return []

    # Reserve 2 tokens for [CLS] and [SEP] added by SentenceTransformers
    effective_size = max(1, min(chunk_size, max(1, max_seq_len - 2)))
    overlap = max(0, min(effective_size - 1, int(effective_size * overlap_pct / 100)))
    step = max(1, effective_size - overlap)

    chunks: list[str] = []
    for start in range(0, len(offsets), step):
        window = offsets[start : start + effective_size]
        start_char = window[0][0]
        end_char = window[-1][1]
        snippet = text[start_char:end_char].strip()
        if snippet:
            chunks.append(snippet)
        if start + effective_size >= len(offsets):
            break

    return chunks


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        replica_id=REPLICA_ID,
        details={"tokenizer_model": EMBEDDING_MODEL},
    )


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ingest")
async def ingest_pdf(
    file: UploadFile = File(...),
    document_id: str = Form(...),
    document_title: str = Form(...),
    document_type: str = Form("policy_wording"),
    product_type: str = Form("general"),
    source_url: str = Form(""),
) -> dict:
    """Parse, deduplicate by SHA-256, embed via embedding service, and upsert to Qdrant."""
    t0 = time.perf_counter()
    raw_bytes = await file.read()

    if not raw_bytes or not file.filename or not file.filename.lower().endswith(".pdf"):
        INGESTION_DOCS.labels(status="invalid").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="400").inc()
        logger.warning("Invalid document rejected", extra={"document_id": document_id})
        raise HTTPException(status_code=400, detail="Uploaded file must be a non-empty PDF")

    doc_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        ensure_collection()
        dup_hits, _ = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[FieldCondition(key="document_sha256", match=MatchValue(value=doc_sha256))]
            ),
            limit=1,
        )
    except Exception as exc:
        INGESTION_DOCS.labels(status="qdrant_error").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="503").inc()
        logger.error("Qdrant unavailable during ingestion", extra={"document_id": document_id, "error": str(exc)})
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}") from exc

    if dup_hits:
        INGESTION_DOCS.labels(status="duplicate").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="200").inc()
        return {"status": "skipped_duplicate", "document_id": document_id, "sha256": doc_sha256}

    try:
        pdf = fitz.open(stream=raw_bytes, filetype="pdf")
        plumber_pdf = pdfplumber.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        INGESTION_DOCS.labels(status="failed").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="400").inc()
        logger.error("PDF parse failed", extra={"document_id": document_id, "error": str(exc)})
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted PDF: {exc}") from exc

    records: list[dict] = []
    active_section: str | None = None
    active_clause: str | None = None

    try:
        for page_idx in range(len(pdf)):
            raw_page_text = _extract_page_text(pdf[page_idx])
            tables = _extract_page_tables(plumber_pdf.pages[page_idx]) if page_idx < len(plumber_pdf.pages) else []
            combined_parts = [raw_page_text] if raw_page_text else []
            if tables:
                combined_parts.append("[Extracted Tables]\n" + "\n\n".join(tables))
            page_text = _clean_text("\n\n".join(combined_parts))

            for idx, chunk_text in enumerate(
                _chunk_tokens(page_text, CHUNK_SIZE, CHUNK_OVERLAP_PCT, EMBEDDING_MAX_SEQ_LEN)
            ):
                chunk_meta = _extract_section_metadata(chunk_text)
                if chunk_meta["section_title"]:
                    active_section = chunk_meta["section_title"]
                    active_clause = chunk_meta["clause_number"]

                chunk_id = f"{document_id}-p{page_idx + 1}-c{idx + 1}-{doc_sha256[:8]}"
                records.append(
                    {
                        "chunk_id": chunk_id,
                        "text": chunk_text,
                        "document_id": document_id,
                        "document_title": document_title,
                        "document_type": document_type,
                        "product_type": product_type,
                        "page_number": page_idx + 1,
                        "section_title": active_section or f"Page {page_idx + 1}",
                        "clause_number": active_clause,
                        "document_sha256": doc_sha256,
                        "document_version": doc_sha256[:12],
                        "source_url": source_url,
                    }
                )
    finally:
        plumber_pdf.close()
        pdf.close()

    if not records:
        INGESTION_DOCS.labels(status="empty").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="422").inc()
        raise HTTPException(status_code=422, detail="No extractable text found in PDF")

    embeddings: list[list[float]] = []
    batch_size = max(1, EMBEDDING_BATCH_SIZE)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            for i in range(0, len(records), batch_size):
                batch_texts = [r["text"] for r in records[i : i + batch_size]]
                emb_resp = await client.post(
                    f"{EMBEDDING_URL}/embed",
                    json={"texts": batch_texts, "is_query": False},
                )
                emb_resp.raise_for_status()
                embeddings.extend(emb_resp.json()["embeddings"])
    except Exception as exc:
        INGESTION_DOCS.labels(status="embedding_error").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="503").inc()
        logger.error("Embedding service failed", extra={"document_id": document_id, "error": str(exc)})
        raise HTTPException(status_code=503, detail=f"Embedding service failed: {exc}") from exc

    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, rec["chunk_id"])),
            vector=vec,
            payload=rec,
        )
        for rec, vec in zip(records, embeddings)
    ]

    try:
        qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        info = qdrant.get_collection(COLLECTION_NAME)
        QDRANT_VECTORS.labels(collection=COLLECTION_NAME).set(info.points_count or 0)
    except Exception as exc:
        INGESTION_DOCS.labels(status="qdrant_error").inc()
        REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="503").inc()
        logger.error("Qdrant upsert failed", extra={"document_id": document_id, "error": str(exc)})
        raise HTTPException(status_code=503, detail=f"Qdrant upsert failed: {exc}") from exc

    INGESTION_DOCS.labels(status="indexed").inc()
    INGESTION_CHUNKS.labels(document_id=document_id).inc(len(points))
    REQUEST_COUNT.labels(service=SERVICE_NAME, endpoint="/ingest", status="200").inc()

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    logger.info("Document ingested", extra={"document_id": document_id, "processing_ms": elapsed_ms})
    return {
        "status": "indexed",
        "document_id": document_id,
        "sha256": doc_sha256,
        "chunks_indexed": len(points),
        "processing_ms": elapsed_ms,
    }
