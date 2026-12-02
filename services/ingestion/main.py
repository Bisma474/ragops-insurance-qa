"""Offline Ingestion Service: PDF parsing (PyMuPDF), SHA-256 deduplication, chunking, and Qdrant upsert."""

import hashlib
import os
import re
import time
import uuid
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from transformers import AutoTokenizer
import httpx
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from shared.logging_utils import configure_logging, get_replica_id
from shared.metrics import INGESTION_CHUNKS, INGESTION_DOCS, QDRANT_VECTORS, REQUEST_COUNT
from shared.schemas import HealthResponse


def _extract_section_metadata(text):
    section_title = None
    clause_number = None

    lines = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    common_headers = {
        "UBL INSURERS",
        "LIMITED",
        "UBL INSURERS LIMITED",
    }

    for line in lines[:20]:

        # SECTION 1 / CLAUSE 2 headings
        section_match = re.search(
            r"(SECTION\s+\d+.*|CLAUSE\s+\d+.*)",
            line,
            re.IGNORECASE
        )

        if section_match:
            section_title = section_match.group(1).strip()

            number_match = re.search(r"\d+", line)

            if number_match:
                clause_number = number_match.group()

            break


        # Numbered clauses:
        # 4. Coverage
        # 4.1 Exclusions

        clause_match = re.match(
            r"^(\d+(?:\.\d+)*)\.?\s+(.+)",
            line
        )

        if clause_match:
            clause_number = clause_match.group(1)
            section_title = clause_match.group(2).strip()
            break


        # Uppercase headings:
        # LIMITATIONS AS TO USE

        if (
            len(line.split()) <= 8
            and line.upper() == line
            and any(char.isalpha() for char in line)
            and line not in common_headers
        ):
            section_title = line
            break


    return {
        "section_title": section_title,
        "clause_number": clause_number
    }

SERVICE_NAME = "ingestion"
REPLICA_ID = get_replica_id()
logger = configure_logging(SERVICE_NAME)

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant-lb")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "insurance_policies_bge_small_v1")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
SHARD_NUMBER = int(os.getenv("QDRANT_SHARD_NUMBER", "3"))
REPLICATION_FACTOR = int(os.getenv("QDRANT_REPLICATION_FACTOR", "2"))
EMBEDDING_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://nginx-gateway:8080/internal/embedding")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP_PCT = int(os.getenv("CHUNK_OVERLAP_PCT", "10"))

TOKENIZER = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

qdrant = QdrantClient(
    host=QDRANT_HOST,
    port=QDRANT_PORT,
    timeout=30.0
)

app = FastAPI(
    title="RAGOps Ingestion Service",
    version="0.1.0"
)


def ensure_collection() -> None:
    """Create the distributed Qdrant collection with sharding & replication if missing."""
    existing = {c.name for c in qdrant.get_collections().collections}

    if COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE
            ),
            shard_number=SHARD_NUMBER,
            replication_factor=REPLICATION_FACTOR,
        )


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_page_text(page) -> str:
    """
    Extract text using PyMuPDF.
    If page has no text, use Tesseract OCR.
    """

    text = page.get_text("text").strip()

    if text:
        return text

    pix = page.get_pixmap(dpi=300)

    img = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    return pytesseract.image_to_string(img)


def _chunk_tokens(
    text: str,
    chunk_size: int = 512,
    overlap_pct: int = 10
) -> list[str]:
    """Token-based chunking using BGE tokenizer."""

    tokens = TOKENIZER.encode(
        text,
        add_special_tokens=False
    )

    if not tokens:
        return []

    overlap = int(chunk_size * overlap_pct / 100)
    step = chunk_size - overlap

    chunks = []

    for start in range(0, len(tokens), step):

        chunk_tokens = tokens[start:start + chunk_size]

        chunk_text = TOKENIZER.decode(
            chunk_tokens,
            skip_special_tokens=True
        )

        chunks.append(chunk_text)

        if start + chunk_size >= len(tokens):
            break

    return chunks


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        replica_id=REPLICA_ID
    )


@app.get("/metrics")
async def metrics() -> Response:
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.post("/ingest")
async def ingest_pdf(
    file: UploadFile = File(...),
    document_id: str = Form(...),
    document_title: str = Form(...),
    document_type: str = Form("policy_wording"),
    product_type: str = Form("general"),
    source_url: str = Form(""),
) -> dict:
    """
    Parse, deduplicate by SHA-256,
    embed via embedding service,
    and upsert to Qdrant.
    """

    t0 = time.perf_counter()

    raw_bytes = await file.read()

    if (
        not raw_bytes
        or not file.filename
        or not file.filename.lower().endswith(".pdf")
    ):
        INGESTION_DOCS.labels(status="invalid").inc()

        REQUEST_COUNT.labels(
            service=SERVICE_NAME,
            endpoint="/ingest",
            status="400"
        ).inc()

        logger.warning(
            "Invalid document rejected",
            extra={"document_id": document_id}
        )

        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be a non-empty PDF"
        )


    doc_sha256 = hashlib.sha256(raw_bytes).hexdigest()


    try:
        ensure_collection()

        dup_hits, _ = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="document_sha256",
                        match=MatchValue(value=doc_sha256)
                    )
                ]
            ),
            limit=1,
        )

        if dup_hits:

            INGESTION_DOCS.labels(status="duplicate").inc()

            REQUEST_COUNT.labels(
                service=SERVICE_NAME,
                endpoint="/ingest",
                status="200"
            ).inc()

            return {
                "status": "skipped_duplicate",
                "document_id": document_id,
                "sha256": doc_sha256
            }


        pdf = fitz.open(
            stream=raw_bytes,
            filetype="pdf"
        )


    except Exception as exc:

        INGESTION_DOCS.labels(status="failed").inc()

        REQUEST_COUNT.labels(
            service=SERVICE_NAME,
            endpoint="/ingest",
            status="400"
        ).inc()

        logger.error(
            "PDF parse failed",
            extra={
                "document_id": document_id,
                "error": str(exc)
            }
        )

        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted PDF: {exc}"
        ) from exc



    records: list[dict] = []


    for page_idx in range(len(pdf)):

        page_text = _clean_text(
            _extract_page_text(pdf[page_idx])
        )


        metadata = _extract_section_metadata(page_text)


        for idx, chunk_text in enumerate(
            _chunk_tokens(
                page_text,
                CHUNK_SIZE,
                CHUNK_OVERLAP_PCT
            )
        ):

            chunk_id = (
                f"{document_id}-p{page_idx + 1}"
                f"-c{idx + 1}-{doc_sha256[:8]}"
            )


            records.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "document_id": document_id,
                    "document_title": document_title,
                    "document_type": document_type,
                    "product_type": product_type,
                    "page_number": page_idx + 1,

                    "section_title":
                        metadata["section_title"]
                        or f"Page {page_idx + 1}",

                    "clause_number":
                        metadata["clause_number"],

                    "document_sha256": doc_sha256,
                    "document_version": doc_sha256[:12],
                    "source_url": source_url,
                }
            )



    if not records:

        INGESTION_DOCS.labels(status="empty").inc()

        raise HTTPException(
            status_code=422,
            detail="No extractable text found in PDF"
        )



    async with httpx.AsyncClient(timeout=60.0) as client:

        emb_resp = await client.post(
            f"{EMBEDDING_URL}/embed",
            json={
                "texts": [
                    r["text"]
                    for r in records
                ],
                "is_query": False
            },
        )

        emb_resp.raise_for_status()

        embeddings = emb_resp.json()["embeddings"]



    points = [

        PointStruct(
            id=str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    rec["chunk_id"]
                )
            ),
            vector=vec,
            payload=rec
        )

        for rec, vec in zip(records, embeddings)

    ]



    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )


    INGESTION_DOCS.labels(status="indexed").inc()

    INGESTION_CHUNKS.labels(
        document_id=document_id
    ).inc(len(points))


    info = qdrant.get_collection(
        COLLECTION_NAME
    )


    QDRANT_VECTORS.labels(
        collection=COLLECTION_NAME
    ).set(
        info.points_count or 0
    )


    REQUEST_COUNT.labels(
        service=SERVICE_NAME,
        endpoint="/ingest",
        status="200"
    ).inc()



    elapsed_ms = round(
        (time.perf_counter() - t0) * 1000,
        2
    )


    logger.info(
        "Document ingested",
        extra={
            "document_id": document_id,
            "processing_ms": elapsed_ms
        }
    )


    return {
        "status": "indexed",
        "document_id": document_id,
        "sha256": doc_sha256,
        "chunks_indexed": len(points),
        "processing_ms": elapsed_ms,
    }