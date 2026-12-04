# Scalable RAGOps Insurance Policy QA System

Production-oriented Retrieval-Augmented Generation (RAG) system for **UBL Insurers Policy Wordings**, featuring independent offline/online pipelines, distributed Qdrant (3 nodes, 3 shards, replication factor 2), horizontal scaling with Nginx load balancing, Prometheus + Grafana + Loki observability, automated Ragas evaluation, and Locust load testing.

---

## 1. Quick Start

### Prerequisites
- Docker & Docker Compose v2+
- Python 3.11+ (for local evaluation & Locust scripts)
- Groq API key (or any OpenAI-compatible LLM endpoint)

### Setup & Deploy
```bash
cp .env.example .env
# Edit .env and set LLM_API_KEY (and RAGAS_LLM_API_KEY if different)

docker compose up --build -d
```

### Verify Services
- **Gateway Health:** `curl http://localhost:8080/health`
- **Qdrant Cluster Info:** `curl http://localhost:6333/cluster`
- **Grafana:** http://localhost:3000 (default `admin` / check `.env`)
- **Prometheus & Alerts:** http://localhost:9090/alerts

### Horizontal Scaling (Staged Benchmarks)
```bash
# Scale one target stateless service at a time (1 -> 2 -> 4 replicas)
docker compose up -d --scale embedding=4
docker compose up -d --scale retrieval=2
docker compose up -d --scale query-api=2
```

---

## 2. Dataset Setup (Local Only — PDFs Gitignored)
1. Download the **5 baseline UBL Policy Wording PDFs** (Assignment Section 4) from https://ublinsurers.com/media/policy-wordings into `data/raw/`. *(Three optional Claim Procedure PDFs are listed in `data/dataset_manifest.json` with `included_in_baseline: false` pending instructor approval.)*
2. Update SHA-256 hashes in `data/dataset_manifest.json`.
3. Ingest documents into Qdrant without interrupting online queries:
```bash
curl -X POST http://localhost:8080/ingest \
  -F "file=@data/raw/motor_insurance_policy_wording.pdf" \
  -F "document_id=ubl-motor-policy" \
  -F "document_title=Motor Insurance Policy Wording" \
  -F "document_type=policy_wording" \
  -F "product_type=motor"
```

---

## 3. Team Division (2-Person 5-Day Sprint — Compute-Aware Split)

Work is divided so **all heavy CPU/RAM/Docker workloads** run on Bisma's machine, while the teammate handles **dataset curation, lightweight Python service logic, Ragas ground-truth authoring, and reporting** (no heavy local Docker stack required).

| Area | Bisma — Heavy Compute, Infra, Scaling & Benchmarking | Teammate — Dataset, Service Logic, Eval Design & Report |
|------|------------------------------------------------------|---------------------------------------------------------|
| **Primary Branches** | `feat/infra-compose`, `feat/gateway-query-api`, `feat/monitoring-logging`, `feat/load-and-fault-tests`, `feat/embedding-service` | `feat/ingestion-pipeline`, `feat/retrieval-generation`, `feat/ragas-evaluation` |
| **Day 1** | Set up GitHub branches, run 3-node Qdrant cluster (`3 shards, RF=2`), Nginx LB, Prometheus + Loki + Grafana + cAdvisor, and embedding container (`bge-small-en-v1.5`) | Download 5 UBL Policy Wordings PDFs, compute SHA-256 hashes, populate `data/dataset_manifest.json`, and build section-aware PyMuPDF + `pdfplumber` chunker |
| **Day 2** | Wire `query-api` retries/timeouts, verify replica-ID round-robin load balancing, build Grafana dashboards, ingest frozen PDFs into Qdrant | Refine `generation/` Groq prompts, citation resolution, abstention rules, and `ingestion/` invalid/duplicate PDF handling (test locally via unit tests / Groq API) |
| **Day 3** | Configure 3 Prometheus alert rules, verify Loki JSON log filters, run baseline **Locust** sweeps (1/10/25/50/100 users) | Author the **50+ verified Q&As** (`15` simple, `10` complex, `10` cross-doc, `5` exclusions, `5` unanswerable, `5` irrelevant) with exact reference answers & page citations |
| **Day 4** | Execute staged **1, 2, 4 replica** Locust benchmarks (simulated + real LLM), run **7 fault-tolerance tests**, execute heavy **Ragas** experiment sweeps (`bge-small` vs `bge-base`, chunk/overlap/top-k) | Build experiment runner & graph-plotting scripts, analyze Ragas & Locust outputs, and draft Technical Report sections (architecture, trade-offs, bottlenecks, limitations) |
| **Day 5** | Together: verify clean `docker compose up --build -d`, expose Grafana Live URL, finalize Technical Report, and rehearse live demo |

### Git Workflow
- `main` stays deployable at all times.
- Work on feature branches (`feat/ingestion-chunker`, `feat/monitoring-alerts`, etc.) and merge via PRs after verifying `docker compose up --build -d`.

---

## 4. Running Evaluation & Load Tests

### Ragas Evaluation
```bash
pip install -r evaluation/requirements.txt
python evaluation/ragas_eval.py --dataset data/eval/eval_questions.example.json
```

### Locust Load Testing
```bash
pip install -r load-tests/requirements.txt
SIMULATE_LLM=true locust -f load-tests/locustfile.py --host http://localhost:8080 --headless -u 25 -r 5 -t 1m
```

---

## 5. API Documentation (via Nginx Gateway `:8080`)

### `GET /health`
Returns gateway liveness status.
- **Response (`200 OK`):**
```json
{"status": "ok", "service": "nginx-gateway"}
```

### `POST /query`
Runs the online RAG pipeline (`embedding` → `retrieval` → `generation`) and returns a grounded answer with backend-resolved citations, stage timings, replica IDs, and token/cost telemetry.

- **Request Body:**
```json
{
  "question": "What risks are covered under the motor insurance policy?",
  "top_k": 5,
  "document_type": null,
  "product_type": null,
  "simulate_llm": false
}
```
- **Response (`200 OK`):**
```json
{
  "request_id": "f62a199057b59733efb4bbf30598a4f0",
  "question": "What risks are covered under the motor insurance policy?",
  "answer": "The motor policy provides cover for accidental loss or damage...",
  "abstained": false,
  "citations": [
    {
      "chunk_id": "ubl-motor-policy-p3-c1-3b971969",
      "document_id": "ubl-motor-policy",
      "document_title": "Motor Insurance Policy Wording",
      "page_number": 3,
      "section_title": "MOTOR INSURANCE (PRIVATE CAR)"
    }
  ],
  "timings_ms": {"total": 5972.95, "embedding": 109.03, "retrieval": 43.5, "generation": 5725.06},
  "replica_ids": {"query_api": "84775ce9071f", "embedding": "be984ded7d6b", "retrieval": "57304365ccfd", "generation": "e0b0a6f5d673"},
  "tokens": {"input": 3151, "output": 642},
  "estimated_cost_usd": 0.000954
}
```

### `POST /ingest`
Parses an uploaded PDF (PyMuPDF + `pdfplumber` tables + Tesseract OCR fallback), deduplicates by SHA-256, generates embeddings, and upserts chunks into the 3-node Qdrant cluster without interrupting online queries.

- **Form Fields:** `file` (PDF), `document_id`, `document_title`, `document_type` (`policy_wording` | `claim_procedure`), `product_type`, `source_url`
- **Response (`200 OK`):**
```json
{
  "status": "indexed",
  "document_id": "ubl-domestic-travel-policy",
  "sha256": "ae80d89e9b74db65e7a071025f62f9300f9fcad3274ed324b424840af0f52413",
  "chunks_indexed": 25,
  "processing_ms": 9901.61
}
```
- **Duplicate (`200 OK`):** `{"status": "skipped_duplicate", ...}`
- **Invalid PDF (`400 Bad Request`):** `{"detail": "Uploaded file must be a non-empty PDF"}`

### Internal Service Endpoints
- `POST /internal/embedding/embed` (`embedding:8001`)
- `POST /internal/retrieval/retrieve` (`retrieval:8002`)
- `POST /internal/generation/generate` (`generation:8003`)
- `GET /metrics` on all Python services (`8000–8004`) and Qdrant (`6333`) for Prometheus scraping.
