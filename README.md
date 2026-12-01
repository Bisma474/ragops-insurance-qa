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
1. Download the 5 approved UBL Policy Wording PDFs from https://ublinsurers.com/media/policy-wordings into `data/raw/`.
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

## 3. Team Division (2-Person 5-Day Sprint)

| Area | Person A — RAG Pipelines & Evaluation | Person B — Platform, Observability & Benchmarking |
|------|---------------------------------------|---------------------------------------------------|
| **Owned Folders** | `services/ingestion/`, `services/embedding/`, `services/retrieval/`, `services/generation/`, `evaluation/`, `data/` | `services/gateway/`, `services/query-api/`, `monitoring/`, `load-tests/`, `docker-compose.yml`, `docs/` |
| **Day 1** | Download & hash 5 UBL PDFs; finalize PyMuPDF section-aware chunker & Qwen/BGE tokenizer | Push repo, verify 3-node Qdrant cluster (`3 shards, RF=2`), bring up Nginx + Prometheus + Loki + Grafana |
| **Day 2** | Refine prompts, backend citation resolution, abstention threshold, and duplicate/version updates | Wire `query-api` retries/timeouts, verify replica-ID round-robin balancing, build Grafana dashboard panels |
| **Day 3** | Author **50+ verified Q&As** (15 simple, 10 complex, 10 cross-doc, 5 exclusions, 5 unanswerable, 5 irrelevant) | Configure 3 Prometheus alert rules, verify Loki JSON log filters, automate Locust sweep (1/10/25/50/100 users) |
| **Day 4** | Run **≥3 Ragas experiments** (chunk size 256 vs 512, overlap 0/10/20%, top-k 3/5/10, `bge-small` vs `bge-base`) | Run 1/2/4-replica Locust benchmarks (simulated + real LLM), plot graphs, execute & capture all 7 fault tests |
| **Day 5** | Together: `docker compose up --build -d` clean test, Grafana Live URL, Technical Report, Demo rehearsal |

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
