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
