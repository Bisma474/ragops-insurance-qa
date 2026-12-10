# Scalable RAGOps Insurance Policy QA System

A production-oriented Retrieval-Augmented Generation (RAG) system for answering questions from **UBL Insurers Policy Wordings**.

The system uses independent ingestion and online query pipelines, distributed Qdrant vector storage, horizontal service scaling, LLM-based answer generation, automated Ragas evaluation, Locust load testing, and centralized observability.

### Key Features

- PDF ingestion using PyMuPDF, pdfplumber, and Tesseract OCR fallback.
- SHA-256-based document deduplication.
- Section-aware text chunking and metadata extraction.
- BAAI/bge-small-en-v1.5 embeddings.
- Distributed Qdrant cluster with 3 nodes, 3 shards, and replication factor 2.
- Nginx gateway and load balancing.
- Groq-based LLM integration.
- Grounded answers with document citations and abstention handling.
- Prometheus, Grafana, Loki, Promtail, and cAdvisor monitoring.
- Automated Ragas evaluation.
- Locust-based load testing and fault-tolerance testing.

---

## 1. Project Architecture

The application follows a microservices-based architecture.

### Main Components

| Component | Responsibility |
|---|---|
| Nginx Gateway | Routes incoming API requests and balances traffic |
| Query API | Coordinates the online RAG pipeline |
| Embedding Service | Converts text into vector embeddings |
| Retrieval Service | Retrieves relevant document chunks |
| Generation Service | Generates grounded answers using an LLM |
| Ingestion Service | Processes PDFs and prepares documents for indexing |
| Qdrant | Stores and retrieves vector embeddings |
| Prometheus | Collects service metrics |
| Grafana | Visualizes monitoring dashboards |
| Loki | Centralizes application logs |
| Promtail | Collects and forwards logs |
| cAdvisor | Monitors container resource usage |

The architecture diagram is available at:

`docs/architecture.md`

---

## 2. Quick Start

### Prerequisites

Install the following software:

- Docker Desktop with Docker Compose v2+
- Python 3.11 or later for local evaluation and testing
- Git
- A Groq API key or another supported OpenAI-compatible LLM API key

### Clone the Repository

```bash
git clone https://github.com/Bisma474/ragops-insurance-qa.git
cd ragops-insurance-qa
```

### Configure Environment Variables

Copy the example environment file:

**Windows CMD:**

```cmd
copy .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Open `.env` and configure the required API keys and service settings.

Example:

```env
LLM_API_KEY=your_groq_api_key
RAGAS_LLM_API_KEY=your_ragas_api_key
```

Use the actual variable names defined in `.env.example`. Do not commit API keys or secrets to GitHub.

### Deploy the Application

Build and start the services:

```bash
docker compose up --build -d
```

Check running containers:

```bash
docker compose ps
```

### Verify Services

| Service | URL |
|---|---|
| Nginx Gateway Health | http://localhost:8080/health |
| Qdrant | http://localhost:6333 |
| Qdrant Cluster Information | http://localhost:6333/cluster |
| Grafana | http://localhost:3000 |
| Prometheus Alerts | http://localhost:9090/alerts |

Grafana credentials depend on the configuration in `.env`.

### Stop the Application

```bash
docker compose down
```

To stop the services and remove their associated volumes:

```bash
docker compose down -v
```

**Warning:** The second command removes persisted Docker volumes and may delete indexed vector data.

---

## 3. Dataset Setup and Document Ingestion

### Dataset Source

The project uses five baseline UBL Policy Wording PDF documents.

Source:

https://ublinsurers.com/media/policy-wordings

The PDF files are stored locally in:

```text
data/raw/
```

The raw PDF directory is Gitignored to avoid committing large source documents.

### Dataset Manifest

The dataset metadata and SHA-256 hashes are maintained in:

```text
data/dataset_manifest.json
```

The manifest records document identifiers, source information, snapshot information, and file hashes.

Three optional Claim Procedure PDFs are listed separately with:

`included_in_baseline: false`

These documents remain excluded from the baseline dataset pending instructor approval.

### Download and Prepare Documents

1. Download the five baseline policy wording PDFs.
2. Place them inside `data/raw/`.
3. Verify their filenames against the dataset manifest.
4. Calculate SHA-256 hashes.
5. Update the manifest with the corresponding hashes.

### Ingest Documents into Qdrant

The ingestion API accepts PDF files through the Nginx Gateway.

Example using Windows CMD:

```cmd
curl -X POST http://localhost:8080/ingest ^
  -F "file=@data/raw/motor_insurance_policy_wording.pdf" ^
  -F "document_id=ubl-motor-policy" ^
  -F "document_title=Motor Insurance Policy Wording" ^
  -F "document_type=policy_wording" ^
  -F "product_type=motor"
```

The ingestion pipeline:

1. Validates the uploaded PDF.
2. Calculates its SHA-256 hash.
3. Checks for duplicate documents.
4. Extracts text using PyMuPDF.
5. Extracts supported table content using pdfplumber.
6. Uses Tesseract OCR fallback where necessary.
7. Splits text into metadata-enriched chunks.
8. Generates embeddings.
9. Stores the resulting vectors and metadata in Qdrant.

The ingestion process is designed to operate independently of online query handling.

---

## 4. Running Evaluation and Load Tests

### 4.1 Ragas Evaluation

The project includes a manually prepared evaluation dataset containing 50 questions.

Dataset location:

`data/eval/eval_questions.json`

Question distribution:

| Category | Questions |
|---|---:|
| Simple factual | 15 |
| Complex conditional | 10 |
| Cross-document | 10 |
| Exclusions and limitations | 5 |
| Unanswerable | 5 |
| Irrelevant | 5 |
| **Total** | **50** |

Each question includes:

- Question ID
- Category
- Question text
- Ground-truth answer
- Expected abstention status
- Source document references
- Page numbers and section information

Install evaluation dependencies:

```bash
pip install -r evaluation/requirements.txt
```

Run the evaluation:

```bash
python evaluation/ragas_eval.py --dataset data/eval/eval_questions.json
```

The evaluation runner uses the configured RAG Gateway and LLM settings.

The Gateway must be running and reachable for live evaluation.

### Evaluation Metrics

The evaluation considers:

| Metric | Purpose |
|---|---|
| Answer Relevancy | Measures how relevant the generated answer is to the question |
| Faithfulness | Measures whether the answer is supported by retrieved context |
| Context Precision | Measures the relevance of retrieved context |
| Context Recall | Measures whether relevant information was retrieved |
| Answer Correctness | Measures agreement with the reference answer |
| Latency | Measures response time |
| Abstention Accuracy | Evaluates appropriate refusal when evidence is insufficient |

The baseline results are available in:

`evaluation/results_baseline.csv`

### 4.2 Locust Load Testing

Install the load-testing dependencies:

```bash
pip install -r load-tests/requirements.txt
```

Run a simulated load test:

```bash
SIMULATE_LLM=true locust -f load-tests/locustfile.py --host http://localhost:8080 --headless -u 25 -r 5 -t 1m
```

Example parameters:

- `-u 25`: Number of concurrent simulated users.
- `-r 5`: User spawn rate per second.
- `-t 1m`: Test duration.
- `SIMULATE_LLM=true`: Enables simulated LLM responses where supported by the application.

### Horizontal Scaling

The architecture supports scaling stateless services.

Example staged scaling commands:

```bash
docker compose up -d --scale embedding=2
docker compose up -d --scale embedding=4
```

Other services can be scaled according to their Docker Compose configuration.

Scaling results are available in:

- `load-tests/results/scaling_summary.csv`
- `load-tests/results/scaling_comparison.png`
- `load-tests/results/real_llm_stats.csv`

---

## 5. API Documentation

All public API requests are routed through the Nginx Gateway on port `8080`.

### 5.1 GET /health

Checks the Gateway health.

**Request:**

```bash
curl http://localhost:8080/health
```

**Example Response:**

```json
{
  "status": "ok",
  "service": "nginx-gateway"
}
```

### 5.2 POST /query

Processes a question through the online RAG pipeline.

**Request:**

```bash
curl -X POST http://localhost:8080/query ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What risks are covered under the motor insurance policy?\",\"top_k\":5}"
```

**Example Request Body:**

```json
{
  "question": "What risks are covered under the motor insurance policy?",
  "top_k": 5,
  "document_type": null,
  "product_type": null,
  "simulate_llm": false
}
```

**Example Response:**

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
  "timings_ms": {
    "total": 5972.95,
    "embedding": 109.03,
    "retrieval": 43.5,
    "generation": 5725.06
  },
  "replica_ids": {
    "query_api": "84775ce9071f",
    "embedding": "be984ded7d6b",
    "retrieval": "57304365ccfd",
    "generation": "e0b0a6f5d673"
  },
  "tokens": {
    "input": 3151,
    "output": 642
  },
  "estimated_cost_usd": 0.000954
}
```

The response includes the generated answer, abstention status, document citations, stage timings, replica identifiers, token usage, and estimated LLM cost.

The values above illustrate the response structure; actual values depend on the request and runtime environment.

### 5.3 POST /ingest

Uploads and indexes a PDF policy document.

**Endpoint:**

`POST http://localhost:8080/ingest`

**Supported Form Fields:**

| Field | Description |
|---|---|
| file | PDF document |
| document_id | Unique document identifier |
| document_title | Document title |
| document_type | `policy_wording` or `claim_procedure` |
| product_type | Insurance product category |
| source_url | Original document source |

**Example Successful Response:**

```json
{
  "status": "indexed",
  "document_id": "ubl-domestic-travel-policy",
  "sha256": "ae80d89e9b74db65e7a071025f62f9300f9fcad3274ed324b424840af0f52413",
  "chunks_indexed": 25,
  "processing_ms": 9901.61
}
```

Possible outcomes:

- `200 OK`: Document successfully indexed.
- `200 OK`: Duplicate document skipped.
- `400 Bad Request`: Invalid or empty PDF upload.

### 5.4 Internal Service Endpoints

The following endpoints are intended for internal service communication:

| Endpoint | Service |
|---|---|
| `POST /internal/embedding/embed` | Embedding |
| `POST /internal/retrieval/retrieve` | Retrieval |
| `POST /internal/generation/generate` | Generation |

Prometheus metrics are exposed by the configured Python services and Qdrant for monitoring and scraping.

---

## 6. Scalability and Performance Results

Locust benchmarks were conducted using different service replica configurations.

At 50 concurrent users, the recorded results were:

| Replicas | Throughput (RPS) | Average Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|
| 1 | 16.72 | 1809.10 | 2100 |
| 2 | 20.37 | 1263.40 | 1900 |
| 4 | 21.33 | 1241.41 | 1700 |

Increasing replicas from one to four improved throughput by approximately 27.6%.

Average latency also decreased as the number of replicas increased.

All configurations recorded a zero-percent request error rate in the supplied benchmark results.

At 100 concurrent users, throughput showed limited improvement between two and four replicas. This suggests that scaling stateless services does not necessarily produce proportional performance gains.

Results and visualizations:

- `load-tests/results/scaling_summary.csv`
- `load-tests/results/scaling_comparison.png`

---

## 7. Fault Tolerance and Reliability

The project documents seven fault-tolerance scenarios:

1. Embedding replica failure.
2. Qdrant node failure.
3. LLM API unavailability.
4. Invalid PDF upload.
5. Duplicate document upload.
6. High concurrent load.
7. Missing relevant retrieval context.

These scenarios evaluate service resilience, input validation, duplicate handling, and unsupported-question behavior.

Detailed results are documented in:

`docs/fault_tolerance_results.md`

---

## 8. Ragas Baseline Evaluation Results

The baseline evaluation recorded 38 evaluated responses.

| Metric | Baseline Score |
|---|---:|
| Answer Relevancy | 0.3567 |
| Faithfulness | 0.8476 |
| Context Precision | 0.2476 |
| Context Recall | 0.4394 |
| Answer Correctness | 0.2933 |
| Average Latency | 21,265.12 ms |

### Observations

- Faithfulness achieved a baseline score of 0.8476, indicating relatively strong grounding in the evaluated context.
- Answer relevancy and answer correctness leave room for improvement.
- Context precision suggests that retrieval quality can be improved by reducing less-relevant retrieved chunks.
- Context recall indicates that relevant information may not always be retrieved.
- Average response latency was approximately 21.27 seconds.

These measurements represent the recorded baseline, not the results of all planned configuration experiments.

Baseline CSV:

`evaluation/results_baseline.csv`

Further experiments involving embedding models, chunk sizes, overlap, and top-k retrieval settings should be reported separately when their results are available.

---

## 9. Limitations

The system has several limitations:

- OCR accuracy can affect text extraction from scanned or image-based policy documents.
- Retrieval quality depends on document parsing, chunking, and embedding quality.
- LLM API latency affects end-to-end response time.
- Increasing replicas does not guarantee proportional throughput improvements.
- The real-LLM load-test sample contains only three requests and should be interpreted cautiously.
- Baseline evaluation metrics indicate opportunities to improve retrieval precision, recall, and answer relevance.
- Evaluation results depend on the quality and coverage of the ground-truth dataset.

---

## 10. Future Improvements

Potential improvements include:

- Introduce hybrid BM25 and vector retrieval using Reciprocal Rank Fusion.
- Evaluate alternative embedding models such as BGE-base.
- Experiment with different chunk sizes and overlap settings.
- Optimize top-k retrieval configurations.
- Implement Redis caching for frequently asked questions.
- Improve OCR quality and PDF preprocessing.
- Explore GPU-based and multi-host deployment.
- Improve monitoring, alerting, and resource optimization.
- Expand evaluation datasets and real-world load-testing coverage.

---

## 11. Repository Structure

```text
ragops-insurance-qa/
│
├── data/
│   ├── raw/
│   ├── eval/
│   │   ├── eval_questions.json
│   │   └── eval_questions.example.json
│   └── dataset_manifest.json
│
├── docs/
│   ├── architecture.md
│   ├── technical_report.md
│   └── fault_tolerance_results.md
│
├── evaluation/
│   ├── ragas_eval.py
│   ├── requirements.txt
│   └── results_baseline.csv
│
├── load-tests/
│   ├── locustfile.py
│   ├── plot_results.py
│   └── results/
│
├── services/
│   └── ...
│
├── tests/
│   └── test_ingestion.py
│
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

This is a high-level project structure. Individual service files and configuration files may vary with the repository version.

---

## 12. Git Workflow and Collaboration

The project uses feature branches for independent development.

Typical workflow:

1. Create or switch to a feature branch.
2. Implement and test changes.
3. Commit changes with descriptive messages.
4. Push the feature branch to GitHub.
5. Create a Pull Request targeting `develop`.
6. Review and merge the Pull Request after verification.

Example:

```bash
git switch -c feat/my-feature
git add .
git commit -m "feat: describe implemented feature"
git push -u origin feat/my-feature
```

The `main` branch should remain deployable.

---

## 13. Conclusion

The RAGOps Insurance Policy QA System provides a distributed architecture for retrieving information and generating answers from UBL insurance policy documents.

It combines document ingestion, vector search, LLM-based generation, citation handling, abstention logic, monitoring, automated evaluation, load testing, and fault-tolerance analysis.

The recorded benchmark results demonstrate improved throughput with additional replicas, while baseline evaluation metrics identify opportunities for further retrieval and generation optimization.

The project provides a foundation for scalable and observable document-based question answering in the insurance domain.
