# RAGOps Insurance QA — System Architecture

## 1. Architecture Overview

The RAGOps Insurance QA system uses a microservices-based architecture to answer questions from UBL insurance policy documents.

The application separates document ingestion from online question answering. This allows documents to be processed and indexed independently of user queries.

## 2. System Architecture Diagram

```mermaid
flowchart LR
    User["Client / Locust"] -->|"POST /query"| GW["Nginx Gateway :8080"]

    subgraph Online["Online Query Pipeline"]
        GW --> QAPI["Query API"]
        QAPI --> EMB["Embedding Service"]
        QAPI --> RET["Retrieval Service"]
        QAPI --> GEN["Generation Service"]
        EMB --> RET
        RET --> GEN
        GEN --> QAPI
        QAPI --> GW
    end

    subgraph Offline["Offline Ingestion Pipeline"]
        Admin["Document Upload"] --> GW
        GW --> ING["Ingestion Service"]
        ING --> EMB
        ING --> QDRANT["Qdrant Cluster"]
    end

    RET --> QDRANT

    subgraph Database["Distributed Vector Database"]
        QDRANT --> Q1["Qdrant Node 1"]
        QDRANT --> Q2["Qdrant Node 2"]
        QDRANT --> Q3["Qdrant Node 3"]
    end

    subgraph Monitoring["Observability"]
        PROM["Prometheus"]
        LOKI["Loki"]
        CAD["cAdvisor"]
        GRAF["Grafana"]
        PROM --> GRAF
        LOKI --> GRAF
        CAD --> PROM
    end
```

## 3. Online Query Pipeline

The online pipeline handles user questions through the Nginx Gateway.

1. The client sends a question to `POST /query`.
2. Nginx Gateway routes the request to the Query API.
3. The Query API coordinates the embedding, retrieval, and generation stages.
4. The Embedding Service converts the question into a vector representation using BAAI/bge-small-en-v1.5.
5. The Retrieval Service searches Qdrant for relevant document chunks.
6. The Generation Service uses the retrieved context and the configured Groq-compatible LLM endpoint to generate a grounded answer.
7. The Query API returns the answer, citations, abstention status, and available request telemetry.

## 4. Offline Ingestion Pipeline

The ingestion pipeline processes policy documents independently of online query handling.

1. A PDF is submitted through `POST /ingest`.
2. The Ingestion Service validates the uploaded document.
3. SHA-256 hashing identifies duplicate documents.
4. PyMuPDF extracts document text.
5. pdfplumber supports table extraction.
6. Tesseract OCR provides fallback processing for scanned pages.
7. Extracted content is divided into chunks and enriched with metadata.
8. The Embedding Service generates vector representations.
9. Document vectors and associated metadata are stored in Qdrant.

The Docker Compose configuration mounts the local `data` directory into the ingestion container as read-only.

## 5. Microservices

| Service | Responsibility | Internal Port |
|---|---|---:|
| Query API | Coordinates online RAG requests | 8000 |
| Embedding | Generates text embeddings | 8001 |
| Retrieval | Retrieves relevant document chunks | 8002 |
| Generation | Generates grounded answers | 8003 |
| Ingestion | Processes and indexes PDF documents | 8004 |
| Nginx Gateway | Routes external and internal requests | 8080 |

The application services have health checks and restart policies defined in Docker Compose.

Stateless application services are designed for horizontal scaling, subject to the configured Nginx routing and service discovery behavior.

## 6. Distributed Qdrant Cluster

The Docker Compose configuration defines three Qdrant nodes:

- `qdrant-node-1`
- `qdrant-node-2`
- `qdrant-node-3`

The nodes use persistent Docker volumes and enable Qdrant clustering.

The documented collection configuration uses:

- Three shards.
- Replication factor of two.

The three-node deployment provides the infrastructure for distributed vector storage. Actual cluster health, collection configuration, and replica placement should be verified at runtime.

## 7. Observability and Monitoring

The monitoring stack contains:

| Component | Responsibility |
|---|---|
| Prometheus | Collects application and infrastructure metrics |
| Grafana | Displays monitoring dashboards |
| Loki | Stores centralized application logs |
| Promtail | Collects and forwards container logs |
| cAdvisor | Provides container resource metrics |

Prometheus uses the configured scrape and alert-rule files.

Grafana is configured to use the monitoring data sources and provisioned dashboards.

## 8. Networking and Persistent Storage

All services are connected through the Docker bridge network:

`ragops-net`

Persistent Docker volumes are configured for:

- Hugging Face model cache.
- Qdrant node 1 storage.
- Qdrant node 2 storage.
- Qdrant node 3 storage.
- Prometheus data.
- Loki data.
- Grafana data.

These volumes allow configured service data to persist across container restarts.

## 9. Deployment and Scaling

The application is deployed using:

```bash
docker compose up --build -d
```

Container status can be inspected using:

```bash
docker compose ps
```

Stateless services can be scaled using Docker Compose where supported by their configuration.

Example:

```bash
docker compose up -d --scale embedding=2
```

Scaling behavior and load distribution should be verified through runtime health checks and load tests.

## 10. Architecture Benefits

- Separation of online querying and offline ingestion.
- Independent microservice responsibilities.
- Distributed vector database infrastructure.
- Support for horizontal scaling of stateless services.
- Persistent storage for vector data and monitoring.
- Centralized logging and metrics collection.
- Document citations and abstention support for more grounded answers.
