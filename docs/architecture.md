# System Architecture

```mermaid
flowchart LR
    User["Client / Locust Load Generator"] -->|POST /query| GW["Nginx Gateway (:8080)"]
    Admin["Offline Trigger"] -->|POST /ingest| GW

    subgraph Online["Online Query Pipeline"]
        GW --> QAPI["query-api (1..N replicas)"]
        QAPI -->|/internal/embedding| GW
        GW --> EMB["embedding (1..N replicas)\nBAAI/bge-small-en-v1.5"]
        QAPI -->|/internal/retrieval| GW
        GW --> RET["retrieval (1..N replicas)"]
        QAPI -->|/internal/generation| GW
        GW --> GEN["generation (1..N replicas)\nGroq OpenAI-compatible"]
    end

    subgraph Offline["Offline Ingestion Pipeline"]
        GW --> ING["ingestion (1..N workers)\nPyMuPDF + SHA-256 Dedup"]
        ING -->|/internal/embedding| GW
        ING -->|:6333| GW
    end

    subgraph Qdrant["3-Node Distributed Qdrant Cluster (3 Shards, RF=2)"]
        GW --> Q1["qdrant-node-1"]
        GW --> Q2["qdrant-node-2"]
        GW --> Q3["qdrant-node-3"]
        Q1 <-->|Raft / P2P :6335| Q2
        Q2 <-->|Raft / P2P :6335| Q3
        Q1 <-->|Raft / P2P :6335| Q3
    end

    subgraph Obs["Observability Stack"]
        PROM["Prometheus (:9090)\n+ 3 Alert Rules"]
        LOKI["Loki (:3100) + Promtail"]
        CAD["cAdvisor (:8081)"]
        GRAF["Grafana (:3000)"]
        PROM --> GRAF
        LOKI --> GRAF
        CAD --> PROM
    end
```
