# Fault-Tolerance & Reliability Test Plan (Section 9)

| # | Scenario | How to Reproduce | Expected Behavior | Verification |
|---|----------|------------------|-------------------|--------------|
| 1 | Embedding replica fails | `docker compose up -d --scale embedding=2`, then `docker kill <embedding-1>` | Nginx stops routing to dead replica; `/query` keeps succeeding via remaining replica | Check `replica_ids.embedding` & 0% 5xx |
| 2 | Qdrant node fails | `docker stop <qdrant-node-3>` (with 3 nodes, 3 shards, `replication_factor=2`) | Nginx retries next Qdrant node; Raft quorum (2/3) holds; retrieval succeeds | `/query` returns 200 + verify `/cluster` API |
| 3 | LLM API unavailable | Set invalid `LLM_API_KEY` or block egress temporarily | Generation performs bounded retries (`LLM_MAX_RETRIES=3`), then returns HTTP 503 gracefully | Check structured logs & Prometheus `rag_llm_errors_total` |
| 4 | Invalid document uploaded | `POST /ingest` with `.txt` file or corrupted bytes as `.pdf` | Returns HTTP 400; logs error; ingestion container stays healthy | `docker compose ps` shows `ingestion` healthy |
| 5 | Duplicate document uploaded | `POST /ingest` same PDF twice | Second upload returns `{"status":"skipped_duplicate"}` via SHA-256 check | Vector count unchanged in Qdrant |
| 6 | High concurrent load | Run Locust with 50 and 100 concurrent users (`SIMULATE_LLM=true`) | Nginx + replicas balance load; `MAX_LLM_CONCURRENCY` protects Groq API | Locust stats + Grafana CPU/latency panels |
| 7 | Relevant context unavailable | Ask out-of-scope question (e.g. `"What is the price of Bitcoin today?"`) | `abstained=true`, empty citations, no hallucinated claims | Verified in `ragas_eval.py` abstention report |
