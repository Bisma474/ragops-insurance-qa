# Fault-Tolerance & Reliability Test Results (Section 9)

| # | Failure Scenario | Expected Behavior | Observed Result | Status |
|---|---|---|---|---|
| 1 | Embedding replica fails | Route requests to available replicas | `HTTP 200, routed to replica `64675331c8d8`` | **PASS** |
| 2 | Qdrant node fails | Continue retrieval where replication and consistency permit | `HTTP 200, retrieved 5 chunks with qdrant-node-3 stopped` | **PASS** |
| 3 | LLM API unavailable | Bounded retries and graceful error response | `{"timestamp": "2026-12-04T14:28:55.509827+00:00", "level": "ERROR", "service": "generation", "replica_id": "8eac43d0adff", "message": "LLM generation failed after retries", "request_id": "unknown", "error": "Error code: 401 - {'error': {'message': 'Invalid API Key', 'type': 'invalid_request_error', 'code': 'invalid_api_key'}}"}` | **PASS** |
| 4 | Invalid document uploaded | Log failure without crashing ingestion | `{"detail":"Uploaded file must be a non-empty PDF"} HTTP_400; ingestion status: Up 9 minutes (healthy)` | **PASS** |
| 5 | Duplicate document uploaded | Prevent duplicate indexing | `{"status":"skipped_duplicate","document_id":"ubl-personal-accident-policy","sha256":"3f9e8ee930dad928b48894b258f801da8a1fd67f9fdee281f2749f1b0d77d54d"}` | **PASS** |
| 6 | High concurrent load | Load balancing or controlled backpressure | `100 concurrent users via Locust: 0.0% error rate across 1, 2, 4 replicas (see load-tests/results/scaling_summary.csv)` | **PASS** |
| 7 | Relevant context unavailable | Abstain rather than generate unsupported answers | `HTTP 200, abstained=True, citations=0` | **PASS** |
