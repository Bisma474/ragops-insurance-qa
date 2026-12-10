# RAGOps Insurance QA System – Technical Report

## 1. Project Overview

The RAGOps Insurance QA system is a Retrieval-Augmented Generation (RAG) application designed to answer questions using UBL insurance policy documents. It retrieves relevant information from indexed policy documents and uses a Large Language Model (LLM) to generate context-grounded answers.

The system aims to provide reliable answers, relevant document citations, and appropriate abstention when sufficient supporting information is unavailable.

## 2. System Architecture

The system uses a microservices-based architecture with an Nginx Gateway as the main entry point.

The architecture consists of:

- **Nginx Gateway:** Routes incoming query and ingestion requests.
- **Query API:** Coordinates the online question-answering pipeline.
- **Embedding service:** Uses BAAI/bge-small-en-v1.5 to convert text into vector embeddings.
- **Retrieval service:** Retrieves relevant document chunks.
- **Generation service:** Uses a Groq OpenAI-compatible LLM integration to generate answers.
- **Ingestion service:** Processes PDF documents and prepares them for indexing.
- **Qdrant:** Stores and retrieves vector embeddings.
- **Monitoring:** Prometheus, Grafana, Loki, Promtail and cAdvisor support observability.

The architecture diagram is available in `docs/architecture.md`.

## 3. Document Ingestion and Processing

The ingestion pipeline processes insurance policy PDFs using PyMuPDF. SHA-256 hashing is used to identify duplicate documents and prevent unnecessary re-indexing.

OCR fallback is used for scanned or image-based PDF pages where ordinary text extraction is insufficient.

The extracted text is divided into chunks, enriched with metadata and converted into embeddings before being stored in Qdrant.

## 4. Evaluation Dataset

A manually prepared evaluation dataset containing 50 questions was created from UBL insurance policy documents.

The dataset covers:

- Simple factual questions: 15
- Complex or conditional questions: 10
- Cross-document questions: 10
- Exclusions and limitations: 5
- Unanswerable questions: 5
- Irrelevant questions: 5

Each question includes a ground-truth answer, expected abstention information and source references.

## 5. Vector Database and Embedding Configuration

The system uses a three-node Qdrant cluster configured with three shards and a replication factor of two.

The embedding model used in the documented architecture is BAAI/bge-small-en-v1.5.

This distributed configuration is intended to support scalable vector storage and retrieval while providing redundancy.

## 6. Scalability and Performance Analysis

Locust was used to evaluate system performance with 1, 2 and 4 replicas under different concurrent user loads.

At 50 concurrent users, the measured results were:

| Replicas | Throughput (RPS) | Average Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|
| 1 | 16.72 | 1809.10 | 2100 |
| 2 | 20.37 | 1263.40 | 1900 |
| 4 | 21.33 | 1241.41 | 1700 |

Increasing replicas from one to four improved throughput by approximately 27.6% at this load level. Average latency also decreased.

All configurations recorded a zero-percent request error rate in the supplied benchmark results.

At 100 concurrent users, throughput showed limited improvement from two to four replicas, indicating that adding replicas does not necessarily produce proportional performance gains.

The benchmark results are available in `load-tests/results/scaling_summary.csv`, and the comparison graph is available in `load-tests/results/scaling_comparison.png`.

## 7. Fault Tolerance and Reliability

Seven fault-tolerance scenarios were documented and passed:

1. Embedding replica failure.
2. Qdrant node failure.
3. LLM API unavailability.
4. Invalid PDF upload.
5. Duplicate document upload.
6. High concurrent load.
7. Missing relevant retrieval context.

These tests demonstrate the system's handling of service failures, invalid inputs, duplicate documents and unsupported questions.

Detailed observations are available in `docs/fault_tolerance_results.md`.

## 8. Ragas Evaluation

[Pending: Insert actual baseline and experiment results after evaluation.]

The evaluation will compare answer relevancy, faithfulness, context precision, context recall and answer correctness. Latency and abstention accuracy will also be analyzed.

## 9. Limitations

- OCR quality may affect text extraction from scanned policy documents.
- Retrieval quality depends on document parsing, chunking and embedding quality.
- LLM response latency can affect end-to-end response time.
- Increasing replicas does not guarantee proportional throughput improvements.
- The real-LLM load test contains only three requests and should be treated as a limited sample.

## 10. Future Improvements

- Introduce hybrid BM25 and vector retrieval with Reciprocal Rank Fusion.
- Implement Redis caching for frequently asked questions.
- Evaluate alternative embedding models and chunking configurations.
- Improve OCR quality and document preprocessing.
- Explore multi-host and GPU-based deployment.
- Improve monitoring and performance optimization.

## 11. Conclusion

The project implements a distributed RAG architecture for answering questions from insurance policy documents. The available benchmark and fault-tolerance evidence demonstrates successful handling of several reliability scenarios and improved throughput with additional replicas.

The final evaluation conclusions will be added after the Ragas baseline and configuration experiments are completed.


## 8. Ragas Evaluation

A baseline Ragas evaluation was performed using the prepared UBL insurance policy question dataset. The evaluation runner recorded 38 evaluated responses.

The measured baseline metrics were:

| Metric | Baseline Score |
|---|---:|
| Answer Relevancy | 0.3567 |
| Faithfulness | 0.8476 |
| Context Precision | 0.2476 |
| Context Recall | 0.4394 |
| Answer Correctness | 0.2933 |
| Average Latency | 21,265.12 ms |

The results indicate relatively strong faithfulness, while answer relevancy, context precision and answer correctness leave room for improvement. The low context precision suggests that retrieval may return some less-relevant chunks.

The average response latency was approximately 21.27 seconds, indicating that end-to-end response time is another area for optimization.

The baseline results are stored in `evaluation/results_baseline.csv`.

Further configuration experiments, including comparisons of retrieval settings, are not included in these baseline measurements. Their results should be added separately when available.
