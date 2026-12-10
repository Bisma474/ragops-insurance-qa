"""Automated RAG evaluation script using Ragas + abstention accuracy tracking."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

load_dotenv()


def query_rag_system(gateway_url: str, question: str, top_k: int, retries: int = 4) -> dict:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(f"{gateway_url}/query", json={"question": question, "top_k": top_k})
                resp.raise_for_status()
                return resp.json()
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if attempt < retries:
                wait_s = 10 * attempt
                print(f"  Attempt {attempt} failed ({exc}); sleeping {wait_s}s before retry...", flush=True)
                time.sleep(wait_s)
    raise last_exc  # type: ignore[misc]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas evaluation against RAGOps Gateway.")
    parser.add_argument("--dataset", default="data/eval/eval_questions.json")
    parser.add_argument("--gateway-url", default="http://localhost:8080")
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "5")))
    parser.add_argument("--output", default="evaluation/results_baseline.csv")
    parser.add_argument("--cache", default="evaluation/.query_cache.json")
    parser.add_argument(
        "--metrics",
        default="answer_relevancy,faithfulness,context_precision,context_recall,answer_correctness",
        help="Comma-separated Ragas metrics to evaluate.",
    )
    args = parser.parse_args()

    payload = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cache_path = Path(args.cache)
    cache: dict[str, dict] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    rows = []
    abstention_rows = []

    questions = payload["questions"]
    for idx, item in enumerate(questions, 1):
        qid = item["id"]
        if qid in cache:
            print(f"[{idx}/{len(questions)}] Using cached {qid}", flush=True)
            result = cache[qid]
        else:
            print(f"[{idx}/{len(questions)}] Querying {qid}...", flush=True)
            result = query_rag_system(args.gateway_url, item["question"], args.top_k)
            cache[qid] = result
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        if item.get("expected_abstain"):
            abstention_rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "expected_abstain": True,
                    "predicted_abstain": result["abstained"],
                    "correct": result["abstained"] is True,
                    "latency_ms": result["timings_ms"]["total"],
                }
            )
            continue

        rows.append(
            {
                "question": item["question"],
                "answer": result["answer"],
                "contexts": [c["text"] for c in result["retrieved_chunks"]],
                "ground_truth": item["ground_truth"],
                "latency_ms": result["timings_ms"]["total"],
            }
        )

    if rows:
        class GatewayEmbeddings(Embeddings):
            def __init__(self, gateway_url: str) -> None:
                self.gateway_url = gateway_url

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        f"{self.gateway_url}/internal/embedding/embed",
                        json={"texts": texts, "is_query": False},
                    )
                    resp.raise_for_status()
                    return resp.json()["embeddings"]

            def embed_query(self, text: str) -> list[float]:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        f"{self.gateway_url}/internal/embedding/embed",
                        json={"texts": [text], "is_query": True},
                    )
                    resp.raise_for_status()
                    return resp.json()["embeddings"][0]

        judge_llm = ChatOpenAI(
            api_key=os.getenv("RAGAS_LLM_API_KEY") or os.getenv("LLM_API_KEY"),
            base_url=os.getenv("RAGAS_LLM_BASE_URL") or os.getenv("LLM_BASE_URL"),
            model=os.getenv("RAGAS_LLM_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.0,
        )
        metric_map = {
            "answer_relevancy": answer_relevancy,
            "faithfulness": faithfulness,
            "context_precision": context_precision,
            "context_recall": context_recall,
            "answer_correctness": answer_correctness,
        }
        selected_metrics = [metric_map[m.strip()] for m in args.metrics.split(",") if m.strip() in metric_map]

        ds = Dataset.from_list(rows)
        scores = evaluate(
            ds,
            metrics=selected_metrics,
            llm=judge_llm,
            embeddings=GatewayEmbeddings(args.gateway_url),
            run_config=RunConfig(max_workers=8, timeout=300, max_retries=10),
        )
        df = scores.to_pandas()
        df["latency_ms"] = [r["latency_ms"] for r in rows]
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print("Ragas summary:\n", df.mean(numeric_only=True))

    if abstention_rows:
        abs_df = pd.DataFrame(abstention_rows)
        acc = abs_df["correct"].mean()
        print(f"Abstention accuracy ({len(abs_df)} samples): {acc:.2%}")


if __name__ == "__main__":
    main()
