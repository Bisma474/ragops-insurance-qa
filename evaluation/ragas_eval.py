"""Automated RAG evaluation script using Ragas + abstention accuracy tracking."""

import argparse
import json
import os
from pathlib import Path

import httpx
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

load_dotenv()


def query_rag_system(gateway_url: str, question: str, top_k: int) -> dict:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{gateway_url}/query", json={"question": question, "top_k": top_k})
        resp.raise_for_status()
        return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas evaluation against RAGOps Gateway.")
    parser.add_argument("--dataset", default="data/eval/eval_questions.example.json")
    parser.add_argument("--gateway-url", default="http://localhost:8080")
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "5")))
    parser.add_argument("--output", default="evaluation/results_baseline.csv")
    args = parser.parse_args()

    payload = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    rows = []
    abstention_rows = []

    for item in payload["questions"]:
        result = query_rag_system(args.gateway_url, item["question"], args.top_k)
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
        judge_llm = ChatOpenAI(
            api_key=os.getenv("RAGAS_LLM_API_KEY") or os.getenv("LLM_API_KEY"),
            base_url=os.getenv("RAGAS_LLM_BASE_URL") or os.getenv("LLM_BASE_URL"),
            model=os.getenv("RAGAS_LLM_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.0,
        )
        ds = Dataset.from_list(rows)
        scores = evaluate(
            ds,
            metrics=[
                answer_relevancy,
                faithfulness,
                context_precision,
                context_recall,
                answer_correctness,
            ],
            llm=judge_llm,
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
