"""Locust load-testing suite for RAGOps Gateway (/query).

Run examples:
  # Infrastructure scaling test (simulated LLM, isolates embedding/retrieval/gateway):
  SIMULATE_LLM=true locust -f load-tests/locustfile.py --host http://localhost:8080 --headless -u 25 -r 5 -t 1m

  # Real end-to-end RAG test (respect Groq RPM/TPM limits):
  SIMULATE_LLM=false locust -f load-tests/locustfile.py --host http://localhost:8080 --headless -u 10 -r 2 -t 1m
"""

import os
import random
from locust import HttpUser, between, task

SAMPLE_QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "Does travel insurance cover damage to a spacecraft?",
    "What is the price of Bitcoin today?",
]

SIMULATE_LLM = os.getenv("SIMULATE_LLM", "true").lower() == "true"


class InsuranceQAUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task
    def ask_policy_question(self) -> None:
        question = random.choice(SAMPLE_QUESTIONS)
        with self.client.post(
            "/query",
            json={"question": question, "top_k": 5, "simulate_llm": SIMULATE_LLM},
            name="/query",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                data = resp.json()
                if "answer" not in data:
                    resp.failure("Missing 'answer' field in response")
