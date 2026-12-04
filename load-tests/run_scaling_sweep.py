"""Automated Locust scaling sweep (1, 2, 4 replicas x 1, 10, 25, 50, 100 users) using Dockerized Locust."""

import csv
import os
import subprocess
import time
from pathlib import Path

REPLICAS = [1, 2, 4]
CONCURRENCY_LEVELS = [1, 10, 25, 50, 100]
DURATION = os.getenv("LOCUST_DURATION", "20s")
TARGET_SERVICE = os.getenv("SCALE_TARGET_SERVICE", "embedding")
DOCKER_NETWORK = os.getenv("DOCKER_NETWORK", "assignment03_ragops-net")
RESULTS_DIR = Path("load-tests/results")


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.stdout + proc.stderr


def sample_docker_stats(service_substr: str) -> tuple[float, float]:
    out = run_cmd(["docker", "stats", "--no-stream", "--format", "{{.Name}},{{.CPUPerc}},{{.MemUsage}}"])
    total_cpu = 0.0
    total_mem_mib = 0.0
    for line in out.strip().splitlines():
        if service_substr not in line:
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        try:
            total_cpu += float(parts[1].replace("%", "").strip())
        except ValueError:
            pass
        mem_part = parts[2].split("/")[0].strip()
        try:
            if mem_part.endswith("GiB"):
                total_mem_mib += float(mem_part[:-3]) * 1024
            elif mem_part.endswith("MiB"):
                total_mem_mib += float(mem_part[:-3])
        except ValueError:
            pass
    return round(total_cpu, 2), round(total_mem_mib, 2)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    host_load_tests = str(Path("load-tests").resolve())
    summary_rows: list[dict] = []

    for replicas in REPLICAS:
        print(f"\n=== Scaling {TARGET_SERVICE} to {replicas} replica(s) ===", flush=True)
        run_cmd(["docker", "compose", "up", "-d", "--scale", f"{TARGET_SERVICE}={replicas}"])
        time.sleep(15)

        for users in CONCURRENCY_LEVELS:
            spawn_rate = min(users, 20)
            prefix_name = f"r{replicas}_u{users}"
            print(f"  Running Locust: replicas={replicas}, users={users}, duration={DURATION}", flush=True)
            run_cmd(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    DOCKER_NETWORK,
                    "-e",
                    "SIMULATE_LLM=true",
                    "-v",
                    f"{host_load_tests}:/mnt/locust",
                    "locustio/locust:2.32.4",
                    "-f",
                    "/mnt/locust/locustfile.py",
                    "--host",
                    "http://nginx-gateway:8080",
                    "--headless",
                    "-u",
                    str(users),
                    "-r",
                    str(spawn_rate),
                    "-t",
                    DURATION,
                    "--csv",
                    f"/mnt/locust/results/{prefix_name}",
                    "--only-summary",
                ]
            )
            cpu_pct, mem_mib = sample_docker_stats(TARGET_SERVICE)

            stats_file = RESULTS_DIR / f"{prefix_name}_stats.csv"
            if stats_file.exists():
                with stats_file.open(encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                agg = next((r for r in rows if r.get("Name") == "Aggregated"), rows[-1] if rows else None)
                if agg:
                    reqs = int(agg.get("Request Count", 0) or 0)
                    fails = int(agg.get("Failure Count", 0) or 0)
                    err_pct = round((fails / reqs) * 100, 2) if reqs else 0.0
                    row = {
                        "replicas": replicas,
                        "users": users,
                        "requests": reqs,
                        "failures": fails,
                        "error_rate_pct": err_pct,
                        "rps": float(agg.get("Requests/s", 0) or 0),
                        "avg_latency_ms": float(agg.get("Average Response Time", 0) or 0),
                        "p95_latency_ms": float(agg.get("95%", 0) or 0),
                        "target_cpu_pct": cpu_pct,
                        "target_mem_mib": mem_mib,
                    }
                    summary_rows.append(row)
                    print(f"    -> RPS={row['rps']:.2f}, Avg={row['avg_latency_ms']:.1f}ms, P95={row['p95_latency_ms']:.1f}ms, Err={err_pct}%", flush=True)

    # Restore baseline 1 replica
    run_cmd(["docker", "compose", "up", "-d", "--scale", f"{TARGET_SERVICE}=1"])

    summary_csv = RESULTS_DIR / "scaling_summary.csv"
    if summary_rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print("\nSaved summary to", summary_csv, flush=True)

        print("Generating comparison plot...", flush=True)
        plot_out = run_cmd(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{host_load_tests}:/mnt/locust",
                "python:3.11-slim",
                "bash",
                "-c",
                "pip install -q matplotlib pandas && python /mnt/locust/plot_results.py",
            ]
        )
        print(plot_out, flush=True)


if __name__ == "__main__":
    main()
