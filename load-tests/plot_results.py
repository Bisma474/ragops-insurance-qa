"""Plot Locust scaling comparison graphs from load-tests/results/scaling_summary.csv."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path("/mnt/locust/results") if Path("/mnt/locust/results").exists() else Path("load-tests/results")
df = pd.read_csv(RESULTS_DIR / "scaling_summary.csv")

if not df.empty:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for r in sorted(df["replicas"].unique()):
        sub = df[df["replicas"] == r]
        axes[0].plot(sub["users"], sub["rps"], marker="o", label=f"{r} replica(s)")
        axes[1].plot(sub["users"], sub["p95_latency_ms"], marker="o", label=f"{r} replica(s)")
        axes[2].plot(sub["users"], sub["error_rate_pct"], marker="o", label=f"{r} replica(s)")

    axes[0].set_title("Throughput (RPS) vs Concurrent Users")
    axes[0].set_xlabel("Concurrent Users")
    axes[0].set_ylabel("Requests / sec")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("P95 Latency (ms) vs Concurrent Users")
    axes[1].set_xlabel("Concurrent Users")
    axes[1].set_ylabel("P95 Latency (ms)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].set_title("Error Rate (%) vs Concurrent Users")
    axes[2].set_xlabel("Concurrent Users")
    axes[2].set_ylabel("Error Rate (%)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "scaling_comparison.png", dpi=150)
    print("Saved plot to", RESULTS_DIR / "scaling_comparison.png")
