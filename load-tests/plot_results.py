"""Plot Locust scaling comparison graphs (RPS, P95 Latency, Error Rate, CPU, Memory)."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path("/mnt/locust/results") if Path("/mnt/locust/results").exists() else Path("load-tests/results")
df = pd.read_csv(RESULTS_DIR / "scaling_summary.csv")

if not df.empty:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    metrics = [
        (axes[0, 0], "rps", "Throughput (RPS) vs Concurrent Users", "Requests / sec"),
        (axes[0, 1], "p95_latency_ms", "P95 Latency (ms) vs Concurrent Users", "P95 Latency (ms)"),
        (axes[0, 2], "error_rate_pct", "Error Rate (%) vs Concurrent Users", "Error Rate (%)"),
        (axes[1, 0], "target_cpu_pct", "Target Service CPU (%) vs Concurrent Users", "Total CPU %"),
        (axes[1, 1], "target_mem_mib", "Target Service Memory (MiB) vs Concurrent Users", "Memory (MiB)"),
    ]

    for ax, col, title, ylabel in metrics:
        for r in sorted(df["replicas"].unique()):
            sub = df[df["replicas"] == r]
            ax.plot(sub["users"], sub[col], marker="o", label=f"{r} replica(s)")
        ax.set_title(title)
        ax.set_xlabel("Concurrent Users")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[1, 2].axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "scaling_comparison.png", dpi=150)
    print("Saved plot to", RESULTS_DIR / "scaling_comparison.png")
