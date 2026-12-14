"""Plot report Table 3: fixed local[4], 16 partitions, three warm runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report_tables import fixed_timings

OUTPUT = Path(__file__).resolve().parent / "density_analysis"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Plot a local report-only benchmark")
    args = parser.parse_args()
    stem = "spark_scaling_report" if args.rerun else "spark_scaling"
    report = json.loads((OUTPUT / f"{stem}.json").read_text(encoding="utf-8"))
    sizes, _, serial, spark, ratios = zip(*fixed_timings(report["rows"]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained")
    for offset, times, label, color in (
        (-0.19, serial, "Sequential Python", "#333333"),
        (0.19, spark, "Spark local[4], 16 partitions", "#aaaaaa"),
    ):
        bars = left.bar([i + offset for i in range(len(sizes))], times, 0.36, label=label, color=color)
        left.bar_label(bars, fmt="%.2f", padding=3)
    left.set(ylabel="Median preprocessing time (s)", ylim=(0, 1.2*max(*serial, *spark)))
    left.legend(frameon=False, fontsize=9)
    bars = right.bar(range(len(sizes)), ratios, 0.50, color="#555555")
    right.axhline(1, color="black", linewidth=0.85, linestyle="--")
    right.bar_label(bars, fmt="%.2fx", padding=3)
    right.set(ylabel="Throughput ratio (Spark / Python)", ylim=(0, 1.2*max(1, *ratios)))
    for ax in (left, right):
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_xlabel("Scenes")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()
