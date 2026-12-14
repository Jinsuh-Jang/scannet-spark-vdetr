"""Plot fixed-partition scaling and the best measured ETL configuration."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_spark import OUTPUT


def main():
    report = json.loads((OUTPUT / "spark_scaling.json").read_text())
    rows = report["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    palette = {25: "#7c899c", 100: "#077f7a", 312: "#30458e"}
    for scenes in palette:
        runs = sorted((row for row in rows if row["scenes"] == scenes and row["method"] == "spark"
                       and row["partitions"] == 16), key=lambda row: row["slots"])
        left.plot([r["slots"] for r in runs], [r["speedup_vs_serial"] for r in runs],
                  marker="o", color=palette[scenes], label=f"{scenes} scenes")
    left.axhline(1, color="#475569", linestyle="--", linewidth=1)
    left.set(xlabel="Spark local[n] task slots", ylabel="Throughput vs sequential Python (×)",
             title="Scaling at 16 partitions", xticks=[1, 4, 6, 8, 12], ylim=(0, None))
    left.legend(frameon=False)

    full = [row for row in rows if row["scenes"] == 312]
    serial = next(row for row in full if row["method"] == "serial")
    baseline = next(row for row in full if row["method"] == "python_pool")
    spark16 = next(row for row in full if row["method"] == "spark" and row["slots"] == 4 and row["partitions"] == 16)
    best = min((row for row in full if row["method"] == "spark"), key=lambda row: row["median_seconds"])
    labels = ["Sequential Python", "Spark local[4], 16 partitions",
              f"Best Spark local[{best['slots']}], {best['partitions']} partitions" + (" (balanced)" if best["balance"] else ""),
              "Python pool, 6 workers"]
    values = [row["median_seconds"] for row in (serial, spark16, best, baseline)]
    bars = right.barh(labels, values, color=["#7c899c","#9eabbc","#30458e","#077f7a"])
    right.bar_label(bars, labels=[f"{v:.2f} s" for v in values], padding=5)
    right.invert_yaxis()
    right.set(xlabel="Median ETL time (s)", title="Full validation split (312 scenes)", xlim=(0,max(values)*1.17))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / "spark_scaling.png", dpi=175)


if __name__ == "__main__":
    main()
