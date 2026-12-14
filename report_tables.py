"""Report tables from the published aggregates. Standard library only."""
from statistics import median


CLASSES = {"picture": "액자", "window": "창문", "door": "문", "chair": "의자"}


def fixed_timings(runs):
    """Compare identical workloads, never the fastest setting per scene count."""
    selected = {}
    for run in runs:
        config = run["method"], run["slots"], run["partitions"], run["balance"]
        if config not in (("serial", 1, 1, False), ("spark", 4, 16, False)):
            continue
        key = run["scenes"], run["method"]
        if key in selected:
            raise ValueError(f"Duplicate run: {key}")
        selected[key] = run
    rows = []
    for size in (25, 100, 312):
        if (size, "serial") not in selected or (size, "spark") not in selected:
            raise ValueError(f"Missing sequential or local[4]/16 run for {size} scenes")
        seq, spark = selected[size, "serial"], selected[size, "spark"]
        if seq["input_points"] != spark["input_points"]:
            raise ValueError(f"Different input sizes: {size}")
        a, b = median(seq["seconds"]), median(spark["seconds"])
        rows.append((size, seq["input_points"], a, b, a/b))
    return rows


def report_rows(summary, density_sql, classes, runs):
    """Match the rounding in the report, including differences before rounding."""
    density = []
    for pct in ("100", "50", "25"):
        d = summary[pct]
        coverage = (int(density_sql[pct]["occupied_voxels_5cm"]) /
                    int(density_sql["100"]["occupied_voxels_5cm"]))
        drop = 100 * (summary["100"]["tp50"] - d["tp50"]) / d["gt"]
        density.append([pct+"%", f'{d["points"]:,}', f"{coverage:.2%}", f'{d["tp50"]:,}',
                        f'{d["tp50"]/d["gt"]:.2%}', f"{drop:.2f}"])
    objects = []
    by_name = {row["class_name"]: row for row in classes}
    for name, label in CLASSES.items():
        r = by_name[name]
        gt = int(r["gt"])
        hits = [int(r["detected_"+p]) for p in ("100", "50", "25")]
        objects.append([label, f"{gt:,}", *(f"{x:,}" for x in hits),
                        f"{100*(hits[0]-hits[2])/gt:.2f}"])
    timing = [[str(n), f"{points:,}", f"{a:.2f}", f"{b:.2f}", f"{factor:.2f}배"]
              for n, points, a, b, factor in fixed_timings(runs)]
    return density, objects, timing
