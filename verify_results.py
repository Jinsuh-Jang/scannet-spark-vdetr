"""Recompute the published tables using Python's standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "density_analysis"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(name):
    with (ANALYSIS / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check(value, message):
    if not value:
        raise ValueError(message)


def main():
    manifest = read(ROOT / "manifest/validation100.json")
    official = set((ROOT / "scannetv2_val.txt").read_text().split())
    check(len(official) == 312 and len(set(manifest)) == len(manifest) == 100, "Split size")
    check(set(manifest) < official, "Invalid validation subset")
    full = ROOT / "val312_density_predictions"
    report = read(full / "summary.json")
    subset = read(ROOT / "val100_density_predictions/summary.json")
    check(report["validation_scenes"] == 312, "Model evaluation size")
    for key in ("checkpoint_sha256", "confidence_gt", "nms_iou", "official_repo_commit", "sampling"):
        check(report[key] == subset[key], key)
    summary = report["conditions"]
    with (full / "scenes.csv").open(encoding="utf-8-sig", newline="") as f:
        predictions = list(csv.DictReader(f))
    per_scene = {(r["scene"],r["density_percent"]):r for r in predictions}
    check(len(predictions) == len(per_scene) == 936, "Detection row coverage")
    stats = read(ANALYSIS / "objects_summary.json")
    sql = table("spark_objects_by_class.csv")
    objects = table("objects.csv")
    check(len(sql) == len(stats["by_class"]) == 18, "Class count")
    check(len(objects) == len({(r["scene"], r["instance_id"]) for r in objects}) == 4364, "GTs")
    check(all(r["scene"] in official for r in objects), "Unknown GT scene")
    for scene in official:
        boxes = [r for r in objects if r["scene"]==scene]
        for pct in ("100", "50", "25"):
            pred = per_scene[scene,pct]
            check(len(boxes)==int(pred["gt"]), scene)
            check(sum(int(r["detected_"+pct]) for r in boxes)==int(pred["tp50"]), scene)
            check(0<=int(pred["tp50"])<=int(pred["tp25"])<=min(len(boxes),int(pred["detections"])), scene)
    for pct in ("100", "50", "25"):
        part = [r for r in predictions if r["density_percent"] == pct]
        for names, ref in [(official, summary[pct]), (set(manifest), subset["conditions"][pct])]:
            rows = [r for r in part if r["scene"] in names]
            for key in ("points", "gt", "detections", "tp25", "tp50"):
                check(sum(int(r[key]) for r in rows) == ref[key], f"{pct}: {key}")
            for threshold in ("25","50"):
                check(math.isclose(ref["tp"+threshold]/ref["gt"],ref["recall"+threshold]), threshold)
    density_sql = {r["density_percent"]:r for r in table("spark_density_312.csv")}
    for row in sql:
        name = row["class_name"]
        group = [o for o in objects if o["class_name"] == name]
        check(len(group) == int(row["gt"]), name)
        for field, expected in stats["by_class"][name].items():
            check(float(row[field]) == expected, f"{name}: {field}")
        for pct in ("100", "50", "25"):
            hits = sum(int(o["detected_" + pct]) for o in group)
            points = median(int(o["points_" + pct]) for o in group)
            check(hits == int(row["detected_" + pct]), name)
            check(points == float(row["median_points_" + pct]), name)
            if pct != "100":
                for label, pair in (("lost", ("1", "0")), ("gained", ("0", "1"))):
                    count = sum((o["detected_100"], o["detected_" + pct]) == pair for o in group)
                    check(count == int(row[label + "_" + pct]), name)

    for n, target in [(25, set(manifest[:25])), (100, set(manifest)), (312, official)]:
        records = table(f"scaling_scene_voxels_{n}.csv")
        expected = {(s, p) for s in target for p in ("100", "50", "25")}
        check(len(records) == len(expected) and {(r["scene"], r["density_percent"]) for r in records} == expected, str(n))
        coverage = {}
        for pct in ("100", "50", "25"):
            subset = [r for r in records if r["density_percent"] == pct]
            points = sum(int(r["points"]) for r in subset)
            coverage[pct] = sum(int(r["occupied_voxels_5cm"]) for r in subset)
            fraction = coverage[pct] / coverage["100"]
            if n == 100:
                check(records == table("scene_voxels.csv"), "Baseline / sweep mismatch")
            if n == 312:
                check(all(int(r["points"])==int(per_scene[r["scene"],pct]["points"]) for r in subset), "Input points")
                check(int(density_sql[pct]["points"])==points, "SQL points")
                check(int(density_sql[pct]["occupied_voxels_5cm"])==coverage[pct], "SQL coverage")
                d = summary[pct]
                hits = sum(int(o["detected_" + pct]) for o in objects)
                check(d["gt"] == len(objects) and d["tp50"] == hits and d["points"] == points, pct)
                check(math.isclose(hits / len(objects), d["recall50"]), "Recall")
                print(f"{pct:>3}% input: {hits}/{len(objects)} recall {hits/len(objects):.2%}, coverage {fraction:.2%}")
            if n == 312:
                print(f"312 scenes, {pct:>3}% input: {points:,} points, coverage {fraction:.2%}")

    runs = read(ANALYSIS / "spark_scaling.json")["rows"]
    serial = {r["scenes"]: median(r["seconds"]) for r in runs if r["method"] == "serial"}
    for r in runs:
        time = median(r["seconds"])
        check(len(r["seconds"]) == 3 and math.isclose(time, r["median_seconds"]), "Timing")
        check(math.isclose(serial[r["scenes"]] / time, r["speedup_vs_serial"]), "Speedup")
    for size in (25, 100, 312):
        group = [r for r in runs if r["method"] == "spark" and r["scenes"] == size]
        best = min(group, key=lambda r: r["median_seconds"])
        print(f"{size} scenes: sequential {serial[size]:.2f}s, best Spark {best['median_seconds']:.2f}s, {best['speedup_vs_serial']:.2f}x")
    print(f"Verified {len(sql)} classes and {len(runs)} benchmark configurations.")


if __name__ == "__main__":
    main()
