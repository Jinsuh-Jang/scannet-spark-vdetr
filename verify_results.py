"""Recompute the published tables using Python's standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from report_tables import report_rows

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


def check_timings(point_counts, stem):
    data = read(ANALYSIS / f"{stem}.json")
    runs = data["rows"]
    csv_runs = table(f"{stem}.csv")
    keys = ("scenes", "method", "slots", "partitions", "balance")

    def key(r):
        return tuple(str(r[k]) for k in keys)

    index = {key(row): row for row in csv_runs}
    check(len(index) == len(csv_runs) == len(runs) == len({key(r) for r in runs}), "Timing keys")
    serial = {r["scenes"]: median(r["seconds"]) for r in runs if r["method"] == "serial"}
    for r in runs:
        k = key(r)
        check(k in index, f"Missing CSV timing: {k}")
        n = r["scenes"]
        points = point_counts[n]
        check(int(index[k]["input_points"]) == r["input_points"] == points, f"Input points: {k}")
        check(len(r["seconds"]) == data["repeats"] == 3 and min(r["seconds"]) > 0, f"Samples: {k}")
        seconds = median(r["seconds"])
        for field, expected in (("median_seconds", seconds), ("speedup_vs_serial", serial[n]/seconds),
                                ("input_points_per_second", points/seconds)):
            check(math.isclose(expected, r[field]) and math.isclose(expected, float(index[k][field])),
                  f"{field}: {k}")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-readme", action="store_true",
                      help="Also compare the published report tables with README.md")
    mode.add_argument("--rerun", action="store_true",
                      help="Use the new spark_scaling_report files instead of published timings")
    args = parser.parse_args()
    scenes = (ROOT / "scannetv2_val.txt").read_text().split()
    official = set(scenes)
    check(len(official) == len(scenes) == 312, "Split size")
    full = ROOT / "val312_density_predictions"
    report = read(full / "summary.json")
    check(report["validation_scenes"] == report["official_validation_size"] == 312, "Model evaluation size")
    check(report["checkpoint_sha256"] == "e89fc150a7229b7ca92694ecf3d3af3021f735cbf4483627bd97c6407e1707ed",
          "Detector checkpoint")
    check(report["confidence_gt"] == report["nms_iou"] == 0.25, "Post-processing thresholds")
    summary = report["conditions"]
    with (full / "scenes.csv").open(encoding="utf-8-sig", newline="") as f:
        predictions = list(csv.DictReader(f))
    per_scene = {(r["scene"],r["density_percent"]):r for r in predictions}
    check(len(predictions) == len(per_scene) == 936, "Detection row coverage")
    stats = read(ANALYSIS / "objects_summary.json")
    sql = table("spark_objects_by_class.csv")
    objects = table("objects.csv")
    check(len(sql) == len(stats["by_class"]) == 18 and
          {r["class_name"] for r in sql} == set(stats["by_class"]) ==
          {r["class_name"] for r in objects}, "Classes")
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
        ref = summary[pct]
        check({r["scene"] for r in part} == official, "Scene IDs")
        for key in ("points", "gt", "detections", "tp25", "tp50"):
            check(sum(int(r[key]) for r in part) == ref[key], f"{pct}: {key}")
        for threshold in ("25","50"):
            check(math.isclose(ref["tp"+threshold]/ref["gt"],ref["recall"+threshold]), threshold)
    density_rows = table("spark_density_312.csv")
    density_sql = {r["density_percent"]:r for r in density_rows}
    check(len(density_rows) == 3 and set(density_sql) == set(summary) == {"100","50","25"}, "Densities")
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

    point_counts = {}
    for n in (25, 100, 312):
        target = set(scenes[:n])
        records = table(f"scaling_scene_voxels_{n}.csv")
        expected = {(s, p) for s in target for p in ("100", "50", "25")}
        check(len(records) == len(expected) and {(r["scene"], r["density_percent"]) for r in records} == expected, str(n))
        coverage = {}
        for pct in ("100", "50", "25"):
            subset = [r for r in records if r["density_percent"] == pct]
            points = sum(int(r["points"]) for r in subset)
            coverage[pct] = sum(int(r["occupied_voxels_5cm"]) for r in subset)
            if pct == "100":
                point_counts[n] = points
            check(all(int(r["points"]) == int(per_scene[r["scene"],pct]["points"]) for r in subset),
                  f"ETL vs inference inputs: {n}, {pct}%")
            if n == 312:
                check(int(density_sql[pct]["points"])==points, "SQL points")
                check(int(density_sql[pct]["occupied_voxels_5cm"])==coverage[pct], "SQL coverage")
                d = summary[pct]
                hits = sum(int(o["detected_" + pct]) for o in objects)
                check(d["gt"] == len(objects) and d["tp50"] == hits and d["points"] == points, pct)
                check(math.isclose(hits / len(objects), d["recall50"]), "Recall")

    runs = check_timings(point_counts, "spark_scaling_report" if args.rerun else "spark_scaling")
    tables = report_rows(summary, density_sql, sql, runs)
    titles = ("점 유지율 | 입력 점 수 | 복셀 보존율 | 검출 수 | Recall@0.50 | 하락 폭 (%p)",
              "물체 | 정답 수 | 100% 검출 | 50% 검출 | 25% 검출 | 25% 하락 폭 (%p)",
              "장면 수 | 입력 점 수 | 순차 Python (초) | Spark (초) | 상대 처리량")
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if args.check_readme else None
    for i, (title, rows) in enumerate(zip(titles, tables), 1):
        print(f"표 {i}. {title}")
        lines = ["| " + " | ".join(row) + " |" for row in rows]
        print("\n".join(lines))
        if readme is not None:
            section = readme.split(f"### 표 {i}. ", 1)
            check(len(section) == 2, f"README: missing table {i}")
            actual = [s for s in section[1].split("\n##", 1)[0].splitlines() if s.startswith("| ")][2:]
            check(actual == lines, f"README: table {i} differs from results")
    print(f"검증 완료: {len(official)}장면, {len(predictions)}행, 정답 {len(objects):,}개, "
          f"{len(sql)}종, 시간 측정 {len(runs)}개 조건. 표 3: local[4], 파티션 16개.")


if __name__ == "__main__":
    main()
