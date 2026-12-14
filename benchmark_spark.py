"""Benchmark identical per-scene point-cloud ETL and verify Spark SQL totals."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np

from density_data import CACHE, RATIOS, ROOT, point_order, validation_scenes

OUTPUT = ROOT / "density_analysis"
RUNTIME = ROOT / "runtime_pkgs"
PARTITIONS = 16


def scene_metrics(scene):
    source = CACHE / f"{scene}_vert.npy"
    if not source.is_file():
        source = ROOT / "scale_validation" / "xyzrgb" / source.name
    cloud = np.load(source, allow_pickle=False)
    if cloud.ndim != 2 or cloud.shape[1] < 6 or not len(cloud) or not np.isfinite(cloud[:, :6]).all():
        raise ValueError(f"Invalid XYZRGB array for {scene}")
    # The origin is the ScanNet XYZ frame. Shifting integer keys is lossless.
    grid = np.floor(cloud[:, :3].astype(np.float64) / 0.05).astype(np.int64)
    grid -= grid.min(axis=0)
    keys = np.ravel_multi_index(grid.T, grid.max(axis=0) + 1)
    order = point_order(scene, len(cloud))
    rows = []
    for ratio in RATIOS:
        count = len(cloud) * ratio // 100
        indices = order[:count] if ratio != 100 else None
        kept = keys if indices is None else keys[indices]
        rows.append((scene, ratio, count, len(np.unique(kept))))
    return rows


def partition_metrics(scenes):
    for scene in scenes:
        yield from scene_metrics(scene)


def serial_totals(rows):
    return {
        ratio: (sum(p for _, r, p, _ in rows if r == ratio),
                sum(v for _, r, _, v in rows if r == ratio))
        for ratio in RATIOS
    }


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    opt = parser.parse_args()
    if opt.repeat < 1:
        parser.error("--repeat must be positive")
    scenes = validation_scenes()
    sys.path.insert(0, str(RUNTIME))
    import pyspark

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    OUTPUT.mkdir(exist_ok=True)
    if os.name == "nt":
        classes = Path(os.environ["SPARK_HOME"]) / "course410_classes"
        classes.mkdir(exist_ok=True)
        jdk = Path(os.environ["JAVA_HOME"]) / "bin"
        subprocess.run([str(jdk / "javac.exe"), "-encoding", "UTF-8", "-cp",
                        str(Path(os.environ["SPARK_HOME"]) / "jars" / "*"),
                        "-d", str(classes), str(ROOT / "SparkSceneTasks.java")], check=True)
    fields = ["scene", "density_percent", "points", "occupied_voxels_5cm"]
    reference = sorted(partition_metrics(scenes))
    totals = serial_totals(reference)
    expected = json.loads((ROOT / "val100_density_predictions" / "summary.json").read_text())
    if any(totals[r][0] != expected["conditions"][str(r)]["points"] for r in RATIOS):
        raise ValueError("Point totals differ from inference inputs")
    write_csv(OUTPUT / "scene_voxels.csv", fields, reference)
    # Use a separate process per master so local[1] and local[4] each have their own JVM.
    runs = {"Python": []}
    for _ in range(opt.repeat):
        start = time.perf_counter()
        rows = list(partition_metrics(scenes))
        elapsed = time.perf_counter() - start
        if sorted(rows) != reference:
            raise RuntimeError("Serial result changed")
        runs["Python"].append(elapsed)
    init = {}
    for master in ("local[1]", "local[4]"):
        proc = subprocess.run([sys.executable, __file__, "--worker", master, str(opt.repeat)],
                              check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        result_lines = [line for line in proc.stdout.splitlines() if line.startswith("SPARK_RESULT ")]
        if len(result_lines) != 1:
            raise RuntimeError(f"Missing benchmark result for {master}: {proc.stdout[-1000:]}")
        detail = json.loads(result_lines[0].removeprefix("SPARK_RESULT "))
        if sorted(map(tuple, detail["rows"])) != reference:
            raise ValueError(f"Per-scene Spark results differ for {master}")
        if {int(k): tuple(v) for k,v in detail["totals"].items()} != totals:
            raise ValueError(f"Spark SQL totals differ for {master}")
        runs[master] = detail["seconds"]
        init[master] = detail["session_seconds"]
        (OUTPUT / f"spark_sql_plan_{master[6]}.txt").write_text(detail["plan"], encoding="utf-8")
        print(f"{master} verified every scene and SQL density total: {detail['seconds']}", flush=True)

    report = {
        "scenes": len(scenes), "input_points_per_run": totals[100][0],
        "numpy": np.__version__, "python": platform.python_version(), "spark": pyspark.__version__,
        "os": platform.platform(), "logical_cpus": os.cpu_count(), "voxel_edge_m": 0.05,
        "scope": "read XYZRGB NPY, validate, sample all three densities, count occupied voxels, collect scene rows; excludes session/first warm-up and separate SQL aggregation",
        "repeat": opt.repeat, "partitions": PARTITIONS, "session_seconds": init,
        "task_runner": "Spark JVM mapPartitions launching one Python process per partition on Windows" if os.name == "nt"
                       else "PySpark mapPartitions using Python workers",
        "validation": "300 scene/density rows plus three Spark SQL grouped totals match Python for both Spark configurations",
        "conditions": {r: dict(points=p, occupied_voxels=v, coverage=v/totals[100][1]) for r,(p,v) in totals.items()},
        "benchmark": {k: dict(seconds=v, median_seconds=median(v), speedup_vs_python=median(runs["Python"])/median(v),
                              input_points_per_second=totals[100][0]/median(v)) for k,v in runs.items()},
    }
    (OUTPUT / "spark_benchmark.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def worker(master, repeat):
    sys.path.insert(0, str(RUNTIME))
    from pyspark.sql import SparkSession, functions as F
    start = time.perf_counter()
    builder = (SparkSession.builder.master(master).appName("ScanNetDensityBenchmark")
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.sql.shuffle.partitions", "4"))
    if os.name == "nt":
        builder.config("spark.driver.extraClassPath", str(Path(os.environ["SPARK_HOME"]) / "course410_classes"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    session_seconds = time.perf_counter() - start
    try:
        scenes = validation_scenes()
        if os.name == "nt":
            sc = spark.sparkContext
            jscenes = spark._jvm.java.util.ArrayList()
            for scene in scenes:
                jscenes.add(scene)

            def collect():
                results = spark._jvm.SparkSceneTasks.collect(sc._jsc, jscenes, PARTITIONS,
                                                              sys.executable, str(Path(__file__).resolve()))
                return [tuple(json.loads(row)) for row in results]
        else:
            rdd = spark.sparkContext.parallelize(scenes, PARTITIONS).mapPartitions(partition_metrics)
            collect = rdd.collect
        rows = collect()  # warm Spark and filesystem cache
        reference = sorted(rows)
        times = []
        for _ in range(repeat):
            started = time.perf_counter()
            rows = collect()
            times.append(time.perf_counter() - started)
            if sorted(rows) != reference:
                raise ValueError("Spark task result changed")
        if os.name == "nt":
            import tempfile
            # Spark reads these 300 summary rows with its JVM CSV reader.
            fd, path = tempfile.mkstemp(prefix="density_rows_", suffix=".csv")
            os.close(fd)
            import atexit
            atexit.register(Path(path).unlink, missing_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows(rows)
            frame = spark.read.schema("scene string, density_percent int, points long, occupied_voxels long").csv(Path(path).as_uri())
        else:
            frame = spark.createDataFrame(rows, "scene string, density_percent int, points long, occupied_voxels long")
        grouped = frame.groupBy("density_percent").agg(
            F.sum("points").alias("points"), F.sum("occupied_voxels").alias("occupied_voxels")
        )
        totals = {r.density_percent: (r.points,r.occupied_voxels) for r in grouped.collect()}
        plan = grouped._jdf.queryExecution().executedPlan().toString()
        print("SPARK_RESULT " + json.dumps(dict(rows=rows, totals=totals, seconds=times, plan=plan,
                                                session_seconds=session_seconds)), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    if sys.argv[1:] == ["--partition"]:
        for row in partition_metrics(line.strip() for line in sys.stdin if line.strip()):
            print(json.dumps(row))
    elif len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        main()
