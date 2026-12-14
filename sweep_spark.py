"""Measure ScanNetV2 ETL scaling at fixed work per scene and verify every output."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import platform
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from benchmark_spark import OUTPUT, RUNTIME, partition_metrics, serial_totals, write_csv
from density_data import CACHE, ROOT, validation_scenes

RUNS = {
    25: ((1, 16, False), (4, 16, False), (6, 6, True)),
    100: tuple((n, 16, False) for n in (1, 4, 6, 8, 12))
        + tuple((n, n, False) for n in (4, 6, 8, 12)) + ((6, 6, True),),
    312: ((1, 16, False), (4, 16, False), (6, 16, False), (8, 16, False), (12, 16, False),
          (4, 4, False), (6, 6, False), (8, 8, False), (12, 12, False), (6, 6, True), (12, 12, True)),
}


def dataset(size):
    # Keep the original partition order for the recorded ETL timings.
    ids = validation_scenes()
    prefix = 100
    ordered = ids[:prefix] + sorted(ids[prefix:])
    return ordered[:size]


def scene_sizes(scenes):
    sizes = {}
    for scene in scenes:
        path = CACHE / f"{scene}_vert.npy"
        sizes[scene] = np.load(path, mmap_mode="r", allow_pickle=False).shape[0]
    return sizes


def split(scenes, parts, balance, sizes):
    batches = [[] for _ in range(parts)]
    load = [0 for _ in batches]
    if not balance:
        return [scenes[i*len(scenes)//parts:(i+1)*len(scenes)//parts] for i in range(parts)]
    for scene in sorted(scenes, key=lambda s: (-sizes[s], s)):
        lightest = min(range(parts), key=load.__getitem__)
        batches[lightest].append(scene)
        load[lightest] += sizes[scene]
    return batches


def timed(run, repeat):
    t = perf_counter()
    expected = sorted(run())
    warmup = perf_counter() - t
    samples = []
    for _ in range(repeat):
        t = perf_counter()
        rows = run()
        samples.append(perf_counter()-t)
        if sorted(rows) != expected:
            raise ValueError("Different results after warm-up")
    return dict(seconds=samples, warmup_seconds=warmup, rows=expected)


def process_batch(batch):
    return list(partition_metrics(batch))


def local(size, repeat, pool=None):
    scenes = dataset(size)
    if pool is None:
        return timed(lambda: list(partition_metrics(scenes)), repeat)
    batches = split(scenes, pool, True, scene_sizes(scenes))
    with ProcessPoolExecutor(pool) as executor:
        return timed(lambda: [row for group in executor.map(process_batch, batches) for row in group], repeat)


def spark_worker(slots, selected_sizes, repeat, configs=RUNS):
    sys.path.insert(0, str(RUNTIME))
    from pyspark.sql import SparkSession

    t = perf_counter()
    master = f"local[{slots}]"
    spark = (SparkSession.builder.master(master).appName("ScanNetScaling")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.driver.extraClassPath", str(Path(os.environ["SPARK_HOME"]) / "course410_classes"))
             .getOrCreate())
    init = perf_counter() - t
    spark.sparkContext.setLogLevel("ERROR")
    try:
        jvm = spark._jvm
        sc = spark.sparkContext
        script = str(ROOT / "benchmark_spark.py")
        for size in selected_sizes:
            scenes = dataset(size)
            counts = scene_sizes(scenes)
            for n, parts, balance in configs[size]:
                if n != slots:
                    continue
                groups = jvm.java.util.ArrayList()
                batches = split(scenes, parts, balance, counts)
                for batch in batches:
                    group = jvm.java.util.ArrayList()
                    for scene in batch:
                        group.add(scene)
                    groups.add(group)

                def collect():
                    result = jvm.SparkSceneTasks.collectBatches(sc._jsc, groups, sys.executable, script)
                    return [tuple(json.loads(row)) for row in result]

                values = timed(collect, repeat)
                print("SCALE_RESULT " + json.dumps(dict(values, slots=n, partitions=parts,
                      balance=balance, scenes=size, session_seconds=init,
                      partition_points=[sum(counts[s] for s in batch) for batch in batches])), flush=True)
    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, choices=tuple(RUNS), default=[25,100,312])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--report-only", action="store_true",
                        help="Only sequential Python and Spark local[4] with 16 partitions")
    parser.add_argument("--worker-slots", type=int)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    configs = {size: [(4, 16, False)] for size in args.sizes} if args.report_only else RUNS
    if args.worker_slots:
        spark_worker(args.worker_slots, args.sizes, args.repeat, configs)
        return
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark_path = Path(os.environ["SPARK_HOME"])
    classes = spark_path / "course410_classes"
    classes.mkdir(exist_ok=True)
    java = Path(os.environ["JAVA_HOME"]) / "bin" / "javac.exe"
    subprocess.run([str(java), "-encoding", "UTF-8", "-cp", str(spark_path / "jars" / "*"),
                    "-d", str(classes), str(ROOT / "SparkSceneTasks.java")], check=True)
    OUTPUT.mkdir(exist_ok=True)
    refs = {}
    results = []
    for size in args.sizes:
        serial = local(size, args.repeat)
        refs[size] = serial.pop("rows")
        totals = serial_totals(refs[size])
        write_csv(OUTPUT / f"scaling_scene_voxels_{size}.csv",
                  ("scene","density_percent","points","occupied_voxels_5cm"), refs[size])
        if len(refs[size]) != size * len(totals):
            raise ValueError("Incomplete ETL grid")
        results.append(dict(serial, scenes=size, method="serial", slots=1, partitions=1, balance=False))
        if size != 25 and not args.report_only:
            pool = local(size, args.repeat, pool=6)
            if pool.pop("rows") != refs[size]:
                raise ValueError("Python process pool disagrees")
            results.append(dict(pool, scenes=size, method="python_pool", slots=6, partitions=6, balance=True))
        print(f"{size} scenes: {totals[100][0]:,} points, serial {median(serial['seconds']):.3f}s", flush=True)

    for n in sorted({n for size in args.sizes for n, _, _ in configs[size]}):
        command = [sys.executable, __file__, "--worker-slots", str(n), "--repeat", str(args.repeat),
                   "--sizes", *map(str,args.sizes)]
        if args.report_only:
            command.append("--report-only")
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8") as process:
            for line in process.stdout:
                if not line.startswith("SCALE_RESULT "):
                    continue
                result = json.loads(line.removeprefix("SCALE_RESULT "))
                if list(map(tuple,result.pop("rows"))) != refs[result["scenes"]]:
                    raise ValueError(f"Spark differs from serial: {result}")
                results.append(dict(result, method="spark"))
                print({k: result[k] for k in ("scenes","slots","partitions","balance")},
                      f"{median(result['seconds']):.3f}s", flush=True)
            if process.wait():
                raise RuntimeError(f"Spark local[{n}] exited with code {process.returncode}")
    assert len([r for r in results if r["method"]=="spark"]) == sum(len(configs[s]) for s in args.sizes)
    baselines = {r["scenes"]:median(r["seconds"]) for r in results if r["method"]=="serial"}
    for r in results:
        sec = median(r["seconds"])
        pts = serial_totals(refs[r["scenes"]])[100][0]
        r.update(median_seconds=sec, input_points=pts, input_points_per_second=pts/sec,
                 speedup_vs_serial=baselines[r["scenes"]]/sec)
    sys.path.insert(0, str(RUNTIME))
    import pyspark

    report = dict(os=platform.platform(), spark_version=pyspark.__version__,
                  numpy_version=np.__version__, python_version=platform.python_version(),
                  logical_cpus=os.cpu_count(), repeats=args.repeat,
                  stage="NPY read, input validation, three density samples, 5 cm voxel occupancy and scene-row collection",
                  metric="warm-cache ETL; excludes Spark session, first run, planning and SQL totals; task process startup included for Spark",
                  validation="Every configuration reproduces serial scene/density rows",
                  rows=results)
    label = "" if args.sizes == [25, 100, 312] else "_" + "_".join(map(str, args.sizes))
    if args.report_only:
        label = "_report" + label
    elif any(r["method"] == "python_pool" for r in results):
        report["python_pool"] = "persistent 6 worker processes, balanced by raw point count"
    (OUTPUT / f"spark_scaling{label}.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    columns = ["scenes","input_points","method","slots","partitions","balance","median_seconds",
               "input_points_per_second","speedup_vs_serial"]
    write_csv(OUTPUT / f"spark_scaling{label}.csv", columns, [[r[c] for c in columns] for r in results])


if __name__ == "__main__":
    main()
