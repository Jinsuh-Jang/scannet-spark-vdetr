"""Use Spark SQL to verify paired GT detection transitions and point counts."""
import json
import csv
import re
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from benchmark_spark import OUTPUT, RUNTIME, write_csv


def main():
    sys.path.insert(0, str(RUNTIME))
    from pyspark.sql import SparkSession, functions as F

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[4]").appName("ScanNetObjectValidation")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    csv_staging = TemporaryDirectory(prefix="course410_objects_")
    try:
        # Use plain file paths in an ASCII staging directory for Hadoop on Windows.
        voxel_file = "scaling_scene_voxels_312.csv"
        paths = {name: Path(csv_staging.name) / name for name in ("objects.csv", voxel_file)}
        for name, path in paths.items():
            copyfile(OUTPUT / name, path)
        metadata = "scene string, instance_id int, class_name string, box_volume_m3 double"
        measures = ", ".join(f"points_{r} int, detected_{r} int" for r in (100, 50, 25))
        objects = (spark.read.option("header", "true").schema(f"{metadata}, {measures}")
                   .csv(paths["objects.csv"].as_uri()))
        voxels = (spark.read.option("header", "true")
                  .schema("scene string, density_percent int, points long, occupied_voxels_5cm long")
                  .csv(paths[voxel_file].as_uri()))
        scenes = voxels.where("density_percent = 100").select("scene")
        official = set((OUTPUT.parent / "scannetv2_val.txt").read_text().split())
        if len(official) != 312 or any(
                {r.scene for r in voxels.filter(F.col("density_percent")==p).select("scene").collect()} != official
                for p in (100,50,25)) or voxels.count() != 936:
            raise ValueError("Incomplete validation grid")
        sums = voxels.groupBy("density_percent").agg(F.sum("points").alias("points"),
                 F.sum("occupied_voxels_5cm").alias("occupied_voxels_5cm")).orderBy(F.desc("density_percent"))
        grouped_rows = sums.collect()
        with paths[voxel_file].open(encoding="utf-8-sig") as source:
            saved = list(csv.DictReader(source))
        for row in grouped_rows:
            for field in ("points", "occupied_voxels_5cm"):
                if row[field] != sum(int(x[field]) for x in saved if int(x["density_percent"])==row.density_percent):
                    raise ValueError(field)
        write_csv(OUTPUT / "spark_density_312.csv",grouped_rows[0].asDict().keys(),grouped_rows)
        data = objects.join(F.broadcast(scenes), on="scene", how="inner")
        checks = [F.count("*").alias("gt")]
        for ratio in (100, 50, 25):
            checks.extend([F.sum(f"detected_{ratio}").alias(f"detected_{ratio}"),
                           F.expr(f"percentile(points_{ratio}, 0.5)").alias(f"median_points_{ratio}")])
            if ratio != 100:
                for old, new, label in ((1, 0, "lost"), (0, 1, "gained")):
                    transition = (F.col("detected_100") == old) & (F.col(f"detected_{ratio}") == new)
                    checks.append(F.sum(transition.cast("int")).alias(f"{label}_{ratio}"))
        grouped = data.groupBy("class_name").agg(*checks).orderBy("class_name")
        rows = grouped.collect()
        expected = json.loads((OUTPUT / "objects_summary.json").read_text())["by_class"]
        actual = {row.class_name: {k: v for k,v in row.asDict().items() if k != "class_name"} for row in rows}
        if actual != expected:
            raise ValueError("Spark SQL class/GT transitions or median point counts differ")
        write_csv(OUTPUT / "spark_objects_by_class.csv", rows[0].asDict().keys(), rows)
        for frame, name in [(grouped, "objects"),(sums,"density_312")]:
            plan = frame._jdf.queryExecution().executedPlan().toString()
            plan = re.sub(r"file:/[^\]]+?\]", "file:/temporary/input.csv]", plan)
            (OUTPUT / f"spark_sql_{name}_plan.txt").write_text(plan.rstrip() + "\n", encoding="utf-8")
        print(f"Spark SQL verified all {len(rows)} classes and {sum(row.gt for row in rows)} GT objects.")
    finally:
        spark.stop()
        csv_staging.cleanup()


if __name__ == "__main__":
    main()
