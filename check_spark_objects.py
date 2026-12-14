"""Use Spark SQL to verify paired GT detection transitions and point counts."""
import json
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
        paths = {name: Path(csv_staging.name) / name for name in ("objects.csv", "scene_voxels.csv")}
        for name, path in paths.items():
            copyfile(OUTPUT / name, path)
        metadata = "scene string, instance_id int, class_name string, box_volume_m3 double"
        measures = ", ".join(f"points_{r} int, detected_{r} int" for r in (100, 50, 25))
        objects = (spark.read.option("header", "true").schema(f"{metadata}, {measures}")
                   .csv(paths["objects.csv"].as_uri()))
        scenes = (spark.read.option("header", "true")
                  .schema("scene string, density_percent int, points long, occupied_voxels_5cm long")
                  .csv(paths["scene_voxels.csv"].as_uri())
                  .where("density_percent = 100").select("scene"))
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
        plan = grouped._jdf.queryExecution().executedPlan().toString()
        (OUTPUT / "spark_sql_objects_plan.txt").write_text(plan + "\n", encoding="utf-8")
        print(f"Spark SQL verified all {len(rows)} classes and {sum(row.gt for row in rows)} GT objects.")
    finally:
        spark.stop()
        csv_staging.cleanup()


if __name__ == "__main__":
    main()
