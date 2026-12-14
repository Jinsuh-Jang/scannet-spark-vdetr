"""Shared scene ETL for the sequential baseline and Spark mapPartitions."""
import csv
import json
import sys

import numpy as np

from density_data import CACHE, RATIOS, ROOT, point_order

OUTPUT = ROOT / "density_analysis"
RUNTIME = ROOT / "runtime_pkgs"


def scene_metrics(scene, cache=CACHE, ratios=RATIOS):
    source = cache / f"{scene}_vert.npy"
    cloud = np.load(source, allow_pickle=False)
    if cloud.ndim != 2 or cloud.shape[1] < 6 or not len(cloud) or not np.isfinite(cloud[:, :6]).all():
        raise ValueError(f"Invalid XYZRGB array for {scene}")
    # The origin is the ScanNet XYZ frame. Shifting integer keys is lossless.
    grid = np.floor(cloud[:, :3].astype(np.float64) / 0.05).astype(np.int64)
    grid -= grid.min(axis=0)
    keys = np.ravel_multi_index(grid.T, grid.max(axis=0) + 1)
    order = point_order(scene, len(cloud))
    rows = []
    for ratio in ratios:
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


if __name__ == "__main__":
    if sys.argv[1:] != ["--partition"]:
        raise SystemExit("Run sweep_spark.py to benchmark the ETL pipeline.")
    for row in partition_metrics(line.strip() for line in sys.stdin if line.strip()):
        print(json.dumps(row))
