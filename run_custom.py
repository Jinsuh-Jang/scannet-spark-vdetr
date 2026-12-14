"""Detect objects in local XYZRGB scenes; evaluate recall if boxes are supplied."""
import argparse
from pathlib import Path

import numpy as np

from analyze_density_objects import NAMES
from benchmark_spark import scene_metrics, write_csv
from check_density_results import CLASSES, bounds, iou, matched_indices
from density_data import RATIOS, ROOT


def read_inputs(folder, ratios):
    scenes = sorted(p.name[:-9] for p in folder.glob("*_vert.npy"))
    if not scenes or not all(scenes):
        raise ValueError("Expected <scene>_vert.npy in the input directory")
    labels = {}
    for scene in scenes:
        x = np.load(folder / f"{scene}_vert.npy", mmap_mode="r")
        if (x.ndim != 2 or x.shape[1] != 6 or x.dtype.kind not in "fiu"
                or len(x) * min(ratios) // 100 < 2 or not np.isfinite(x).all()
                or x[:, 3:].min() < 0 or x[:, 3:].max() > 255):
            raise ValueError(f"{scene}: expected finite N x 6 XYZRGB with RGB in [0,255] and enough points")
        path = folder / f"{scene}_bbox.npy"
        if path.exists():
            gt = np.load(path)
            if (gt.ndim != 2 or gt.shape[1] != 7 or gt.dtype.kind not in "fiu"
                    or not np.isfinite(gt).all() or (gt[:, 3:6] <= 0).any()
                    or not np.isin(gt[:, 6], CLASSES).all()):
                raise ValueError(f"{scene}: invalid GT dimensions, extents or NYU40 IDs")
            labels[scene] = gt.astype(np.float64)
    if labels and len(labels) != len(scenes):
        raise ValueError("Provide boxes for every scene or use a separate directory for unlabeled scenes")
    return scenes, labels


def export(folder, out, ratios, scenes, labels):
    rows, boxes, objects = [], [], []
    for scene in scenes:
        for _, pct, points, occupied in scene_metrics(scene, folder, ratios):
            with np.load(out / str(pct) / f"{scene}.npz") as z:
                if points != int(z["input_points"]):
                    raise ValueError(f"{scene}: inconsistent input count")
                keep = z["kept_query_ids"]
                lo, hi = bounds(z["box_corners"][keep])
                scores = z["objectness_prob"][keep]
                classes = z["sem_cls_logits"][keep].argmax(1)
            for c, score, center, extent in zip(classes, scores, (lo+hi)/2, hi-lo):
                boxes.append((scene, pct, NAMES[c], CLASSES[c], score, *center, *extent))
            row = [scene, pct, points, occupied, len(keep)]
            if labels:
                gt = labels[scene]
                ids = gt[:, 6]
                overlap = iou((lo, hi), (gt[:, :3]-gt[:, 3:6]/2, gt[:, :3]+gt[:, 3:6]/2))
                hits = [set(matched_indices(overlap, np.asarray(CLASSES)[classes], ids, t))
                        for t in (0.25, 0.50)]
                row.extend((len(gt), len(hits[0]), len(hits[1])))
                for i, label in enumerate(ids):
                    objects.append((scene, pct, i, NAMES[CLASSES.index(label)], int(i in hits[0]), int(i in hits[1])))
            rows.append(row)

    columns = ["points", "occupied_voxels_5cm", "detections"]
    if labels:
        columns.extend(["gt", "tp25", "tp50"])
        write_csv(out / "objects.csv", ["scene", "density_percent", "gt_index", "class_name",
                  "detected_25iou", "detected_50iou"], objects)
    write_csv(out / "boxes.csv", ["scene", "density_percent", "class_name", "nyu40id", "objectness",
              "cx", "cy", "cz", "dx", "dy", "dz"], boxes)
    write_csv(out / "scenes.csv", ["scene", "density_percent", *columns], rows)
    totals = []
    for pct in ratios:
        sums = [sum(r[k] for r in rows if r[1] == pct) for k in range(2, 2+len(columns))]
        if labels:
            gt, tp25, tp50 = sums[-3:]
            sums.extend([tp25/gt, tp50/gt] if gt else ["", ""])
        totals.append([pct, *sums])
    metrics = ["recall25", "recall50"] if labels else []
    write_csv(out / "summary.csv", ["density_percent", *columns, *metrics], totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory with *_vert.npy and optional *_bbox.npy")
    parser.add_argument("--densities", type=int, nargs="+", default=RATIOS, metavar="PERCENT")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if len(set(args.densities)) != len(args.densities) or not all(1 <= p <= 100 for p in args.densities):
        parser.error("Use unique integer percentages from 1 to 100")
    if args.out.exists() or (ROOT / "val312_density_predictions") in args.out.resolve().parents:
        parser.error("Choose a new output directory outside the official results")
    scenes, labels = read_inputs(args.folder, args.densities)
    from infer_density import run_inference
    args.out.mkdir(parents=True)
    run_inference(scenes, args.folder, args.out, args.densities)
    export(args.folder, args.out, args.densities, scenes, labels)
    print("Saved", args.out / "summary.csv")


if __name__ == "__main__":
    main()
