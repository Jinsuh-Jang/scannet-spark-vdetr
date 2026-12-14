"""Attribute paired validation recall changes to GT instances and retained points."""
import json

import numpy as np

from benchmark_spark import OUTPUT, write_csv
from check_density_results import CLASSES, OUT, bounds, iou
from density_data import CACHE, RATIOS, point_order, validation_scenes

NAMES = ("cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf",
         "picture", "counter", "desk", "curtain", "refrigerator", "shower curtain",
         "toilet", "sink", "bathtub", "garbage bin")


def instance_mapping(scene, xyz, gt):
    instance = np.load(CACHE / f"{scene}_ins_label.npy").ravel()
    semantic = np.load(CACHE / f"{scene}_sem_label.npy").ravel()
    if xyz.shape[0] != len(instance) or len(semantic) != len(instance):
        raise ValueError(f"Label length differs from cloud in {scene}")
    order = np.argsort(instance, kind="stable")
    instances, starts = np.unique(instance[order], return_index=True)
    labels = semantic[order[starts]]
    lower = np.minimum.reduceat(xyz[order], starts, axis=0)
    upper = np.maximum.reduceat(xyz[order], starts, axis=0)
    signature = np.column_stack(((lower+upper)/2, upper-lower, labels))
    mapping = []
    for box in gt:
        candidates = np.flatnonzero(
            (instances != 0) & np.all(np.isclose(signature, box, atol=2e-5, rtol=0), axis=1)
        )
        if len(candidates) != 1:
            raise ValueError(f"{scene}: GT bbox has {len(candidates)} matching instances")
        mapping.append(int(instances[candidates[0]]))
    if len(mapping) != len(set(mapping)):
        raise ValueError(f"{scene}: ambiguous GT to instance mapping")
    return instance, mapping


def matched_gt(scene, ratio, gt, threshold):
    with np.load(OUT / str(ratio) / f"{scene}.npz") as result:
        keep = result["kept_query_ids"]
        scores = result["objectness_prob"][keep]
        assert np.all(scores > 0.25) and np.all(scores[:-1] >= scores[1:])
        pred = bounds(result["box_corners"][keep])
        classes = result["sem_cls_logits"][keep].argmax(1)
    gt_bounds = gt[:, :3]-gt[:, 3:6]/2, gt[:, :3]+gt[:, 3:6]/2
    gt_classes = np.array([CLASSES.index(label) for label in gt[:, 6]])
    overlaps = iou(pred, gt_bounds)
    hits = np.zeros(len(gt), dtype=bool)
    for row, cls in zip(overlaps, classes):
        same_class = np.flatnonzero(gt_classes == cls)
        if len(same_class):
            best = same_class[np.argmax(row[same_class])]
            if row[best] >= threshold:
                hits[best] = True
    return hits


def group_stats(records):
    stats = {"gt": len(records)}
    for ratio in (50, 25):
        base = [r["detected_100"] for r in records]
        reduced = [r[f"detected_{ratio}"] for r in records]
        stats[f"lost_{ratio}"] = sum(b and not d for b,d in zip(base,reduced))
        stats[f"gained_{ratio}"] = sum(d and not b for b,d in zip(base,reduced))
    for ratio in RATIOS:
        stats[f"detected_{ratio}"] = sum(r[f"detected_{ratio}"] for r in records)
        stats[f"median_points_{ratio}"] = float(np.median([r[f"points_{ratio}"] for r in records]))
    return stats


def main():
    records = []
    for scene in validation_scenes():
        xyz = np.load(CACHE / f"{scene}_vert.npy")[:, :3]
        gt = np.load(CACHE / f"{scene}_bbox.npy")
        instance, mapping = instance_mapping(scene, xyz, gt)
        order = point_order(scene, len(xyz))
        counts = {
            ratio: np.bincount(instance[order[:len(xyz)*ratio//100]].astype(np.int64), minlength=int(instance.max())+1)
            for ratio in RATIOS
        }
        hits = {ratio: matched_gt(scene, ratio, gt, 0.50) for ratio in RATIOS}
        for idx, (inst, box) in enumerate(zip(mapping, gt)):
            row = dict(scene=scene, instance_id=inst, class_name=NAMES[CLASSES.index(box[6])],
                       box_volume_m3=float(box[3:6].prod()))
            for ratio in RATIOS:
                row[f"points_{ratio}"] = int(counts[ratio][inst])
                row[f"detected_{ratio}"] = int(hits[ratio][idx])
            records.append(row)
    totals = group_stats(records)
    expected = json.loads((OUT / "summary.json").read_text())["conditions"]
    for ratio in RATIOS:
        assert totals[f"detected_{ratio}"] == expected[str(ratio)]["tp50"]

    classes = {name: group_stats([r for r in records if r["class_name"]==name])
               for name in NAMES if any(r["class_name"]==name for r in records)}
    edges = np.quantile([r["box_volume_m3"] for r in records], [1/3, 2/3])
    size = {}
    for index, name in enumerate(("small", "medium", "large")):
        size[name] = group_stats([r for r in records if np.searchsorted(edges, r["box_volume_m3"], side="right")==index])
    medians = {}
    for ratio in (50, 25):
        for label, detected in (("lost",0), ("retained",1)):
            subset = [r for r in records if r["detected_100"] and r[f"detected_{ratio}"]==detected]
            medians[f"{ratio}_{label}"] = float(np.median([r[f"points_{ratio}"] for r in subset]))
    report = dict(metric="matched GT at IoU >= 0.50, fixed confidence > 0.25",
                  all=totals, by_class=classes, volume_bin_edges_m3=edges.tolist(),
                  by_gt_box_volume=size, median_reduced_points_of_originally_detected=medians)
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "objects.csv", list(records[0]), [r.values() for r in records])
    (OUTPUT / "objects_summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
