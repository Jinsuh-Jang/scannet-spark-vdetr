"""Verify all 936 outputs and compare detections at fixed confidence."""
from pathlib import Path
import csv
import os
import json
import numpy as np
from density_data import CACHE, validation_scenes

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('SCANNET_PREDICTIONS', ROOT/'val312_density_predictions'))
CLASSES = [3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36,39]
SHA = 'e89fc150a7229b7ca92694ecf3d3af3021f735cbf4483627bd97c6407e1707ed'


def bounds(corners):
    xyz = corners[..., [0,2,1]].astype('float64')
    xyz[...,2] *= -1  # camera -> upright ScanNet depth space
    return xyz.min(1), xyz.max(1)


def iou(a,b):
    lo,hi = a
    other_lo,other_hi = b
    inter = (np.minimum(hi[:,None],other_hi)-np.maximum(lo[:,None],other_lo)).clip(0).prod(2)
    union = (hi-lo).prod(1)[:,None]+(other_hi-other_lo).prod(1)-inter
    return inter/np.maximum(union,1e-15)


def matched_indices(ious,classes,gt_classes,threshold):
    used = set()
    for row,cls in zip(ious,classes):  # ordered by descending confidence
        candidates = np.where(gt_classes==cls)[0]
        if len(candidates):
            best = candidates[np.argmax(row[candidates])]
            if row[best] >= threshold:
                used.add(int(best))
    return sorted(used)


def true_positives(ious, classes, gt_classes, threshold):
    return len(matched_indices(ious, classes, gt_classes, threshold))


def main():
    scenes = validation_scenes()
    rows = []
    for pct in (100,50,25):
        if {f.stem for f in (OUT/str(pct)).glob("*.npz")} != set(scenes):
            raise ValueError(f"Expected exactly 312 predictions at {pct}%")
    for scene in scenes:
        gt = np.load(CACHE/f'{scene}_bbox.npy')
        gt_classes = np.array([CLASSES.index(v) for v in gt[:,6]])
        gt_bounds = gt[:,:3]-gt[:,3:6]/2, gt[:,:3]+gt[:,3:6]/2
        n = len(np.load(CACHE/f'{scene}_vert.npy',mmap_mode='r'))
        for pct in (100,50,25):
            with np.load(OUT/str(pct)/f'{scene}.npz') as z:
                assert str(z['scene'])==scene and str(z['sha256'])==SHA and int(z['percent'])==pct
                points = int(z['input_points'])
                assert points==n*pct//100 and int(z['original_points'])==n
                logits, corners, scores = z['sem_cls_logits'], z['box_corners'], z['objectness_prob']
                assert logits.shape==(1024,18) and corners.shape==(1024,8,3) and scores.shape==(1024,)
                assert all(np.isfinite(x).all() for x in (scores,corners,logits))
                keep = z['kept_query_ids']
                assert len(np.unique(keep)) == len(keep) and np.all((0 <= keep) & (keep < len(scores)))
                corners,classes,scores = corners[keep],logits[keep].argmax(1),scores[keep]
            assert np.all(scores>0.25) and np.all(np.diff(scores)<=0)
            overlaps = iou(bounds(corners),gt_bounds)
            rows.append(dict(scene=scene, density_percent=pct, points=points, gt=len(gt),
                             detections=len(classes), tp25=true_positives(overlaps,classes,gt_classes,0.25),
                             tp50=true_positives(overlaps,classes,gt_classes,0.50)))
    totals = {}
    for pct in (100,50,25):
        row = {k:sum(v[k] for v in rows if v["density_percent"] == pct)
               for k in ("points","gt","detections","tp25","tp50")}
        row['recall25'] = row['tp25']/row['gt']
        row['recall50'] = row['tp50']/row['gt']
        totals[pct] = row
    report = dict(validation_scenes=len(scenes),official_validation_size=312,
                  checkpoint_sha256=SHA,official_repo_commit='9062d75fe2c91e5d4a771b5325483fc330a3e827',
                  backend='PyTorch sparse on one GPU; deterministic voxel representative and FPS tie order',
                  sampling='per-scene SHA256 first 8 bytes little-endian / numpy default_rng permutation, nested prefixes; original point order retained',
                  metric='micro recall; match each prediction to its highest-IoU same-class GT, count each GT at most once',
                  confidence_gt=0.25,nms_iou=0.25,conditions=totals)
    with (OUT/'scenes.csv').open('w',encoding='utf-8',newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(report,indent=2)
    (OUT/'summary.json').write_text(text+'\n')
    print(text)


if __name__=='__main__':
    main()
