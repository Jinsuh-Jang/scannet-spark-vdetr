"""Verify all val100 forward outputs and compare detections at fixed confidence."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from density_data import CACHE, validation_scenes

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'val100_density_predictions'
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


def true_positives(ious,classes,gt_classes,threshold):
    used = set()
    for row,cls in zip(ious,classes):  # ordered by descending confidence
        candidates = np.where(gt_classes==cls)[0]
        if len(candidates):
            best = candidates[np.argmax(row[candidates])]
            if row[best] >= threshold:
                used.add(int(best))
    return len(used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-cache', action='store_true', help='Also verify separate reference detections in SCANNET_CACHE')
    options = parser.parse_args()
    scenes = validation_scenes()
    ratios = ('cached100',100,50,25) if options.compare_cache else (100,50,25)
    totals = {k:dict(gt=0,detections=0,tp25=0,tp50=0,points=0) for k in ratios}
    agree = 0
    for scene in scenes:
        gt = np.load(CACHE/f'{scene}_bbox.npy')
        gt_classes = np.array([CLASSES.index(v) for v in gt[:,6]])
        gt_bounds = gt[:,:3]-gt[:,3:6]/2, gt[:,:3]+gt[:,3:6]/2
        n = len(np.load(CACHE/f'{scene}_vert.npy',mmap_mode='r'))
        if options.compare_cache:
            info = json.loads((CACHE/f'{scene}_summary.json').read_text())
            assert info['checkpoint_sha256']==SHA and info.get('sampled_input_points',info.get('input_points'))==n
        for pct,row in totals.items():
            if pct=='cached100':
                with np.load(CACHE/f'{scene}_predictions.npz') as z:
                    corners,classes,scores = z['box_corners'].reshape(-1,8,3),z['class_ids'],z['scores']
                points = n
            else:
                with np.load(OUT/str(pct)/f'{scene}.npz') as z:
                    assert str(z['scene'])==scene and str(z['sha256'])==SHA and int(z['percent'])==pct
                    points = int(z['input_points'])
                    assert points==n*pct//100 and int(z['original_points'])==n
                    assert z['sem_cls_logits'].shape==(1024,18) and z['box_corners'].shape==(1024,8,3)
                    assert all(np.isfinite(z[k]).all() for k in ('objectness_prob','box_corners','sem_cls_logits'))
                    keep = z['kept_query_ids']
                    corners,classes,scores = z['box_corners'][keep],z['sem_cls_logits'][keep].argmax(1),z['objectness_prob'][keep]
            assert np.all(scores>0.25) and np.all(np.diff(scores)<=0)
            pred = bounds(corners)
            overlaps = iou(pred,gt_bounds)
            row['gt']+=len(gt)
            row['points']+=points
            row['detections']+=len(classes)
            row['tp25']+=true_positives(overlaps,classes,gt_classes,0.25)
            row['tp50']+=true_positives(overlaps,classes,gt_classes,0.50)
            if pct=='cached100':
                cached,cached_cls = pred,classes
            if pct==100 and options.compare_cache:
                cross = iou(pred,cached)
                eligible = (cross>=0.50) & (classes[:,None]==cached_cls)
                a,b = linear_sum_assignment(-eligible.astype('float64'))
                agree += int(eligible[a,b].sum())
    for row in totals.values():
        row['recall25'] = row['tp25']/row['gt']
        row['recall50'] = row['tp50']/row['gt']
    report = dict(validation_scenes=len(scenes),official_validation_size=312,
                  checkpoint_sha256=SHA,official_repo_commit='9062d75fe2c91e5d4a771b5325483fc330a3e827',
                  backend='PyTorch sparse on one GPU; deterministic voxel representative and FPS tie order',
                  sampling='per-scene SHA256 first 8 bytes little-endian / numpy default_rng permutation, nested prefixes; original point order retained',
                  metric='micro detection recall across selected validation scenes at fixed objectness; same class, one-to-one GT matching',
                  confidence_gt=0.25,nms_iou=0.25,conditions=totals)
    if options.compare_cache:
        report['same_class_pairs_to_cached100_iou_ge_050'] = agree
    text = json.dumps(report,indent=2)
    (OUT/'summary.json').write_text(text+'\n')
    print(text)


if __name__=='__main__':
    main()
