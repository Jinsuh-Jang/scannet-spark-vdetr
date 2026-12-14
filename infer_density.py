"""Single-GPU V-DETR inference on the complete ScanNetV2 validation split."""
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [os.environ.get('VDETR_ROOT', str(ROOT/'V-DETR')), str(ROOT/'runtime_pkgs')]
from datasets.scannet import ScannetDatasetConfig, MEAN_COLOR_RGB
from models.model_vdetr import ModelVDETR, build_decoder
from utils.nms import nms_3d_faster_samecls
from val_sparse import SparseResNetFPN
from density_data import CACHE, RATIOS, point_order, validation_scenes

SHA = 'e89fc150a7229b7ca92694ecf3d3af3021f735cbf4483627bd97c6407e1707ed'


class LocalVDETR(ModelVDETR):
    def __init__(self, args, config, state):
        # Construct the official detector and decoder. Sparse weights are
        # consumed by SparseResNetFPN under the original checkpoint names.
        super().__init__(None, None, build_decoder(args,config), config,
                         encoder_dim=args.enc_dim,decoder_dim=args.dec_dim,
                         num_queries=args.nqueries,querypos_mlp=True,minkowski=False,
                         voxel_size=args.voxel_size,npoint=args.preenc_npoints,
                         proj_nohid=args.proj_nohid,args=args)
        sparse = {k:v for k,v in state.items() if k.startswith(('pre_encoder.', 'up_block_', 'out_block_'))}
        dense = {k:v for k,v in state.items() if k not in sparse and k != 'pos_embedding.gauss_B'}
        self.load_state_dict(dense, strict=True)
        self.sparse = SparseResNetFPN(sparse,'cuda:0')

    def run_encoder(self, point_clouds):
        return self.sparse(point_clouds[0],self.voxel_size,self.npoint)


def run_inference(scenes, cache, out, ratios):
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU via CUDA_VISIBLE_DEVICES.')
    ckpt = Path(os.environ.get('VDETR_CHECKPOINT', ROOT/'scannet_540ep.pth'))
    with ckpt.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Unexpected V-DETR checkpoint hash')
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(ckpt,map_location='cpu',weights_only=False)
    config = ScannetDatasetConfig()
    model = LocalVDETR(checkpoint['args'],config,checkpoint['model']).cuda().eval()
    del checkpoint
    print(f'{torch.cuda.get_device_name(0)} | {len(scenes)} scenes | official weights {SHA[:12]}',flush=True)
    for scene in scenes:
        cloud = np.load(cache/f'{scene}_vert.npy')[:, :6].astype(np.float32)
        if not np.isfinite(cloud).all():
            raise ValueError(f'Invalid input {scene}')
        cloud[:,3:] = (cloud[:,3:]-MEAN_COLOR_RGB)/256.
        order = point_order(scene, len(cloud))
        for pct in ratios:
            folder = out/str(pct)
            folder.mkdir(parents=True,exist_ok=True)
            target = folder/f'{scene}.npz'
            if target.exists():
                continue
            started = time.perf_counter()
            n = len(cloud)*pct//100
            selected = cloud if pct==100 else cloud[np.sort(order[:n])]
            if not n or np.any(np.ptp(selected[:, :3], axis=0) == 0):
                raise ValueError(f'{scene} at {pct}% needs points spanning all three axes')
            pts = torch.from_numpy(selected).cuda().unsqueeze(0)
            inputs = dict(point_clouds=pts,point_cloud_dims_min=pts[:,:,:3].amin(1),
                          point_cloud_dims_max=pts[:,:,:3].amax(1))
            with torch.inference_mode():
                result = model(inputs)['outputs']
                raw = {k:result[k][0].cpu().numpy() for k in ('sem_cls_logits','objectness_prob','box_corners')}
            del result
            if not all(np.isfinite(v).all() for v in raw.values()):
                raise ValueError(f'Nonfinite output {scene} {pct}')
            corners = raw['box_corners']
            cls = raw['sem_cls_logits'].argmax(-1)
            scores = raw['objectness_prob']
            boxes = np.column_stack([corners.min(1),corners.max(1),scores,cls]).astype(np.float64)
            keep = np.asarray(nms_3d_faster_samecls(boxes,0.25))
            keep = keep[scores[keep]>0.25]
            elapsed = time.perf_counter()-started
            tmp = target.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, scene=scene,percent=pct,input_points=n,original_points=len(cloud),
                                    sha256=SHA,seconds=elapsed,kept_query_ids=keep,**raw)
            os.replace(tmp,target)
            print(f'{scene} {pct}%: {n} points, {len(keep)} detections, {elapsed:.2f}s',flush=True)


if __name__=='__main__':
    out = Path(os.environ.get('SCANNET_PREDICTIONS', ROOT/'val312_density_predictions'))
    run_inference(validation_scenes(), CACHE, out, RATIOS)
