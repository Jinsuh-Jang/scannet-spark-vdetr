"""Batch-one PyTorch implementation of the sparse operations used by scannet_540ep.

Coordinates are integer voxel indices at the current stride. Kernel offsets use
MinkowskiEngine's HYPER_CUBE ordering (x fastest). Coordinate order and FPS ties
may differ between this backend and the original CUDA hash table.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from numba import njit


def pack(xyz):
    # Signed fields, XYZ lexicographic order; indoor coordinates fit comfortably.
    x, y, z = (xyz.long() + (1 << 19)).unbind(1)
    return (x << 40) + (y << 20) + z


def unpack(keys):
    mask = (1 << 20) - 1
    return torch.stack((keys >> 40, (keys >> 20) & mask, keys & mask), 1) - (1 << 19)


class Grid:
    def __init__(self, keys):
        self.keys = keys
        self.xyz = unpack(keys)
        self.maps = {}

    def down(self):
        return Grid(torch.unique(pack(self.xyz // 2), sorted=True))

    def pairs(self, dest, size, stride):
        tag = (dest, size, stride)
        if tag not in self.maps:
            center = pack(dest.xyz * stride)
            pairs = []
            for k in range(size ** 3):
                x, y, z = k % size, k // size % size, k // size ** 2
                shift = size // 2 if size % 2 else 0
                key = center + ((x-shift) << 40) + ((y-shift) << 20) + (z-shift)
                idx = torch.searchsorted(self.keys, key).clamp_max(len(self.keys)-1)
                dst = torch.where(self.keys[idx] == key)[0]
                pairs.append((idx[dst], dst))
            self.maps[tag] = pairs
        return self.maps[tag]


def conv(feat, pairs, weights, count, transpose=False):
    result = feat.new_zeros((count, weights.shape[-1]))
    for k, (src, dst) in enumerate(pairs):
        if transpose:
            src, dst = dst, src
        if len(src):
            # Indices are unique within each offset.
            result.index_add_(0, dst, feat.index_select(0, src) @ weights[k])
    return result


@njit(cache=True)
def fps(points, count):
    """PointNet++ farthest-first sampling, including its near-origin exclusion."""
    n = len(points)
    smallest = np.full(n, np.float32(1e10))
    valid = (points[:, 0]**2 + points[:, 1]**2 + points[:, 2]**2) > 1e-3
    out = np.zeros(count, dtype=np.int64)
    for j in range(1, count):
        p = points[out[j-1]]
        best, idx = -1.0, 0
        for k in range(n):
            if valid[k]:
                a, b, c = points[k, 0]-p[0], points[k, 1]-p[1], points[k, 2]-p[2]
                smallest[k] = min(smallest[k], a*a + b*b + c*c)
                if smallest[k] > best:
                    best, idx = smallest[k], k
        out[j] = idx
    return out


class SparseResNetFPN:
    def __init__(self, weights, device):
        self.w = {k:v.to(device) for k,v in weights.items()}
        self.used = set()

    def weight(self, name):
        self.used.add(name)
        return self.w[name]

    def bn(self, x, prefix):
        p = prefix + '.bn.'
        return F.batch_norm(x, self.weight(p+'running_mean'), self.weight(p+'running_var'),
                            self.weight(p+'weight'), self.weight(p+'bias'), training=False)

    def apply_conv(self, x, src, dst, name, size, stride=1, up=False):
        pairs = dst.pairs(src,size,stride) if up else src.pairs(dst,size,stride)
        return conv(x, pairs, self.weight(name+'.kernel'), len(dst.keys), up)

    def __call__(self, cloud, voxel_size, count):
        coords = torch.floor(cloud[:, :3] / voxel_size).long()
        if coords.abs().max().item() >= (1<<18):
            raise ValueError('Coordinate outside supported indoor range')
        keys = pack(coords)
        order = keys.argsort(stable=True)
        ordered = keys[order]
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[1:] = ordered[1:] != ordered[:-1]
        indices = order[first]
        g = Grid(ordered[first])
        child = g.down()
        x = self.apply_conv(cloud[indices], g, child, 'pre_encoder.conv1', 3, 2)
        x = self.bn(x, 'pre_encoder.norm1').relu_()
        g = child
        stages = []
        for stage, blocks in enumerate((3, 4, 6, 3), 1):
            for block in range(blocks):
                p = f'pre_encoder.layer{stage}.{block}.'
                stride = 2 if block == 0 else 1
                dest = g.down() if stride == 2 else g
                residual = x
                y = self.apply_conv(x,g,dest,p+'conv1',3,stride)
                y = self.bn(y,p+'norm1').relu_()
                y = self.apply_conv(y,dest,dest,p+'conv2',3)
                y = self.bn(y,p+'norm2')
                if stride == 2:
                    residual = self.apply_conv(x,g,dest,p+'downsample.0',1,2)
                    residual = self.bn(residual,p+'downsample.1')
                x = (y+residual).relu_()
                g = dest
            stages.append((g,x))
        for i in (3,2,1):
            dest, skip = stages[i-1]
            p = f'up_block_{i}.'
            x = self.apply_conv(x,g,dest,p+'0',2,2,True)
            x = F.elu(self.bn(x,p+'1'))
            x = self.apply_conv(x,dest,dest,p+'3',3)
            x = skip + F.elu(self.bn(x,p+'4'))
            g = dest
        x = self.apply_conv(x,g,g,'out_block_0.0',3)
        x = F.elu(self.bn(x,'out_block_0.1'))
        unused = set(self.w)-self.used
        if any(not k.endswith('.num_batches_tracked') for k in unused):
            raise ValueError(f'Unconsumed backbone state: {unused}')
        xyz = g.xyz.float() * (4 * voxel_size)
        idx = torch.from_numpy(fps(xyz.cpu().numpy(), count)).to(x.device)
        # Remove references to per-forward maps (including within-grid cycles).
        for grid, _ in stages:
            grid.maps.clear()
        return xyz[idx][None], x[idx][:,None], idx[None]
