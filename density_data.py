"""Shared validation manifest and the sampling rule used by the GPU run."""
import hashlib
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("SCANNET_CACHE", ROOT / "data"))
RATIOS = (100, 50, 25)


def validation_scenes():
    scenes = (ROOT / "scannetv2_val.txt").read_text().split()
    if len(scenes) != 312 or len(set(scenes)) != 312:
        raise ValueError("Expected 312 unique validation scenes")
    return scenes


def point_order(scene, size):
    seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(size)
