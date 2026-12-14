"""Shared validation manifest and the sampling rule used by the GPU run."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("SCANNET_CACHE", ROOT / "data"))
RATIOS = (100, 50, 25)
MANIFEST = ROOT / "manifest" / "validation100.json"


def validation_scenes():
    scenes = (ROOT / "scannetv2_val.txt").read_text().split()
    if len(scenes) != 312 or len(set(scenes)) != 312:
        raise ValueError("Expected 312 unique validation scenes")
    return scenes


def benchmark_subset():
    chosen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    official = set(validation_scenes())
    if len(set(chosen)) != len(chosen) or len(chosen) != 100 or not set(chosen) <= official:
        raise ValueError("The experiment must use the 100 registered validation scenes")
    return chosen


def point_order(scene, size):
    seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(size)
