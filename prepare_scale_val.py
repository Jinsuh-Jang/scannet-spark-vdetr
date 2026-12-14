"""Acquire only the official ScanNetV2 validation geometry for the detector and ETL."""
import os
import shutil
import sys
from time import sleep
from urllib.request import urlopen

import numpy as np

from density_data import ROOT, CACHE

SCALE = ROOT / "scale_validation"
RAW = SCALE / "raw"
BASE = os.environ.get("SCANNET_V2_SCANS_URL", "").rstrip("/")
sys.path.insert(0, str(ROOT / "runtime_pkgs"))
from plyfile import PlyData


def download(url, path):
    if path.is_file():
        return path.stat().st_size
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=40) as response, tmp.open("wb") as handle:
                count = response.headers.get("Content-Length")
                shutil.copyfileobj(response, handle, length=1024**2)
            size = tmp.stat().st_size
            if not size or (count and size != int(count)):
                raise OSError(f"Incomplete response for {url}")
            tmp.replace(path)
            return size
        except OSError:
            if attempt == 2:
                raise
            sleep(2**attempt)


def prepare(scene):
    base = RAW / scene
    base.mkdir(parents=True, exist_ok=True)
    ply = base / f"{scene}_vh_clean_2.ply"
    metadata = base / f"{scene}.txt"
    size = sum(download(f"{BASE}/{scene}/{file.name}", file) for file in (ply, metadata))
    target = CACHE / f"{scene}_vert.npy"
    if not target.is_file():
        vertex = PlyData.read(ply)["vertex"].data
        cloud = np.column_stack([vertex[name] for name in ("x", "y", "z", "red", "green", "blue")]).astype(np.float32)
        alignment, = [line.split("=", 1)[1] for line in metadata.read_text(encoding="utf-8").splitlines()
                      if line.startswith("axisAlignment ")]
        matrix = np.fromstring(alignment, sep=" ", dtype=np.float64).reshape(4, 4)
        homogeneous = np.ones((len(cloud), 4), dtype=np.float64)
        homogeneous[:, :3] = cloud[:, :3]
        cloud[:, :3] = (homogeneous @ matrix.T)[:, :3]
        if not len(cloud) or not np.isfinite(cloud).all():
            raise ValueError(f"Invalid points for {scene}")
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as handle:
            np.save(handle, cloud, allow_pickle=False)
        os.replace(tmp, target)
    return size
