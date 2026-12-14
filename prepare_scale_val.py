"""Acquire only the official ScanNetV2 validation geometry used for ETL scaling."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
from time import sleep
from urllib.request import urlopen

import numpy as np

from density_data import CACHE, ROOT, validation_scenes

SCALE = ROOT / "scale_validation"
PROCESSED = SCALE / "xyzrgb"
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
    target = PROCESSED / f"{scene}_vert.npy"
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


def main():
    if not BASE.startswith("https://"):
        raise SystemExit("Set SCANNET_V2_SCANS_URL to the HTTPS scans directory from your licensed ScanNet downloader.")
    original = set(validation_scenes())
    official = sorted(set((ROOT / "scannetv2_val.txt").read_text().split()))
    if len(official) != 312 or not original <= set(official):
        raise ValueError("Official validation split check failed")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    new = [scene for scene in official if scene not in original]
    # Keep BLAS from spawning threads inside each download/preparation job (set in the launcher).
    downloaded = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = {pool.submit(prepare, scene): scene for scene in new}
        for count, task in enumerate(as_completed(pending), 1):
            downloaded += task.result()
            if count % 20 == 0 or count == len(new):
                print(f"{count}/{len(new)} additional validation scenes prepared", flush=True)
    paths = {scene: (CACHE if scene in original else PROCESSED) / f"{scene}_vert.npy" for scene in official}
    report = {
        "validation_scenes": len(paths), "existing_scenes": len(original), "new_scenes": len(new),
        "new_raw_bytes": downloaded, "xyzrgb_bytes": sum(p.stat().st_size for p in paths.values()),
        "points": sum(np.load(p, mmap_mode="r", allow_pickle=False).shape[0] for p in paths.values()),
        "source": "ScanNet v2 (authorized access required)", "downloaded_types": ["_vh_clean_2.ply", ".txt"],
        "scenes": official,
    }
    (SCALE / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "scenes"}, flush=True)


if __name__ == "__main__":
    main()
