"""Rebuild the patch files used in the paper from the public .mat scenes and the shipped split indices.

How the patches are built:

* windows of ws x ws pixels, positions = window top-left corner (row, col) in the (padded) scene;
* zero padding by ws // 2, except HSI-CNN/PaviaU, whose windows were cut without padding (border pixels skipped);
* raw sensor values (uint16 / int16), no rescaling;
* each window is flattened column by column to (ws*ws, B)
  (``[scene[y][x] for x in cols for y in rows]``);
* labels are ground truth - 1, shape (N, 1), int32;
* ``mean`` / ``std``: per pixel position and band over X_train (``np.mean(X_train, axis=0)``), shape (ws*ws, B);
* test_split1 (explanations, XAI evaluation) and test_split2 (accuracy) are the two halves of the shuffled test set.

Output: ``data/processed/{model}_{dataset}.h5`` with group ``window_size_{ws}_stride_1`` and the dataset names the
loaders read (X_train, y_train, positions_train, [X_valid, ...], X_test_split1, X_test_split2, mean, std).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from ..config import RAW_FILES, ExperimentConfig

SPLITS = ("train", "valid", "test_split1", "test_split2")
SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
CHUNK = 2048


def load_scene(dataset: str, raw_root: Path):
    """Return (cube (H, W, B) in its raw integer dtype, ground truth (H, W))."""
    spec = RAW_FILES[dataset]
    folder = Path(raw_root) / spec["dir"]
    cube_path, gt_path = folder / spec["cube"], folder / spec["gt"]
    for p in (cube_path, gt_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. See the README for download instructions.")
    return loadmat(cube_path)[spec["cube_key"]], loadmat(gt_path)[spec["gt_key"]]


def _windows(img: np.ndarray, pos: np.ndarray, ws: int) -> np.ndarray:
    """Cut windows at top-left positions and flatten them column by column: (N, ws*ws, ...)."""
    ar = np.arange(ws)
    rows = pos[:, 0, None] + ar                      # (N, ws)
    cols = pos[:, 1, None] + ar
    win = img[rows[:, None, :], cols[:, :, None]]    # (N, ws[col], ws[row], ...) -> column-major order
    return win.reshape(len(pos), ws * ws, *img.shape[2:])


def cut_patches(cube: np.ndarray, pos: np.ndarray, ws: int, padded: bool) -> np.ndarray:
    m = ws // 2
    scene = np.pad(cube, ((m, m), (m, m), (0, 0))) if padded else cube
    return _windows(scene, pos, ws)


def load_splits(name: str, splits_dir: Path = SPLITS_DIR) -> dict:
    path = Path(splits_dir) / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (split indices are part of the repository).")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _per_position_stats(dset, n: int) -> tuple[np.ndarray, np.ndarray]:
    """np.mean / np.std over axis 0, accumulated in float64 chunks (X_train can be several GB)."""
    s = np.zeros(dset.shape[1:], np.float64)
    for i in range(0, n, CHUNK):
        s += dset[i:i + CHUNK].astype(np.float64).sum(0)
    mean = s / n
    ss = np.zeros_like(mean)
    for i in range(0, n, CHUNK):
        d = dset[i:i + CHUNK].astype(np.float64) - mean
        ss += (d * d).sum(0)
    return mean, np.sqrt(ss / n)


def prepare(cfg: ExperimentConfig, splits_dir: Path = SPLITS_DIR) -> Path:
    spl = load_splits(cfg.name, splits_dir)
    ws, padded = int(spl["ws"]), bool(spl["padded"])
    cube, gt = load_scene(cfg.dataset, Path(cfg.data_dir) / "raw")
    m = ws // 2
    scene = np.pad(cube, ((m, m), (m, m), (0, 0))) if padded else cube
    gt_scene = np.pad(gt, m) if padded else gt

    out = cfg.h5_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        g = f.create_group(f"window_size_{ws}_stride_1")
        g.attrs["Description"] = cfg.dataset
        for split in SPLITS:
            if f"y_{split}" not in spl:
                continue
            pos, y = spl[f"positions_{split}"], spl[f"y_{split}"]
            centre = gt_scene[pos[:, 0] + m, pos[:, 1] + m].astype(np.int64) - 1
            if not np.array_equal(centre, y):
                raise RuntimeError(f"{cfg.name}/{split}: split labels do not match {cfg.dataset} ground truth. "
                                   "Is the right .mat file in data/raw?")
            X = g.create_dataset(f"X_{split}", shape=(len(pos), ws * ws, cube.shape[2]), dtype=cube.dtype)
            for i in range(0, len(pos), CHUNK):
                X[i:i + CHUNK] = _windows(scene, pos[i:i + CHUNK], ws)
            g.create_dataset(f"y_{split}", data=y.astype(np.int32)[:, None])
            g.create_dataset(f"positions_{split}", data=pos.astype(np.int32))
            if cfg.name == "hsicnn_paviau":
                g.create_dataset(f"labels_per_patch_{split}", data=_windows(gt_scene, pos, ws).astype(np.uint8))
        mean, std = _per_position_stats(g["X_train"], len(spl["y_train"]))
        g.create_dataset("mean", data=mean)
        g.create_dataset("std", data=std)

    sizes = {s: len(spl[f"y_{s}"]) for s in SPLITS if f"y_{s}" in spl}
    print(f"[prepare] {cfg.name}: ws={ws}, padded={padded}, {cube.shape[2]} bands, splits {sizes}")
    print(f"[prepare] wrote {out}")
    return out
