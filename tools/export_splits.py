"""Author-only tool: export the train/valid/test split indices from the paper's HDF5 files.

The HDF5 files are too large and partly derived from third-party data, so the repository ships only *which* pixels
went into which split:
``splits/{model}_{dataset}.npz``. ``python main.py prepare`` rebuilds the patch files from the public .mat scenes and
these indices.

Usage (needs the paper's data files, so only the author can run it):
    python tools/export_splits.py --source-dir <folder with the HDF5 files> --raw-dir data/raw

The tool checks that every exported label equals the ground truth at the window centre and that a sample of the stored
patches is rebuilt bit-for-bit from the .mat cube.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaiband.data.prepare import SPLITS, cut_patches, load_scene  # noqa: E402

# HDF5 files used for the paper, relative to --source-dir.
SOURCE_FILES = {
    "hsicnn_paviau": "PaviaU/single_label_patch_data_3__HSI_CNN_data_full_patch_labels_no_mapping01_Oct_2024_18_37_30_test_split.hdf5",
    "hsicnn_salinas": "Salinas/HSI-CNN_Split_Testset/single_label_patch_data_3_test_size_25%_date_06_Feb_2025_17_51_21_HSI-CNN__06_Feb_2025_17_59_30.hdf5",
    "tricnn_paviau": "PaviaU/TRI-CNN_Split_Testset/single_label_patch_data_13__TRI-CNN_22_Nov_2024_16_13_39_26_Nov_2024_10_39_39.hdf5",
    "tricnn_salinas": "Salinas/TRI-CNN_Split_Testset/single_label_patch_data_11_test_size_25%_date_06_Feb_2025_17_18_29_TRI-CNN__06_Feb_2025_17_21_51.hdf5",
}

# HSI-CNN/PaviaU windows are cut without padding (border pixels skipped); all other presets zero-pad the scene.
PADDED = {"hsicnn_paviau": False, "hsicnn_salinas": True, "tricnn_paviau": True, "tricnn_salinas": True}


def export(name: str, source: Path, raw_dir: Path, out_dir: Path, n_check: int = 500) -> None:
    model, dataset = name.split("_")
    with h5py.File(source, "r") as f:
        group_name = next(iter(f.keys()))
        g = f[group_name]
        ws = int(group_name.split("_")[2])
        arrays = {}
        for split in SPLITS:
            if f"y_{split}" in g:
                arrays[f"positions_{split}"] = g[f"positions_{split}"][...].astype(np.int32)
                arrays[f"y_{split}"] = g[f"y_{split}"][...].astype(np.int32).ravel()
        x_check = g["X_train"][:n_check]

    cube, gt = load_scene(dataset, raw_dir)
    m = ws // 2
    gt_p = np.pad(gt, m) if PADDED[name] else gt
    for split in SPLITS:
        if f"y_{split}" not in arrays:
            continue
        pos, y = arrays[f"positions_{split}"], arrays[f"y_{split}"]
        centre = gt_p[pos[:, 0] + m, pos[:, 1] + m].astype(np.int64) - 1
        if not np.array_equal(centre, y):
            raise RuntimeError(f"{name}/{split}: labels do not match the ground truth at the window centre")
    rebuilt = cut_patches(cube, arrays["positions_train"][:n_check], ws, PADDED[name])
    if not np.array_equal(rebuilt, x_check):
        raise RuntimeError(f"{name}: rebuilt training patches differ from the source file")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.npz"
    np.savez_compressed(out, ws=ws, padded=PADDED[name], **arrays)
    sizes = {s: len(arrays[f"y_{s}"]) for s in SPLITS if f"y_{s}" in arrays}
    print(f"[export] {name}: ws={ws}, padded={PADDED[name]}, {sizes} -> {out} ({out.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-dir", required=True, type=Path, help="folder holding the paper's HDF5 files")
    p.add_argument("--raw-dir", default=Path("data/raw"), type=Path)
    p.add_argument("--out-dir", default=Path("splits"), type=Path)
    a = p.parse_args()
    for name, rel in SOURCE_FILES.items():
        export(name, a.source_dir / rel, a.raw_dir, a.out_dir)


if __name__ == "__main__":
    main()
