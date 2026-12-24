"""Load the prepared patches and normalise them the way each experiment did.

Patches are stored as (N, ws*ws, B) in raw sensor units (see ``prepare.py``). The normalisation depends on
the model and dataset:

- HSI-CNN (both datasets): mean/std per band from X_train, then ``ToPILImage() + ToTensor()`` on each patch.
- TRI-CNN PaviaU: mean/std per band from X_train, no transform.
- TRI-CNN Salinas: the per-pixel-position mean/std stored with the patches, no transform.

With a band subset (retraining on selected bands) the bands are taken first and per-band statistics are
recomputed on the subset (for both models and both datasets).
"""
from __future__ import annotations

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SPLITS = ("train", "valid", "test_split1", "test_split2")
_CHUNK = 4096


def group_name(ws: int) -> str:
    return f"window_size_{ws}_stride_1"


def available_splits(h5_path, ws: int) -> list[str]:
    with h5py.File(h5_path, "r") as f:
        return [s for s in SPLITS if f"X_{s}" in f[group_name(ws)]]


def n_classes(h5_path, ws: int) -> int:
    # num_classes = len(np.unique(all_labels)) over every split.
    with h5py.File(h5_path, "r") as f:
        g = f[group_name(ws)]
        labels = np.concatenate([g[f"y_{s}"][...].ravel() for s in SPLITS if f"y_{s}" in g])
    return len(np.unique(labels))


def compute_stats(cfg, bands=None):
    """Mean and std used to normalise every split of this experiment."""
    with h5py.File(cfg.h5_path, "r") as f:
        g = f[group_name(cfg.ws)]
        if cfg.norm == "position" and bands is None:
            return g["mean"][...], g["std"][...]
        # Retraining on selected bands always recomputes per-band statistics on the subset.
        X = g["X_train"][...]
    if bands is not None:
        X = X[:, :, bands]
    mean = np.mean(X, axis=(0, 1))  # mean per band
    std = np.std(X, axis=(0, 1))    # std per band
    std[std == 0] = 1               # no band has zero variance in PaviaU or Salinas, so this changes nothing
    return mean, std


def _pil_round_trip(X: np.ndarray) -> torch.Tensor:
    from torchvision.transforms import transforms
    t = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor()])
    return torch.stack([t(torch.from_numpy(x)) for x in X])


def load_split(cfg, split: str, stats, bands=None, max_samples: int = 0, float32_norm: bool = False):
    """Normalised patches of one split as model-ready float32 tensors.

    Returns ``(X, y, positions)``: X is (N, ws*ws, B), or (N, 1, ws*ws, B) after the HSI-CNN PIL step;
    y is int64 (N,) with labels 0..C-1.
    float32_norm: normalise in float32 (X, mean and std cast first), as the TRI-CNN Salinas SHAP loader did; the
    values differ from the float64 default in the last bits only.
    """
    mean, std = stats
    with h5py.File(cfg.h5_path, "r") as f:
        g = f[group_name(cfg.ws)]
        n = g[f"X_{split}"].shape[0]
        if max_samples:
            n = min(n, max_samples)
        y = g[f"y_{split}"][:n].ravel().astype(np.int64)
        pos = g[f"positions_{split}"][:n].astype(np.int64)
        B = len(bands) if bands is not None else g[f"X_{split}"].shape[-1]
        X = np.empty((n, cfg.ws * cfg.ws, B), dtype=np.float32)
        for i in range(0, n, _CHUNK):  # chunked so that Salinas fits in memory; same values as one pass
            x = g[f"X_{split}"][i:min(i + _CHUNK, n)]
            if bands is not None:
                x = x[:, :, bands]
            # (X - mean) / std in float64, then np.asarray(..., dtype='float32') per sample.
            if float32_norm:
                X[i:i + len(x)] = (x.astype(np.float32) - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
            else:
                X[i:i + len(x)] = (x - mean) / std
    X = _pil_round_trip(X) if cfg.pil_transform else torch.from_numpy(X)
    return X, torch.from_numpy(y), torch.from_numpy(pos)


class PatchesDataset(Dataset):
    """(sample, label, position) triples."""

    def __init__(self, X, y, pos):
        self.X, self.y, self.pos = X, y, pos

    def __getitem__(self, index):
        return self.X[index], self.y[index], self.pos[index]

    def __len__(self):
        return len(self.X)


def make_loader(X, y, pos, batch_size: int, shuffle: bool) -> DataLoader:
    # Shuffling draws from torch's global generator, which set_seed() seeds.
    return DataLoader(PatchesDataset(X, y, pos), batch_size=batch_size, shuffle=shuffle)
