"""Explanation methods, with per-experiment settings (see each module and xai_settings.py).

``run_explain`` computes the relevance of every test_split1 sample for the explained model and writes
<out_dir>/<model>_<dataset>/xai/<method>/relevance.npy (with positions and labels in samples.npz). Layouts:
  HSI-CNN LRP/RISE: (N, B, ws, ws), the transposed patch layout that was explained (see lrp_hsicnn.to_lrp_input)
  TRI-CNN LRP/RISE: (N, ws, ws, B), the model input layout
  SHAP:             (N, B)
"""
from __future__ import annotations

import random

import numpy as np
import torch
from tqdm import tqdm

from ..config import ExperimentConfig
from ..data.dataset import compute_stats, load_split, n_classes
from ..models import build_model
from ..utils import get_device
from ..xai_settings import settings


def explained_data(cfg: ExperimentConfig, float32_norm: bool = False):
    """test_split1 patches (normalised as the explainers saw them), labels and positions."""
    icfg = cfg.xai_input_config()
    return load_split(icfg, "test_split1", compute_stats(icfg), max_samples=cfg.max_samples,
                      float32_norm=float32_norm)


def load_xai_model(cfg: ExperimentConfig, n_bands: int, which: str = "xai", device="cpu"):
    """The explained model ("xai") or the Table 2 model of the same seed ("full"), in eval mode."""
    path = cfg.xai_model_path() if which == "xai" else cfg.model_dir("full", cfg.xai_seed) / "model.pth"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `train` first.")
    model = build_model(cfg, n_bands, n_classes(cfg.h5_path, cfg.ws))
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def _seed_all(seed: int = 42):
    from ..train import set_seed
    set_seed(seed)
    np.random.seed(seed)


def run_explain(cfg: ExperimentConfig, method: str) -> None:
    s = settings(cfg.model, cfg.dataset, method)["explain"]
    device = get_device(cfg.device)
    X, y, pos = explained_data(cfg)
    n, B = len(X), X.shape[-1]
    out = cfg.xai_dir(method)
    out.mkdir(parents=True, exist_ok=True)
    hsi = cfg.model == "hsicnn"
    if hsi:
        from .lrp_hsicnn import to_lrp_input
        inputs = lambda a, b: to_lrp_input(X[a:b].to(device), cfg.ws, B)  # noqa: E731
    else:
        inputs = lambda a, b: X[a:b].to(device).unsqueeze(1).view(-1, 1, cfg.ws, cfg.ws, B)  # noqa: E731
    shape = (n, B) if method == "shap" else ((n, B, cfg.ws, cfg.ws) if hsi else (n, cfg.ws, cfg.ws, B))
    # SHAP values are kept in float64 (their order decides the band ranking).
    dtype = np.float64 if method == "shap" else np.float32
    R = np.lib.format.open_memmap(out / "relevance.npy", mode="w+", dtype=dtype, shape=shape)

    # The model is built after seeding: its initialisation draws from torch's generator before the RISE masks do.
    _seed_all(42)
    model = load_xai_model(cfg, B, "xai", device)

    if method == "lrp":
        if hsi:
            from .lrp_hsicnn import explain_batch
            explainer, bs = model, 256
        else:
            from .lrp_tricnn import explain_batch, fold_batchnorm
            explainer, bs = fold_batchnorm(model), 32
        for a in tqdm(range(0, n, bs), desc="LRP"):
            b = min(a + bs, n)
            R[a:b] = explain_batch(explainer, inputs(a, b), y[a:b].to(device)).cpu().numpy()
    elif method == "rise":
        from .rise_hsicnn import RISE
        rise = RISE(model, device, B, ws=cfg.ws, num_masks=100 if cfg.quick else 5000, normalise=s["normalise"],
                    layout=cfg.model)
        for i in tqdm(range(n), desc="RISE"):
            R[i] = rise.forward(inputs(i, i + 1), int(y[i])).cpu().numpy().reshape(shape[1:])
    elif method == "shap":
        from . import shap_hsicnn as shap
        trials = 2 if cfg.quick else s["trials"]
        if s["estimator"] == "batch":
            np.random.seed(42)
            random.seed(42)
            bs = s["batch"]
            for a in tqdm(range(0, n, bs), desc="SHAP"):
                b = min(a + bs, n)
                R[a:b] = shap.shapley_values_batch(model, inputs(a, b), B, trials)
        elif s["estimator"] == "per_sample":
            for a in tqdm(range(0, n, 100), desc="SHAP"):
                b = min(a + 100, n)
                R[a:b] = shap.shapley_values_per_sample(model, inputs(a, b), B, trials, s["prediction_batch"],
                                                        layout=cfg.model)
        elif s["estimator"] == "shared_subsets":
            for a in tqdm(range(0, n, 100), desc="SHAP"):
                b = min(a + 100, n)
                R[a:b] = shap.shapley_values_shared_subsets(model, inputs(a, b), B, trials, s["prediction_batch"])
        else:
            raise ValueError(s["estimator"])
    else:
        raise ValueError(method)
    R.flush()
    del R
    np.savez(out / "samples.npz", positions=pos.numpy(), labels=y.numpy())
    print(f"[explain] {cfg.name}/{method}: {n} samples -> {out / 'relevance.npy'}")
