"""Evaluation of explanations, with per-experiment settings (see each module and xai_settings.py).

``run_evaluate`` reads <out_dir>/<model>_<dataset>/xai/<method>/relevance.npy and writes, in the same folder,
metrics.json (Average Drop for Table 1, deletion/insertion AUCs) and band_scores.npz (per-band confidence drop and
gain, from which ``run_select`` picks the top-k bands into selected_k<k>.json).
"""
from __future__ import annotations

import random

import numpy as np
import torch

from ..config import ExperimentConfig
from ..data.dataset import compute_stats, load_split
from ..explain import explained_data, load_xai_model
from ..utils import get_device, load_json, save_json
from ..xai_settings import settings


def _bands_last_to_input(x):
    """(N, B, H, W) -> TRI-CNN input (N, 1, H, W, B)."""
    return x.permute(0, 2, 3, 1).unsqueeze(1)


def band_means(cfg: ExperimentConfig, device) -> torch.Tensor:
    """Per-band mean of the normalised training patches: the value a band is replaced by in the deletion test."""
    icfg = cfg.xai_input_config()
    X, _, _ = load_split(icfg, "train", compute_stats(icfg))
    return X.double().reshape(-1, X.shape[-1]).mean(0).float().to(device)


def run_evaluate(cfg: ExperimentConfig, method: str) -> dict:
    s = settings(cfg.model, cfg.dataset, method)
    out = cfg.xai_dir(method)
    path = out / "relevance.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `explain` first.")
    device = get_device(cfg.device)
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    if s.get("cudnn_benchmark"):
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    try:
        return _evaluate(cfg, method, s, out, path, device)
    finally:  # do not leak the setting into a later experiment run in the same process
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags


def _evaluate(cfg, method, s, out, path, device) -> dict:
    X, y, _ = explained_data(cfg, float32_norm=s.get("float32_norm", False))
    R = torch.from_numpy(np.array(np.load(path, mmap_mode="r")[:len(X)]))
    B = X.shape[-1]
    model = load_xai_model(cfg, B, s["eval_model"], device)
    means = band_means(cfg, device)
    hsi = cfg.model == "hsicnn"

    if method == "shap":
        from . import shap_eval
        if hsi:
            from ..explain.lrp_hsicnn import to_lrp_input
            data, to_input = to_lrp_input(X, cfg.ws, B), shap_eval._identity
        else:
            data = X.view(-1, cfg.ws, cfg.ws, B).permute(0, 3, 1, 2).unsqueeze(1)
            to_input = lambda x: x.permute(0, 1, 3, 4, 2).contiguous()  # noqa: E731
        r = shap_eval.evaluate_shap(model, data, y, R.numpy(), means, to_input=to_input,
                                    **getattr(shap_eval, s["shap_eval"]))
        metrics = {k: v for k, v in r.items() if not k.startswith("band_")}
        metrics["Average Drop"] *= 100  # percent, as in Table 1
    else:
        from .avg_drop import average_drop
        from .del_ins import deletion_insertion
        if hsi:
            from ..explain.lrp_hsicnn import to_lrp_input
            imgs, to_input = to_lrp_input(X, cfg.ws, B)[:, 0], None
        else:  # maps and model input are (N, ws, ws, B); the band-wise code wants (N, B, H, W)
            imgs, to_input = X.view(-1, cfg.ws, cfg.ws, B).permute(0, 3, 1, 2), _bands_last_to_input
            R = R.permute(0, 3, 1, 2)
        a = s["avg_drop"]
        kw = {"to_input": to_input} if to_input else {}
        ad_model = load_xai_model(cfg, B, s["avg_drop_model"], device) if "avg_drop_model" in s else model
        metrics = average_drop(ad_model, imgs, R, y, a["mask"], batch_size_eval=a["batch"], eps=a["eps"], amp=a["amp"],
                               **kw)
        d = dict(s["del_ins"])
        subset = d.pop("subset", None)
        di, dR, dy = imgs, R, y
        if subset and subset < len(imgs):
            random.seed(42)
            idx = random.sample(range(len(imgs)), subset)
            di, dR, dy = imgs[idx], R[idx], y[idx]
        r = deletion_insertion(model, di, dR, dy, means, batch_size_eval=d.pop("batch"), **kw, **d)
        metrics.update({k: v for k, v in r.items() if "AUC" in k})
        if subset:
            metrics["Deletion/insertion samples"] = len(di)
    np.savez(out / "band_scores.npz", **{k: np.asarray(r[k]) for k in
                                         ("band_drop_sum", "band_gain_sum", "band_drop_pct", "band_gain_pct")})
    metrics = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in metrics.items()}
    save_json(metrics, out / "metrics.json")
    print(f"[evaluate] {cfg.name}/{method}: Average Drop {metrics['Average Drop']:.3f}%, "
          f"insertion AUC {metrics['Insertion AUC']:.4f}, deletion AUC {metrics['Deletion AUC']:.4f}")
    return metrics


def run_select(cfg: ExperimentConfig, method: str, ks) -> None:
    from .del_ins import select_bands
    s = settings(cfg.model, cfg.dataset, method)["select"]
    path = cfg.xai_dir(method) / "band_scores.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `evaluate` first.")
    scores = dict(np.load(path))
    for k in ks:
        bands, combined = select_bands(scores, k, **s)
        save_json({"k": k, "bands": bands, "combined_score": combined}, cfg.xai_dir(method) / f"selected_k{k}.json")
        print(f"[select] {cfg.name}/{method} k={k}: {bands}")


__all__ = ["band_means", "run_evaluate", "run_select", "load_json"]
