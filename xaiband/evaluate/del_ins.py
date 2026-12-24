"""Band-level deletion / insertion and band influence scores.

Images and maps are passed as (N, B, H, W); ``to_input`` turns them into the model input.
The per-sample updates are made with indexed tensor operations.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _rank_bands(relevance, rescale=False):
    """Bands ordered by summed positive relevance, most relevant first. relevance: (N, B, H, W)."""
    positive = relevance.clone()
    positive[positive < 0] = 0
    per_band = positive.sum(dim=(2, 3))
    if rescale:
        per_band = (per_band - per_band.min()) / per_band.max() - per_band.min()
    return torch.argsort(per_band, dim=1, descending=True)


def _unsqueeze(x):
    return x.unsqueeze(1)


def _scores(net, x, labels, to_input=_unsqueeze):
    with torch.no_grad():
        return torch.softmax(net(to_input(x)), dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)


def _attribute(change, order, per_step, steps, bands, attribution):
    """Per-band score from the confidence change of each step. change: (n, steps), positive = useful band.

    "per_sample": each sample's change is split equally over the bands it removed/added in that step (LRP, HSI-CNN
    RISE). "mean_share": the step's mean change over the batch is shared out by how often each band was removed/added
    in that step (TRI-CNN RISE).
    """
    n = change.shape[0]
    score = torch.zeros((n, bands) if attribution == "per_sample" else (bands,), device=change.device)
    for step in range(steps):
        idx = order[:, step * per_step:min((step + 1) * per_step, bands)]
        if attribution == "per_sample":
            per_band = change[:, step] / idx.shape[1]
            score.scatter_add_(1, idx, per_band.unsqueeze(1).expand_as(idx).contiguous())
        elif attribution == "mean_share":
            counts = torch.bincount(idx.flatten(), minlength=bands).double()
            score += (change[:, step].mean().item() * counts / idx.numel()).float()
        else:
            raise ValueError(attribution)
    return score.sum(dim=0) if attribution == "per_sample" else score


def deletion(net, images, relevance, labels, band_means, fraction=0.2, to_input=_unsqueeze, rescale=False,
             attribution="per_sample"):
    """Replace the most relevant bands by their training mean, ``fraction`` of the bands per step."""
    n, bands = images.shape[:2]
    order = _rank_bands(relevance, rescale)
    per_step = max(1, math.floor(bands * fraction))
    steps = math.ceil(bands / per_step)
    conf = torch.zeros((n, steps + 1), device=images.device)
    x = images.clone()
    conf[:, 0] = _scores(net, x, labels, to_input)
    rows = torch.arange(n, device=images.device).unsqueeze(1)
    for step in range(steps):
        idx = order[:, step * per_step:min((step + 1) * per_step, bands)]
        x[rows, idx] = band_means[idx].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, *x.shape[2:])
        conf[:, step + 1] = _scores(net, x, labels, to_input)
    band_drop = _attribute(conf[:, :-1] - conf[:, 1:], order, per_step, steps, bands, attribution)
    curve = conf.mean(dim=0).cpu().numpy()
    xs = np.linspace(0, 1, num=steps + 1)
    return np.trapz(curve, xs), band_drop, curve, xs


def insertion(net, images, relevance, labels, fraction=0.2, to_input=_unsqueeze, attribution="per_sample",
              band_means=None):
    """Start from a blank input and put back the most relevant bands, ``fraction`` of the bands per step.

    The blank input is all zeros, or the band means when ``band_means`` is given (TRI-CNN RISE).
    """
    n, bands = images.shape[:2]
    order = _rank_bands(relevance)
    per_step = max(1, math.floor(bands * fraction))
    steps = math.ceil(bands / per_step)
    conf = torch.zeros((n, steps + 1), device=images.device)
    if band_means is None:
        x = torch.zeros_like(images)
    else:
        x = band_means.view(1, -1, *([1] * (images.dim() - 2))).expand_as(images).clone()
    conf[:, 0] = _scores(net, x, labels, to_input)
    rows = torch.arange(n, device=images.device).unsqueeze(1)
    for step in range(steps):
        idx = order[:, step * per_step:min((step + 1) * per_step, bands)]
        x[rows, idx] = images[rows, idx]
        conf[:, step + 1] = _scores(net, x, labels, to_input)
    band_gain = _attribute(conf[:, 1:] - conf[:, :-1], order, per_step, steps, bands, attribution)
    curve = conf.mean(dim=0).cpu().numpy()
    xs = np.linspace(0, 1, len(curve))
    return np.trapz(curve, xs), band_gain, curve, xs


def deletion_insertion(net, images, relevance, labels, band_means, fraction=0.2, batch_size_eval=1000,
                       to_input=_unsqueeze, rescale=False, attribution="per_sample", insertion_from_means=False):
    """Deletion/insertion over all samples, processed in batches.

    Returns the overall AUCs and curves (and the mean of the per-batch AUCs) and, per
    band, the average confidence drop (deletion) and gain (insertion) in percent, from which the bands are selected.
    """
    n, bands = images.shape[:2]
    device = band_means.device
    drop_sum = torch.zeros(bands, device=device)
    gain_sum = torch.zeros(bands, device=device)
    del_curves, ins_curves, del_aucs, ins_aucs = [], [], [], []
    for start in range(0, n, batch_size_eval):
        sl = slice(start, min(start + batch_size_eval, n))
        # inputs may stay on the CPU; one batch at a time is moved to the device of band_means
        im, rel, lab = images[sl].to(device), relevance[sl].to(device), labels[sl].to(device)
        da, d, dc, xs = deletion(net, im, rel, lab, band_means, fraction, to_input, rescale, attribution)
        ia, g, ic, _ = insertion(net, im, rel, lab, fraction, to_input, attribution,
                                 band_means if insertion_from_means else None)
        drop_sum += d
        gain_sum += g
        del_curves.append(dc)
        ins_curves.append(ic)
        del_aucs.append(da)
        ins_aucs.append(ia)
    del_curve, ins_curve = np.mean(del_curves, axis=0), np.mean(ins_curves, axis=0)
    return {"Number of Samples": n,
            "Deletion AUC": float(np.trapz(del_curve, xs)), "Insertion AUC": float(np.trapz(ins_curve, xs)),
            "Deletion AUC (mean of batches)": float(np.mean(del_aucs)),
            "Insertion AUC (mean of batches)": float(np.mean(ins_aucs)),
            "x": xs, "deletion_curve": del_curve, "insertion_curve": ins_curve,
            "band_drop_sum": drop_sum.cpu().numpy(), "band_gain_sum": gain_sum.cpu().numpy(),
            "band_drop_pct": (drop_sum / n * 100).cpu().numpy(), "band_gain_pct": (gain_sum / n * 100).cpu().numpy()}


def select_bands(result, k, values="percent", decimals=4, sort_kind="stable"):
    """Top-k bands from deletion and insertion impact.

    The top-k bands by confidence drop and the top-k by confidence gain are each scaled by their largest value;
    a band's score is the sum of its two scaled values (0 if it is not in that list); the k best scores are kept.

    ``values``: "percent" (mean change x 100) or "fraction" (mean change). Once rounded, the two can give different
    ties and so order the last bands differently.
    ``decimals``: how many decimals the values are rounded to.
    ``sort_kind``: numpy sort used for the top-k. The choices per experiment are in ``xai_settings.py``.
    """
    scale = {"percent": 1.0, "fraction": 0.01}[values]

    def top(total, pct):
        idx = np.argsort(-total, kind=sort_kind)[:k]
        return [int(b) for b in idx], [round(float(pct[b] * scale), decimals) for b in idx]

    del_bands, del_vals = top(result["band_drop_sum"], result["band_drop_pct"])
    ins_bands, ins_vals = top(result["band_gain_sum"], result["band_gain_pct"])
    deletion_scores = {b: v / max(del_vals) for b, v in zip(del_bands, del_vals)}
    insertion_scores = {b: v / max(ins_vals) for b, v in zip(ins_bands, ins_vals)}
    combined = {b: deletion_scores.get(b, 0) + insertion_scores.get(b, 0) for b in set(del_bands + ins_bands)}
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
    return [b for b, _ in ranked], [s for _, s in ranked]
