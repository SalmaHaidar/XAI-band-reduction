"""Evaluation of per-band SHAP values (one value per band, no spatial map): Average Drop, deletion and insertion.

It differs from the LRP/RISE evaluation (``del_ins.py``) in how band scores are formed and aggregated.
``data`` is always (N, 1, B, H, W); ``to_input`` turns it into the model input
(identity for HSI-CNN, bands moved last for TRI-CNN). Tensors may stay on the CPU: each forward pass moves its
chunk to the model's device.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _identity(x):
    return x


def _scores(net, x, labels, to_input=_identity, chunk=None, amp=False):
    """Softmax score of the true class, in chunks of ``chunk`` samples (None = all at once)."""
    device = next(net.parameters()).device
    chunk = chunk or len(x)
    out = []
    with torch.no_grad(), torch.autocast("cuda", enabled=amp):
        for s in range(0, len(x), chunk):
            xb, yb = to_input(x[s:s + chunk].to(device)), labels[s:s + chunk].to(device)
            out.append(torch.softmax(net(xb), dim=1).gather(1, yb.unsqueeze(1)).squeeze(1).float())
    return torch.cat(out).to(x.device)


def average_drop_batch(shap_values, net, data, labels, batch_size_eval=32, scale="outer", drop_eps=0.0,
                       to_input=_identity):
    """Average Drop for one outer batch. data: (N, 1, B, H, W); shap_values: numpy (N, B).

    scale="outer": the SHAP values are min-max scaled over the whole outer batch (+1e-8 in the denominator; HSI-CNN).
    scale="inner": they are min-max scaled over each batch of ``batch_size_eval`` samples (no +1e-8; TRI-CNN).
    """
    s_orig_all = _scores(net, data, labels, to_input, chunk=None if scale == "outer" else batch_size_eval)
    if scale == "outer":
        sv = shap_values.copy()
        sv = (sv - sv.min()) / (sv.max() - sv.min() + 1e-8)
    n = len(data)
    running_drop = running_increase = 0.0
    total_ci = count_ci = 0
    max_increase = masked_sum = 0.0
    for start in range(0, n, batch_size_eval):
        end = min(start + batch_size_eval, n)
        if scale == "inner":
            svb = shap_values[start:end]
            svb = (svb - svb.min()) / (svb.max() - svb.min())
        else:
            svb = sv[start:end]
        mask = torch.tensor(svb, dtype=torch.float).view(end - start, 1, -1, 1, 1).to(data.device)
        s_new = _scores(net, data[start:end] * mask, labels[start:end], to_input)
        s_orig = s_orig_all[start:end]
        running_drop += (torch.clamp(s_orig - s_new, min=0) / (s_orig + drop_eps)).sum().item()
        inc = s_new - s_orig
        pos = inc > 0
        if pos.any():
            if scale == "outer":
                total_ci += inc[pos].mean().item() * pos.sum().item()
            else:
                total_ci += inc[pos].sum().item()
            count_ci += pos.sum().item()
            max_increase = max(max_increase, inc[pos].max().item())
        running_increase += pos.sum().item()
        masked_sum += s_new.sum().item()
    return (running_drop / n, running_increase / n, s_orig_all.sum().item() / n, masked_sum / n,
            total_ci / count_ci if count_ci else 0.0, max_increase)


def _order(shap_values, positive=True):
    shap_pos = np.copy(shap_values)
    if positive:
        shap_pos[shap_pos < 0] = 0
    return np.argsort(-shap_pos, axis=1)


def _run(net, data, labels, shap_values, fraction, fill, band_means, to_input, chunk, amp_first, positive=True):
    """Shared loop of deletion (bands replaced by their means) and insertion (start from zeros, put bands back)."""
    order = _order(shap_values, positive)
    n, bands = data.shape[0], data.shape[2]
    per_step = max(1, math.floor(bands * fraction))
    steps = math.ceil(bands / per_step)
    conf = torch.zeros((n, steps + 1))
    x = data.clone() if fill == "means" else torch.zeros_like(data)
    conf[:, 0] = _scores(net, x, labels, to_input, chunk, amp=amp_first).cpu()
    order_t = torch.from_numpy(order).to(data.device)
    rows = torch.arange(n, device=data.device).unsqueeze(1)
    for step in range(steps):
        idx = order_t[:, step * per_step:min(bands, (step + 1) * per_step)]
        if fill == "means":
            x[rows, 0, idx] = band_means.to(data.device)[idx].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, *x.shape[3:])
        else:
            x[rows, 0, idx] = data[rows, 0, idx]
        conf[:, step + 1] = _scores(net, x, labels, to_input, chunk).cpu()
    return _band_scores(conf, order, steps, per_step, bands, drop=fill == "means")


def deletion(shap_values, net, data, labels, band_means, fraction=0.2, to_input=_identity, chunk=None,
             amp_first=False, positive=True):
    return _run(net, data, labels, shap_values, fraction, "means", band_means, to_input, chunk, amp_first, positive)


def insertion(shap_values, net, data, labels, fraction=0.2, to_input=_identity, chunk=None, amp_first=False,
              positive=True):
    return _run(net, data, labels, shap_values, fraction, "zeros", None, to_input, chunk, amp_first, positive)


def _band_scores(conf, order, steps, per_step, bands, drop):
    change = (conf[:, :-1] - conf[:, 1:]) if drop else (conf[:, 1:] - conf[:, :-1])
    change = change.numpy()
    n = conf.shape[0]
    band_change = np.zeros((n, bands))
    for step in range(steps):
        idx = order[:, step * per_step:min(bands, (step + 1) * per_step)]
        band_change[np.arange(n)[:, None], idx] = change[:, step:step + 1]
    curve = conf.mean(dim=0).numpy()
    xs = np.linspace(0, 1, steps + 1)
    return np.trapz(curve, xs), band_change.mean(axis=0), curve, xs


# Settings of the HSI-CNN and TRI-CNN SHAP evaluations.
HSICNN = dict(batch_size_eval=1000, ad_batch=32, ad_scale="outer", ad_drop_eps=0.0, chunk=None, amp_first=False,
              positive=False)
HSICNN_SALINAS = dict(HSICNN, positive=True)
TRICNN = dict(batch_size_eval=None, ad_batch=16, ad_scale="inner", ad_drop_eps=1e-8, chunk=32, amp_first=True,
              positive=True)
TRICNN_SALINAS = dict(TRICNN, del_chunk=64)


def evaluate_shap(net, data, labels, shap_values, band_means, fraction=0.2, batch_size_eval=1000, ad_batch=32,
                  ad_scale="outer", ad_drop_eps=0.0, chunk=None, amp_first=False, positive=False,
                  to_input=_identity, del_chunk=None):
    """Average Drop, deletion/insertion AUC and band scores over all samples.

    HSI-CNN: outer batches of 1000 (``HSICNN``); TRI-CNN: all samples in one pass, forward passes in chunks of 32
    (``TRICNN``, batch_size_eval=None).
    """
    n = len(data)
    batch_size_eval = batch_size_eval or n
    acc = np.zeros(5)
    max_ci = 0.0
    del_aucs, ins_aucs, del_bands, ins_bands = [], [], [], []
    for start in range(0, n, batch_size_eval):
        sl = slice(start, min(start + batch_size_eval, n))
        cnt = sl.stop - sl.start
        ad, cir, ps, mps, mci, mx = average_drop_batch(shap_values[sl], net, data[sl], labels[sl], ad_batch,
                                                       ad_scale, ad_drop_eps, to_input)
        acc += np.array([ad, cir, ps, mps, mci]) * cnt
        max_ci = max(max_ci, mx)
        da, db, _, xs = deletion(shap_values[sl], net, data[sl], labels[sl], band_means, fraction, to_input,
                                 del_chunk or chunk, amp_first, positive)
        ia, ib, _, _ = insertion(shap_values[sl], net, data[sl], labels[sl], fraction, to_input, chunk, amp_first,
                                 positive)
        del_aucs.append(da); ins_aucs.append(ia); del_bands.append(db); ins_bands.append(ib)
    ad, cir, ps, mps, mci = acc / n
    drop, gain = np.mean(np.stack(del_bands), axis=0), np.mean(np.stack(ins_bands), axis=0)
    return {"Number of Samples": n, "Average Drop": ad, "Average Prediction Score": ps,
            "Average Masked Prediction Score": mps, "Mean Confidence Increase": mci,
            "Maximum Confidence Increase": max_ci, "Confidence Increase Rate": cir,
            "Deletion AUC": float(np.mean(del_aucs)), "Insertion AUC": float(np.mean(ins_aucs)),
            "band_drop_sum": drop, "band_gain_sum": gain, "band_drop_pct": drop * 100, "band_gain_pct": gain * 100}
