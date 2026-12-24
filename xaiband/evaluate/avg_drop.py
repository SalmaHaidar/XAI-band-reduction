"""Average Drop (Table 1) for LRP and RISE maps. The settings of each experiment are in ``xai_settings.py``."""
from __future__ import annotations

import numpy as np
import torch


def make_mask(relevance, mask_type):
    """Mask for one sample from its relevance map (B, H, W)."""
    if mask_type == "per_pixel":
        # The whole relevance map (bands x pixels, positive and negative values) is min-max scaled to [0, 1] and
        # used as the mask, so every band at every pixel is scaled by its own relevance.
        relevance = (relevance - relevance.min()) / (relevance.max() - relevance.min())
        return relevance.float()
    if mask_type == "per_band_normalized":
        rb = relevance.sum(dim=(1, 2))
        rb = (rb - rb.min()) / (rb.max() - rb.min())
        return rb.float().unsqueeze(1).unsqueeze(2)
    if mask_type == "per_band_sum":
        relevance = (relevance - relevance.min()) / (relevance.max() - relevance.min())
        return relevance.sum(dim=(1, 2)).float().unsqueeze(1).unsqueeze(2)
    raise ValueError(mask_type)


def _unsqueeze(x):
    return x.unsqueeze(1)


def _average_drop_batch(net, images, relevances, labels, mask_type, batch_size_eval, eps, amp=False,
                        to_input=_unsqueeze):
    """Average Drop and confidence statistics for one outer batch."""
    softmax = torch.nn.Softmax(dim=1)
    masked = torch.stack([img * make_mask(rel, mask_type) for img, rel in zip(images, relevances)])
    running_drop = running_increase = total = 0
    total_conf_incr = count_conf_incr = 0
    max_increase = score_sum = masked_score_sum = 0
    for start in range(0, len(images), batch_size_eval):
        end = min(start + batch_size_eval, len(images))
        y = labels[start:end].unsqueeze(1)
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            s_orig = softmax(net(to_input(images[start:end]))).gather(1, y).squeeze(1)
            s_new = softmax(net(to_input(masked[start:end]))).gather(1, y).squeeze(1)
        running_drop += (torch.clamp(s_orig - s_new, min=0) / (s_orig + eps)).cpu().numpy().sum()
        inc = s_new - s_orig
        pos = inc > 0
        if pos.any():
            total_conf_incr += inc[pos].mean().item() * pos.sum().item()
            count_conf_incr += pos.sum().item()
            max_increase = max(max_increase, inc[pos].max().item())
        running_increase += pos.sum().item()
        total += end - start
        score_sum += s_orig.sum().item()
        masked_score_sum += s_new.sum().item()
    mean_ci = total_conf_incr / count_conf_incr if count_conf_incr else 0.0
    return (running_drop / total, running_increase / total, score_sum / total, masked_score_sum / total,
            mean_ci, max_increase)


def average_drop(net, images, relevances, labels, mask_type="per_pixel", batch_size_eval=500, eps=0.0, amp=False,
                 to_input=_unsqueeze):
    """Average Drop in percent, plus the other confidence statistics.

    ``images`` and ``relevances`` are (N, B, H, W) in the layout the relevance maps were computed in.
    ``eps`` is added to the unmasked score in the denominator (1e-8 for some experiments, 0 for others).
    For TRI-CNN with the per-pixel mask they may stay (N, ws, ws, B), the layout of the maps and of the model input;
    the per-band masks need (N, B, H, W) with ``to_input=lambda x: x.permute(0, 2, 3, 1).unsqueeze(1)``.
    """
    n = len(images)
    device = next(net.parameters()).device
    acc = np.zeros(5)
    max_ci = 0.0
    for start in range(0, n, batch_size_eval):  # outer loop over batches
        end = min(start + batch_size_eval, n)
        # inputs may stay on the CPU; one outer batch at a time is moved to the model's device
        ad, cir, ps, mps, mci, mx = _average_drop_batch(
            net, images[start:end].to(device), relevances[start:end].to(device), labels[start:end].to(device),
            mask_type, batch_size_eval, eps, amp, to_input)
        acc += np.array([ad, cir, ps, mps, mci]) * (end - start)
        max_ci = max(max_ci, mx)
    ad, cir, ps, mps, mci = acc / n
    return {"Number of Samples": n, "Average Prediction Score": ps, "Average Masked Prediction Score": mps,
            "Mean Confidence Increase": mci, "Maximum Confidence Increase": max_ci,
            "Confidence Increase Rate": cir, "Average Drop": ad * 100}
