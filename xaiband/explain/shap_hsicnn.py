"""Monte Carlo Shapley values per band (HSI-CNN and TRI-CNN).

For each band and each trial, a random subset S of the other bands is drawn (size uniform in [0, B-1]); the
contribution is f(S + band) - f(S) for the predicted class, with bands outside the subset set to zero. The value of
a band is the mean contribution over the trials. Random numbers come from numpy's global generator, drawn in the
order band -> trial -> sample, so the same seed and batch size give the same values.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def shapley_values_batch(model, data_samples, num_bands, num_trials_per_feature=30):
    """Shapley values (batch, B) for inputs (batch, 1, B, H, W)."""
    model.eval()
    batch_size = data_samples.size(0)
    device = data_samples.device
    shapley_values = np.zeros((batch_size, num_bands))
    predictions = torch.argmax(model(data_samples), dim=1)
    rows = torch.arange(batch_size, device=device)
    for band in range(num_bands):
        contributions = np.zeros((batch_size, num_trials_per_feature))
        all_other_bands = np.array([np.delete(np.arange(num_bands), band) for _ in range(batch_size)])
        for trial in range(num_trials_per_feature):
            subset_sizes = np.random.randint(0, num_bands, size=batch_size)
            keep = np.zeros((batch_size, num_bands), dtype=bool)
            for i in range(batch_size):
                if subset_sizes[i] > 0:
                    keep[i, np.random.choice(all_other_bands[i], subset_sizes[i], replace=False)] = True
            keep_s = torch.from_numpy(keep).to(device)
            keep_union = keep_s.clone()
            keep_union[:, band] = True
            shape = (batch_size, 1, num_bands, 1, 1)
            # Bands outside the subset are set to zero.
            input_s = data_samples * keep_s.view(shape)
            input_s_union = data_samples * keep_union.view(shape)
            f_s = F.softmax(model(input_s), dim=1)[rows, predictions]
            f_s_union = F.softmax(model(input_s_union), dim=1)[rows, predictions]
            contributions[:, trial] = (f_s_union - f_s).cpu().numpy()
        shapley_values[:, band] = np.mean(contributions, axis=1)
    return shapley_values


@torch.no_grad()
def shapley_values_per_sample(model, data_samples, num_bands, num_trials_per_feature=5, prediction_batch_size=100,
                              layout="hsicnn"):
    """Shapley values (batch, B) as ``ShapleyCalculator.calculate_batch`` (HSI-CNN Salinas, T=5) and
    ``Shap.calculate_batch`` (TRI-CNN Salinas, T=10) compute them.

    data_samples is the model input: (batch, 1, B, H, W) for layout="hsicnn", (batch, 1, H, W, B) for "tricnn".

    Same estimator as ``shapley_values_batch``, but the loop runs sample -> band -> trial, so the numpy draws come in
    that order.
    """
    model.eval()
    batch_size = data_samples.size(0)
    shapley_values = np.zeros((batch_size, num_bands))
    predictions = torch.argmax(model(data_samples), dim=1).cpu().numpy()
    shape = (-1, 1, num_bands, 1, 1) if layout == "hsicnn" else (-1, 1, 1, 1, num_bands)
    for i in range(batch_size):
        sample = data_samples[i:i + 1]
        cls = int(predictions[i])
        for band in range(num_bands):
            other_bands = [b for b in range(num_bands) if b != band]
            keep = np.zeros((num_trials_per_feature, num_bands), dtype=bool)
            for t in range(num_trials_per_feature):
                subset_size = np.random.randint(0, num_bands)
                if subset_size > 0:
                    keep[t, np.random.choice(other_bands, subset_size, replace=False)] = True
            keep_s = torch.from_numpy(keep).to(sample.device)
            keep_union = keep_s.clone()
            keep_union[:, band] = True
            contributions = []
            for s in range(0, num_trials_per_feature, prediction_batch_size):
                k_s, k_u = keep_s[s:s + prediction_batch_size], keep_union[s:s + prediction_batch_size]
                f_s = F.softmax(model(sample * k_s.view(shape)), dim=1)[:, cls]
                f_u = F.softmax(model(sample * k_u.view(shape)), dim=1)[:, cls]
                contributions.extend((f_u - f_s).cpu().numpy())
            shapley_values[i, band] = np.mean(contributions)
    return shapley_values


@torch.no_grad()
def shapley_values_shared_subsets(model, data_samples, num_bands, num_trials_per_feature=30,
                                  prediction_batch_size=32):
    """Shapley values (batch, B) as ``calculate_shapley_values_batch_vectorized`` (TRI-CNN) computes them.

    data_samples: (batch, 1, H, W, B), the TRI-CNN input. One random subset per sample and trial (each band kept with
    probability 0.5) is drawn once and reused for every band, with that band switched off (S) and on (S + band).
    """
    model.eval()
    device = data_samples.device
    batch_size = data_samples.size(0)
    t = num_trials_per_feature
    shapley_values = np.zeros((batch_size, num_bands))
    predictions = torch.argmax(model(data_samples), dim=1).cpu().numpy()
    subsets = np.random.randint(0, 2, size=(batch_size, t, num_bands)).astype(bool)
    inputs_expanded = data_samples.repeat_interleave(t, dim=0)
    targets = torch.from_numpy(np.tile(np.repeat(predictions, t), 2)).to(device)
    for band in range(num_bands):
        without = subsets.copy()
        without[:, :, band] = False
        with_band = without.copy()
        with_band[:, :, band] = True
        masks = torch.from_numpy(np.concatenate([without, with_band]).reshape(2 * batch_size * t, num_bands))
        masks = masks.float().to(device).view(-1, 1, 1, 1, num_bands)
        all_inputs = torch.cat([inputs_expanded, inputs_expanded]) * masks
        out = []
        for i in range(0, len(all_inputs), prediction_batch_size):
            p = F.softmax(model(all_inputs[i:i + prediction_batch_size]), dim=1)
            out.append(p[torch.arange(len(p), device=device), targets[i:i + prediction_batch_size]].cpu().numpy())
        outputs_all = np.concatenate(out).reshape(2, batch_size, t)
        shapley_values[:, band] = (outputs_all[1] - outputs_all[0]).mean(axis=1)
    return shapley_values
