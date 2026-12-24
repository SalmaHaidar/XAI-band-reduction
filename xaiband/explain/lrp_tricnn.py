"""LRP for TRI-CNN (PaviaU and Salinas).

BatchNorm layers are folded into the preceding Conv3d (on a copy of the model). Relevance starts at the true-class
logit, goes back through fc3, fc2 and fc1, is split over the three branches (spectral, spatial, spectral-spatial),
goes back through conv2 and conv1 of each branch, and the three input relevances are summed. Every step is per
sample, so a batch gives the same maps as one sample at a time.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

LRP_RULES = {
    "fc3": "0", "fc2": "epsilon", "fc1": "epsilon",
    "conv2_spectral": "epsilon", "conv1_spectral": "gamma",
    "conv2_spatial": "epsilon", "conv1_spatial": "gamma",
    "conv2_spectral_spatial": "epsilon", "conv1_spectral_spatial": "gamma",
}
EPSILON = 1e-6
GAMMA = 0.25
BRANCHES = ("spectral", "spatial", "spectral_spatial")


def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Copy of ``model`` with each bn1_<branch> folded into conv1_<branch> and replaced by Identity."""
    model = copy.deepcopy(model).eval()
    with torch.no_grad():
        for b in BRANCHES:
            conv, bn = getattr(model, f"conv1_{b}"), getattr(model, f"bn1_{b}")
            scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).reshape(-1, 1, 1, 1, 1)
            conv.weight.data = conv.weight.data * scale
            conv.bias.data = (conv.bias.data - bn.running_mean) * scale.squeeze() + bn.bias.data
            setattr(model, f"bn1_{b}", nn.Identity())
    return model


@torch.no_grad()
def _forward(model, x):
    """Forward pass of the folded model, recording the input of every layer LRP goes through."""
    acts, feats = {}, []
    for b in BRANCHES:
        conv1, conv2 = getattr(model, f"conv1_{b}"), getattr(model, f"conv2_{b}")
        acts[f"conv1_{b}"] = x
        h = F.relu(conv1(x))
        acts[f"conv2_{b}"] = h
        h = F.relu(conv2(h))
        acts[f"x_{b}"] = h
        feats.append(h.flatten(1))
    h = torch.cat(feats, 1)
    acts["fc1"] = h
    h = F.relu(model.fc1(h))  # dropout is the identity in eval mode
    acts["fc2"] = h
    h = F.relu(model.fc2(h))
    acts["fc3"] = h
    return model.fc3(h), acts


def lrp_linear(layer, R, activation, rule, epsilon=EPSILON, gamma=GAMMA):
    weight, bias = layer.weight, layer.bias
    z = activation @ weight.t() + bias
    z = z + 1e-9
    if rule == "epsilon":
        z = z + epsilon * torch.sign(z)
        return activation * ((R / z) @ weight)
    if rule == "gamma":
        weight_gamma = weight + gamma * torch.clamp(weight, min=0)
        z = activation @ weight_gamma.t() + bias + 1e-9
        return activation * ((R / z) @ weight_gamma)
    if rule == "0":
        return activation * ((R / (z + 1e-9)) @ weight)
    raise ValueError(f"Unsupported LRP rule: {rule}")


def lrp_conv3d(layer, R, activation, rule, epsilon=EPSILON, gamma=GAMMA):
    weight = layer.weight + gamma * torch.clamp(layer.weight, min=0) if rule == "gamma" else layer.weight
    z = F.conv3d(activation, weight, layer.bias, stride=layer.stride, padding=layer.padding,
                 dilation=layer.dilation) + 1e-9
    R = R.view_as(z)
    if rule == "epsilon":
        z = z + epsilon * torch.sign(z)
    elif rule not in ("gamma", "0"):
        raise ValueError(f"Unsupported LRP rule: {rule}")
    # output_padding recovers the input size that the strided convolution dropped (compute_output_padding)
    output_padding = []
    for i in range(3):
        expected = ((R.shape[i + 2] - 1) * layer.stride[i] - 2 * layer.padding[i]
                    + layer.dilation[i] * (layer.kernel_size[i] - 1) + 1)
        output_padding.append(max(0, activation.shape[i + 2] - expected))
    c = F.conv_transpose3d(R / z, weight, stride=layer.stride, padding=layer.padding,
                           output_padding=tuple(output_padding), dilation=layer.dilation)
    return activation * c


@torch.no_grad()
def explain_batch(folded_model, x, labels, rules=None):
    """Input relevance (N, ws, ws, B) for inputs (N, 1, ws, ws, B) and their true labels.

    A few entries of each map have a near-zero denominator (the conv1 gamma rule on raw, signed input with only a 1e-9
    stabiliser), so their value depends on which GPU kernel runs. The input is copied into fresh (aligned) memory so
    the kernels are the same whatever the batch or the slice.
    """
    rules = rules or LRP_RULES
    out, acts = _forward(folded_model, x.clone())
    R = torch.zeros_like(out)
    rows = torch.arange(len(labels), device=out.device)
    R[rows, labels] = out[rows, labels]
    for name in ("fc3", "fc2", "fc1"):
        R = lrp_linear(getattr(folded_model, name), R, acts[name], rules[name])
    sizes = [acts[f"x_{b}"][0].numel() for b in BRANCHES]
    total = 0
    for b, Rb in zip(BRANCHES, torch.split(R, sizes, dim=1)):
        Rb = Rb.reshape(acts[f"x_{b}"].shape)
        for layer in ("conv2", "conv1"):
            name = f"{layer}_{b}"
            Rb = lrp_conv3d(getattr(folded_model, name), Rb, acts[name], rules[name])
        total = total + Rb
    return total[:, 0]
