"""LRP for HSI-CNN (PaviaU and Salinas).

A batch is processed at once; every operation acts on each sample independently, so the relevance values are the
same as one sample at a time.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Rule per layer.
LRP_RULES = {"fc2": "0", "fc1": "epsilon", "conv2": "epsilon", "conv1": "gamma"}
EPSILON = 1e-6
GAMMA = 0.25


def redistribute_relevance_based_on_neighbors(R_input, num_missing_bands=7, spread_ratio=0.1):
    """Give the last ``num_missing_bands`` bands a share of the relevance of the last band conv1 covers."""
    if num_missing_bands <= 0:
        return R_input
    last_covered_relevance = R_input[:, :, -num_missing_bands - 1, :, :].clone()
    additional_relevance = last_covered_relevance * spread_ratio
    per_band_relevance = additional_relevance / num_missing_bands
    redistribution_tensor = torch.zeros_like(R_input)
    redistribution_tensor[:, :, -num_missing_bands:, :, :] = per_band_relevance.unsqueeze(2)
    R_input += redistribution_tensor
    return R_input


def lrp_linear(layer, R, activation, rule="epsilon", epsilon=EPSILON, gamma=GAMMA):
    weight, bias = layer.weight, layer.bias
    z = activation @ weight.t() + bias
    z = z + 1e-9  # prevent division by zero
    if rule == "epsilon":
        z += epsilon * torch.sign(z)
        s = R / z
        c = s @ weight
        R_input = activation * c
    elif rule == "gamma":
        weight_gamma = weight + gamma * torch.clamp(weight, min=0)
        z = activation @ weight_gamma.t() + bias + 1e-9
        s = R / z
        c = s @ weight_gamma
        R_input = activation * c
    elif rule == "0":
        s = R / (z + 1e-9)
        c = s @ weight
        R_input = activation * c
    else:
        raise ValueError(f"Unsupported LRP rule: {rule}")
    return R_input.view(activation.shape)


def lrp_conv2d(layer, R, activation, rule="epsilon", epsilon=EPSILON, gamma=GAMMA):
    weight, bias = layer.weight, layer.bias
    z = F.conv2d(activation, weight, bias, stride=layer.stride, padding=layer.padding)
    z = z + 1e-9
    if rule == "epsilon":
        z += epsilon * torch.sign(z)
        s = R / z
        c = F.conv_transpose2d(s, weight.data.clone(), stride=layer.stride, padding=layer.padding)
        R_input = activation * c
    elif rule == "gamma":
        weight_gamma = weight + gamma * torch.clamp(weight, min=0)
        z = F.conv2d(activation, weight_gamma, bias, stride=layer.stride, padding=layer.padding) + 1e-9
        s = R / z
        c = F.conv_transpose2d(s, weight_gamma.data.clone(), stride=layer.stride, padding=layer.padding)
        R_input = activation * c
    elif rule == "0":
        s = R / (z + 1e-9)
        c = F.conv_transpose2d(s, weight.data.clone(), stride=layer.stride, padding=layer.padding)
        R_input = activation * c
    else:
        raise ValueError(f"Unsupported LRP rule: {rule}")
    return R_input


def lrp_conv3d(layer, R, activation, rule="epsilon", epsilon=EPSILON, gamma=GAMMA, output_padding=(0, 0, 0)):
    weight, bias = layer.weight, layer.bias
    z = F.conv3d(activation, weight, bias, stride=layer.stride, padding=layer.padding)
    z = z + 1e-9
    if R.shape != z.shape:
        R = R.view_as(z)
    w = weight
    if rule == "epsilon":
        z += epsilon * torch.sign(z)
    elif rule == "gamma":
        w = weight + gamma * torch.clamp(weight, min=0)
        z = F.conv3d(activation, w, bias, stride=layer.stride, padding=layer.padding) + 1e-9
    elif rule == "0":
        z = z + 1e-9
    else:
        raise ValueError(f"Unsupported LRP rule: {rule}")
    s = R / z
    # Same operation as an nn.ConvTranspose3d with these weights and no bias.
    c = F.conv_transpose3d(s, w.data.clone(), stride=layer.stride, padding=layer.padding,
                           output_padding=output_padding)
    return activation * c


def assign_relevance(output, y_true):
    """Start relevance: the logit of the true class, zero elsewhere."""
    R = torch.zeros_like(output)
    idx = torch.arange(len(y_true), device=output.device)
    R[idx, y_true] = output[idx, y_true]
    return R


def to_lrp_input(sample, ws, n_bands):
    """Loader batch (N, 1, ws*ws, B) -> (N, 1, B, ws, ws) as built for LRP."""
    return sample.unsqueeze(1).view(-1, 1, ws, ws, n_bands).permute(0, 1, 4, 3, 2)


@torch.no_grad()
def explain_batch(model, x, labels, num_missing_bands=7, spread_ratio=0.1):
    """Relevance (N, B, ws, ws) for a batch in LRP input layout (N, 1, B, ws, ws)."""
    activations, outputs, hooks = {}, {}, []

    def get_activation(name):
        def hook(module, inp, out):
            activations[name] = inp[0].detach()
            outputs[name] = out.detach()
        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv3d, nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_hook(get_activation(name)))
    output = model(x)
    for h in hooks:
        h.remove()

    R_current = assign_relevance(output, labels)
    for layer_name, layer in [("fc2", model.fc2), ("fc1", model.fc1), ("conv2", model.conv2), ("conv1", model.conv1)]:
        rule = LRP_RULES[layer_name]
        activation = activations[layer_name]
        R_current = R_current.view_as(outputs[layer_name])
        if isinstance(layer, nn.Linear):
            activation = activation.view(activation.size(0), -1)
            R_current = lrp_linear(layer, R_current, activation, rule)
        elif isinstance(layer, nn.Conv2d):
            R_current = lrp_conv2d(layer, R_current, activation, rule)
        else:  # conv1: pad the transposed convolution back to the full number of bands
            d_in, stride, k, pad = activation.shape[2], layer.stride[0], layer.kernel_size[0], layer.padding[0]
            d_out = (d_in + 2 * pad - k) // stride + 1
            output_padding = (d_in - ((d_out - 1) * stride - 2 * pad + k), 0, 0)
            R_current = lrp_conv3d(layer, R_current, activation, rule, output_padding=output_padding)
    R_current = redistribute_relevance_based_on_neighbors(R_current, num_missing_bands, spread_ratio)
    return R_current[:, 0]
