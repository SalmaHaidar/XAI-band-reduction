"""RISE for HSI-CNN and TRI-CNN (for TRI-CNN the masks are laid out as its input, bands last).

One set of masks is drawn once (after set_seed(42)) and reused for every sample. Mask type '1D': each band is kept
or zeroed (Bernoulli, p = density) at all pixels of the patch.
"""
from __future__ import annotations

import torch
from torch.distributions.bernoulli import Bernoulli


class RISE:
    def __init__(self, model, device, n_bands, ws=3, num_masks=5000, mask_type="1D", density=0.5,
                 normalise="n_masks", layout="hsicnn"):
        self.model, self.device = model, device
        self.n_bands, self.ws = n_bands, ws
        self.num_masks, self.mask_type, self.density = num_masks, mask_type, density
        self.normalise = normalise
        self.layout = layout
        self.masks = self.generate_masks()

    def generate_masks(self):
        bernoulli_dist = Bernoulli(probs=self.density)
        if self.mask_type == "1D":
            masks = bernoulli_dist.sample((self.num_masks, 1, 1, 1, self.n_bands))
            masks = masks.expand(-1, -1, self.ws, self.ws, -1)
        elif self.mask_type == "3D":
            masks = bernoulli_dist.sample((self.num_masks, 1, self.ws, self.ws, self.n_bands))
        else:
            raise ValueError("mask_type must be either '1D' or '3D'")
        if self.layout == "tricnn":
            return masks.to(self.device)  # (num_masks, 1, ws, ws, B)
        return masks.permute(0, 1, 4, 2, 3).to(self.device)  # (num_masks, 1, B, ws, ws)

    @torch.no_grad()
    def forward(self, input_image, target_class, batch_size=100):
        """Saliency of one input for ``target_class`` (the true label).

        HSI-CNN: input (1, 1, B, ws, ws) -> saliency (B, ws, ws). TRI-CNN: input (1, 1, ws, ws, B) -> (ws, ws, B).
        """
        self.model.eval()
        masked_inputs = input_image * self.masks
        preds = torch.cat([self.model(masked_inputs[i:i + batch_size])
                           for i in range(0, self.num_masks, batch_size)])
        scores = preds[:, target_class]  # logits, not probabilities
        weights = scores.view(-1, 1, 1, 1, 1)
        if self.normalise == "n_masks":
            saliency_map = (weights * self.masks).sum(dim=0) / (self.num_masks * self.density + 1e-8)
        elif self.normalise == "minmax_sum":
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            weights = scores.view(-1, 1, 1, 1, 1)
            saliency_map = (weights * self.masks).sum(dim=0) / (weights.sum() + 1e-8)
        else:
            raise ValueError(self.normalise)
        return saliency_map.squeeze(0)
