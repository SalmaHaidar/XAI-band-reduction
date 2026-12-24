from ..config import (HSICNN_CONV1_FULL, HSICNN_CONV1_SELECTED, TRICNN_KERNELS_FULL, TRICNN_KERNELS_SELECTED)
from .hsi_cnn import HSI_CNN
from .tri_cnn import TriCNN


def build_model(cfg, n_bands, n_classes, method=None):
    """Architecture for ``cfg.model`` / ``cfg.dataset``.

    ``method`` is None for the full band set, or the XAI method whose band selection is being retrained
    (the selected-band architecture differs from the full-band one, and for HSI-CNN also between methods).
    """
    if cfg.model == "hsicnn":
        k, s = HSICNN_CONV1_FULL if method is None else HSICNN_CONV1_SELECTED[(cfg.dataset, method)]
        return HSI_CNN(input_channels=n_bands, n_classes=n_classes, patch_size=cfg.ws, spec_kernel=k, spec_stride=s)
    if cfg.model == "tricnn":
        kw = TRICNN_KERNELS_FULL[cfg.dataset] if method is None else TRICNN_KERNELS_SELECTED
        return TriCNN(num_class=n_classes, dropout=cfg.dropout, input_size=(1, 1, cfg.ws, cfg.ws, n_bands), **kw)
    raise ValueError(cfg.model)


__all__ = ["HSI_CNN", "TriCNN", "build_model"]
