"""HSI-CNN (Luo et al., ICALIP 2018).

The first convolution's spectral kernel and stride are arguments, because the
full-band and the selected-band runs used different values (see ``config.HSICNN_CONV1_*``).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class HSI_CNN(nn.Module):
    """
    HSI-CNN: A Novel Convolution Neural Network for Hyperspectral Image
    Yanan Luo, Jie Zou, Chengfei Yao, Tao Li, Gang Bai
    International Conference on Pattern Recognition 2018
    """

    @staticmethod
    def weight_init(m):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
            init.kaiming_uniform_(m.weight)
            if m.bias is not None:
                init.zeros_(m.bias)

    def __init__(self, input_channels, n_classes, patch_size=3, n_planes=90, spec_kernel=24, spec_stride=9):
        super(HSI_CNN, self).__init__()
        self.input_channels = input_channels
        self.patch_size = patch_size
        self.n_planes = n_planes
        self.conv1 = nn.Conv3d(1, 90, (spec_kernel, 3, 3), padding=0, stride=(spec_stride, 1, 1))
        self.conv2 = nn.Conv2d(1, 64, (3, 3), stride=(1, 1))
        self.features_size = self._get_final_flattened_size()
        self.fc1 = nn.Linear(self.features_size, 1024)
        self.fc2 = nn.Linear(1024, n_classes)
        self.apply(self.weight_init)

    def _get_final_flattened_size(self):
        with torch.no_grad():
            x = torch.zeros((1, 1, self.input_channels, self.patch_size, self.patch_size))
            x = self.conv1(x)
            b = x.size(0)
            x = x.view(b, 1, -1, self.n_planes)
            x = self.conv2(x)
            _, c, w, h = x.size()
        return c * w * h

    def forward(self, x):
        x = F.relu(self.conv1(x))
        batch_size = x.size(0)
        x = x.view(batch_size, 1, -1, self.n_planes)
        x = F.relu(self.conv2(x))
        x = x.view(batch_size, -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def compute_l2_loss(self, w):
        return torch.square(w).sum()

    def to_model_input(self, sample):
        """Batch from the data loader -> (b, 1, B, ws, ws)."""
        ws, B = self.patch_size, self.input_channels
        return sample.view(-1, ws, ws, B).permute(0, 3, 1, 2).unsqueeze(1)
