"""TRI-CNN (three-branch 3-D CNN; Alkhatib et al., Remote Sensing 2023).

The spectral kernel and stride are arguments, because PaviaU, Salinas and the
selected-band runs each used different values (see ``config.TRICNN_KERNELS_*``). Spatial kernels are 3x3 throughout.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TriCNN(nn.Module):
    def __init__(self, num_class, dropout, input_size, spec_kernel=7, spec_stride=3, ss_kernel=3, ss_stride=3):
        super(TriCNN, self).__init__()
        self.input_size = input_size  # (1, 1, ws, ws, B)

        # Spectral branch
        self.conv1_spectral = nn.Conv3d(in_channels=1, out_channels=64, kernel_size=(1, 1, spec_kernel),
                                        stride=(1, 1, spec_stride))
        self.bn1_spectral = nn.BatchNorm3d(64)
        self.conv2_spectral = nn.Conv3d(in_channels=64, out_channels=64, kernel_size=(1, 1, spec_kernel),
                                        stride=(1, 1, spec_stride))

        # Spatial branch
        self.conv1_spatial = nn.Conv3d(in_channels=1, out_channels=64, kernel_size=(3, 3, 1))
        self.bn1_spatial = nn.BatchNorm3d(64)
        self.conv2_spatial = nn.Conv3d(in_channels=64, out_channels=64, kernel_size=(3, 3, 1))

        # Spectral-spatial branch
        self.conv1_spectral_spatial = nn.Conv3d(in_channels=1, out_channels=64, kernel_size=(3, 3, ss_kernel),
                                                stride=(1, 1, ss_stride))
        self.bn1_spectral_spatial = nn.BatchNorm3d(64)
        self.conv2_spectral_spatial = nn.Conv3d(in_channels=64, out_channels=64, kernel_size=(3, 3, ss_kernel),
                                                stride=(1, 1, ss_stride))

        self.num_features = self._get_num_features(input_size)

        self.fc1 = nn.Linear(self.num_features, 512)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(256, num_class)

    def _get_num_features(self, input_size):
        H, W, D = input_size[2], input_size[3], input_size[4]
        x = torch.zeros(1, 1, H, W, D)

        x_spectral = F.relu(self.bn1_spectral(self.conv1_spectral(x)))
        x_spectral = F.relu(self.conv2_spectral(x_spectral))
        num_features_spectral = x_spectral.numel()

        x_spatial = F.relu(self.bn1_spatial(self.conv1_spatial(x)))
        x_spatial = F.relu(self.conv2_spatial(x_spatial))
        num_features_spatial = x_spatial.numel()

        x_spectral_spatial = F.relu(self.bn1_spectral_spatial(self.conv1_spectral_spatial(x)))
        x_spectral_spatial = F.relu(self.conv2_spectral_spatial(x_spectral_spatial))
        num_features_spectral_spatial = x_spectral_spatial.numel()

        total_num_features = num_features_spectral + num_features_spatial + num_features_spectral_spatial
        total_num_features = total_num_features // x.size(0)
        return total_num_features

    def forward(self, x):
        x_spectral = F.relu(self.bn1_spectral(self.conv1_spectral(x)))
        x_spectral = F.relu(self.conv2_spectral(x_spectral))
        x_spectral = x_spectral.view(x_spectral.size(0), -1)

        x_spatial = F.relu(self.bn1_spatial(self.conv1_spatial(x)))
        x_spatial = F.relu(self.conv2_spatial(x_spatial))
        x_spatial = x_spatial.view(x_spatial.size(0), -1)

        x_spectral_spatial = F.relu(self.bn1_spectral_spatial(self.conv1_spectral_spatial(x)))
        x_spectral_spatial = F.relu(self.conv2_spectral_spatial(x_spectral_spatial))
        x_spectral_spatial = x_spectral_spatial.view(x_spectral_spatial.size(0), -1)

        result = torch.cat((x_spectral, x_spatial, x_spectral_spatial), dim=1)

        result = F.relu(self.fc1(result))
        result = self.dropout1(result)
        result = F.relu(self.fc2(result))
        result = self.dropout2(result)
        result = self.fc3(result)
        return result

    def to_model_input(self, sample):
        """Batch from the data loader -> (b, 1, ws, ws, B)."""
        _, _, ws, _, B = self.input_size
        return sample.unsqueeze(1).view(-1, 1, ws, ws, B)
