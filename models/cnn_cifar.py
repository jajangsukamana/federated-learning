"""
CNN model for CIFAR-10 dataset.

Architecture:
- Conv1: 3->64, 5x5
- Conv2: 64->128, 5x5
- FC1: 128*5*5 -> 256
- FC2: 256 -> 128
- FC3: 128 -> 10 (logits)
"""

import torch.nn as nn
import torch.nn.functional as F


class CNNCIFAR(nn.Module):
    """CNN for CIFAR-10 classification (10 classes, 32x32 RGB)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        # Input: (batch, 3, 32, 32)
        x = F.relu(self.conv1(x))       # (batch, 64, 32, 32)
        x = F.max_pool2d(x, 2)           # (batch, 64, 16, 16)
        x = F.relu(self.conv2(x))       # (batch, 128, 16, 16)
        x = F.max_pool2d(x, 2)           # (batch, 128, 8, 8)
        x = x.view(x.size(0), -1)       # (batch, 128*8*8)
        x = F.relu(self.fc1(x))          # (batch, 256)
        x = F.relu(self.fc2(x))          # (batch, 128)
        x = self.fc3(x)                  # (batch, 10)
        return F.log_softmax(x, dim=1)
