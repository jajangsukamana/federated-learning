"""
CNN model for MNIST dataset.

Architecture:
- Conv1: 1->32, 5x5
- Conv2: 32->64, 5x5
- FC1: 1024 -> 512
- FC2: 512 -> 10 (logits, NLLLoss expects log-probabilities)
"""

import torch.nn as nn
import torch.nn.functional as F


class CNNMNIST(nn.Module):
    """CNN for MNIST classification (10 digits, 28x28 grayscale)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        # Input: (batch, 1, 28, 28)
        x = F.relu(self.conv1(x))       # (batch, 32, 28, 28)
        x = F.max_pool2d(x, 2)           # (batch, 32, 14, 14)
        x = F.relu(self.conv2(x))       # (batch, 64, 14, 14)
        x = F.max_pool2d(x, 2)           # (batch, 64, 7, 7)
        x = x.view(x.size(0), -1)       # (batch, 64*7*7)
        x = F.relu(self.fc1(x))          # (batch, 512)
        x = self.fc2(x)                  # (batch, 10)
        return F.log_softmax(x, dim=1)
