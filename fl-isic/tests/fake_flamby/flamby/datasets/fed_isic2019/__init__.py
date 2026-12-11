"""Stand-in for flamby.datasets.fed_isic2019 so isic.py runs on a CPU in
seconds: small random images, a tiny conv net with BatchNorm, plain cross
entropy. Each hospital gets its own label mix, so the methods actually differ.
Only the names isic.py imports are provided."""
import torch
from torch import nn
from torch.utils.data import Dataset

BATCH_SIZE = 8
LR = 5e-4
NUM_CLIENTS = 6
SIZES = [60, 40, 32, 24, 16, 12]


class FedIsic2019(Dataset):
    def __init__(self, center=0, train=True, pooled=False, data_path=None):
        g = torch.Generator().manual_seed(100 * center + int(train))
        n = SIZES[center] if train else max(4, SIZES[center] // 4)
        # hospital-specific label mix: center c favours class c
        probs = torch.full((8,), 1.0)
        probs[center] = 6.0
        self.y = torch.multinomial(probs, n, replacement=True, generator=g)
        self.x = torch.randn(n, 3, 8, 8, generator=g) + self.y.view(-1, 1, 1, 1) * 0.3

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class Baseline(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 8))

    def forward(self, x):
        return self.net(x)


class BaselineLoss(nn.CrossEntropyLoss):
    pass
