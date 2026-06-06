import torch.nn as nn
import config


class ClassificationHead(nn.Module):
    """最终版点云分类头。"""

    def __init__(self, in_dim: int):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),

            nn.Linear(256, config.NUM_CLASSES)
        )

    def forward(self, x):
        return self.classifier(x)