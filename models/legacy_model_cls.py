import torch
import torch.nn as nn

import config
from models.heads import ClassificationHead
from utils.pointops import index_points, knn_torch


class LegacyLocalGrouper(nn.Module):
    """Original kNN local feature module used by best_model_cls_final.pth."""

    def __init__(self, in_dim: int, out_dim: int, k: int):
        super().__init__()
        self.k = k

        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2 + 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU()
        )

        if in_dim != out_dim:
            self.res_proj = nn.Linear(in_dim, out_dim)
        else:
            self.res_proj = nn.Identity()

    def forward(self, coords: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        idx = knn_torch(coords, self.k)

        neighbor_coords = index_points(coords, idx)
        neighbor_feats = index_points(feats, idx)

        center_coords = coords.unsqueeze(2).expand_as(neighbor_coords)
        center_feats = feats.unsqueeze(2).expand_as(neighbor_feats)

        relative_coords = neighbor_coords - center_coords
        relative_dist = torch.norm(relative_coords, dim=-1, keepdim=True)

        local_feat = torch.cat(
            [center_feats, neighbor_feats - center_feats, relative_coords, relative_dist],
            dim=-1
        )

        local_feat = self.mlp(local_feat)
        local_feat = torch.max(local_feat, dim=2)[0]

        return local_feat + self.res_proj(feats)


class LegacyPointTransformerBackbone(nn.Module):
    """Original stable LocalGrouper + Transformer backbone."""

    def __init__(self):
        super().__init__()

        self.embedding = nn.Sequential(
            nn.Linear(3, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.GELU(),
            nn.Linear(config.EMBED_DIM, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.GELU()
        )

        self.local_grouper = LegacyLocalGrouper(
            in_dim=config.EMBED_DIM,
            out_dim=config.LOCAL_DIM,
            k=config.KNN_K
        )

        self.pos_embedding = nn.Sequential(
            nn.Linear(3, config.LOCAL_DIM),
            nn.GELU(),
            nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.LOCAL_DIM,
            nhead=config.NUM_HEADS,
            dim_feedforward=config.TRANSFORMER_DIM,
            dropout=config.DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.NUM_LAYERS
        )

        self.norm = nn.LayerNorm(config.LOCAL_DIM)

    def forward(self, points: torch.Tensor):
        x = self.embedding(points)
        x = self.local_grouper(points, x)
        x = x + self.pos_embedding(points)

        transformer_out = self.transformer(x)
        x = self.norm(x + transformer_out)

        global_max = torch.max(x, dim=1)[0]
        global_avg = torch.mean(x, dim=1)
        global_std = torch.std(x, dim=1)
        global_feat = torch.cat([global_max, global_avg, global_std], dim=-1)

        return x, global_feat


class LegacyPointCloudClassifier(nn.Module):
    """Classifier wrapper for the original stable model checkpoint."""

    def __init__(self):
        super().__init__()
        self.backbone = LegacyPointTransformerBackbone()
        self.head = ClassificationHead(in_dim=config.LOCAL_DIM * 3)

    def forward(self, points):
        _, global_feat = self.backbone(points)
        return self.head(global_feat)
