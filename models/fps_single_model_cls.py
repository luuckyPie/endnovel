import torch
import torch.nn as nn

import config
from models.heads import ClassificationHead
from utils.pointops import (
    farthest_point_sample_torch,
    index_points,
    knn_point,
    knn_torch,
)


class SingleScaleLocalGrouper(nn.Module):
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


class SingleScaleFPSKNNPatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_groups = config.NUM_GROUPS
        self.group_size = config.GROUP_SIZE

        self.geo_mlp = nn.Sequential(
            nn.Linear(4, config.LOCAL_DIM),
            nn.LayerNorm(config.LOCAL_DIM),
            nn.GELU(),
            nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM)
        )

        self.patch_mlp = nn.Sequential(
            nn.Linear(config.LOCAL_DIM * 2, config.LOCAL_DIM),
            nn.LayerNorm(config.LOCAL_DIM),
            nn.GELU(),
            nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM),
            nn.LayerNorm(config.LOCAL_DIM),
            nn.GELU()
        )

        self.token_norm = nn.LayerNorm(config.LOCAL_DIM)

    def forward(self, points: torch.Tensor, point_tokens: torch.Tensor):
        with torch.no_grad():
            center_idx = farthest_point_sample_torch(
                points,
                self.num_groups,
                random_start=self.training
            )

        centers = index_points(points, center_idx)

        with torch.no_grad():
            neighbor_idx = knn_point(self.group_size, centers, points)

        grouped_points = index_points(points, neighbor_idx)
        grouped_tokens = index_points(point_tokens, neighbor_idx)

        relative_coords = grouped_points - centers.unsqueeze(2)
        relative_dist = torch.norm(relative_coords, dim=-1, keepdim=True)
        geo_feat = self.geo_mlp(torch.cat([relative_coords, relative_dist], dim=-1))

        center_tokens = index_points(point_tokens, center_idx).unsqueeze(2)
        center_tokens = center_tokens.expand_as(grouped_tokens)

        patch_feat = torch.cat([grouped_tokens - center_tokens, geo_feat], dim=-1)
        patch_feat = self.patch_mlp(patch_feat)
        patch_tokens = torch.max(patch_feat, dim=2)[0]
        patch_tokens = self.token_norm(patch_tokens + index_points(point_tokens, center_idx))

        return centers, patch_tokens


class SingleScalePointTransformerBackbone(nn.Module):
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

        self.local_grouper = SingleScaleLocalGrouper(
            in_dim=config.EMBED_DIM,
            out_dim=config.LOCAL_DIM,
            k=config.KNN_K
        )
        self.patch_embed = SingleScaleFPSKNNPatchEmbed()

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
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.NUM_LAYERS)

        patch_encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.LOCAL_DIM,
            nhead=config.NUM_HEADS,
            dim_feedforward=config.TRANSFORMER_DIM,
            dropout=config.DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.patch_transformer = nn.TransformerEncoder(patch_encoder_layer, num_layers=2)

        self.fusion = nn.Sequential(
            nn.Linear(config.LOCAL_DIM * 2, config.LOCAL_DIM),
            nn.LayerNorm(config.LOCAL_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT)
        )

        self.norm = nn.LayerNorm(config.LOCAL_DIM)

    def forward(self, points: torch.Tensor):
        x = self.embedding(points)
        point_tokens = self.local_grouper(points, x)

        point_tokens = point_tokens + self.pos_embedding(points)
        point_tokens = self.transformer(point_tokens)

        centers, patch_tokens = self.patch_embed(points, point_tokens)
        patch_tokens = patch_tokens + self.pos_embedding(centers)
        patch_tokens = self.patch_transformer(patch_tokens)

        point_global = torch.max(point_tokens, dim=1, keepdim=True)[0]
        point_global = point_global.expand(-1, patch_tokens.size(1), -1)

        x = self.fusion(torch.cat([patch_tokens, point_global], dim=-1))
        x = self.norm(x + patch_tokens)

        global_max = torch.max(x, dim=1)[0]
        global_avg = torch.mean(x, dim=1)
        global_std = torch.std(x, dim=1)
        global_feat = torch.cat([global_max, global_avg, global_std], dim=-1)

        return x, global_feat


class SingleScaleFPSPointCloudClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SingleScalePointTransformerBackbone()
        self.head = ClassificationHead(in_dim=config.LOCAL_DIM * 3)

    def forward(self, points):
        _, global_feat = self.backbone(points)
        return self.head(global_feat)
