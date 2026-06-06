import torch
import torch.nn as nn

import config
from utils.pointops import (
    farthest_point_sample_torch,
    index_points,
    knn_point,
    knn_torch,
)


def build_geometry_stats(
    relative_coords: torch.Tensor,
    relative_dist: torch.Tensor
) -> torch.Tensor:
    coord_mean = torch.mean(relative_coords, dim=2)
    coord_std = torch.std(relative_coords, dim=2)
    coord_max = torch.max(relative_coords, dim=2)[0]
    coord_min = torch.min(relative_coords, dim=2)[0]
    dist_mean = torch.mean(relative_dist, dim=2)
    dist_max = torch.max(relative_dist, dim=2)[0]
    dist_std = torch.std(relative_dist, dim=2)

    return torch.cat(
        [
            coord_mean,
            coord_std,
            coord_max,
            coord_min,
            dist_mean,
            dist_max,
            dist_std
        ],
        dim=-1
    )

def build_covariance_stats(relative_coords: torch.Tensor) -> torch.Tensor:
    coords = relative_coords.float()
    centered = coords - torch.mean(coords, dim=2, keepdim=True)
    cov = torch.matmul(centered.transpose(-1, -2), centered)
    cov = cov / max(relative_coords.size(2) - 1, 1)
    if cov.is_cuda:
        with torch.amp.autocast("cuda", enabled=False):
            eigvals = torch.linalg.eigvalsh(cov.float()).clamp_min(0.0)
    else:
        eigvals = torch.linalg.eigvalsh(cov.float()).clamp_min(0.0)
    eigvals = torch.flip(eigvals, dims=[-1])
    eig_sum = torch.sum(eigvals, dim=-1, keepdim=True).clamp_min(1e-6)
    eig_norm = eigvals / eig_sum
    lambda1 = eigvals[..., 0:1].clamp_min(1e-6)
    linearity = (eigvals[..., 0:1] - eigvals[..., 1:2]) / lambda1
    planarity = (eigvals[..., 1:2] - eigvals[..., 2:3]) / lambda1
    scattering = eigvals[..., 2:3] / lambda1
    cov_stats = torch.cat([eig_norm, linearity, planarity, scattering], dim=-1)
    return cov_stats.to(relative_coords.dtype)


def zero_last_linear(module: nn.Module) -> None:
    for layer in reversed(module):
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
            return


class LocalGrouper(nn.Module):
    """Coordinate-guided kNN local feature enhancement for point tokens."""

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
            [
                center_feats,
                neighbor_feats - center_feats,
                relative_coords,
                relative_dist
            ],
            dim=-1
        )

        local_feat = self.mlp(local_feat)
        local_feat = torch.max(local_feat, dim=2)[0]

        residual = self.res_proj(feats)
        return local_feat + residual


class FPSKNNPatchEmbed(nn.Module):
    """FPS-selected local patch embedding with multi-scale kNN neighborhoods."""

    def __init__(self):
        super().__init__()
        self.num_groups = config.NUM_GROUPS
        self.group_size = config.GROUP_SIZE
        self.extra_group_sizes = list(getattr(config, "MULTISCALE_EXTRA_GROUP_SIZES", []))
        self.use_geometry_stats = getattr(config, "USE_GEOMETRY_STATS", False)
        self.use_covariance_stats = getattr(config, "USE_COVARIANCE_STATS", False)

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

        self.extra_patch_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.LOCAL_DIM * 2, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU(),
                nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU()
            )
            for _ in self.extra_group_sizes
        ])

        if self.use_geometry_stats:
            self.stat_mlp = nn.Sequential(
                nn.Linear(15, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU(),
                nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM)
            )

        if self.use_covariance_stats:
            self.cov_mlp = nn.Sequential(
                nn.Linear(6, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU(),
                nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM)
            )
            zero_last_linear(self.cov_mlp)

        scale_count = 1 + len(self.extra_group_sizes)
        if scale_count > 1:
            self.scale_fusion = nn.Sequential(
                nn.Linear(config.LOCAL_DIM * scale_count, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU(),
                nn.Dropout(config.DROPOUT)
            )
        else:
            self.scale_fusion = nn.Identity()

        self.token_norm = nn.LayerNorm(config.LOCAL_DIM)

    def _encode_scale(
        self,
        points: torch.Tensor,
        point_tokens: torch.Tensor,
        centers: torch.Tensor,
        center_tokens: torch.Tensor,
        group_size: int,
        patch_mlp: nn.Module
    ) -> torch.Tensor:
        with torch.no_grad():
            neighbor_idx = knn_point(group_size, centers, points)

        grouped_points = index_points(points, neighbor_idx)
        grouped_tokens = index_points(point_tokens, neighbor_idx)

        relative_coords = grouped_points - centers.unsqueeze(2)
        relative_dist = torch.norm(relative_coords, dim=-1, keepdim=True)
        geo_feat = self.geo_mlp(torch.cat([relative_coords, relative_dist], dim=-1))

        center_tokens_expanded = center_tokens.unsqueeze(2).expand_as(grouped_tokens)

        patch_feat = torch.cat([grouped_tokens - center_tokens_expanded, geo_feat], dim=-1)
        patch_feat = patch_mlp(patch_feat)

        patch_tokens = torch.max(patch_feat, dim=2)[0]

        if self.use_geometry_stats:
            stats = build_geometry_stats(
                relative_coords,
                relative_dist
            )
            patch_tokens = patch_tokens + self.stat_mlp(stats)

        if self.use_covariance_stats:
            patch_tokens = patch_tokens + self.cov_mlp(build_covariance_stats(relative_coords))

        return patch_tokens

    def forward(self, points: torch.Tensor, point_tokens: torch.Tensor):
        with torch.no_grad():
            center_idx = farthest_point_sample_torch(
                points,
                self.num_groups,
                random_start=self.training
            )

        centers = index_points(points, center_idx)
        center_tokens = index_points(point_tokens, center_idx)

        scale_tokens = [
            self._encode_scale(
                points,
                point_tokens,
                centers,
                center_tokens,
                self.group_size,
                self.patch_mlp
            )
        ]

        for group_size, patch_mlp in zip(self.extra_group_sizes, self.extra_patch_mlps):
            scale_tokens.append(
                self._encode_scale(
                    points,
                    point_tokens,
                    centers,
                    center_tokens,
                    group_size,
                    patch_mlp
                )
            )

        if len(scale_tokens) > 1:
            patch_tokens = self.scale_fusion(torch.cat(scale_tokens, dim=-1))
            patch_tokens = patch_tokens + scale_tokens[0]
        else:
            patch_tokens = scale_tokens[0]

        patch_tokens = self.token_norm(patch_tokens + center_tokens)

        return centers, patch_tokens


class HierarchicalPatchEmbed(nn.Module):
    """Second-stage FPS-kNN aggregation over local patch tokens."""

    def __init__(self):
        super().__init__()
        self.num_groups = config.SECOND_NUM_GROUPS
        self.group_size = config.SECOND_GROUP_SIZE
        self.use_geometry_stats = getattr(config, "USE_GEOMETRY_STATS", False)
        self.use_covariance_stats = getattr(config, "USE_COVARIANCE_STATS", False)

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

        if self.use_geometry_stats:
            self.stat_mlp = nn.Sequential(
                nn.Linear(15, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU(),
                nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM)
            )

        if self.use_covariance_stats:
            self.cov_mlp = nn.Sequential(
                nn.Linear(6, config.LOCAL_DIM),
                nn.LayerNorm(config.LOCAL_DIM),
                nn.GELU(),
                nn.Linear(config.LOCAL_DIM, config.LOCAL_DIM)
            )
            zero_last_linear(self.cov_mlp)

        self.token_norm = nn.LayerNorm(config.LOCAL_DIM)

    def forward(self, centers: torch.Tensor, patch_tokens: torch.Tensor):
        with torch.no_grad():
            center_idx = farthest_point_sample_torch(
                centers,
                self.num_groups,
                random_start=self.training
            )

        super_centers = index_points(centers, center_idx)
        center_tokens = index_points(patch_tokens, center_idx)

        with torch.no_grad():
            neighbor_idx = knn_point(self.group_size, super_centers, centers)

        grouped_centers = index_points(centers, neighbor_idx)
        grouped_tokens = index_points(patch_tokens, neighbor_idx)

        relative_coords = grouped_centers - super_centers.unsqueeze(2)
        relative_dist = torch.norm(relative_coords, dim=-1, keepdim=True)
        geo_feat = self.geo_mlp(torch.cat([relative_coords, relative_dist], dim=-1))

        center_tokens_expanded = center_tokens.unsqueeze(2).expand_as(grouped_tokens)
        local_feat = torch.cat([grouped_tokens - center_tokens_expanded, geo_feat], dim=-1)
        local_feat = self.patch_mlp(local_feat)
        super_tokens = torch.max(local_feat, dim=2)[0]

        if self.use_geometry_stats:
            stats = build_geometry_stats(
                relative_coords,
                relative_dist
            )
            super_tokens = super_tokens + self.stat_mlp(stats)

        if self.use_covariance_stats:
            super_tokens = super_tokens + self.cov_mlp(build_covariance_stats(relative_coords))

        super_tokens = self.token_norm(super_tokens + center_tokens)

        return super_centers, super_tokens


class PointTransformerBackbone(nn.Module):
    """Hybrid point/patch Transformer backbone with FPS-kNN input embedding."""

    def __init__(self):
        super().__init__()
        self.input_dim = getattr(config, "INPUT_DIM", 3)

        self.embedding = nn.Sequential(
            nn.Linear(self.input_dim, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.GELU(),
            nn.Linear(config.EMBED_DIM, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.GELU()
        )

        self.local_grouper = LocalGrouper(
            in_dim=config.EMBED_DIM,
            out_dim=config.LOCAL_DIM,
            k=config.KNN_K
        )

        self.patch_embed = FPSKNNPatchEmbed()
        self.use_hierarchical = getattr(config, "USE_HIERARCHICAL_PATCHES", False)
        if self.use_hierarchical:
            self.hierarchical_embed = HierarchicalPatchEmbed()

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

        patch_encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.LOCAL_DIM,
            nhead=config.NUM_HEADS,
            dim_feedforward=config.TRANSFORMER_DIM,
            dropout=config.DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.patch_transformer = nn.TransformerEncoder(
            patch_encoder_layer,
            num_layers=2
        )

        if self.use_hierarchical:
            hier_encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.LOCAL_DIM,
                nhead=config.NUM_HEADS,
                dim_feedforward=config.TRANSFORMER_DIM,
                dropout=config.DROPOUT,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )

            self.hierarchical_transformer = nn.TransformerEncoder(
                hier_encoder_layer,
                num_layers=getattr(config, "SECOND_NUM_LAYERS", 1)
            )

        self.fusion = nn.Sequential(
            nn.Linear(config.LOCAL_DIM * 2, config.LOCAL_DIM),
            nn.LayerNorm(config.LOCAL_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT)
        )

        self.norm = nn.LayerNorm(config.LOCAL_DIM)

    def forward(self, points: torch.Tensor):
        coords = points[:, :, :3]
        model_input = points[:, :, :self.input_dim]

        x = self.embedding(model_input)
        point_tokens = self.local_grouper(coords, x)

        point_tokens = point_tokens + self.pos_embedding(coords)
        point_tokens = self.transformer(point_tokens)

        centers, patch_tokens = self.patch_embed(coords, point_tokens)
        patch_tokens = patch_tokens + self.pos_embedding(centers)
        patch_tokens = self.patch_transformer(patch_tokens)

        point_global = torch.max(point_tokens, dim=1, keepdim=True)[0]
        point_global = point_global.expand(-1, patch_tokens.size(1), -1)

        x = self.fusion(torch.cat([patch_tokens, point_global], dim=-1))
        x = self.norm(x + patch_tokens)

        if self.use_hierarchical:
            super_centers, x = self.hierarchical_embed(centers, x)
            x = x + self.pos_embedding(super_centers)
            x = self.hierarchical_transformer(x)

        global_max = torch.max(x, dim=1)[0]
        global_avg = torch.mean(x, dim=1)
        global_std = torch.std(x, dim=1)

        global_feat = torch.cat([global_max, global_avg, global_std], dim=-1)

        return x, global_feat
