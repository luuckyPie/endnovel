import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from models.backbone import PointTransformerBackbone
from models.heads import ClassificationHead
from utils.pointops import index_points, knn_torch


class AttentionGlobalEnhancer(nn.Module):
    """Learn a weighted summary over Transformer patch tokens."""

    def __init__(self, token_dim: int, out_dim: int):
        super().__init__()

        self.score = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim // 4),
            nn.GELU(),
            nn.Linear(token_dim // 4, 1)
        )

        self.proj = nn.Sequential(
            nn.Linear(token_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(config.DROPOUT)
        )

        self.scale = nn.Parameter(
            torch.tensor(float(getattr(config, "ATTENTION_POOL_SCALE", 0.2)))
        )

    def forward(self, tokens):
        weights = torch.softmax(self.score(tokens), dim=1)
        pooled = torch.sum(tokens * weights, dim=1)
        return self.proj(pooled) * self.scale


class EdgeConvBlock(nn.Module):
    """Lightweight EdgeConv block over a fixed kNN graph."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2 + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU()
        )

    def forward(self, coords, feats, idx):
        neighbor_feats = index_points(feats, idx)
        neighbor_coords = index_points(coords, idx)
        center_feats = feats.unsqueeze(2).expand_as(neighbor_feats)
        center_coords = coords.unsqueeze(2).expand_as(neighbor_coords)

        edge_feat = torch.cat(
            [
                center_feats,
                neighbor_feats - center_feats,
                neighbor_coords - center_coords
            ],
            dim=-1
        )
        edge_feat = self.mlp(edge_feat)
        return torch.max(edge_feat, dim=2)[0]


class EdgeAuxiliaryClassifier(nn.Module):
    """Auxiliary dynamic-graph classifier used as a residual logits branch."""

    def __init__(self):
        super().__init__()
        self.k = getattr(config, "EDGE_K", 20)
        self.edge1 = EdgeConvBlock(3, 64)
        self.edge2 = EdgeConvBlock(64, 128)
        self.classifier = nn.Sequential(
            nn.Linear((64 + 128) * 2, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(128, config.NUM_CLASSES)
        )

    def forward(self, points):
        coords = points[:, :, :3]
        with torch.no_grad():
            idx = knn_torch(coords, self.k)

        feat1 = self.edge1(coords, coords, idx)
        feat2 = self.edge2(coords, feat1, idx)
        feat = torch.cat([feat1, feat2], dim=-1)
        global_feat = torch.cat(
            [
                torch.max(feat, dim=1)[0],
                torch.mean(feat, dim=1)
            ],
            dim=-1
        )
        return self.classifier(global_feat)


def knn_feature(x: torch.Tensor, k: int) -> torch.Tensor:
    inner = -2.0 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    return pairwise_distance.topk(k=k, dim=-1)[1]


def get_graph_feature(x: torch.Tensor, k: int) -> torch.Tensor:
    batch_size, num_dims, num_points = x.size()
    idx = knn_feature(x, k)
    device = x.device

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)

    x_t = x.transpose(2, 1).contiguous()
    feature = x_t.view(batch_size * num_points, num_dims)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x_center = x_t.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x_center, x_center), dim=3)
    return feature.permute(0, 3, 1, 2).contiguous()


class DGCNNAuxiliaryClassifier(nn.Module):
    """Dynamic graph CNN branch for complementary local geometric logits."""

    def __init__(self):
        super().__init__()
        self.k = getattr(config, "DGCNN_K", 20)
        emb_dim = getattr(config, "DGCNN_EMB_DIM", 1024)

        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, emb_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * 2, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(config.DROPOUT),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, config.NUM_CLASSES)
        )

    def forward(self, points):
        x = points[:, :, :3].transpose(2, 1).contiguous()

        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.conv5(x)

        global_max = F.adaptive_max_pool1d(x, 1).view(x.size(0), -1)
        global_avg = F.adaptive_avg_pool1d(x, 1).view(x.size(0), -1)
        return self.classifier(torch.cat((global_max, global_avg), dim=1))


class PointCloudClassifier(nn.Module):
    """Point cloud classifier with FPS-kNN Transformer backbone."""

    def __init__(self):
        super().__init__()

        self.backbone = PointTransformerBackbone()
        self.use_attention_pooling = getattr(config, "USE_ATTENTION_POOLING", False)
        self.use_edge_aux = getattr(config, "USE_EDGE_AUX", False)
        self.use_dgcnn_aux = getattr(config, "USE_DGCNN_AUX", False)
        self.last_aux_logits = None
        self.last_dgcnn_logits = None

        head_in_dim = config.LOCAL_DIM * 3
        if self.use_attention_pooling:
            self.attention_pool = AttentionGlobalEnhancer(
                token_dim=config.LOCAL_DIM,
                out_dim=head_in_dim
            )

        self.head = ClassificationHead(in_dim=head_in_dim)
        if self.use_edge_aux:
            self.edge_aux = EdgeAuxiliaryClassifier()
            self.edge_logit_scale = nn.Parameter(
                torch.tensor(float(getattr(config, "EDGE_LOGIT_SCALE_INIT", 0.0)))
            )
        if self.use_dgcnn_aux:
            self.dgcnn_aux = DGCNNAuxiliaryClassifier()
            self.dgcnn_logit_scale = nn.Parameter(
                torch.tensor(float(getattr(config, "DGCNN_LOGIT_SCALE_INIT", 0.0)))
            )

    def forward(self, points):
        tokens, global_feat = self.backbone(points)
        if self.use_attention_pooling:
            global_feat = global_feat + self.attention_pool(tokens)
        logits = self.head(global_feat)
        self.last_aux_logits = None
        self.last_dgcnn_logits = None
        if self.use_edge_aux:
            self.last_aux_logits = self.edge_aux(points)
            logits = logits + self.edge_logit_scale * self.last_aux_logits
        if self.use_dgcnn_aux:
            self.last_dgcnn_logits = self.dgcnn_aux(points)
            fusion_scale = getattr(config, "DGCNN_FUSION_SCALE_OVERRIDE", None)
            if fusion_scale is None:
                fusion_scale = self.dgcnn_logit_scale
            else:
                fusion_scale = float(fusion_scale)
            logits = logits + fusion_scale * self.last_dgcnn_logits
        return logits
