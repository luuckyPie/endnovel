import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config
from utils.pointops import (
    read_off,
    sample_points_from_mesh,
    sample_points_with_normals_from_mesh,
    farthest_point_sample_numpy,
    normalize_point_cloud,
    random_jitter,
    random_scale,
)


def random_rotate_z(points: np.ndarray) -> np.ndarray:
    """绕 z 轴随机旋转点云。"""
    theta = np.random.uniform(0, 2 * np.pi)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    rot = np.array([
        [cos_theta, -sin_theta, 0],
        [sin_theta, cos_theta, 0],
        [0, 0, 1]
    ], dtype=np.float32)

    points = points.copy()
    points[:, :3] = points[:, :3] @ rot.T
    if points.shape[1] > 3:
        points[:, 3:6] = points[:, 3:6] @ rot.T
    return points.astype(np.float32)


def random_shift(points: np.ndarray, shift_range: float = 0.1) -> np.ndarray:
    """随机平移点云。"""
    shifts = np.random.uniform(-shift_range, shift_range, size=(1, 3))
    points = points.copy()
    points[:, :3] = points[:, :3] + shifts
    return points.astype(np.float32)


def random_point_dropout(points: np.ndarray, max_dropout_ratio: float = 0.1) -> np.ndarray:
    """随机丢弃部分点，并用第一个点替代。"""
    dropout_ratio = np.random.random() * max_dropout_ratio
    drop_idx = np.where(np.random.random(points.shape[0]) <= dropout_ratio)[0]

    if len(drop_idx) > 0:
        points[drop_idx, :] = points[0, :]

    return points.astype(np.float32)


class ModelNet40Dataset(Dataset):
    """ModelNet40 原始 OFF 数据集读取器，支持 4096 点缓存。"""

    def __init__(
        self,
        split: str = "train",
        limit: int = None,
        use_cache: bool = True,
        random_sample: bool = None
    ):
        self.split = split
        self.num_points = config.NUM_POINTS
        self.cache_points = config.CACHE_POINTS
        self.data_root = config.DATA_ROOT
        self.metadata_csv = config.METADATA_CSV
        self.use_cache = use_cache
        self.use_normals = getattr(config, "USE_NORMALS", False)

        if random_sample is None:
            self.random_sample = split == "train"
        else:
            self.random_sample = random_sample

        cache_suffix = "points_normals" if self.use_normals else "points"
        self.cache_dir = os.path.join(
            os.path.dirname(self.metadata_csv),
            f"cache_modelnet40_{cache_suffix}_{self.cache_points}"
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        self.df = pd.read_csv(self.metadata_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        if limit is not None:
            self.df = self.df.iloc[:limit].reset_index(drop=True)

        class_names = sorted([
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d))
        ])
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.labels = [
            self.class_to_idx[row["object_id"].rsplit("_", 1)[0]]
            for _, row in self.df.iterrows()
        ]

    def __len__(self):
        return len(self.df)

    def _resolve_off_path(self, row) -> str:
        rel_path = row["object_path"]
        full_path = os.path.join(self.data_root, rel_path)

        if os.path.exists(full_path):
            return full_path

        object_id = row["object_id"]
        split = row["split"]
        filename = object_id + ".off"

        inferred_class = object_id.rsplit("_", 1)[0]
        candidate = os.path.join(self.data_root, inferred_class, split, filename)

        if os.path.exists(candidate):
            return candidate

        csv_class = row["class"]
        candidate2 = os.path.join(self.data_root, csv_class, split, filename)

        if os.path.exists(candidate2):
            return candidate2

        raise FileNotFoundError(f"Cannot find OFF file for {object_id}")

    def _get_cache_path(self, object_id: str) -> str:
        normal_tag = "_normals" if self.use_normals else ""
        cache_name = f"{object_id}_{self.cache_points}{normal_tag}.npy"
        return os.path.join(self.cache_dir, cache_name)

    def _load_or_create_cache_points(self, row) -> np.ndarray:
        object_id = row["object_id"]
        cache_path = self._get_cache_path(object_id)

        if self.use_cache and os.path.exists(cache_path):
            points = np.load(cache_path)
            expected_dim = 6 if self.use_normals else 3
            if points.ndim == 2 and points.shape[1] == expected_dim:
                return points.astype(np.float32)

        full_path = self._resolve_off_path(row)
        vertices, faces = read_off(full_path)

        if self.use_normals:
            points = sample_points_with_normals_from_mesh(
                vertices,
                faces,
                n_points=self.cache_points * 2
            )
        else:
            points = sample_points_from_mesh(vertices, faces, n_points=self.cache_points * 2)
        points = farthest_point_sample_numpy(points, self.cache_points)
        points = points.astype(np.float32)

        if self.use_cache:
            np.save(cache_path, points)

        return points

    def _sample_input_points(self, points: np.ndarray) -> np.ndarray:
        n = len(points)

        if n == 0:
            dim = 6 if self.use_normals else 3
            return np.zeros((self.num_points, dim), dtype=np.float32)

        if n >= self.num_points:
            if self.random_sample:
                idx = np.random.choice(n, self.num_points, replace=False)
                points = points[idx]
            else:
                points = points[:self.num_points]
        else:
            idx = np.random.choice(n, self.num_points, replace=True)
            points = points[idx]

        return points.astype(np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        object_id = row["object_id"]
        class_name = object_id.rsplit("_", 1)[0]
        label = self.class_to_idx[class_name]

        try:
            cache_points = self._load_or_create_cache_points(row)
            points = self._sample_input_points(cache_points)

            if config.NORMALIZE:
                points = normalize_point_cloud(points)

            if self.split == "train" and config.USE_AUGMENT:
                if getattr(config, "AUG_ROTATE_Z", True):
                    points = random_rotate_z(points)
                if getattr(config, "AUG_SCALE", True):
                    points = random_scale(
                        points,
                        low=getattr(config, "AUG_SCALE_LOW", 0.8),
                        high=getattr(config, "AUG_SCALE_HIGH", 1.25)
                    )
                if getattr(config, "AUG_SHIFT", True):
                    points = random_shift(
                        points,
                        shift_range=getattr(config, "AUG_SHIFT_RANGE", 0.1)
                    )
                if getattr(config, "AUG_JITTER", True):
                    points = random_jitter(
                        points,
                        sigma=getattr(config, "AUG_JITTER_SIGMA", 0.005),
                        clip=getattr(config, "AUG_JITTER_CLIP", 0.02)
                    )
                if getattr(config, "AUG_POINT_DROPOUT", True):
                    points = random_point_dropout(
                        points,
                        max_dropout_ratio=getattr(config, "AUG_POINT_DROPOUT_MAX", 0.05)
                    )

        except Exception as e:
            print(f"[WARNING] Failed to load {object_id}: {e}")
            dim = 6 if self.use_normals else 3
            points = np.zeros((self.num_points, dim), dtype=np.float32)

        return torch.tensor(points, dtype=torch.float32), int(label)
