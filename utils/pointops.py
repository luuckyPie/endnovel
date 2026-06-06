import numpy as np
import torch


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """归一化点云到单位球附近。"""
    coords = points[:, :3]
    centroid = np.mean(coords, axis=0)
    coords = coords - centroid
    max_dist = np.max(np.sqrt(np.sum(coords ** 2, axis=1)))
    coords = coords / (max_dist + 1e-6)
    if points.shape[1] > 3:
        return np.concatenate([coords, points[:, 3:]], axis=1).astype(np.float32)
    return coords.astype(np.float32)


def random_jitter(points: np.ndarray, sigma: float = 0.01, clip: float = 0.05) -> np.ndarray:
    """对点云添加随机噪声。"""
    jitter = np.clip(sigma * np.random.randn(*points[:, :3].shape), -clip, clip)
    points = points.copy()
    points[:, :3] = points[:, :3] + jitter
    return points.astype(np.float32)


def random_scale(points: np.ndarray, low: float = 0.8, high: float = 1.25) -> np.ndarray:
    """对点云做随机缩放。"""
    scale = np.random.uniform(low, high)
    points = points.copy()
    points[:, :3] = points[:, :3] * scale
    return points.astype(np.float32)


def read_off(file_path: str):
    """读取 OFF 网格文件，返回顶点和三角面。"""
    with open(file_path, "r") as f:
        first_line = f.readline().strip()

        if first_line == "OFF":
            counts = f.readline().strip().split()
        elif first_line.startswith("OFF"):
            counts = first_line[3:].strip().split()
            if len(counts) < 3:
                counts = f.readline().strip().split()
        else:
            raise ValueError(f"Invalid OFF file: {file_path}")

        n_verts, n_faces, _ = map(int, counts[:3])

        vertices = []
        for _ in range(n_verts):
            parts = f.readline().strip().split()
            if len(parts) >= 3:
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
        vertices = np.array(vertices, dtype=np.float64)

        faces = []
        for _ in range(n_faces):
            parts = f.readline().strip().split()
            if len(parts) < 4:
                continue
            nums = list(map(int, parts))
            face_n = nums[0]
            if face_n < 3:
                continue
            tri = nums[1:4]
            if min(tri) < 0 or max(tri) >= len(vertices):
                continue
            faces.append(tri)
        faces = np.array(faces, dtype=np.int64)

    return vertices, faces


def sample_points_from_vertices(vertices: np.ndarray, n_points: int = 1024) -> np.ndarray:
    """从顶点中直接采样点云，作为兜底方案。"""
    valid_mask = np.all(np.isfinite(vertices), axis=1)
    vertices = vertices[valid_mask]

    if len(vertices) == 0:
        return np.zeros((n_points, 3), dtype=np.float32)

    if len(vertices) >= n_points:
        idx = np.random.choice(len(vertices), n_points, replace=False)
    else:
        idx = np.random.choice(len(vertices), n_points, replace=True)

    return vertices[idx].astype(np.float32)


def sample_points_from_mesh(vertices: np.ndarray, faces: np.ndarray, n_points: int = 2048) -> np.ndarray:
    """从网格表面采样点云。"""
    if vertices is None or len(vertices) == 0:
        return np.zeros((n_points, 3), dtype=np.float32)

    if faces is None or len(faces) == 0:
        return sample_points_from_vertices(vertices, n_points)

    valid_face_mask = np.all((faces >= 0) & (faces < len(vertices)), axis=1)
    faces = faces[valid_face_mask]

    if len(faces) == 0:
        return sample_points_from_vertices(vertices, n_points)

    tri_vertices = vertices[faces]
    finite_tri_mask = np.all(np.isfinite(tri_vertices), axis=(1, 2))
    tri_vertices = tri_vertices[finite_tri_mask]

    if len(tri_vertices) == 0:
        return sample_points_from_vertices(vertices, n_points)

    vec1 = tri_vertices[:, 1] - tri_vertices[:, 0]
    vec2 = tri_vertices[:, 2] - tri_vertices[:, 0]
    cross = np.cross(vec1, vec2)
    face_areas = np.linalg.norm(cross, axis=1) * 0.5

    valid_area_mask = np.isfinite(face_areas) & (face_areas > 1e-12)
    tri_vertices = tri_vertices[valid_area_mask]
    face_areas = face_areas[valid_area_mask]

    if len(face_areas) == 0:
        return sample_points_from_vertices(vertices, n_points)

    area_sum = np.sum(face_areas)
    if not np.isfinite(area_sum) or area_sum <= 1e-12:
        return sample_points_from_vertices(vertices, n_points)

    face_probs = face_areas / area_sum
    if np.any(~np.isfinite(face_probs)):
        return sample_points_from_vertices(vertices, n_points)

    face_indices = np.random.choice(len(tri_vertices), size=n_points, p=face_probs)
    chosen_tris = tri_vertices[face_indices]

    u = np.random.rand(n_points, 1)
    v = np.random.rand(n_points, 1)
    mask = (u + v) > 1
    u[mask] = 1 - u[mask]
    v[mask] = 1 - v[mask]

    sampled_points = (
        chosen_tris[:, 0]
        + u * (chosen_tris[:, 1] - chosen_tris[:, 0])
        + v * (chosen_tris[:, 2] - chosen_tris[:, 0])
    )

    return sampled_points.astype(np.float32)


def _radial_normals(points: np.ndarray) -> np.ndarray:
    centered = points - np.mean(points, axis=0, keepdims=True)
    length = np.linalg.norm(centered, axis=1, keepdims=True)
    return (centered / (length + 1e-6)).astype(np.float32)


def sample_points_with_normals_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_points: int = 2048
) -> np.ndarray:
    """Sample mesh surface points with face normals as extra point features."""
    if vertices is None or len(vertices) == 0:
        return np.zeros((n_points, 6), dtype=np.float32)

    if faces is None or len(faces) == 0:
        points = sample_points_from_vertices(vertices, n_points)
        return np.concatenate([points, _radial_normals(points)], axis=1).astype(np.float32)

    valid_face_mask = np.all((faces >= 0) & (faces < len(vertices)), axis=1)
    faces = faces[valid_face_mask]

    if len(faces) == 0:
        points = sample_points_from_vertices(vertices, n_points)
        return np.concatenate([points, _radial_normals(points)], axis=1).astype(np.float32)

    tri_vertices = vertices[faces]
    finite_tri_mask = np.all(np.isfinite(tri_vertices), axis=(1, 2))
    tri_vertices = tri_vertices[finite_tri_mask]

    if len(tri_vertices) == 0:
        points = sample_points_from_vertices(vertices, n_points)
        return np.concatenate([points, _radial_normals(points)], axis=1).astype(np.float32)

    vec1 = tri_vertices[:, 1] - tri_vertices[:, 0]
    vec2 = tri_vertices[:, 2] - tri_vertices[:, 0]
    cross = np.cross(vec1, vec2)
    face_areas = np.linalg.norm(cross, axis=1) * 0.5

    valid_area_mask = np.isfinite(face_areas) & (face_areas > 1e-12)
    tri_vertices = tri_vertices[valid_area_mask]
    cross = cross[valid_area_mask]
    face_areas = face_areas[valid_area_mask]

    if len(face_areas) == 0:
        points = sample_points_from_vertices(vertices, n_points)
        return np.concatenate([points, _radial_normals(points)], axis=1).astype(np.float32)

    face_normals = cross / (np.linalg.norm(cross, axis=1, keepdims=True) + 1e-12)
    area_sum = np.sum(face_areas)
    if not np.isfinite(area_sum) or area_sum <= 1e-12:
        points = sample_points_from_vertices(vertices, n_points)
        return np.concatenate([points, _radial_normals(points)], axis=1).astype(np.float32)

    face_probs = face_areas / area_sum
    if np.any(~np.isfinite(face_probs)):
        points = sample_points_from_vertices(vertices, n_points)
        return np.concatenate([points, _radial_normals(points)], axis=1).astype(np.float32)

    face_indices = np.random.choice(len(tri_vertices), size=n_points, p=face_probs)
    chosen_tris = tri_vertices[face_indices]
    chosen_normals = face_normals[face_indices]

    u = np.random.rand(n_points, 1)
    v = np.random.rand(n_points, 1)
    mask = (u + v) > 1
    u[mask] = 1 - u[mask]
    v[mask] = 1 - v[mask]

    sampled_points = (
        chosen_tris[:, 0]
        + u * (chosen_tris[:, 1] - chosen_tris[:, 0])
        + v * (chosen_tris[:, 2] - chosen_tris[:, 0])
    )

    return np.concatenate(
        [sampled_points.astype(np.float32), chosen_normals.astype(np.float32)],
        axis=1
    )


def farthest_point_sample_numpy(points: np.ndarray, npoint: int) -> np.ndarray:
    """最远点采样 FPS。"""
    n, _ = points.shape
    if n <= npoint:
        return points

    coords = points[:, :3]
    centroids = np.zeros((npoint,), dtype=np.int64)
    distance = np.ones((n,)) * 1e10
    farthest = np.random.randint(0, n)

    for i in range(npoint):
        centroids[i] = farthest
        centroid = coords[farthest]
        dist = np.sum((coords - centroid) ** 2, axis=1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance)

    return points[centroids]


def farthest_point_sample_torch(
    points: torch.Tensor,
    npoint: int,
    random_start: bool = True
) -> torch.Tensor:
    """Batched farthest point sampling on GPU.

    Args:
        points: Tensor with shape (B, N, 3).
        npoint: Number of centroids to sample.
        random_start: Use a random first centroid. Disable this for stable evaluation.

    Returns:
        Long tensor with shape (B, npoint).
    """
    device = points.device
    b, n, _ = points.shape
    npoint = min(npoint, n)

    centroids = torch.zeros(b, npoint, dtype=torch.long, device=device)
    distance = torch.full((b, n), 1e10, device=device)
    batch_indices = torch.arange(b, dtype=torch.long, device=device)
    if random_start:
        farthest = torch.randint(0, n, (b,), dtype=torch.long, device=device)
    else:
        centroid = torch.mean(points, dim=1, keepdim=True)
        dist_to_centroid = torch.sum((points - centroid) ** 2, dim=-1)
        farthest = torch.max(dist_to_centroid, dim=-1)[1]

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = points[batch_indices, farthest, :].view(b, 1, 3)
        dist = torch.sum((points - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1)[1]

    return centroids


def pairwise_distance_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """计算两组点之间的两两欧氏距离平方。"""
    xx = torch.sum(x ** 2, dim=-1, keepdim=True)
    yy = torch.sum(y ** 2, dim=-1).unsqueeze(1)
    inner = torch.matmul(x, y.transpose(1, 2))
    dist = xx + yy - 2 * inner
    return dist


def knn_torch(x: torch.Tensor, k: int) -> torch.Tensor:
    """计算每个点的 k 近邻索引。"""
    dist = pairwise_distance_torch(x, x)
    idx = dist.topk(k=k + 1, dim=-1, largest=False)[1][:, :, 1:]
    return idx


def knn_point(k: int, query: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Find k nearest support points for each query point.

    Args:
        k: Number of neighbors.
        query: Tensor with shape (B, S, 3).
        support: Tensor with shape (B, N, 3).

    Returns:
        Long tensor with shape (B, S, k).
    """
    dist = pairwise_distance_torch(query, support)
    return dist.topk(k=k, dim=-1, largest=False)[1]


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """按索引提取点特征。"""
    device = points.device
    b = points.shape[0]

    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)

    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1

    batch_indices = torch.arange(b, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]

    return new_points
