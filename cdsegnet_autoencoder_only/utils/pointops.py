from typing import Tuple

import torch


def farthest_point_sample(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    """
    Deterministic farthest point sampling implemented in pure PyTorch.

    Parameters
    ----------
    points:
        Tensor of shape (B, N, 3).
    num_samples:
        Number of samples to draw.

    Returns
    -------
    indices: Long tensor of shape (B, num_samples).
    """
    device = points.device
    B, N, _ = points.shape
    num_samples = min(num_samples, N)
    centroids = torch.zeros(B, num_samples, dtype=torch.long, device=device)
    distances = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(num_samples):
        centroids[:, i] = farthest
        centroid = points[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((points - centroid) ** 2, dim=-1)
        mask = dist < distances
        distances[mask] = dist[mask]
        farthest = torch.max(distances, dim=1).indices
    return centroids


def index_points(points: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Gather points (or features) according to indices without broadcasting.

    Parameters
    ----------
    points:
        Tensor of shape (B, N, C).
    indices:
        Tensor of shape (B, ..., K) with indices along dimension=1.

    Returns
    -------
    gathered: Tensor of shape (B, ..., K, C).
    """
    B, N, C = points.shape
    view_shape = list(indices.shape) + [C]
    flatten_indices = indices.reshape(B, -1)
    batch_offsets = torch.arange(B, device=points.device).unsqueeze(1) * N
    flatten_indices = (flatten_indices + batch_offsets).reshape(-1)
    gathered = points.reshape(B * N, C)[flatten_indices]
    return gathered.reshape(*view_shape)


def knn_indices(query: torch.Tensor, reference: torch.Tensor, k: int) -> torch.Tensor:
    """
    Compute k nearest neighbours between query and reference point sets.

    Parameters
    ----------
    query:
        (B, M, 3)
    reference:
        (B, N, 3)
    k:
        Number of neighbours.

    Returns
    -------
    indices: (B, M, k) long tensor indexing into reference.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    distances = torch.cdist(query, reference, p=2)
    k = min(k, reference.shape[1])
    return torch.topk(distances, k=k, dim=-1, largest=False).indices


def three_nn_interpolate(
    target_points: torch.Tensor,
    source_points: torch.Tensor,
    source_features: torch.Tensor,
    k: int = 3,
) -> torch.Tensor:
    """
    Interpolate features from sparse source_points onto target_points using kNN.
    """
    idx = knn_indices(target_points, source_points, k=k)
    neighbor_points = index_points(source_points, idx)
    neighbor_features = index_points(source_features, idx)
    dist = torch.linalg.norm(target_points.unsqueeze(2) - neighbor_points, dim=-1)
    inv_dist = 1.0 / (dist + 1e-8)
    norm = torch.sum(inv_dist, dim=-1, keepdim=True)
    weights = inv_dist / norm
    interpolated = torch.sum(neighbor_features * weights.unsqueeze(-1), dim=2)
    return interpolated
