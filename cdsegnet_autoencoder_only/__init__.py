"""
Minimal autoencoder-only implementation inspired by CDSegNet's conditional
network.  Exposes dataset and model factory helpers used by the training
script.
"""

from .data.replica import ReplicaPointCloudDataset
from .models.point_autoencoder import PointTransformerLikeAutoEncoder

__all__ = [
    "ReplicaPointCloudDataset",
    "PointTransformerLikeAutoEncoder",
]
