import json
import math
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
import numpy as np


def _read_ascii_pcd(path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Minimal ASCII PCD parser for x y z label fields.

    Parameters
    ----------
    path:
        Path to the ASCII .pcd file.

    Returns
    -------
    coords: (N, 3) float32 array
    labels: (N,) int64 array
    """
    with path.open("r") as handle:
        # Skip header (first line starts with '#', followed by nine metadata lines).
        for _ in range(11):
            next(handle)
        data = np.loadtxt(handle, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Expected x y z label columns in {path}, got shape {data.shape}")
    coords = data[:, :3].astype(np.float32, copy=False)
    labels = data[:, 3].astype(np.int64, copy=False)
    return coords, labels


def _load_label_names(semantic_json: pathlib.Path) -> Dict[int, str]:
    if not semantic_json.exists():
        return {}
    with semantic_json.open("r") as handle:
        payload = json.load(handle)
    return {int(entry["id"]): entry.get("class", "unknown") for entry in payload.get("segmentation", [])}


@dataclass(frozen=True)
class SceneData:
    name: str
    coords: np.ndarray  # (N, 3)
    labels: np.ndarray  # (N,), mapped to contiguous ids
    raw_label_names: Dict[int, str]


class ReplicaPointCloudDataset(Dataset):
    """
    Sample point-cloud patches from Replica scenes for semantic segmentation.

    Each __getitem__ returns a random subset of `num_points` points along with
    their per-point labels.  The dataset keeps point clouds in memory for fast
    sampling and supports basic augmentations.
    """

    def __init__(
        self,
        root: pathlib.Path,
        split: str,
        num_points: int = 4096,
        samples_per_scene: int = 200,
        scene_names: Optional[Sequence[str]] = None,
        cache_dir: Optional[pathlib.Path] = None,
        augment: bool = False,
        rotation_axis: str = "z",
        jitter_sigma: float = 0.01,
        jitter_clip: float = 0.05,
        seed: Optional[int] = None,
        label_map: Optional[Dict[int, int]] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.root = pathlib.Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Replica root {self.root} does not exist")
        self.num_points = num_points
        self.samples_per_scene = samples_per_scene
        self.augment = augment
        self.rotation_axis = rotation_axis
        self.jitter_sigma = jitter_sigma
        self.jitter_clip = jitter_clip

        self._rng = np.random.default_rng(seed)

        if scene_names is None:
            scene_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        else:
            scene_dirs = [self.root / name for name in scene_names]
        if not scene_dirs:
            raise ValueError(f"No scenes found in {self.root}")

        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.ignore_labels = {-1, -2}
        self.scenes: List[SceneData] = []
        global_labels: Dict[int, int] = {} if label_map is None else dict(label_map)

        # Stage 1: load raw data
        raw_scenes: List[Tuple[str, np.ndarray, np.ndarray, Dict[int, str]]] = []
        global_name_lookup: Dict[int, str] = {}
        for scene_dir in scene_dirs:
            pcd_path = scene_dir / "semantic_pointcloud_full.pcd"
            if not pcd_path.exists():
                raise FileNotFoundError(f"{pcd_path} missing")
            cache_path = self.cache_dir / f"{scene_dir.name}.npz" if self.cache_dir is not None else None

            coords: np.ndarray
            labels: np.ndarray
            cache_loaded = False
            if cache_path is not None and cache_path.exists():
                try:
                    with np.load(cache_path, allow_pickle=False) as cached:
                        coords = cached["coords"]
                        labels = cached["labels"]
                    cache_loaded = True
                except Exception:
                    cache_path.unlink(missing_ok=True)
            if not cache_loaded:
                coords, labels = _read_ascii_pcd(pcd_path)
                if cache_path is not None:
                    np.savez_compressed(cache_path, coords=coords, labels=labels)

            raw_name_map = _load_label_names(scene_dir / "semantic.json")
            raw_scenes.append((scene_dir.name, coords, labels, raw_name_map))
            if label_map is None:
                for label in np.unique(labels):
                    if label in self.ignore_labels:
                        continue
                    global_labels.setdefault(int(label), len(global_labels))
            for label, name in raw_name_map.items():
                global_name_lookup.setdefault(label, name)

        if not global_labels:
            raise RuntimeError("No valid semantic labels discovered.")

        if label_map is not None:
            self.label_map = dict(sorted(label_map.items(), key=lambda kv: kv[1]))
        else:
            self.label_map = dict(sorted(global_labels.items(), key=lambda kv: kv[1]))
        self.index_to_label = {idx: lbl for lbl, idx in self.label_map.items()}
        if class_names is not None:
            self.class_names = list(class_names)
        else:
            derived_names = []
            for idx in range(len(self.label_map)):
                original_label = self.index_to_label[idx]
                derived_names.append(global_name_lookup.get(original_label, f"class_{original_label}"))
            self.class_names = derived_names

        # Stage 2: filter invalid points & remap labels to contiguous ids
        for name, coords, labels, name_map in raw_scenes:
            valid_mask = np.isin(labels, list(self.label_map.keys()))
            coords = coords[valid_mask]
            labels = labels[valid_mask]
            mapped = np.vectorize(self.label_map.__getitem__, otypes=[np.int64])(labels)
            self.scenes.append(
                SceneData(
                    name=name,
                    coords=coords,
                    labels=mapped.astype(np.int64, copy=False),
                    raw_label_names=name_map,
                )
            )

        self.samples = len(self.scenes) * self.samples_per_scene

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        scene = self.scenes[index % len(self.scenes)]
        coords, labels, centroid = self._sample(scene)
        if self.augment:
            coords = self._augment(coords)
        coords = torch.from_numpy(coords).float()
        labels = torch.from_numpy(labels).long()
        sample = {
            "points": coords,
            "labels": labels,
            "scene": scene.name,
            "centroid": torch.from_numpy(centroid).float(),
        }
        return sample

    # --------------------------------------------------------------------- #
    # Sampling helpers
    # --------------------------------------------------------------------- #

    def _sample(self, scene: SceneData) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = scene.coords.shape[0]
        if total == 0:
            raise RuntimeError(f"Scene {scene.name} has no valid points")
        if total <= self.num_points:
            choice = np.arange(total)
        else:
            choice = self._rng.choice(total, size=self.num_points, replace=False)
        coords = scene.coords[choice]
        labels = scene.labels[choice]
        centroid = coords.mean(axis=0, keepdims=True)
        coords = coords - centroid
        return coords, labels, centroid.squeeze(0)

    # --------------------------------------------------------------------- #
    # Data augmentation
    # --------------------------------------------------------------------- #

    def _augment(self, coords: np.ndarray) -> np.ndarray:
        if self.rotation_axis == "z":
            theta = self._rng.uniform(0, 2 * math.pi)
            rot = np.array(
                [
                    [math.cos(theta), -math.sin(theta), 0.0],
                    [math.sin(theta), math.cos(theta), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            coords = coords @ rot.T
        if self.jitter_sigma > 0:
            jitter = self._rng.normal(0.0, self.jitter_sigma, size=coords.shape)
            jitter = np.clip(jitter, -self.jitter_clip, self.jitter_clip).astype(np.float32)
            coords = coords + jitter
        return coords

    # --------------------------------------------------------------------- #
    # Utility getters
    # --------------------------------------------------------------------- #

    @property
    def num_classes(self) -> int:
        return len(self.label_map)

    @property
    def label_mapping(self) -> Dict[int, int]:
        return dict(self.label_map)

    def label_names(self) -> List[str]:
        return self.class_names
