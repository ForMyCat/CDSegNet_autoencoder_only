#!/usr/bin/env python3
"""
Offline inference utility for the CDSegNet autoencoder-only model.

Loads a trained checkpoint, runs predictions over Replica point-cloud samples,
optionally stores per-sample outputs, and (when labels are available) reports
standard segmentation metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from cdsegnet_autoencoder_only import PointTransformerLikeAutoEncoder, ReplicaPointCloudDataset
from cdsegnet_autoencoder_only.utils import compute_metrics, update_confusion_matrix


def parse_list(argument) -> Optional[Sequence[str]]:
    if argument is None:
        return None
    if isinstance(argument, (list, tuple)):
        return [str(item).strip() for item in argument if str(item).strip()]
    text = str(argument).strip()
    if text == "":
        return None
    return [item.strip() for item in text.split(",") if item.strip()]


def write_ascii_pcd(path: Path, points: np.ndarray, labels: np.ndarray) -> None:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected points with shape (N, 3).")
    if labels.shape[0] != points.shape[0]:
        raise ValueError("Points and labels must have matching length.")

    n_points = points.shape[0]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z label\n"
        "SIZE 4 4 4 2\n"
        "TYPE F F F I\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n_points}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n_points}\n"
        "DATA ascii\n"
    )

    stacked = np.column_stack((points.astype(np.float32), labels.astype(np.int64)))
    with path.open("w", encoding="utf-8") as handle:
        handle.write(header)
        np.savetxt(handle, stacked, fmt="%.8f %.8f %.8f %d")


def load_metadata(meta_path: Path) -> Dict[str, object]:
    if not meta_path.exists():
        raise FileNotFoundError(f"Dataset metadata file {meta_path} is missing.")
    payload = torch.load(meta_path, map_location="cpu", weights_only=False)
    if "label_map" not in payload:
        raise KeyError(f"{meta_path} does not contain a 'label_map'.")
    return payload


def resolve_from_checkpoint(
    cli_value,
    checkpoint_cfg: Dict[str, object],
    key: Optional[str],
    *,
    required: bool = False,
):
    if cli_value is not None:
        return cli_value
    if key is not None and checkpoint_cfg is not None and key in checkpoint_cfg and checkpoint_cfg[key] is not None:
        return checkpoint_cfg[key]
    if required:
        raise ValueError(f"Argument '{key}' must be provided via CLI or checkpoint config.")
    return None


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference with a trained CDSegNet autoencoder-only model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("./outputs/checkpoints/best.pt"), help="Path to the trained checkpoint.")
    parser.add_argument("--meta-path", type=Path, default=Path("./outputs/dataset_meta.pt"), help="Path to dataset metadata generated during training.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Path to the dataset to use for inference. Overrides --data-root when provided.",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="Replica dataset root. Defaults to the value stored in the checkpoint config.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for cached numpy point clouds. Defaults to checkpoint config.")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/inference"), help="Directory to store inference artefacts.")
    parser.add_argument("--split", type=str, default="val", choices=("train", "val", "test"), help="Dataset split to run inference on.")
    parser.add_argument("--scenes", type=str, default=None, help="Comma separated list of scene names. Defaults to checkpoint config.")
    parser.add_argument("--num-points", type=int, default=None, help="Number of points sampled per scene. Defaults to checkpoint config.")
    parser.add_argument("--samples-per-scene", type=int, default=None, help="Samples per scene to draw. Defaults to checkpoint config.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size used during inference.")
    parser.add_argument("--workers", type=int, default=4, help="Number of DataLoader worker processes.")
    parser.add_argument("--device", type=str, default=None, help="Device for inference (e.g. 'cuda', 'cpu'). Defaults to checkpoint config or CUDA if available.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for deterministic sampling. Defaults to checkpoint config.")
    parser.add_argument("--no-save", action="store_true", help="Do not write per-sample prediction files.")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip metric computation (useful when ground-truth labels are unavailable).")
    parser.add_argument("--store-labels", action="store_true", help="Include ground-truth labels in saved prediction files.")
    parser.add_argument(
        "--save-format",
        choices=("npz", "pcd", "both"),
        default="pcd",
        help="Format used for per-sample outputs.",
    )
    parser.add_argument("--full-scene", action="store_true", help="Infer full scenes without random sampling.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Number of points processed per chunk when --full-scene is enabled.")
    return parser


def instantiate_model(
    num_classes: int,
    checkpoint_cfg: Dict[str, object],
    device: torch.device,
) -> PointTransformerLikeAutoEncoder:
    dropout = float(checkpoint_cfg.get("dropout", 0.0)) if checkpoint_cfg is not None else 0.0
    model = PointTransformerLikeAutoEncoder(num_classes=num_classes, dropout=dropout)
    model.to(device)
    return model


def build_dataset(
    *,
    data_root: Path,
    cache_dir: Optional[Path],
    split: str,
    num_points: int,
    samples_per_scene: int,
    scene_names: Optional[Sequence[str]],
    label_map: Dict[int, int],
    class_names: Sequence[str],
    seed: Optional[int],
) -> ReplicaPointCloudDataset:
    return ReplicaPointCloudDataset(
        root=data_root,
        split=split,
        num_points=num_points,
        samples_per_scene=samples_per_scene,
        scene_names=scene_names,
        cache_dir=cache_dir,
        augment=False,
        seed=seed,
        label_map=label_map,
        class_names=class_names,
    )


@torch.no_grad()
def run_inference(
    model: PointTransformerLikeAutoEncoder,
    dataloader: DataLoader,
    device: torch.device,
    output_dir: Path,
    *,
    save_outputs: bool,
    include_labels: bool,
    compute_metric: bool,
    class_names: Sequence[str],
    raw_label_lookup: np.ndarray,
    save_format: str,
) -> Dict[str, float]:
    model.eval()
    confusion = torch.zeros(model.num_classes, model.num_classes, device=device) if compute_metric else None

    save_npz = save_outputs and save_format in {"npz", "both"}
    save_pcd = save_outputs and save_format in {"pcd", "both"}

    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)

    sample_index = 0

    for batch in dataloader:
        points = batch["points"].to(device, non_blocking=True)
        logits = model(points)
        predictions = logits.argmax(dim=-1).cpu()

        if compute_metric:
            labels = batch["labels"].to(device, non_blocking=True)
            update_confusion_matrix(confusion, labels.view(-1), predictions.view(-1).to(device))

        if save_outputs:
            for b in range(points.size(0)):
                centered_points = batch["points"][b].cpu().numpy()
                centroid = batch.get("centroid")
                if centroid is not None:
                    centroid_np = centroid[b].cpu().numpy()
                else:
                    centroid_np = np.zeros(3, dtype=np.float32)
                original_points = centered_points + centroid_np.reshape(1, 3)

                pred_indices = predictions[b].numpy()
                raw_predictions = raw_label_lookup[pred_indices]

                if save_npz:
                    payload = {
                        "points": centered_points,
                        "predictions": pred_indices,
                        "scene": np.array(batch["scene"][b]),
                        "centroid": centroid_np,
                    }
                    if include_labels and "labels" in batch:
                        payload["labels"] = batch["labels"][b].cpu().numpy()
                    filename = f"{sample_index:06d}_{batch['scene'][b]}.npz"
                    np.savez_compressed(output_dir / filename, **payload)

                if save_pcd:
                    filename = f"{sample_index:06d}_{batch['scene'][b]}.pcd"
                    write_ascii_pcd(output_dir / filename, original_points, raw_predictions)
                sample_index += 1

    metrics = compute_metrics(confusion) if compute_metric and confusion is not None else {}
    if compute_metric and metrics:
        summary_path = output_dir / "metrics.json" if save_outputs else None
        if summary_path is not None:
            with summary_path.open("w") as handle:
                json.dump(
                    {
                        "miou": metrics["miou"],
                        "overall_acc": metrics["overall_acc"],
                        "num_classes": model.num_classes,
                        "class_names": list(class_names),
                    },
                    handle,
                    indent=2,
                )
    return metrics


def _predict_scene_logits(
    model: PointTransformerLikeAutoEncoder,
    coords: np.ndarray,
    chunk_size: int,
    device: torch.device,
) -> np.ndarray:
    total = coords.shape[0]
    predictions = np.empty(total, dtype=np.int64)
    start = 0
    while start < total:
        end = min(start + chunk_size, total)
        chunk = coords[start:end]
        centroid = chunk.mean(axis=0, keepdims=True)
        centered = chunk - centroid
        inputs = torch.from_numpy(centered.astype(np.float32, copy=False)).unsqueeze(0).to(device)
        logits = model(inputs)
        predictions[start:end] = logits.squeeze(0).argmax(dim=-1).cpu().numpy()
        start = end
    return predictions


@torch.no_grad()
def run_full_scene_inference(
    model: PointTransformerLikeAutoEncoder,
    dataset: ReplicaPointCloudDataset,
    device: torch.device,
    output_dir: Path,
    *,
    chunk_size: int,
    save_outputs: bool,
    compute_metric: bool,
    raw_label_lookup: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, float]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    model.eval()
    confusion = torch.zeros(model.num_classes, model.num_classes, device=device) if compute_metric else None

    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)

    for scene in dataset.scenes:
        coords = scene.coords
        gt_labels = scene.labels
        scene_name = scene.name

        preds = _predict_scene_logits(model, coords, chunk_size, device)

        if compute_metric:
            gt_tensor = torch.from_numpy(gt_labels).to(device)
            pred_tensor = torch.from_numpy(preds).to(device)
            update_confusion_matrix(confusion, gt_tensor.view(-1), pred_tensor.view(-1))

        if save_outputs:
            raw_predictions = raw_label_lookup[preds]
            out_path = output_dir / f"{scene_name}_predictions.pcd"
            write_ascii_pcd(out_path, coords, raw_predictions)

    metrics = compute_metrics(confusion) if compute_metric and confusion is not None else {}
    if compute_metric and metrics and save_outputs:
        summary_path = output_dir / "metrics.json"
        with summary_path.open("w") as handle:
            json.dump(
                {
                    "miou": metrics["miou"],
                    "overall_acc": metrics["overall_acc"],
                    "num_classes": model.num_classes,
                    "class_names": list(class_names),
                },
                handle,
                indent=2,
            )
    return metrics


def main() -> None:
    parser = create_argument_parser()
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint {args.checkpoint} not found.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_cfg = checkpoint.get("config", {})

    metadata = load_metadata(args.meta_path)
    label_map: Dict[int, int] = metadata["label_map"]
    class_names: Sequence[str] = metadata.get("class_names", [f"class_{i}" for i in range(len(label_map))])

    dataset_root_arg = args.dataset_path if args.dataset_path is not None else args.data_root
    data_root = resolve_from_checkpoint(dataset_root_arg, checkpoint_cfg, "data_root", required=True)
    cache_dir = resolve_from_checkpoint(args.cache_dir, checkpoint_cfg, "cache_dir")
    num_points = int(resolve_from_checkpoint(args.num_points, checkpoint_cfg, "num_points", required=True))
    if args.samples_per_scene is not None:
        samples_per_scene = int(args.samples_per_scene)
    else:
        inferred_key = "samples_per_scene"
        if args.split != "train":
            inferred_key = "val_samples_per_scene" if "val_samples_per_scene" in checkpoint_cfg else "samples_per_scene"
        samples_per_scene = int(resolve_from_checkpoint(None, checkpoint_cfg, inferred_key, required=True))
    seed = resolve_from_checkpoint(args.seed, checkpoint_cfg, "seed")

    if args.scenes is not None:
        scenes = parse_list(args.scenes)
    else:
        scene_key: Optional[str]
        if args.split == "train":
            scene_key = "train_scenes"
        elif args.split == "val":
            scene_key = "val_scenes"
        else:
            scene_key = None
        scenes = parse_list(resolve_from_checkpoint(None, checkpoint_cfg, scene_key))

    device_name = resolve_from_checkpoint(args.device, checkpoint_cfg, "device")
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    dataset = build_dataset(
        data_root=Path(data_root),
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        split=args.split,
        num_points=num_points,
        samples_per_scene=samples_per_scene,
        scene_names=scenes,
        label_map=label_map,
        class_names=class_names,
        seed=int(seed) if seed is not None else None,
    )
    model = instantiate_model(num_classes=dataset.num_classes, checkpoint_cfg=checkpoint_cfg, device=device)
    model.load_state_dict(checkpoint["model_state"])

    raw_label_lookup = np.zeros(dataset.num_classes, dtype=np.int64)
    for raw_label, mapped in dataset.label_mapping.items():
        raw_label_lookup[mapped] = raw_label

    chunk_size = args.chunk_size if args.chunk_size is not None else num_points

    if args.full_scene:
        metrics = run_full_scene_inference(
            model=model,
            dataset=dataset,
            device=device,
            output_dir=args.output_dir,
            chunk_size=chunk_size,
            save_outputs=not args.no_save,
            compute_metric=not args.skip_metrics,
            raw_label_lookup=raw_label_lookup,
            class_names=dataset.label_names(),
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )

        metrics = run_inference(
            model=model,
            dataloader=dataloader,
            device=device,
            output_dir=args.output_dir,
            save_outputs=not args.no_save,
            include_labels=args.store_labels,
            compute_metric=not args.skip_metrics,
            class_names=dataset.label_names(),
            raw_label_lookup=raw_label_lookup,
            save_format=args.save_format,
        )

    if metrics:
        print(json.dumps({"miou": metrics["miou"], "overall_acc": metrics["overall_acc"]}, indent=2))
    else:
        print("Inference completed.")


if __name__ == "__main__":
    main()
