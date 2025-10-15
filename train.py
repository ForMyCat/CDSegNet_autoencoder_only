#!/usr/bin/env python3
import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader

from cdsegnet_autoencoder_only import (
    PointTransformerLikeAutoEncoder,
    ReplicaPointCloudDataset,
)
from cdsegnet_autoencoder_only.utils import compute_metrics, update_confusion_matrix
from tqdm import tqdm

def parse_list(argument: Optional[str]) -> Optional[Sequence[str]]:
    if argument is None or argument.strip() == "":
        return None
    return [item.strip() for item in argument.split(",") if item.strip()]


@dataclass
class TrainConfig:
    data_root: Path
    output_dir: Path
    cache_dir: Path
    train_scenes: Optional[Sequence[str]]
    val_scenes: Optional[Sequence[str]]
    num_points: int
    batch_size: int
    val_batch_size: int
    samples_per_scene: int
    val_samples_per_scene: int
    learning_rate: float
    weight_decay: float
    epochs: int
    num_workers: int
    device: str
    seed: int
    dropout: float


def build_config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        data_root=Path(args.data_root).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        cache_dir=Path(args.cache_dir).resolve(),
        train_scenes=parse_list(args.train_scenes),
        val_scenes=parse_list(args.val_scenes),
        num_points=args.num_points,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size or args.batch_size,
        samples_per_scene=args.samples_per_scene,
        val_samples_per_scene=args.val_samples_per_scene,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        num_workers=args.workers,
        device=args.device,
        seed=args.seed,
        dropout=args.dropout,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    num_samples = 0
    confusion = torch.zeros(model.num_classes, model.num_classes, device=device)
    for batch in dataloader:
        points = batch["points"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(points)
        loss = criterion(logits.reshape(-1, model.num_classes), labels.view(-1))
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * points.size(0)
        num_samples += points.size(0)

        predictions = logits.argmax(dim=-1)
        update_confusion_matrix(confusion, labels.view(-1), predictions.view(-1))

    metrics = compute_metrics(confusion)
    metrics["loss"] = running_loss / max(num_samples, 1)
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    num_samples = 0
    confusion = torch.zeros(model.num_classes, model.num_classes, device=device)
    for batch in dataloader:
        points = batch["points"].to(device)
        labels = batch["labels"].to(device)
        logits = model(points)
        loss = criterion(logits.reshape(-1, model.num_classes), labels.view(-1))

        running_loss += loss.item() * points.size(0)
        num_samples += points.size(0)

        predictions = logits.argmax(dim=-1)
        update_confusion_matrix(confusion, labels.view(-1), predictions.view(-1))

    metrics = compute_metrics(confusion)
    metrics["loss"] = running_loss / max(num_samples, 1)
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    config: TrainConfig,
    best_metric: float,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "config": asdict(config),
    }
    torch.save(payload, path)


def prepare_datasets(config: TrainConfig):
    cache_dir = config.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = ReplicaPointCloudDataset(
        root=config.data_root,
        split="train",
        num_points=config.num_points,
        samples_per_scene=config.samples_per_scene,
        scene_names=config.train_scenes,
        cache_dir=cache_dir,
        augment=True,
        seed=config.seed,
    )
    val_dataset = ReplicaPointCloudDataset(
        root=config.data_root,
        split="val",
        num_points=config.num_points,
        samples_per_scene=config.val_samples_per_scene,
        scene_names=config.val_scenes,
        cache_dir=cache_dir,
        augment=False,
        seed=config.seed + 1,
        label_map=train_dataset.label_mapping,
        class_names=train_dataset.label_names(),
    )
    return train_dataset, val_dataset


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train CDSegNet autoencoder-only segmentation model.")
    parser.add_argument("--data-root", type=str, default="../E_data/replica_dataset/preprocessed", help="Path to Replica dataset root.")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory to store checkpoints and logs.")
    parser.add_argument("--cache-dir", type=str, default="./cache", help="Directory for cached numpy point clouds.")
    parser.add_argument("--train-scenes", type=str, default="apartment_0,apartment_1", help="Comma separated scene names for training split.")
    parser.add_argument("--val-scenes", type=str, default="apartment_2", help="Comma separated scene names for validation split.")
    parser.add_argument("--num-points", type=int, default=4096, help="Number of points sampled per scene.")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--val-batch-size", type=int, default=None, help="Validation batch size (defaults to training batch size).")
    parser.add_argument("--samples-per-scene", type=int, default=200, help="Samples per scene per epoch for training.")
    parser.add_argument("--val-samples-per-scene", type=int, default=50, help="Samples per scene per epoch for validation.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run training on.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate used in MLP blocks.")
    return parser


def main() -> None:
    parser = create_argument_parser()
    args = parser.parse_args()
    config = build_config(args)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "checkpoints").mkdir(exist_ok=True)
    (config.output_dir / "logs").mkdir(exist_ok=True)

    with (config.output_dir / "train_config.json").open("w") as handle:
        json.dump(asdict(config), handle, indent=2, default=str)

    set_seed(config.seed)
    device = torch.device(config.device)

    train_dataset, val_dataset = prepare_datasets(config)
    torch.save(
        {
            "label_map": train_dataset.label_mapping,
            "class_names": train_dataset.label_names(),
        },
        config.output_dir / "dataset_meta.pt",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = PointTransformerLikeAutoEncoder(
        num_classes=train_dataset.num_classes,
        dropout=config.dropout,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss()

    best_miou = 0.0
    for epoch in tqdm(range(1, config.epochs + 1)):
        train_stats = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_stats = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        log_message = (
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_stats['loss']:.4f} train_mIoU={train_stats['miou']:.4f} "
            f"val_loss={val_stats['loss']:.4f} val_mIoU={val_stats['miou']:.4f}"
        )
        print(log_message, flush=True)
        with (config.output_dir / "logs" / "metrics.txt").open("a") as handle:
            handle.write(log_message + "\n")

        checkpoint_dir = config.output_dir / "checkpoints"
        save_checkpoint(
            checkpoint_dir / "latest.pt",
            model,
            optimizer,
            epoch,
            config,
            best_miou,
        )
        if val_stats["miou"] > best_miou:
            best_miou = val_stats["miou"]
            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                optimizer,
                epoch,
                config,
                best_miou,
            )


if __name__ == "__main__":
    main()
