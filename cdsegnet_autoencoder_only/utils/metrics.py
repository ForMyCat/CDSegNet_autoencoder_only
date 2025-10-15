from typing import Dict

import torch


def update_confusion_matrix(confusion: torch.Tensor, labels: torch.Tensor, predictions: torch.Tensor) -> None:
    """
    In-place update of a confusion matrix.

    Parameters
    ----------
    confusion:
        (num_classes, num_classes) tensor where rows = ground truth.
    labels:
        (N,) tensor with ground truth class indices.
    predictions:
        (N,) tensor with predicted class indices.
    """
    with torch.no_grad():
        mask = labels >= 0
        labels = labels[mask]
        predictions = predictions[mask]
        indices = labels * confusion.shape[1] + predictions
        vals = torch.bincount(indices, minlength=confusion.numel()).float()
        confusion += vals.reshape_as(confusion)


def compute_metrics(confusion: torch.Tensor) -> Dict[str, float]:
    tp = confusion.diag()
    fp = confusion.sum(dim=0) - tp
    fn = confusion.sum(dim=1) - tp
    denom = tp + fp + fn
    iou = torch.where(denom > 0, tp / denom, torch.zeros_like(tp))
    miou = iou.mean().item()
    overall_acc = (tp.sum() / confusion.sum()).item() if confusion.sum() > 0 else 0.0
    return {
        "miou": miou,
        "overall_acc": overall_acc,
    }
