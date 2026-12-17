"""Confusion-matrix based segmentation metrics."""

import numpy as np
import torch

from railvo.seg.classes import IGNORE_INDEX


class ConfusionMatrix:
    def __init__(self, num_classes: int):
        self.n = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        valid = target != IGNORE_INDEX
        idx = target[valid].cpu() * self.n + pred[valid].cpu()
        self.mat += torch.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        m = self.mat.double()
        tp = m.diag()
        denom = m.sum(0) + m.sum(1) - tp
        return torch.where(denom > 0, tp / denom, torch.nan).numpy()

    def miou(self) -> float:
        return float(np.nanmean(self.iou()))

    def precision_recall(self) -> tuple[np.ndarray, np.ndarray]:
        m = self.mat.double()
        tp = m.diag()
        prec = torch.where(m.sum(0) > 0, tp / m.sum(0), torch.nan)
        rec = torch.where(m.sum(1) > 0, tp / m.sum(1), torch.nan)
        return prec.numpy(), rec.numpy()

    def pixel_acc(self) -> float:
        return float(self.mat.diag().sum() / self.mat.sum().clamp(min=1))
