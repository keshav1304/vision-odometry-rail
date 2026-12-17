"""Figures about the rail-finding network: training progress, test scores, example predictions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from railvo.seg.classes import CLASSES, COLORS_BGR, colorize_mask
from railvo.seg.evaluate import predict
from railvo.seg.railsem19 import RailSem19
from railvo.viz.speed_figures import BLUE, GRID, INK, ORANGE, RAW

# Test images at the 25th percentile, median, 75th percentile and maximum of rail IoU.
EXAMPLES = ("rs02940", "rs00980", "rs07960", "rs06920")


def plot_training(run: Path, path: Path) -> None:
    """Validation scores during training, and the final IoU of every class on the test images."""
    log = pd.read_csv(run / "log.csv")
    log = log[log.val_miou.notna()]
    test = json.loads((run / "eval" / "metrics.json").read_text())["test"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.6), width_ratios=[1.25, 1])
    for col, color, label in (("val_miou", BLUE, "all classes"), ("rail", ORANGE, "rail only")):
        a.plot(log.iter / 1000, log[col], color=color, lw=2.2, marker="o", ms=4)
        a.annotate(
            label, (log.iter.iloc[-1] / 1000, log[col].iloc[-1]), (8, 0),
            textcoords="offset points", va="center", weight="bold",
        )  # fmt: skip
    a.set_xlim(0, 23.5)
    a.set_ylim(0.5, 0.8)
    a.set_title("Score on unseen images while training")
    a.set_xlabel("training steps (thousands)")
    a.set_ylabel("overlap with the labels (IoU)")
    a.grid(axis="y", color=GRID, lw=0.8)

    iou = sorted(((v["iou"], c) for c, v in test["classes"].items()))
    for y, (v, c) in enumerate(iou):
        b.barh(y, v, height=0.62, color=ORANGE if c == "rail" else RAW)
        b.annotate(f"{v:.2f}", (v, y), (5, 0), textcoords="offset points", va="center")
    b.set_yticks(range(len(iou)), [c for _, c in iou], color=INK)
    b.tick_params(axis="y", length=0)
    b.set_xlim(0, 1.08)
    b.set_title(f"Test images, per class (mean {test['miou']:.2f})")
    b.set_xlabel("overlap with the labels (IoU)")
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_predictions(model, root: Path, device: torch.device, path: Path) -> None:
    """Predicted class maps for a few test images. No RailSem19 image or label is shown."""
    ds = RailSem19(root, "test", train=False)
    fig, axes = plt.subplots(1, len(EXAMPLES), figsize=(16, 3.1))
    for ax, frame in zip(axes, EXAMPLES, strict=True):
        x, _ = ds[ds.ids.index(frame)]
        pred = predict(model, x[None].to(device))[0].cpu().numpy().astype(np.uint8)
        ax.imshow(colorize_mask(pred)[:, :, ::-1])
        ax.axis("off")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS_BGR[k][::-1] / 255) for k in range(len(CLASSES))
    ]
    fig.legend(handles, CLASSES, loc="lower center", ncol=len(CLASSES), frameon=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.16, wspace=0.03)
    fig.savefig(path, dpi=120)
    plt.close(fig)
