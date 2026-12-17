"""Figures about the rail-finding network: training progress, test scores, example predictions."""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from railvo.seg.classes import CLASSES, COLORS_BGR, IGNORE_INDEX, colorize_mask
from railvo.seg.evaluate import predict
from railvo.seg.railsem19 import RailSem19, normalize
from railvo.viz.speed_figures import BLUE, GRID, INK, ORANGE, RAW, TICK

# Test images for variety: snow, dusk, a road crossing and fog. None shows people or cars up close:
# RailSem19 asks to remove personal data before publishing.
EXAMPLES = ("rs05979", "rs00980", "rs01900", "rs06920")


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
    """A few test images, each with its predicted classes on the right."""
    ds = RailSem19(root, "test", train=False)
    fig = plt.figure(figsize=(16, 5.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.09, 1, 1], wspace=0.015, hspace=0.06,
                          left=0.005, right=0.995, top=0.99, bottom=0.08)  # fmt: skip
    for k, frame in enumerate(EXAMPLES):
        i = ds.ids.index(frame)
        pred = predict(model, ds[i][0][None].to(device))[0].cpu().numpy().astype(np.uint8)
        img = cv2.resize(ds.load_raw(i)[0], pred.shape[::-1], interpolation=cv2.INTER_AREA)
        for side, pic in enumerate((img, colorize_mask(pred))):
            ax = fig.add_subplot(gs[k // 2, 3 * (k % 2) + side])
            ax.imshow(pic[:, :, ::-1])
            ax.axis("off")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS_BGR[k][::-1] / 255) for k in range(len(CLASSES))
    ]
    fig.legend(handles, CLASSES, loc="lower center", ncol=len(CLASSES), frameon=False)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_class_share(root: Path, path: Path, every: int = 17) -> None:
    """How much of the RailSem19 training labels each class covers."""
    train = RailSem19(root, "train", train=False)
    counts = np.zeros(len(CLASSES))
    for i in range(0, len(train), every):
        _, lab = train.load_raw(i)
        counts += np.bincount(lab[lab != IGNORE_INDEX], minlength=len(CLASSES))
    share = 100 * counts / counts.sum()

    fig, b = plt.subplots(figsize=(9, 4))
    order = np.argsort(share)
    for y, k in enumerate(order):
        rail = CLASSES[k] == "rail"
        b.barh(y, share[k], height=0.62, color=ORANGE if rail else RAW)
        b.annotate(
            f"{share[k]:.0f}%", (share[k], y), (5, 0), textcoords="offset points", va="center",
            weight="bold" if rail else "normal",
        )  # fmt: skip
    b.set_yticks(range(len(order)), [CLASSES[k] for k in order], color=INK)
    b.tick_params(axis="y", length=0)
    b.set_xticks([])
    b.spines["bottom"].set_visible(False)
    b.set_title("Rails are only a sliver of each image (share of pixels)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _feature_picture(f: torch.Tensor) -> np.ndarray:
    """(C, H, W) features -> RGB picture of their three main directions of variation."""
    x = f.flatten(1).T.float().cpu()
    x = x - x.mean(0)
    _, _, v = torch.linalg.svd(x.T @ x)
    y = (x @ v[:3].T).numpy()
    lo, hi = np.percentile(y, [2, 98], axis=0)
    return np.clip((y - lo) / (hi - lo), 0, 1).reshape(*f.shape[1:], 3)


@torch.no_grad()
def plot_network(model, img_bgr: np.ndarray, device: torch.device, path: Path) -> None:
    """SegFormer as a diagram, drawn from its real features and output for one image."""
    h = round(img_bgr.shape[0] * 1536 / img_bgr.shape[1] / 32) * 32
    small = cv2.resize(img_bgr, (1536, h), interpolation=cv2.INTER_AREA)
    out = model(pixel_values=normalize(small)[None].to(device), output_hidden_states=True)
    pred = predict(model, normalize(small)[None].to(device))[0].cpu().numpy().astype(np.uint8)
    ratio = h / 1536

    fig = plt.figure(figsize=(15, 4.3))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    mid = 2.55

    def show(pic: np.ndarray, x: float, width: float) -> None:
        half = width * ratio / 2
        ax.imshow(pic, extent=(x, x + width, mid - half, mid + half), interpolation="nearest")

    def arrow(a: tuple[float, float], b: tuple[float, float]) -> None:
        ax.annotate("", b, a, arrowprops={"arrowstyle": "->", "color": TICK, "lw": 1.6})

    def label(x: float, y: float, text: str, **kw) -> None:
        ax.text(x, y, text, ha="center", va="center", **kw)

    show(small[:, :, ::-1], 0.2, 2.9)
    label(1.65, 4.0, "Image", weight="bold")
    x, rail_y = 3.55, 1.0
    widths = (1.9, 1.55, 1.2, 0.9)
    start = x
    arrow((3.15, mid), (x - 0.05, mid))
    for k, (f, w) in enumerate(zip(out.hidden_states, widths, strict=True)):
        show(_feature_picture(f[0]), x, w)
        label(x + w / 2, mid + w * ratio / 2 + 0.17, f"1/{4 * 2**k} size", color=TICK)
        ax.plot([x + w / 2] * 2, [mid - w * ratio / 2 - 0.06, rail_y], color=TICK, lw=1.6)
        if k < 3:
            arrow((x + w + 0.04, mid), (x + w + 0.36, mid))
        x += w + 0.4
    end = x - 0.4
    label((start + end) / 2, 4.0, "Encoder: fine detail to whole scene", weight="bold")
    label((start + end) / 2, 0.5, "started from ImageNet weights, then fine-tuned", color=BLUE)

    box = plt.Rectangle((10.45, mid - 0.8), 1.0, 1.6, facecolor="#f4f4f4", edgecolor=TICK)
    ax.add_patch(box)
    label(10.95, mid, "combine\nall four\nscales")
    ax.plot([start + widths[0] / 2, 10.95], [rail_y, rail_y], color=TICK, lw=1.6)
    arrow((10.95, rail_y), (10.95, mid - 0.84))
    label(10.95, 4.0, "Decoder", weight="bold")
    label(10.95, 0.5, "trained from scratch", color=BLUE)
    arrow((11.5, mid), (11.85, mid))
    show(colorize_mask(pred)[:, :, ::-1], 11.9, 2.9)
    label(13.35, 4.0, "A class for every pixel", weight="bold")
    label(13.35, 0.5, "rails in cyan", color=TICK)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.3)
    ax.set_aspect("equal")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_split_view(img_bgr: np.ndarray, class_map: np.ndarray, path: Path) -> None:
    """One 16:9 picture: the camera image on the left, its predicted classes on the right."""
    w, h = 1600, 900
    scale = w / img_bgr.shape[1]
    full = (w, round(img_bgr.shape[0] * scale))
    photo = cv2.resize(img_bgr, full, interpolation=cv2.INTER_AREA)
    classes = cv2.resize(class_map, full, interpolation=cv2.INTER_NEAREST)
    top = (full[1] - h) // 2
    photo, classes = photo[top : top + h], colorize_mask(classes[top : top + h])
    cut = w // 2
    out = np.hstack([photo[:, :cut], classes[:, cut:]])
    out[:, cut - 3 : cut + 3] = 255
    cv2.imwrite(str(path), out)
