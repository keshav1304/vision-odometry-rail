"""RailSem19 dataset: deterministic block split, label remapping, and augmentations (OpenCV only).

Split: images are grouped in consecutive blocks of 100; within every 1000 images, the first 800
go to train, the next 100 to val, the last 100 to test. Neighbouring frames (possible
near-duplicates) therefore stay in the same split, while every split still spans the whole
index range.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from railvo.seg.classes import IGNORE_INDEX, rs19_lut

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def split_of(index: int) -> str:
    pos = index % 1000
    return "train" if pos < 800 else "val" if pos < 900 else "test"


def list_split(root: Path, split: str) -> list[str]:
    """Frame ids (e.g. 'rs00042') in `split`, sorted."""
    ids = sorted(p.stem for p in (root / "jpgs" / "rs19_val").glob("rs*.jpg"))
    return [i for i in ids if split_of(int(i[2:7])) == split]


@dataclass
class AugConfig:
    out_hw: tuple[int, int] = (576, 1024)  # (H, W) of network input
    scale_range: tuple[float, float] = (0.45, 0.85)  # relative to the 1920x1080 original
    hflip: bool = True
    color_jitter: float = 0.25  # brightness/contrast/saturation amplitude


def normalize(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1).copy())


def _color_jitter(img: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    f = img.astype(np.float32)
    f *= 1 + rng.uniform(-amp, amp)  # brightness
    mean = f.mean()
    f = (f - mean) * (1 + rng.uniform(-amp, amp)) + mean  # contrast
    gray = f.mean(axis=2, keepdims=True)
    f = (f - gray) * (1 + rng.uniform(-amp, amp)) + gray  # saturation
    return np.clip(f, 0, 255).astype(np.uint8)


class RailSem19(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        train: bool,
        aug: AugConfig | None = None,
        limit: int | None = None,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.ids = list_split(self.root, split)[:limit]
        self.train = train
        self.aug = aug or AugConfig()
        self.lut = rs19_lut()
        self.seed = seed

    def __len__(self) -> int:
        return len(self.ids)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        fid = self.ids[i]
        img = cv2.imread(str(self.root / "jpgs" / "rs19_val" / f"{fid}.jpg"), cv2.IMREAD_COLOR)
        lab = cv2.imread(str(self.root / "uint8" / "rs19_val" / f"{fid}.png"), cv2.IMREAD_GRAYSCALE)
        return img, self.lut[lab]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, lab = self.load_raw(i)
        H, W = self.aug.out_hw
        if not self.train:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
            return normalize(img), torch.from_numpy(lab.astype(np.int64))

        rng = np.random.default_rng()
        s = rng.uniform(*self.aug.scale_range)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lab = cv2.resize(lab, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        # pad (if needed) then random crop to (H, W)
        ph, pw = max(H - img.shape[0], 0), max(W - img.shape[1], 0)
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            lab = cv2.copyMakeBorder(lab, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE_INDEX)
        y = rng.integers(0, img.shape[0] - H + 1)
        x = rng.integers(0, img.shape[1] - W + 1)
        img, lab = img[y : y + H, x : x + W], lab[y : y + H, x : x + W]
        if self.aug.hflip and rng.random() < 0.5:
            img, lab = img[:, ::-1], lab[:, ::-1]
        if self.aug.color_jitter > 0:
            img = _color_jitter(img, self.aug.color_jitter, rng)
        return normalize(np.ascontiguousarray(img)), torch.from_numpy(lab.astype(np.int64))
