"""Small OpenCV drawing helpers (no extra dependencies)."""

import cv2
import numpy as np


def colorize(values: np.ndarray, vmin: float, vmax: float, cmap=cv2.COLORMAP_TURBO) -> np.ndarray:
    """Map scalar values to (N, 3) BGR uint8 colors."""
    v = np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    return cv2.applyColorMap((v * 255).astype(np.uint8).reshape(-1, 1), cmap).reshape(-1, 3)


def draw_points(img: np.ndarray, uv: np.ndarray, colors: np.ndarray, radius: int = 2) -> np.ndarray:
    """Draw points far-to-near is the caller's job (sort first); returns a copy."""
    out = img.copy()
    for (u, v), c in zip(uv.astype(int), colors, strict=True):
        cv2.circle(out, (int(u), int(v)), radius, tuple(int(x) for x in c), -1, cv2.LINE_AA)
    return out


def put_label(img: np.ndarray, text: str, org=(20, 50), scale: float = 1.2) -> np.ndarray:
    out = img.copy()
    for color, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return out


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    s = max_side / max(img.shape[:2])
    return img if s >= 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
