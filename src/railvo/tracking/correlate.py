"""Displacement between two track strips by whole-texture correlation.

Sleepers repeat every ~0.6 m, so shifts that are off by one sleeper also correlate well. Ballast and
debris do not repeat and decide between them; `Shift.margin` says how clearly.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from railvo.bev.strip import StripSpec


@dataclass(frozen=True)
class Shift:
    distance_m: float  # travel along the track from the first strip to the second
    score: float  # normalized correlation, 1 = identical
    margin: float  # score minus the best score at least 0.3 m away
    peaks: list[tuple[float, float]] = field(default_factory=list)  # every (distance, score) peak
    curve: np.ndarray | None = field(default=None, repr=False)  # score at 0, 1, 2, ... px of travel


def texture(strip: np.ndarray) -> np.ndarray:
    """Gray strip with lighting removed and local contrast normalized."""
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    d = g - cv2.GaussianBlur(g, (0, 0), 25)
    return d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 25)) + 2)


def match_strips(
    before: np.ndarray,
    after: np.ndarray,
    spec: StripSpec,
    max_travel_m: float = 3.0,
    half_width_m: float = 0.62,
    side_px: int = 6,
) -> Shift:
    """Forward travel between two `texture` strips made with the same `spec`.

    The near part of `after` is looked up further ahead in `before`. Only the area between the
    rails is used: the rails look the same everywhere.
    """
    px = spec.m_per_px
    cols = np.abs(spec.lateral) < half_width_m
    before, after = before[:, cols], after[:, cols]
    n = round(max_travel_m / px)
    if n + 50 > len(after):
        raise ValueError("strip too short for this much travel")
    template = after[n:, side_px:-side_px]
    score = cv2.matchTemplate(before, template, cv2.TM_CCOEFF_NORMED).max(axis=1)
    score = score[::-1]  # index = travel in px
    # Local maxima: the true shift plus the ones a whole number of sleepers away.
    up = np.concatenate([[True], score[1:] >= score[:-1]])
    down = np.concatenate([score[:-1] > score[1:], [True]])
    peaks = [(_refine(score, i) * px, float(score[i])) for i in np.flatnonzero(up & down)]
    peaks = sorted(peaks, key=lambda p: -p[1])[:12]
    best_m, best_score = peaks[0]  # one source of truth, also when two neighbors tie
    far = np.abs(np.arange(len(score)) * px - best_m) >= 0.3
    return Shift(best_m, best_score, best_score - float(score[far].max()), peaks, score)


def _refine(score: np.ndarray, i: int) -> float:
    """Sub-pixel peak position from a parabola through three samples."""
    if not 0 < i < len(score) - 1:
        return float(i)
    a, b, c = score[i - 1 : i + 2]
    curve = a - 2 * b + c
    return float(i + 0.5 * (a - c) / curve) if curve < 0 else float(i)
