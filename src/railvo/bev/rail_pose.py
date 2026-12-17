"""Camera height and tilt from the two rails of the track the train is on.

Only the rail mask, the lens calibration and the known rail spacing are used, so this works on
footage without extrinsics. The track frame has its origin on the top-of-rail plane directly below
the camera: X forward along the camera's heading, Y left, Z up. In it the track centerline is
y(x) = offset + heading * x + curvature * x^2 / 2, and the rails run half a spacing to each side.

Camera roll is assumed to be zero: two rails cannot separate it from the other unknowns, and for a
camera near the middle of the track 0.3 deg of roll changes the scale by only about 0.1 %.
"""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from railvo.calib.geometry import Camera, make_T
from railvo.seg.rail_lines import CENTER_SPACING_MM, row_runs

RAIL_SPACING_M = CENTER_SPACING_MM / 1000  # between railhead centers, which is what masks give


@dataclass(frozen=True)
class RailPose:
    height_m: float  # camera above the top of the rails
    pitch_rad: float  # positive = looking down
    offset_m: float  # track centerline at x = 0 (positive = track is left of the camera)
    heading: float  # dy/dx of the centerline at x = 0
    curvature: float  # 1/m, positive = curving left
    rms_px: float = float("nan")
    n_rows: int = 0

    def center_y(self, x: np.ndarray) -> np.ndarray:
        return self.offset_m + self.heading * x + self.curvature * x**2 / 2

    def slope(self, x: np.ndarray) -> np.ndarray:
        return self.heading + self.curvature * x

    def camera(self, K: np.ndarray, dist: np.ndarray, width: int, height: int) -> Camera:
        """The camera posed in the track frame."""
        c, s = np.cos(self.pitch_rad), np.sin(self.pitch_rad)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        T = make_T(R, np.array([0, 0, self.height_m]))
        return Camera("from_rails", K, dist, width, height, T)


def normalize_points(uv: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Pixels -> undistorted image coordinates at depth 1 (x right, y down)."""
    return cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(float), K, dist).reshape(-1, 2)


def to_ground(
    ab: np.ndarray, height_m: float, pitch_rad: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect viewing rays with the plane `height_m` below the camera: x, y, depth scale."""
    a, b = ab[:, 0], ab[:, 1]
    c, s = np.cos(pitch_rad), np.sin(pitch_rad)
    scale = height_m / np.maximum(s + b * c, 1e-6)
    return scale * (c - b * s), -a * scale, scale


def link_rails(mask: np.ndarray, max_jump_px: float = 4.0, max_gap: int = 12, min_rows: int = 40):
    """Join the rail pixels of a mask into lines, from the bottom row up.

    Returns a list of (N, 2) arrays of (x, row) run centers in mask pixels.
    """
    chains: list[list[tuple[float, int]]] = []
    live: list[list[tuple[float, int]]] = []
    for y in range(mask.shape[0] - 1, -1, -1):
        centers, widths = row_runs(mask[y])
        # Wide runs are merged rails, and runs at the border are cut off: their centers are wrong.
        ok = (widths < 0.04 * mask.shape[1]) & (centers - widths / 2 > 0)
        ok &= centers + widths / 2 < mask.shape[1] - 1
        centers = centers[ok]
        live = [c for c in live if c[-1][1] - y <= max_gap]
        cand = []
        for i, c in enumerate(live):
            back = c[-min(len(c), 15)]
            dy = back[1] - c[-1][1]
            rate = (c[-1][0] - back[0]) / dy if dy >= 8 else 0.0
            pred = c[-1][0] + rate * (c[-1][1] - y)
            cand += [(abs(x - pred), i, j) for j, x in enumerate(centers)]
        used_i, used_j = set(), set()
        for d, i, j in sorted(cand):
            if d > max_jump_px or i in used_i or j in used_j:
                continue
            live[i].append((float(centers[j]), y))
            used_i.add(i)
            used_j.add(j)
        for j, x in enumerate(centers):
            if j not in used_j:
                live.append([(float(x), y)])
                chains.append(live[-1])
    return [np.array(c, float) for c in chains if len(c) >= min_rows]


def _common_rows(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, i, j = np.intersect1d(left[:, 1], right[:, 1], return_indices=True)
    return left[i], right[j]


def fit_rail_pose(
    left_uv: np.ndarray,
    right_uv: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    max_depth_m: float = 30.0,
    height_m: float | None = None,
    spacing_m: float = RAIL_SPACING_M,
) -> RailPose | None:
    """Fit to matching rows of the two rails (original-image pixels).

    With `height_m` the height is held fixed (it is constant for a camera bolted to the train)
    and only the tilt and the track shape are fitted.
    """
    la, ra = normalize_points(left_uv, K, dist), normalize_points(right_uv, K, dist)
    gap = ra[:, 0] - la[:, 0]
    # Depth follows from the spacing alone (spacing / gap), before any pose is known.
    near = (gap > 0) & (spacing_m / np.maximum(gap, 1e-9) <= max_depth_m)
    if near.sum() < 20:
        return None
    la, ra, gap = la[near], ra[near], gap[near]

    # Start: the gap shrinks linearly with the row and reaches zero at the horizon.
    slope, icpt = np.polyfit(la[:, 1], gap, 1)
    if slope <= 0:
        return None
    pitch0, h0 = np.arctan(icpt / slope), spacing_m / slope
    f = K[0, 0]

    def unpack(p):
        return (height_m, *p) if height_m is not None else tuple(p)

    def residuals(p):
        h, pitch, off, head, curv = unpack(p)
        out = []
        for ab, side in ((la, 0.5), (ra, -0.5)):
            x, y, scale = to_ground(ab, h, pitch)
            m = head + curv * x
            want = off + head * x + curv * x**2 / 2 + side * spacing_m * np.sqrt(1 + m**2)
            out.append((y - want) / scale * f)
        return np.concatenate(out)

    mid = np.column_stack([(la[:, 0] + ra[:, 0]) / 2, la[:, 1]])
    x, y, _ = to_ground(mid, height_m or h0, pitch0)
    c2, c1, c0 = np.polyfit(x, y, 2)
    p0 = [pitch0, c0, c1, 2 * c2]
    if height_m is None:
        p0 = [h0, *p0]
    scale = [1.0, 0.01, 0.1, 0.01, 0.001][5 - len(p0) :]
    sol = least_squares(residuals, p0, x_scale=scale, loss="soft_l1", f_scale=3.0)
    rms = float(np.sqrt(np.mean(residuals(sol.x) ** 2)))
    return RailPose(*map(float, unpack(sol.x)), rms_px=rms, n_rows=len(la))


def _rails_between(left: np.ndarray, right: np.ndarray, lines: list[np.ndarray]) -> int:
    """How many other rail lines run between the two, over at least half of their rows."""
    n = 0
    for line in lines:
        _, i, j = np.intersect1d(left[:, 1], line[:, 1], return_indices=True)
        inside = (line[j, 0] > left[i, 0] + 1) & (line[j, 0] < right[i, 0] - 1)
        n += bool(inside.sum() >= 0.5 * len(left))
    return n


def candidate_poses(
    mask: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    image_hw: tuple[int, int],
    height_range_m: tuple[float, float] = (2.0, 5.0),
    **fit_kw,
) -> list[tuple[RailPose, np.ndarray, np.ndarray]]:
    """Every pair of rail lines that could be the track under the camera, best first.

    Each entry is (pose, left rail, right rail), rails in original-image pixels.
    """
    H, W = image_hw
    h, w = mask.shape
    lines = [(c + 0.5) * [W / w, H / h] - 0.5 for c in link_rails(mask)]
    out, between = [], []
    for a, b in combinations(lines, 2):
        left, right = _common_rows(a, b)
        if len(left) < 40:
            continue
        if np.median(left[:, 0] - right[:, 0]) > 0:
            left, right = right, left
        pose = fit_rail_pose(left, right, K, dist, **fit_kw)
        if pose is None or abs(pose.pitch_rad) > 0.35:
            continue
        if not height_range_m[0] < pose.height_m < height_range_m[1]:
            continue
        if abs(pose.offset_m) > RAIL_SPACING_M / 2 or pose.rms_px > 12:
            continue  # the camera is not above this track, or these are not two parallel rails
        out.append((pose, left, right))
        between.append(_rails_between(left, right, lines))
    if not out:
        return []
    # Prefer a good fit, a camera near the middle of the track, rails visible over many rows (at a
    # switch, rails of different tracks can look parallel over a short stretch) and no other rail
    # in between (a conductor rail with the far running rail looks like a wider track).
    longest = max(o[0].n_rows for o in out)
    cost = [
        p.rms_px + 4 * abs(p.offset_m) + 6 * (1 - p.n_rows / longest) + 4 * n
        for (p, _, _), n in zip(out, between, strict=True)
    ]
    return [out[i] for i in np.argsort(cost, kind="stable")]


def sequence_poses(
    masks: list[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
    image_hw: tuple[int, int],
    height_m: float | None = None,
    tolerance: float = 0.05,
    max_jump_m: float = 0.3,
    max_lost: int = 5,
) -> list[RailPose | None]:
    """One pose per frame, choosing the track whose height agrees across frames.

    The camera is bolted to the train, so its height is constant; the tilt is not (the train
    rocks) and stays per frame. A known `height_m` settles scenes that stay ambiguous in every
    frame, such as standing at a switch. The track also has to stay in place from one frame to the
    next (within `max_jump_m`, 10-25 m ahead), so the choice cannot flip between the two routes of a
    switch. Frames without a matching track give None; after `max_lost` of them it starts afresh.
    """
    per_frame = [candidate_poses(m, K, dist, image_hw) for m in masks]
    if height_m is None:
        best = [c[0][0].height_m for c in per_frame if c]
        if not best:
            return [None] * len(masks)
        height_m = float(np.median(best))
    x = np.array([10.0, 17.5, 25.0])
    out: list[RailPose | None] = []
    last, lost = None, 0
    for cands in per_frame:
        ok = [p for p, _, _ in cands if abs(p.height_m / height_m - 1) <= tolerance]
        if last is not None:
            jump = [float(np.abs(p.center_y(x) - last.center_y(x)).max()) for p in ok]
            ok = [ok[i] for i in np.argsort(jump, kind="stable") if jump[i] <= max_jump_m]
        out.append(ok[0] if ok else None)
        if ok:
            last, lost = ok[0], 0
        else:
            lost += 1
            if lost >= max_lost:
                last = None
    return out
