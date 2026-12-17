"""Metric top-down strip of the track: rows = distance along the track, columns = across it."""

from dataclasses import dataclass

import cv2
import numpy as np

from railvo.bev.rail_pose import RailPose
from railvo.calib.geometry import Camera

# Sleepers and ballast lie below the rail tops. LiDAR on the OSDaR23 sequences gives a median of
# 0.17-0.20 m between the rails; a 60E1 rail (172 mm) plus its pad is about 0.18 m.
TRACKBED_DROP_M = 0.18


@dataclass(frozen=True)
class StripSpec:
    near_m: float = 13.0  # along the track, from the camera
    far_m: float = 25.0
    half_width_m: float = 1.4  # sleepers are about 2.6 m long
    m_per_px: float = 0.01

    @property
    def s(self) -> np.ndarray:
        """Distance along the track of each row; the first row is the farthest."""
        n = round((self.far_m - self.near_m) / self.m_per_px)
        return self.far_m - (np.arange(n) + 0.5) * self.m_per_px

    @property
    def lateral(self) -> np.ndarray:
        """Offset from the track center of each column, left positive; first column = left."""
        n = round(2 * self.half_width_m / self.m_per_px)
        return self.half_width_m - (np.arange(n) + 0.5) * self.m_per_px


def track_points(pose: RailPose, s: np.ndarray, lateral: np.ndarray, drop_m: float) -> np.ndarray:
    """Track-frame points at arc length `s` along the centerline and offset `lateral` from it."""
    x = np.arange(0.0, float(np.max(s)) + 1.0, 0.05)
    arc = np.concatenate([[0], np.cumsum(np.hypot(1, pose.slope(x[:-1] + 0.025)) * 0.05)])
    xc = np.interp(s, arc, x)
    m = pose.slope(xc)
    n = np.hypot(1, m)
    return np.stack(
        [xc - lateral * m / n, pose.center_y(xc) + lateral / n, np.full_like(xc, -drop_m)], -1
    )


def project_all(cam: Camera, pts: np.ndarray) -> np.ndarray:
    """Pixels of track-frame points, without dropping the ones outside the image."""
    p = cam.base_to_optical(pts)
    uv, _ = cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)
    return uv.reshape(-1, 2)


def warp_strip(
    img: np.ndarray, cam: Camera, pose: RailPose, spec: StripSpec, drop_m: float = TRACKBED_DROP_M
) -> np.ndarray:
    """Resample the image onto the strip. `cam` must be `pose.camera(...)`.

    Anything at `drop_m` below the rail tops appears at its true position and scale; the rails
    themselves are higher, so they appear slightly too far away and too far apart.
    """
    s, lat = np.meshgrid(spec.s, spec.lateral, indexing="ij")
    uv = project_all(cam, track_points(pose, s.ravel(), lat.ravel(), drop_m))
    uv = uv.reshape(*s.shape, 2).astype(np.float32)
    return cv2.remap(img, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
