"""Rigid transforms and pinhole projection.

Convention: `T_a_b` is a 4x4 transform mapping points from frame `b` into frame `a`.

OSDaR23 sensor frames use vehicle-style axes (X forward, Y left, Z up), including the cameras.
Projection needs the optical convention (X right, Y down, Z forward), see `R_OPT_FROM_VEH`.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# Rotate vehicle-style camera axes (X fwd, Y left, Z up) into optical axes (X right, Y down, Z fwd)
R_OPT_FROM_VEH = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def quat_xyzw_to_rot(q: list[float] | np.ndarray) -> np.ndarray:
    """Unit quaternion [x, y, z, w] -> 3x3 rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform to (N, 3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with OpenCV distortion and its pose in the `base` (rail) frame."""

    name: str
    K: np.ndarray  # 3x3
    dist: np.ndarray  # (k1, k2, p1, p2, k3)
    width: int
    height: int
    T_base_cam: np.ndarray  # camera (vehicle-style axes) -> base

    def base_to_optical(self, pts_base: np.ndarray) -> np.ndarray:
        """(N, 3) base-frame points -> (N, 3) points in the optical camera frame."""
        return transform(invert_T(self.T_base_cam), pts_base) @ R_OPT_FROM_VEH.T

    def project(
        self, pts_base: np.ndarray, min_depth_m: float = 0.5
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project base-frame points into the image.

        Returns (uv (M, 2), depth_m (M,), idx (M,)) for points in front of the camera and
        inside the image; `idx` indexes into the input array.
        """
        p = self.base_to_optical(pts_base)
        front = p[:, 2] > min_depth_m
        # Reject points far outside the FOV before distorting: the polynomial distortion
        # model blows up away from the image and can fold such points back into view.
        xn = p[:, :2] / np.where(front, p[:, 2], 1.0)[:, None]
        half_w = (self.width / 2) / self.K[0, 0]
        half_h = (self.height / 2) / self.K[1, 1]
        cx_off = (self.K[0, 2] - self.width / 2) / self.K[0, 0]
        cy_off = (self.K[1, 2] - self.height / 2) / self.K[1, 1]
        near_fov = (np.abs(xn[:, 0] + cx_off) < 1.3 * half_w) & (
            np.abs(xn[:, 1] + cy_off) < 1.3 * half_h
        )
        keep = np.flatnonzero(front & near_fov)
        if keep.size == 0:
            return np.empty((0, 2)), np.empty(0), keep
        uv, _ = cv2.projectPoints(p[keep], np.zeros(3), np.zeros(3), self.K, self.dist)
        uv = uv.reshape(-1, 2)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0)
        inside &= uv[:, 1] < self.height
        return uv[inside], p[keep[inside], 2], keep[inside]
