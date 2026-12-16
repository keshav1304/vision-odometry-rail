"""OSDaR23 sequence loader: frames, per-sensor timestamps, calibration, LiDAR and INS data.

Layout (one folder per sequence):
    <seq>/<seq>_labels.json   OpenLABEL: streams (intrinsics), coordinate_systems (extrinsics),
                              frames (per-stream sync timestamps + file URIs)
    <seq>/rgb_highres_center/012_<unix_ts>.png, ..., lidar/*.pcd, novatel_oem7_inspva/*.csv
"""

import json
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from railvo.calib.geometry import Camera, make_T, quat_xyzw_to_rot


class OSDaR23Sequence:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.name = self.root.name
        with open(self.root / f"{self.name}_labels.json") as f:
            self._ol = json.load(f)["openlabel"]

    # --- frames and timestamps -------------------------------------------------------------
    @cached_property
    def frame_ids(self) -> list[int]:
        return sorted(int(k) for k in self._ol["frames"])

    def _frame_stream(self, frame_id: int, stream: str) -> dict:
        return self._ol["frames"][str(frame_id)]["frame_properties"]["streams"][stream]

    def timestamp(self, frame_id: int, stream: str | None = None) -> float:
        """Frame timestamp (s); with `stream`, that sensor's own sync timestamp."""
        props = self._ol["frames"][str(frame_id)]["frame_properties"]
        if stream is None:
            return float(props["timestamp"])
        return float(self._frame_stream(frame_id, stream)["stream_properties"]["sync"]["timestamp"])

    def path(self, frame_id: int, stream: str) -> Path:
        return self.root / self._frame_stream(frame_id, stream)["uri"].lstrip("/")

    # --- calibration -----------------------------------------------------------------------
    @cached_property
    def camera_names(self) -> list[str]:
        return sorted(k for k, s in self._ol["streams"].items() if s["type"] == "camera")

    def T_base_sensor(self, sensor: str) -> np.ndarray:
        cs = self._ol["coordinate_systems"][sensor]
        assert cs["parent"] == "base", f"{sensor}: unexpected parent {cs['parent']!r}"
        pose = cs["pose_wrt_parent"]
        return make_T(quat_xyzw_to_rot(pose["quaternion"]), np.array(pose["translation"]))

    def camera(self, name: str) -> Camera:
        intr = self._ol["streams"][name]["stream_properties"]["intrinsics_pinhole"]
        K = np.array(intr["camera_matrix"], dtype=float).reshape(3, 4)[:, :3]
        return Camera(
            name=name,
            K=K,
            dist=np.array(intr["distortion_coeffs"], dtype=float),
            width=int(intr["width_px"]),
            height=int(intr["height_px"]),
            T_base_cam=self.T_base_sensor(name),
        )

    # --- sensor data -----------------------------------------------------------------------
    def load_image(self, frame_id: int, stream: str = "rgb_highres_center") -> np.ndarray:
        """BGR uint8 image (as stored; not undistorted)."""
        img = cv2.imread(str(self.path(frame_id, stream)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.path(frame_id, stream))
        return img

    def load_lidar(self, frame_id: int) -> pd.DataFrame:
        """Point cloud in the base frame: columns x, y, z, intensity, timestamp, sensor_index."""
        path = self.path(frame_id, "lidar")
        with open(path) as f:
            header = [next(f) for _ in range(11)]
        fields = next(h for h in header if h.startswith("FIELDS")).split()[1:]
        assert header[-1].strip() == "DATA ascii", f"unsupported PCD encoding in {path}"
        df = pd.read_csv(path, sep=" ", skiprows=11, names=fields, header=None)
        T = self.T_base_sensor("lidar")
        if not np.allclose(T, np.eye(4)):
            xyz = df[["x", "y", "z"]].to_numpy() @ T[:3, :3].T + T[:3, 3]
            df[["x", "y", "z"]] = xyz
        return df

    def _ins_file(self, folder: str, frame_id: int) -> Path:
        matches = sorted((self.root / folder).glob(f"{frame_id:03d}_*.csv"))
        if not matches:
            raise FileNotFoundError(f"{folder} for frame {frame_id} in {self.root}")
        return matches[0]

    def load_inspva(self, frame_id: int) -> pd.Series:
        """INS position/velocity/attitude: lat, lon, height, {north,east,up}_velocity (m/s), ..."""
        return pd.read_csv(self._ins_file("novatel_oem7_inspva", frame_id)).iloc[0]

    def speed_mps(self, frame_id: int) -> float:
        """Ground-truth horizontal speed from the INS (m/s)."""
        r = self.load_inspva(frame_id)
        return float(np.hypot(r["north_velocity"], r["east_velocity"]))
