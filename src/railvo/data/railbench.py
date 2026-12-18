"""RAIL-BENCH Odometry: selective download and loader.

The images come as one 140 GB zip. The server supports byte ranges, so `download_scene` reads the
zip index and fetches only the members of one scene.

License: non-commercial research / personal use, no redistribution.
https://www.mrt.kit.edu/railbench/ego_motion_estimation
"""

import http.client
import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_URL = "https://www.mrt.kit.edu/railbench_data/odometry/"
SCENES_URL = BASE_URL + "scenes.zip"
SCENES = tuple(f"scene_{n:02d}_train" for n in range(1, 23))  # the scenes this project uses


def _get(url: str, start: int | None = None, length: int = 0, tries: int = 8) -> bytes:
    headers = {"User-Agent": "python-urllib"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    for k in range(tries):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as r:
                if start is not None and r.status != 206:
                    raise RuntimeError("server ignored the byte range; refusing to fetch it all")
                data = r.read()
            if start is not None and len(data) != length:
                raise OSError(f"short read: {len(data)} of {length} bytes")
            return data
        except (OSError, http.client.HTTPException):  # the latter when the server hangs up early
            if k == tries - 1:
                raise
            time.sleep(min(2**k, 60))
    raise AssertionError("unreachable")


class _HttpFile(io.RawIOBase):
    """Read-only seekable view of a remote file, enough for `zipfile` to read the index."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = _get(self.url, self.pos, n)
        self.pos += n
        return n


def remote_index(url: str = SCENES_URL) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(io.BufferedReader(_HttpFile(url), 1 << 20)) as z:
        return [i for i in z.infolist() if not i.is_dir()]


def extract_member(blob: bytes, info: zipfile.ZipInfo) -> bytes:
    """Decode one zip member from bytes starting at its local header; verifies the CRC."""
    if blob[:4] != b"PK\x03\x04":
        raise ValueError(f"no local header for {info.filename}")
    start = 30 + sum(struct.unpack("<HH", blob[26:30]))
    raw = blob[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"unsupported compression in {info.filename}")
    if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
        raise OSError(f"checksum mismatch in {info.filename}")
    return raw


def _fetch(info: zipfile.ZipInfo, out: Path, url: str) -> None:
    if out.exists() and out.stat().st_size == info.file_size:
        return
    # The local header's name/extra lengths can differ from the index, so read a little more.
    length = 30 + len(info.filename.encode()) + 1024 + info.compress_size
    tmp = out.with_suffix(".part")
    tmp.write_bytes(extract_member(_get(url, info.header_offset, length), info))
    tmp.rename(out)


def download_small_files(root: Path, scenes: tuple[str, ...] = SCENES) -> None:
    """Scene overview, calibration and ground-truth poses (< 1 MB), only for `scenes`."""
    root.mkdir(parents=True, exist_ok=True)
    overview = pd.read_csv(io.BytesIO(_get(BASE_URL + "data_overview.csv")))
    overview = overview[overview.scene.isin(scenes)]
    overview.to_csv(root / "data_overview.csv", index=False)
    keep = {f"{s}.parquet" for s in scenes} | set(overview.intrinsics_file)
    for name in ("calibration.zip", "gt_poses.zip"):
        with zipfile.ZipFile(io.BytesIO(_get(BASE_URL + name))) as z:
            z.extractall(root, [m for m in z.namelist() if Path(m).name in keep])


def download_scene(
    root: Path, scene: str, index: list[zipfile.ZipInfo], workers: int = 4, url: str = SCENES_URL
) -> None:
    """Fetch one scene (e.g. "scene_11_train"). Safe to re-run; finished files are skipped."""
    members = [i for i in index if Path(i.filename).parent.name == scene]
    if not members:
        raise ValueError(f"{scene} is not in the archive")
    out = root / "scenes" / scene
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        jobs = [ex.submit(_fetch, i, out / Path(i.filename).name, url) for i in members]
        for j in tqdm(jobs, desc=scene, mininterval=10):
            j.result()


class RailBenchScene:
    """One RAIL-BENCH Odometry scene: images, intrinsics and (training only) camera poses.

    `image_dir` reads the images from another folder, such as a JPEG copy with the same names.
    """

    def __init__(self, root: Path, scene: str, image_dir: Path | None = None):
        self.root, self.name = Path(root), scene
        meta = pd.read_csv(self.root / "data_overview.csv").set_index("scene").loc[scene]
        intr = json.loads((self.root / "calibration" / meta["intrinsics_file"]).read_text())
        self.K = np.array(intr["camera_matrix"], float)
        self.dist = np.array(intr["distortion_coeffs"], float)
        self.width, self.height = int(intr["width_px"]), int(intr["height_px"])
        # Files are named <frame>_<unix time>.png
        folder = image_dir or self.root / "scenes" / scene
        files = [p for p in folder.glob("*_*") if p.suffix in (".png", ".jpg")]
        self.files = sorted(files, key=self._time)
        self.t_s = np.array([self._time(p) for p in self.files])
        gt = self.root / "gt_poses" / "train" / f"{scene}.parquet"
        self.poses = pd.read_parquet(gt) if gt.exists() else None

    @staticmethod
    def _time(p: Path) -> float:
        return float(p.stem.split("_", 1)[1])

    def __len__(self) -> int:
        return len(self.files)

    def load_image(self, i: int) -> np.ndarray:
        img = cv2.imread(str(self.files[i]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.files[i])
        return img

    def speed_mps(self, window_s: float = 0.5) -> pd.DataFrame:
        """Ground-truth speed at each pose timestamp: columns t_s, speed_mps."""
        if self.poses is None:
            raise ValueError(f"{self.name} has no ground truth")
        t = self.poses["timestamp"].to_numpy()
        xyz = self.poses[["t_x", "t_y", "t_z"]].to_numpy()
        return pd.DataFrame({"t_s": t, "speed_mps": speed_from_positions(t, xyz, window_s)})


def speed_from_positions(t_s: np.ndarray, xyz: np.ndarray, window_s: float) -> np.ndarray:
    """Norm of the least-squares velocity over a centered window (shorter at the ends)."""
    out = np.full(len(t_s), np.nan)
    for i, t in enumerate(t_s):
        m = np.abs(t_s - t) <= window_s / 2 + 1e-6
        if m.sum() < 2:
            continue
        dt = t_s[m] - t_s[m].mean()
        out[i] = np.linalg.norm(dt @ (xyz[m] - xyz[m].mean(0)) / (dt @ dt))
    return out
