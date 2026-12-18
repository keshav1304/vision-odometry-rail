"""End to end: images -> rail masks -> camera pose -> track strips -> travel -> filtered speed."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from railvo.bev.rail_pose import RailPose, sequence_poses
from railvo.bev.strip import StripSpec, warp_strip
from railvo.calib.geometry import Camera
from railvo.data.railbench import RailBenchScene
from railvo.seg.evaluate import RAIL, predict
from railvo.seg.railsem19 import normalize
from railvo.tracking.correlate import Shift, match_strips, texture
from railvo.tracking.kalman import SpeedEstimate, SpeedKalman


@dataclass
class Clip:
    """A video with lens calibration and reference speed."""

    name: str
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    t_s: np.ndarray
    load: Callable[[int], np.ndarray]
    true_speed_mps: np.ndarray  # at each frame

    def __len__(self) -> int:
        return len(self.t_s)

    def camera(self, pose: RailPose) -> Camera:
        return pose.camera(self.K, self.dist, self.width, self.height)


def railbench_clip(root: Path, scene: str, image_dir: Path | None = None) -> Clip:
    sc = RailBenchScene(root, scene, image_dir)
    gt = sc.speed_mps()
    v = np.interp(sc.t_s, gt.t_s, gt.speed_mps)
    return Clip(scene, sc.K, sc.dist, sc.width, sc.height, sc.t_s, sc.load_image, v)


def rail_masks(clip: Clip, model, device, width: int, cache: Path | None = None) -> np.ndarray:
    """(N, h, w) bool rail masks; saved to and reused from `cache`."""
    if cache and cache.exists():
        masks = np.load(cache)["masks"]
        if len(masks) == len(clip) and masks.shape[2] == width:
            return masks
    h = round(clip.height * width / clip.width / 32) * 32
    out = []
    for i in tqdm(range(len(clip)), desc=f"{clip.name}: rails", mininterval=20):
        small = cv2.resize(clip.load(i), (width, h), interpolation=cv2.INTER_AREA)
        out.append(predict(model, normalize(small)[None].to(device))[0].cpu().numpy() == RAIL)
    masks = np.array(out)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, masks=masks)
    return masks


@dataclass
class Result:
    """Per frame: pose. Per frame `i` >= 1: the match with and the speed since frame i - 1."""

    poses: list[RailPose | None]
    shifts: list[Shift | None]
    estimates: list[SpeedEstimate | None]
    # The match with frame i - 2: what a train twice as fast would give, without extra motion blur.
    skip_shifts: list[Shift | None]

    def table(self, clip: Clip) -> pd.DataFrame:
        rows = []
        for i in range(1, len(clip)):
            dt = clip.t_s[i] - clip.t_s[i - 1]
            m, e, skip = self.shifts[i], self.estimates[i], self.skip_shifts[i]
            v = clip.true_speed_mps
            step_m = (v[1:] + v[:-1]) / 2 * np.diff(clip.t_s)
            rows.append(
                {
                    "clip": clip.name,
                    "frame": i,
                    "t_s": clip.t_s[i] - clip.t_s[0],
                    "dt_s": dt,
                    # Speed, like the reference; the direction is in `reversing`.
                    "raw_mps": abs(m.distance_m) / dt if m else np.nan,
                    "score": m.score if m else np.nan,
                    "margin": m.margin if m else np.nan,
                    "kf_mps": abs(e.speed_mps) if e else np.nan,
                    "reversing": bool(e and e.speed_mps < 0),
                    "kf_sd": e.speed_sd if e else np.nan,
                    "coasted": bool(e and e.used_m is None),
                    "true_mps": clip.true_speed_mps[i],
                    # The raw reading is an average over the step, so compare it with the same.
                    "true_step_mps": clip.true_speed_mps[i - 1 : i + 1].mean(),
                    "skip_travel_m": abs(skip.distance_m) if skip else np.nan,
                    "true_skip_travel_m": step_m[i - 2 : i].sum() if i >= 2 else np.nan,
                }
            )
        return pd.DataFrame(rows)


def estimate_speed(
    clip: Clip,
    masks: np.ndarray,
    spec: StripSpec | None = None,
    height_m: float | None = None,
    both_ways: bool = True,
) -> Result:
    """Run everything after segmentation. Causal from the filter on: no future frames are used.

    `both_ways=False` only looks for forward travel, as in the frozen 30-clip test.
    """
    spec = spec or StripSpec()
    poses = sequence_poses(list(masks), clip.K, clip.dist, (clip.height, clip.width), height_m)
    kf, shifts, estimates, skips = SpeedKalman(), [None], [None], []
    last = before_last = None
    for i in tqdm(range(len(clip)), desc=f"{clip.name}: speed", mininterval=20):
        p = poses[i]
        now = None
        if p:
            now = texture(warp_strip(clip.load(i), clip.camera(p), p, spec))
        if i:
            pair = last is not None and now is not None
            m = match_strips(last, now, spec, both_ways=both_ways) if pair else None
            shifts.append(m)
            estimates.append(kf.step(m, clip.t_s[i] - clip.t_s[i - 1]))
        both = before_last is not None and now is not None
        skips.append(match_strips(before_last, now, spec, both_ways=both_ways) if both else None)
        before_last, last = last, now
    return Result(poses, shifts, estimates, skips)
