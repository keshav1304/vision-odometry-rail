"""Speed accuracy on RAIL-BENCH scenes with ground truth, with the settings left alone.

The scenes are large (91 GB for all 30), so each is downloaded, measured, saved as a smaller JPEG
copy and then deleted again. Only folders created here are deleted.
"""

import pickle
import shutil
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from railvo.data.railbench import download_scene
from railvo.pipeline import estimate_speed, rail_masks, railbench_clip

KMH = 3.6
MARKER = ".downloaded_by_benchmark"
MIN_FREE_BYTES = 8e9


def clip_metrics(t: pd.DataFrame) -> dict:
    """Accuracy of one clip from `Result.table`. Frames without a speed count as missing."""
    has = t.kf_mps.notna()
    err = (t.kf_mps - t.true_mps)[has] * KMH
    raw_m = (t.raw_mps - t.true_step_mps) * t.dt_s  # travel error of single readings
    near = raw_m[raw_m.abs() < 0.3]  # the right sleeper
    true_m = t.true_step_mps * t.dt_s
    nan = float("nan")
    return {
        "seconds": t.dt_s.sum(),
        "fps": 1 / t.dt_s.median(),
        "true_min_kmh": t.true_mps.min() * KMH,
        "true_mean_kmh": t.true_mps.mean() * KMH,
        "true_max_kmh": t.true_mps.max() * KMH,
        "coverage": has.mean(),
        "rmse_kmh": np.sqrt((err**2).mean()) if len(err) else nan,
        "worst_kmh": err.abs().max() if len(err) else nan,
        "bias_kmh": err.mean() if len(err) else nan,
        "distance_m": (t.kf_mps * t.dt_s).sum(),
        "distance_true_m": true_m[has].sum(),  # over the same frames
        "within_1kmh": (err.abs() <= 1).sum() / len(t),
        "read": t.raw_mps.notna().mean(),
        "right_sleeper": len(near) / len(t),
        "reading_scatter_cm": near.std() * 100,
        "coasted": t.coasted.mean(),
    }


def verdict(m: dict) -> str:
    """Fixed before the 26 new scenes were run."""
    if m["coverage"] < 0.5 or not m["rmse_kmh"] <= 5:
        return "failed"
    return "good" if m["coverage"] >= 0.95 and m["rmse_kmh"] <= 1 else "weak"


def save_jpegs(files: list[Path], out: Path, quality: int = 92) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def convert(p: Path) -> None:
        dst = out / f"{p.stem}.jpg"
        if not dst.exists():
            tmp = out / f"tmp.{p.stem}"
            ok, data = cv2.imencode(".jpg", cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise OSError(f"could not encode {p}")
            tmp.write_bytes(data.tobytes())
            tmp.rename(dst)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(convert, files))


def poses_table(poses) -> pd.DataFrame:
    keys = ("height_m", "pitch_rad", "offset_m", "heading", "curvature", "rms_px", "n_rows")
    return pd.DataFrame([{k: getattr(p, k) if p else np.nan for k in keys} for p in poses])


def run_scene(
    root: Path,
    scene: str,
    index: list[zipfile.ZipInfo],
    model,
    device,
    width: int,
    run: str,
    out: Path,
    copies: Path,
) -> dict:
    """Download (if needed), measure, keep a JPEG copy, clean up. Returns the metrics."""
    images, folder = root / "scenes" / scene, out / scene
    folder.mkdir(parents=True, exist_ok=True)
    if not images.exists():
        images.mkdir(parents=True)
        (images / MARKER).touch()
    ours = (images / MARKER).exists()
    if ours:
        members = [i for i in index if Path(i.filename).parent.name == scene]
        if shutil.disk_usage(root).free - sum(i.file_size for i in members) < MIN_FREE_BYTES:
            raise OSError("not enough free disk space")
        download_scene(root, scene, index)
    clip = railbench_clip(root, scene)
    masks = rail_masks(clip, model, device, width, folder / f"masks_{run}_{width}.npz")
    res = estimate_speed(clip, masks)
    t = res.table(clip)
    t.to_csv(folder / "speed.csv", index=False)
    poses_table(res.poses).to_csv(folder / "poses.csv", index_label="frame")
    (folder / "result.pkl").write_bytes(pickle.dumps(res))
    if ours:
        files = sorted(images.glob("*.png"))
        save_jpegs(files, copies / scene)
        if len(list((copies / scene).glob("*.jpg"))) != len(files):
            raise OSError("JPEG copy is incomplete; keeping the originals")
        shutil.rmtree(images)
    return clip_metrics(t)


def run_all(scenes: list[str], out: Path, **kw) -> pd.DataFrame:
    """Every scene gets a row, also when it could not be run. Finished scenes are not run again."""
    rows = []
    for s in scenes:
        done = out / s / "speed.csv"
        try:
            finished = done.exists() and not (kw["root"] / "scenes" / s / MARKER).exists()
            m = clip_metrics(pd.read_csv(done)) if finished else run_scene(scene=s, out=out, **kw)
            rows.append({"scene": s, "verdict": verdict(m), **m, "error": ""})
        except Exception as e:
            traceback.print_exc()
            rows.append({"scene": s, "verdict": "not run", "error": repr(e)})
        pd.DataFrame(rows).to_csv(out / "benchmark.csv", index=False)
        print(pd.Series(rows[-1]).to_string(), "\n", flush=True)
    return pd.DataFrame(rows)


def rerun_scene(root: Path, scene: str, frozen: Path, out: Path, copies: Path, masks: str) -> dict:
    """Measure a scene again with the current code, from the frozen run's rail masks.

    Uses the original PNGs if they are still there, else the JPEG copy. No download.
    """
    images = root / "scenes" / scene
    clip = railbench_clip(root, scene, None if images.exists() else copies / scene)
    res = estimate_speed(clip, np.load(frozen / scene / masks)["masks"])
    folder = out / scene
    folder.mkdir(parents=True, exist_ok=True)
    t = res.table(clip)
    t.to_csv(folder / "speed.csv", index=False)
    poses_table(res.poses).to_csv(folder / "poses.csv", index_label="frame")
    (folder / "result.pkl").write_bytes(pickle.dumps(res))
    return clip_metrics(t)


def rerun_all(scenes: list[str], out: Path, frozen: Path, **kw) -> pd.DataFrame:
    """`rerun_scene` for each scene; the table sits next to the frozen one, not over it."""
    rows = []
    for s in scenes:
        m = rerun_scene(scene=s, frozen=frozen, out=out, **kw)
        rows.append({"scene": s, "verdict": verdict(m), **m})
        print(pd.Series(rows[-1]).to_string(), "\n", flush=True)
    table = pd.DataFrame(rows)
    old = out / "benchmark.csv"
    if old.exists():  # keep scenes measured in earlier calls
        prev = pd.read_csv(old)
        table = pd.concat([prev[~prev.scene.isin(table.scene)], table]).sort_values("scene")
    table.to_csv(old, index=False)
    return table
