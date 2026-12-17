"""Estimate train speed on every downloaded RAIL-BENCH clip.

Writes tables, figures, videos and a report:

uv run python scripts/run_speed.py                 # everything
uv run python scripts/run_speed.py --no-video      # numbers and figures only
uv run python scripts/run_speed.py --readme        # also redraw docs/images/ (no photos in them)

Output goes to <outputs>/speed/; open report.html there. It contains RAIL-BENCH images, so keep it
local: the license does not allow redistributing them.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from railvo.device import get_device
from railvo.paths import get_path
from railvo.pipeline import estimate_speed, rail_masks, railbench_clip
from railvo.seg.evaluate import load_checkpoint, predict
from railvo.seg.railsem19 import normalize
from railvo.viz.report import write_report
from railvo.viz.seg_figures import plot_predictions, plot_training
from railvo.viz.speed_figures import plot_high_speed, plot_method, plot_results, strip_picture
from railvo.viz.speed_video import write_video


def summary_row(title: str, t: pd.DataFrame) -> dict:
    e, r = t.kf_mps - t.true_mps, t.raw_mps - t.true_step_mps
    return {
        "Clip": title,
        "Length (s)": round(t.dt_s.sum(), 1),
        "True speed (km/h)": f"{t.true_mps.min() * 3.6:.0f}-{t.true_mps.max() * 3.6:.0f}",
        "Single readings: typical error (km/h)": round(np.sqrt((r**2).mean()) * 3.6, 2),
        "Single readings: worst (km/h)": round(r.abs().max() * 3.6, 1),
        "Filtered: typical error (km/h)": round(np.sqrt((e**2).mean()) * 3.6, 2),
        "Filtered: worst (km/h)": round(e.abs().max() * 3.6, 1),
        "Distance measured (m)": round((t.kf_mps * t.dt_s).sum(), 1),
        "Distance true (m)": round((t.true_step_mps * t.dt_s).sum(), 1),
        "Readings ignored": int(t.coasted.sum()),
    }


def class_map(clip, model, device, width: int, i: int) -> np.ndarray:
    """Predicted class of every pixel of frame i, at network resolution."""
    h = round(clip.height * width / clip.width / 32) * 32
    small = cv2.resize(clip.load(i), (width, h), interpolation=cv2.INTER_AREA)
    return predict(model, normalize(small)[None].to(device))[0].cpu().numpy().astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="b2_full")
    ap.add_argument("--width", type=int, default=1536, help="SegFormer input width")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--readme", action="store_true", help="also write docs/images/")
    a = ap.parse_args()

    out = get_path("outputs") / "speed"
    folders = [(out, True)]  # (where figures go, may they show camera images?)
    if a.readme:
        docs = Path(__file__).resolve().parents[1] / "docs" / "images"
        docs.mkdir(parents=True, exist_ok=True)
        folders.append((docs, False))
    device = get_device()
    run = get_path("outputs") / "segformer" / a.run
    model, _ = load_checkpoint(run / "best.pt", device)
    rb = get_path("railbench")
    clips = []
    for d in sorted((rb / "scenes").glob("scene_*")):
        n = int(d.name.split("_")[1])
        clips.append((n, f"RAIL-BENCH scene {n}", railbench_clip(rb, d.name)))

    rows, tables, videos = [], {}, []
    strips = {False: {}, True: {}}  # by "shows a camera image", then scene
    for n, title, clip in clips:
        folder = out / clip.name
        folder.mkdir(parents=True, exist_ok=True)
        masks = rail_masks(clip, model, device, a.width, folder / f"masks_{a.run}_{a.width}.npz")
        res = estimate_speed(clip, masks)
        t = res.table(clip)
        t.to_csv(folder / "speed.csv", index=False)
        rows.append(summary_row(title, t))
        print(pd.Series(rows[-1]).to_string(), "\n", flush=True)
        tables[title] = t
        if n == 11:
            for where, photos in folders:
                classes = None if photos else class_map(clip, model, device, a.width, 60)
                plot_method(clip, res, masks, 60, where / "how_it_works.png", classes)
        if n in (12, 18):
            for _, photos in folders:
                i = {12: 180, 18: 180}[n]
                pic = strip_picture(clip, res, i, photos)[-600:]  # the nearest 6 m
                strips[photos][n] = (pic, f"{clip.true_speed_mps[i] * 3.6:.0f} km/h")
        if not a.no_video:
            write_video(clip, res, title, out / f"{clip.name}.mp4")
        if (out / f"{clip.name}.mp4").exists():
            videos.append((n, title, f"{clip.name}.mp4"))
    for where, photos in folders:
        plot_results(tables, where / "results.png")
        plot_high_speed(tables, strips[photos][12], strips[photos][18], where / "high_speed.png")
        plot_training(run, where / "training.png")
        plot_predictions(model, get_path("railsem19"), device, where / "predictions.png")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    write_report(out, summary, tables, videos)
    print(f"wrote {out / 'report.html'}")


if __name__ == "__main__":
    main()
