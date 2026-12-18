"""Estimate train speed on every downloaded RAIL-BENCH clip.

Writes tables, figures, videos and a report:

uv run python scripts/run_speed.py                 # everything
uv run python scripts/run_speed.py --no-video      # numbers and figures only
uv run python scripts/run_speed.py --readme        # also update docs/images/

Output goes to <outputs>/speed/; open report.html there.
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from railvo.device import get_device
from railvo.paths import get_path
from railvo.pipeline import estimate_speed, rail_masks, railbench_clip
from railvo.seg.evaluate import load_checkpoint, predict
from railvo.seg.railsem19 import normalize
from railvo.viz.report import BENCHMARK_NOTES, HERO_SCENE, write_report
from railvo.viz.seg_figures import (
    plot_class_share,
    plot_network,
    plot_predictions,
    plot_training,
    write_split_view,
)
from railvo.viz.speed_figures import (
    plot_benchmark,
    plot_high_speed,
    plot_method,
    plot_results,
    strip_picture,
)
from railvo.viz.speed_video import write_preview, write_video

# Where the 8 s previews for the README start: the most telling part of each clip.
PREVIEW_START_S = {11: 5, 12: 8, 18: 8, 21: 10}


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


def update_readme_images(out: Path, videos: list[tuple[int, str, str]]) -> None:
    """Copy the report's figures to docs/images/ and add a short preview of every video."""
    docs = Path(__file__).resolve().parents[1] / "docs" / "images"
    docs.mkdir(parents=True, exist_ok=True)
    for f in (*out.glob("*.png"), out / "split_view.jpg"):
        shutil.copy(f, docs / f.name)
    for n, _, file in videos:
        write_preview(out / file, docs / f"scene_{n}.webp", PREVIEW_START_S.get(n, 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="b2_full")
    ap.add_argument("--width", type=int, default=1536, help="SegFormer input width")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--readme", action="store_true", help="also write docs/images/")
    a = ap.parse_args()

    out = get_path("outputs") / "speed"
    device = get_device()
    run = get_path("outputs") / "segformer" / a.run
    model, _ = load_checkpoint(run / "best.pt", device)
    rb = get_path("railbench")
    clips = []
    for d in sorted((rb / "scenes").glob("scene_*")):
        n = int(d.name.split("_")[1])
        clips.append((n, f"RAIL-BENCH scene {n}", railbench_clip(rb, d.name)))

    rows, tables, videos = [], {}, []
    strips = {}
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
            plot_method(clip, res, masks, 60, out / "how_it_works.png")
            plot_network(model, clip.load(60), device, out / "network.png")
        if n == HERO_SCENE:
            classes = class_map(clip, model, device, a.width, 60)
            write_split_view(clip.load(60), classes, out / "split_view.jpg")
        if n in (12, 18):
            pic = strip_picture(clip, res, 180)[-600:]  # the nearest 6 m
            strips[n] = (pic, f"{clip.true_speed_mps[180] * 3.6:.0f} km/h")
        if not a.no_video:
            write_video(clip, res, title, out / f"{clip.name}.mp4")
        if (out / f"{clip.name}.mp4").exists():
            videos.append((n, title, f"{clip.name}.mp4"))
    railsem19 = get_path("railsem19")
    plot_results(tables, out / "results.png")
    plot_high_speed(tables, strips[12], strips[18], out / "high_speed.png")
    plot_training(run, out / "training.png")
    plot_predictions(model, railsem19, device, out / "predictions.png")
    plot_class_share(railsem19, out / "class_share.png")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    # The RAIL-BENCH test, if scripts/run_benchmark.py has been run: frozen, and again after fixes
    tests = [get_path("outputs") / d / "benchmark.csv" for d in ("benchmark", "benchmark_fixed")]
    frozen, fixed = (pd.read_csv(f) if f.exists() else None for f in tests)
    full = fixed is not None and frozen is not None and len(fixed) == len(frozen)
    bench = fixed if full else frozen
    if bench is not None:
        plot_benchmark(bench, BENCHMARK_NOTES, out / "benchmark.png")
    write_report(out, summary, tables, videos, bench, frozen if bench is fixed else None)
    print(f"wrote {out / 'report.html'}")
    if a.readme:
        update_readme_images(out, videos)


if __name__ == "__main__":
    main()
