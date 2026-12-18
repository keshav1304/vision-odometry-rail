"""Still figures for the speed results: the method, the result per clip and the effect of blur."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch

from railvo.bev.strip import StripSpec, warp_strip
from railvo.pipeline import Clip, Result
from railvo.viz.speed_video import draw_camera, travelled_m

BLUE, ORANGE = "#257de0", "#f47230"  # light-surface steps of a colorblind-checked palette
INK, TICK, GRID, RAW = "#191919", "#444444", "#e4e4e4", "#b4b4b4"
plt.rcParams.update(
    {"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID}
    | {"xtick.color": TICK, "ytick.color": TICK, "axes.spines.top": False}
    | {"axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left"}
)


def plot_results(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Speed over time, one panel per clip."""
    rows = (len(tables) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13, 3.7 * rows), squeeze=False)
    for ax, (name, t) in zip(axes.flat, tables.items(), strict=False):
        rmse = np.sqrt(((t.kf_mps - t.true_mps) ** 2).mean()) * 3.6
        ax.plot(t.t_s, t.raw_mps * 3.6, color=RAW, lw=1, label="single readings")
        ax.plot(t.t_s, t.kf_mps * 3.6, color=BLUE, lw=2.2, label="ours, with Kalman filter")
        ax.plot(t.t_s, t.true_mps * 3.6, color=ORANGE, lw=1.6, ls=(0, (4, 3)), label="true speed")
        ax.set_title(f"{name}: typical error {rmse:.1f} km/h")
        ax.set_xlabel("seconds")
        ax.set_ylabel("km/h")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(tables) :]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def strip_picture(clip: Clip, result: Result, i: int) -> np.ndarray:
    """RGB top-down strip of frame i, brightened."""
    p = result.poses[i]
    s = warp_strip(clip.load(i), clip.camera(p), p, StripSpec())
    gain = float(np.clip(215 / max(np.percentile(s[:, 80:200], 98), 1), 1, 2.5))
    return cv2.convertScaleAbs(cv2.cvtColor(s, cv2.COLOR_BGR2RGB), alpha=gain)


def plot_method(clip: Clip, result: Result, masks: np.ndarray, i: int, path: Path) -> None:
    """The five steps on frames i - 1 and i of one clip."""
    spec = StripSpec()
    shift, est, odo = result.shifts[i], result.estimates[i], travelled_m(clip, result)
    assert shift is not None and est is not None and est.used_m is not None
    pose, img = result.poses[i], clip.load(i)
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(
        2, 4, width_ratios=[2.6, 0.6, 0.6, 2.0], wspace=0.28, hspace=0.42,
        left=0.02, right=0.98, top=0.91, bottom=0.08,
    )  # fmt: skip

    ax = fig.add_subplot(gs[0, 0])
    size = (1200, round(1200 * clip.height / clip.width))
    view = cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m = cv2.resize(masks[i].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    view[m] = (0.25 * view[m] + 0.75 * np.array([51, 140, 237])).astype(np.uint8)
    ax.imshow(view)
    ax.set_title("1. A neural network finds the rails")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(draw_camera(img, clip, pose, odo[i], size))
    ax.set_title("2. Their known spacing gives distances")
    ax.axis("off")

    axes = []
    for k, j in enumerate((i - 1, i)):
        ax = fig.add_subplot(gs[:, 1 + k])
        ax.imshow(strip_picture(clip, result, j), aspect="auto")
        ax.set_xlabel("0.1 s earlier" if k == 0 else "now", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        axes.append(ax)
    axes[0].set_title("3. From above, the ground shifts")
    h = len(spec.s)
    for y in np.linspace(0.08, 0.82, 6) * h:
        a, b = (1, 1 - y / h), (0, 1 - (y + est.used_m / spec.m_per_px) / h)
        fig.add_artist(
            ConnectionPatch(
                a,
                b,
                "axes fraction",
                "axes fraction",
                axesA=axes[0],
                axesB=axes[1],
                arrowstyle="->",
                color=BLUE,
                lw=1.6,
            )  # fmt: skip
        )

    ax = fig.add_subplot(gs[0, 3])
    cm = np.arange(len(shift.curve)) * spec.m_per_px * 100
    ax.axvspan(
        (est.predicted_m - est.gate_m) * 100, (est.predicted_m + est.gate_m) * 100,
        color=BLUE, alpha=0.14, lw=0,
    )  # fmt: skip
    ax.plot(cm, np.maximum(shift.curve, 0), color=INK, lw=1.6)
    score = max(p[1] for p in shift.peaks if abs(p[0] - est.used_m) < 1e-9)
    ax.plot(est.used_m * 100, score, "o", color=BLUE, ms=9, mec="white", mew=2)
    dt = clip.t_s[i] - clip.t_s[i - 1]
    label = f"{est.used_m * 100:.0f} cm in {dt:.1f} s = {est.used_m / dt * 3.6:.0f} km/h"
    ax.annotate(
        label, (est.used_m * 100, score), (12, 6), textcoords="offset points", weight="bold"
    )
    ax.set_title("4. The best-matching shift gives the speed")
    ax.set_xlabel("shift tried (cm)\nother peaks: off by whole sleepers; shaded: allowed by filter")
    ax.set_ylabel("match (1 = identical)")
    ax.set_ylim(0, 1.18)
    ax.set_xlim(0, 300)

    ax = fig.add_subplot(gs[1, 3])
    t = result.table(clip)
    ax.plot(t.t_s, t.raw_mps * 3.6, color=RAW, lw=1, label="single readings")
    ax.plot(t.t_s, t.kf_mps * 3.6, color=BLUE, lw=2.2, label="with Kalman filter")
    ax.plot(t.t_s, t.true_mps * 3.6, color=ORANGE, lw=1.6, ls=(0, (4, 3)), label="true speed")
    ax.set_title("5. The Kalman filter removes the jumps")
    ax.set_xlabel("seconds")
    ax.set_ylabel("km/h")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def travel_scatter(
    tables: dict[str, pd.DataFrame], lo_m: float = 1.5, hi_m: float = 1.8
) -> list[tuple[str, float, float, int, bool]]:
    """Scatter (cm) of single travel readings between `lo_m` and `hi_m`, per clip.

    Covers normal frame pairs and pairs with one frame skipped. Returns (clip, mean speed in km/h,
    standard deviation in cm, number of readings, skipped a frame?).
    """
    out = []
    for name, t in tables.items():
        step = t.true_step_mps * t.dt_s
        for skipped, est, true in (
            (False, t.raw_mps * t.dt_s, step),
            (True, t.skip_travel_m, t.true_skip_travel_m),
        ):
            use = (true > lo_m) & (true <= hi_m) & est.notna()
            if use.sum() >= 30:
                sd = float((est - true)[use].std() * 100)
                out.append((name, float(t.true_mps[use].mean() * 3.6), sd, int(use.sum()), skipped))
    return out


def plot_high_speed(
    tables: dict[str, pd.DataFrame],
    sharp: tuple[np.ndarray, str],
    blurred: tuple[np.ndarray, str],
    path: Path,
) -> None:
    """Why fast clips are harder: what blur does to the ground, and to the readings."""
    fig = plt.figure(figsize=(15, 5.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 2.3, 2.3], wspace=0.26,
                          left=0.02, right=0.985, top=0.88, bottom=0.14)  # fmt: skip
    for k, (pic, label) in enumerate((sharp, blurred)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(pic)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(label)
        if k == 0:
            ax.set_title("1. Blur wipes out the ground")

    ax = fig.add_subplot(gs[0, 2])
    fast = max(tables, key=lambda n: tables[n].true_mps.mean())
    for name, t in tables.items():
        err = (t.raw_mps - t.true_step_mps) * 3.6
        color, label = (ORANGE, fast.split()[-1]) if name == fast else (RAW, None)
        ax.plot(t.true_step_mps * 3.6, err, "o", color=color, ms=4, mec="white", mew=0.4)
        if label:
            ax.annotate(f"scene {label}", (54, 4.5), color=INK, weight="bold")
    ax.annotate("other clips", (8, 4.5), color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title("2. Single readings scatter more")
    ax.set_xlabel("true speed (km/h)")
    ax.set_ylabel("error of a single reading (km/h)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    ax = fig.add_subplot(gs[0, 3])
    bars = sorted(travel_scatter(tables), key=lambda b: b[2])
    for y, (name, kmh, sd, _, skipped) in enumerate(bars):
        ax.barh(y, sd, height=0.5, color=BLUE if skipped else ORANGE)
        ax.annotate(f"{sd:.1f} cm", (sd, y), (6, 0), textcoords="offset points", va="center")
        how = "skipping a frame" if skipped else "every frame"
        ax.annotate(
            f"{name.removeprefix('RAIL-BENCH ')}, {kmh:.0f} km/h, {how}",
            (0, y + 0.33), (2, 0), textcoords="offset points", va="bottom",
        )  # fmt: skip
    ax.set_ylim(-0.5, len(bars) - 0.1)
    ax.set_xlim(0, max(b[2] for b in bars) * 1.2)
    ax.set_yticks([])
    ax.set_title("3. Same 1.5-1.8 m jump, sharp or blurred")
    ax.set_xlabel("scatter of the measured distance (cm)")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_benchmark(bench: pd.DataFrame, notes: dict[int, str], path: Path) -> None:
    """Typical error of every clip against its speed, with the verdict lines."""
    n = bench.scene.str[6:8].astype(int)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.axhspan(1, 5, color="#f4f4f4", lw=0)
    for y, text in ((1, "good below 1 km/h"), (5, "failed above 5 km/h")):
        ax.axhline(y, color=TICK, lw=0.9, ls=(0, (4, 3)))
        ax.annotate(text, (103, y), (0, 4), textcoords="offset points", ha="right", color=TICK)
    for fast, color, marker, label in (
        (True, BLUE, "o", "camera A, 10 images/s (22 clips)"),
        (False, ORANGE, "s", "camera B, 4.6 images/s (8 clips)"),
    ):
        m = (n < 23) == fast
        ax.plot(bench.true_mean_kmh[m], bench.rmse_kmh[m], marker, color=color, ms=9, mec="white",
                mew=2, ls="none", label=label)  # fmt: skip
    for i, k in n.items():
        if k in notes and bench.verdict[i] != "good":
            near_line = bench.rmse_kmh[i] < 1.5  # keep the text off the 1 km/h line
            ax.annotate(f"{k}: {notes[k]}", (bench.true_mean_kmh[i], bench.rmse_kmh[i]),
                        (7, 3) if near_line else (9, -4), textcoords="offset points", color=INK,
                        fontsize=10, va="bottom" if near_line else "baseline")  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(0.08, 120)
    ax.set_xlim(0, 104)
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("average true speed of the clip (km/h)")
    ax.set_ylabel("typical error (km/h)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
