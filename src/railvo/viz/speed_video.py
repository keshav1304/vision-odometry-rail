"""Video that shows how the speed is measured: camera view, track strips, speed plot.

The yellow markers are painted at fixed places on the track (every 5 m) and moved only by the
*estimated* travel. If the estimate is right they look glued to the ground. Their labels are meters
from where the clip started, not from the train.
"""

import subprocess
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from railvo.bev.rail_pose import RAIL_SPACING_M
from railvo.bev.strip import TRACKBED_DROP_M, StripSpec, project_all, track_points, warp_strip
from railvo.pipeline import Clip, Result

W, H = 1920, 1080
# RGB. Dark-surface steps of a colorblind-checked palette.
BG, PANEL = (25, 25, 25), (34, 34, 34)
INK, MUTED, GRID = (239, 239, 239), (156, 156, 156), (62, 62, 62)
BLUE, ORANGE, RAW, YELLOW = (51, 140, 237), (231, 102, 36), (118, 118, 118), (255, 214, 64)

CAM = (24, 76, 1240, 755)  # x, y, w, h
STRIP_H, STRIP_W, STRIP_Y = 755, 176, 76
STRIP_X = (1292, 1556)
PLOT = (64, 880, 1832, 160)
MARK_EVERY_M = 5.0


@cache
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    weight = "bold" if bold else "normal"
    return ImageFont.truetype(
        font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight)),
        size,
    )


def travelled_m(clip: Clip, result: Result) -> np.ndarray:
    """Distance covered at each frame, from the filtered speed."""
    v = np.array([e.speed_mps if e else 0.0 for e in result.estimates])
    v[0] = v[1] if len(v) > 1 else 0.0
    return np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(clip.t_s))])


def _marks(odo: float, near: float, far: float) -> list[tuple[float, float]]:
    """(marker's place along the track, its distance ahead of the camera)."""
    first = np.ceil((odo + near) / MARK_EVERY_M) * MARK_EVERY_M
    return [(m, m - odo) for m in np.arange(first, odo + far, MARK_EVERY_M)]


def draw_camera(img: np.ndarray, clip: Clip, pose, odo: float, size: tuple[int, int]) -> np.ndarray:
    """RGB camera view with fitted rails and ground markers."""
    w, h = size
    out = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if pose is None:
        return out
    cam, k = clip.camera(pose), np.array([w / clip.width, h / clip.height])

    def px(s, lat, drop):
        return (project_all(cam, track_points(pose, s, lat, drop)) * k).round().astype(np.int32)

    s = np.linspace(10, 50, 160)
    for side in (0.5, -0.5):
        uv = px(s, np.full_like(s, side * RAIL_SPACING_M), 0.0)
        cv2.polylines(out, [uv], False, BLUE, 3, cv2.LINE_AA)
    for m, ahead in _marks(odo, 12.0, 45.0):
        # A 25 cm wide painted bar across the sleepers.
        lat = np.array([1.3, -1.3, -1.3, 1.3])
        quad = px(ahead + np.array([0.125, 0.125, -0.125, -0.125]), lat, TRACKBED_DROP_M)
        layer = out.copy()
        cv2.fillConvexPoly(layer, quad, YELLOW, cv2.LINE_AA)
        out = cv2.addWeighted(layer, 0.75, out, 0.25, 0)
        x, y = quad[1]
        if 0 < y < h - 5 and x < w - 90:
            size_px = float(np.clip(18 / ahead, 0.45, 1.1))
            for c, t in (((0, 0, 0), 5), (YELLOW, 2)):
                cv2.putText(out, f"{m:.0f} m", (x + 10, y + 6), 0, size_px, c, t, cv2.LINE_AA)
    return out


def _strip_view(strip: np.ndarray | None, spec: StripSpec, odo: float) -> np.ndarray:
    if strip is None:
        return np.full((STRIP_H, STRIP_W, 3), PANEL, np.uint8)
    out = cv2.resize(strip, (STRIP_W, STRIP_H), interpolation=cv2.INTER_AREA)
    gain = np.clip(210 / max(float(np.percentile(out[:, 50:125], 98)), 1), 1, 2.5)
    out = cv2.convertScaleAbs(out, alpha=float(gain))  # brighten dark footage for display only
    out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    for m, ahead in _marks(odo, spec.near_m, spec.far_m):
        y = _strip_row(ahead, spec)
        cv2.line(out, (0, y), (STRIP_W, y), YELLOW, 4)
        for c, t in (((0, 0, 0), 4), (YELLOW, 2)):
            cv2.putText(out, f"{m:.0f} m", (6, y - 9), 0, 0.55, c, t, cv2.LINE_AA)
    return out


def _strip_row(ahead_m: float, spec: StripSpec) -> int:
    return round((spec.far_m - ahead_m) / (spec.far_m - spec.near_m) * STRIP_H)


class _Axes:
    """Minimal line-chart axes drawn straight onto the frame."""

    def __init__(self, box, xlim, ylim):
        self.box, self.xlim, self.ylim = box, xlim, ylim

    def xy(self, x, y) -> np.ndarray:
        bx, by, bw, bh = self.box
        u = bx + (np.asarray(x, float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * bw
        v = by + bh - (np.asarray(y, float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * bh
        return np.stack([u, np.clip(v, by, by + bh)], -1)

    def grid(self, d: ImageDraw.ImageDraw, xticks, yticks, xfmt, yfmt, xlabel):
        bx, by, bw, bh = self.box
        for v in yticks:
            y = self.xy(self.xlim[0], v)[1]
            d.line([(bx, y), (bx + bw, y)], fill=GRID, width=1)
            d.text((bx - 8, y), yfmt(v), font=_font(14), fill=MUTED, anchor="rm")
        for v in xticks:
            x = self.xy(v, self.ylim[0])[0]
            d.text((x, by + bh + 6), xfmt(v), font=_font(14), fill=MUTED, anchor="ma")
        d.text((bx + bw, by + bh + 24), xlabel, font=_font(14), fill=MUTED, anchor="ra")

    def line(self, a: np.ndarray, x, y, color, width, dash=0):
        p = self.xy(x, y)
        p = p[np.isfinite(p).all(1)]
        if len(p) < 2:
            return
        if not dash:
            cv2.polylines(
                a, [(p * 8).round().astype(np.int32)], False, color, width, cv2.LINE_AA, 3
            )
            return
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        for s in np.arange(0, run[-1], 2 * dash):
            t = np.linspace(s, min(s + dash, run[-1]), 5)
            q = np.column_stack([np.interp(t, run, p[:, 0]), np.interp(t, run, p[:, 1])])
            cv2.polylines(
                a, [(q * 8).round().astype(np.int32)], False, color, width, cv2.LINE_AA, 3
            )


def _nice_step(span: float, n: int) -> float:
    steps = [0.5, 1, 2, 5, 10, 20, 50]
    return next((s for s in steps if span / s <= n), 100)


class SpeedVideo:
    def __init__(self, clip: Clip, result: Result, title: str, spec: StripSpec | None = None):
        self.clip, self.result, self.title = clip, result, title
        self.spec = spec or StripSpec()
        self.odo = travelled_m(clip, result)
        self.t = clip.t_s - clip.t_s[0]
        tab = result.table(clip)
        self.raw_kmh = np.r_[np.nan, tab.raw_mps * 3.6]
        self.kf_kmh = np.r_[np.nan, tab.kf_mps * 3.6]
        self.true_kmh = clip.true_speed_mps * 3.6
        self._last = None  # strip of the previous frame

    def frame(self, i: int) -> np.ndarray:
        """RGB frame `i`. Call in order: the previous strip is remembered."""
        clip, res, spec = self.clip, self.result, self.spec
        pose, est = res.poses[i], res.estimates[i]
        img = clip.load(i)
        strip = warp_strip(img, clip.camera(pose), pose, spec) if pose else None
        a = np.full((H, W, 3), BG, np.uint8)
        x, y, w, h = CAM
        a[y : y + h, x : x + w] = draw_camera(img, clip, pose, self.odo[i], (w, h))
        used = est.used_m if est else None
        for sx, st, odo in (
            (STRIP_X[0], self._last, self.odo[max(i - 1, 0)]),
            (STRIP_X[1], strip, self.odo[i]),
        ):
            a[STRIP_Y : STRIP_Y + STRIP_H, sx : sx + STRIP_W] = _strip_view(st, spec, odo)
        self._last = strip
        if used is not None:  # lines joining the same piece of ground in both strips
            for s in np.arange(spec.near_m + 3, spec.far_m, 2.0):
                p0 = (STRIP_X[0] + STRIP_W + 4, STRIP_Y + _strip_row(s, spec))
                p1 = (STRIP_X[1] - 4, STRIP_Y + _strip_row(s - used, spec))
                cv2.line(a, p0, p1, MUTED, 1, cv2.LINE_AA)

        top = max(np.nanmax(self.true_kmh), np.nanmax(self.kf_kmh)) * 1.1 + 1
        low = min(np.nanmin(self.true_kmh), np.nanmin(self.kf_kmh)) * 0.9 - 1
        low = low if low > 0.4 * top else min(0.0, low + 1)  # zoom in if the speed stays high
        sy, sx_ = _nice_step(top - low, 4), _nice_step(self.t[-1], 15)
        speed = _Axes(PLOT, (0, max(self.t[-1], 1)), (low, top))
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        xs = np.arange(0, self.t[-1] + 0.01, sx_)
        ys = np.arange(np.ceil(low / sy) * sy, top, sy) + 0.0  # + 0.0 turns -0 into 0
        speed.grid(d, xs, ys, "{:g}".format, "{:g}".format, "seconds")
        self._text(d, i, est, used)
        a = np.array(im)

        now = slice(0, i + 1)
        speed.line(a, self.t[now], self.raw_kmh[now], RAW, 1)
        speed.line(a, self.t[now], self.kf_kmh[now], BLUE, 3)
        speed.line(a, self.t[now], self.true_kmh[now], ORANGE, 2, dash=7)
        return a

    def _text(self, d: ImageDraw.ImageDraw, i: int, est, used) -> None:
        def t(x, y, s, size=18, fill=INK, bold=False, anchor="ls"):
            d.text((x, y), s, font=_font(size, bold), fill=fill, anchor=anchor)

        t(24, 44, self.title, 26, bold=True)
        note = "Yellow bars: fixed points on the track, in meters from the start of the clip"
        t(CAM[0] + CAM[2], 60, note, 18, MUTED, anchor="rs")
        t(STRIP_X[0] + STRIP_W / 2, 60, "0.1 s earlier", 18, MUTED, anchor="ms")
        t(STRIP_X[1] + STRIP_W / 2, 60, "now", 18, MUTED, anchor="ms")
        mid = (STRIP_X[0] + STRIP_W + STRIP_X[1]) / 2
        if used is not None:
            t(mid, 44, "moved", 15, MUTED, anchor="ms")
            t(mid, 64, f"{used * 100:.0f} cm", 18, bold=True, anchor="ms")
        elif est:  # the filter rejected the match and relied on its prediction
            t(mid, 44, "reading", 15, YELLOW, anchor="ms")
            t(mid, 64, "ignored", 15, YELLOW, anchor="ms")

        x = STRIP_X[1] + STRIP_W + 22
        kmh = self.kf_kmh[i]
        t(x, 104, "Our speed", 17, MUTED)
        t(x, 156, "-" if np.isnan(kmh) else f"{abs(kmh):.1f}", 46, bold=True)
        t(x, 182, "km/h", 17, MUTED)
        t(x, 250, "True speed", 17, MUTED)
        t(x, 284, f"{self.true_kmh[i]:.1f}", 28)
        t(x, 308, "km/h", 17, MUTED)
        t(x, 376, "Travelled", 17, MUTED)
        t(x, 410, f"{self.odo[i]:.0f} m", 28)

        y = PLOT[1] - 18
        t(24, y, "Speed (km/h)", 18, bold=True)
        for lx, color, width, name in (
            (190, BLUE, 4, "ours, filtered"),
            (370, RAW, 2, "single readings"),
            (565, ORANGE, 3, "true speed"),
        ):
            for k in (0, 10, 20) if color == ORANGE else (0,):  # dashed, as in the plot
                x0, n = 24 + lx + k, 6 if color == ORANGE else 26
                d.line([(x0, y - 6), (x0 + n, y - 6)], fill=color, width=width)
            t(24 + lx + 34, y, name, 16, MUTED)


def write_video(clip: Clip, result: Result, title: str, path: Path, fps: float | None = None):
    """Render every frame to an H.264 mp4 (needs ffmpeg on the PATH). Real time by default."""
    fps = fps or 1 / float(np.median(np.diff(clip.t_s)))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{W}x{H}", "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-crf", "21"]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    view = SpeedVideo(clip, result, title)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for i in tqdm(range(len(clip)), desc=f"{clip.name}: video", mininterval=20):
            proc.stdin.write(view.frame(i).tobytes())
        proc.stdin.close()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed for {path}")


def write_preview(video: Path, path: Path, start_s: float, length_s: float = 8.0) -> None:
    """Part of a video as a small looping WebP, which GitHub shows inside a README."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(start_s * fps))
    frames = []
    for _ in range(round(length_s * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(small[:, :, ::-1]))
    cap.release()
    if not frames:
        raise RuntimeError(f"cannot read {video} at {start_s} s")
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0,
        quality=55, method=4,
    )  # fmt: skip
