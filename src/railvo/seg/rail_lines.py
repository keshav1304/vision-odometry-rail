"""Rail position error: predicted rail mask vs. annotated rail polylines, row by row.

IoU penalizes a rail that is one pixel too wide, which the BEV does not care about. Here we compare
the *center* of each predicted rail with the annotated line on the same image row, and express the
error as a fraction of the rail spacing on that row ("gauge" below). Multiplied by the real
center-to-center spacing this is an approximate lateral error in mm (it assumes little camera roll).

Where the line sits on the rail matters. Track gauge (1435 mm) is measured between the *inner*
faces of the railheads, but a mask's centerline runs along the *middle* of the head, so predicted
rail centers are about 1435 + 72 = 1507 mm apart. RailSem19 lines are centered on the rail.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GAUGE_MM = 1435.0  # between inner faces
HEAD_WIDTH_MM = 72.0  # typical (60E1 rail profile)
CENTER_SPACING_MM = GAUGE_MM + HEAD_WIDTH_MM


@dataclass
class RailPair:
    left: np.ndarray  # (N, 2) xy pixels, original image
    right: np.ndarray
    ego: bool = False


def x_at_rows(poly: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """x of a polyline at each row (NaN outside its vertical extent)."""
    order = np.argsort(poly[:, 1], kind="stable")
    return np.interp(rows, poly[order, 1], poly[order, 0], left=np.nan, right=np.nan)


def row_runs(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centers and widths (px) of the runs of True in a 1D array; pixel i is centered at i."""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    start, end = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return (start + end - 1) / 2.0, (end - start).astype(float)


def rail_position_records(
    rail_mask: np.ndarray,
    pairs: list[RailPair],
    image_hw: tuple[int, int],
    row_step: int = 8,
    match_tol: float = 0.25,
    min_gauge_px: float = 8.0,
) -> list[dict]:
    """One record per annotated rail pair and sampled row.

    `rail_mask` may be smaller than the original image (`image_hw`); pixel values are reported in
    original-image pixels. A rail counts as found if a predicted run is centered within
    `match_tol` x local gauge of it (NaN offset otherwise).
    """
    H, W = image_hw
    h, w = rail_mask.shape
    rows = np.arange(0, H, row_step, dtype=float)
    out = []
    for k, p in enumerate(pairs):
        xl, xr = x_at_rows(p.left, rows), x_at_rows(p.right, rows)
        for y, a, b in zip(rows, xl, xr, strict=True):
            gauge = b - a
            if not np.isfinite(gauge) or gauge < min_gauge_px or a < 0 or b > W - 1:
                continue
            my = min(int((y + 0.5) * h / H), h - 1)
            centers = (row_runs(rail_mask[my])[0] + 0.5) * W / w - 0.5
            offs = []
            for gt in (a, b):
                d = centers - gt
                j = int(np.argmin(np.abs(d))) if d.size else -1
                offs.append(d[j] if j >= 0 and abs(d[j]) <= match_tol * gauge else np.nan)
            out.append(
                dict(pair=k, ego=p.ego, y=y, gauge_px=gauge, off_left=offs[0], off_right=offs[1])
            )
    return out


def railsem19_pairs(json_path: Path) -> list[RailPair]:
    """Annotated rail pairs; `ego` = the pair that gets widest in the image (a heuristic)."""
    objs = json.loads(Path(json_path).read_text())["objects"]
    pairs = []
    for o in objs:
        if o["label"] != "rail" or "polyline-pair" not in o:
            continue
        a, b = (np.array(p, float) for p in o["polyline-pair"])
        if len(a) < 2 or len(b) < 2:
            continue
        rows = np.arange(max(a[:, 1].min(), b[:, 1].min()), min(a[:, 1].max(), b[:, 1].max()))
        if rows.size and np.nanmedian(x_at_rows(a, rows) - x_at_rows(b, rows)) > 0:
            a, b = b, a
        pairs.append(RailPair(a, b))
    if pairs:
        rows = np.arange(0, 1080, 4.0)
        widest = [
            np.nanmax(np.nan_to_num(x_at_rows(p.right, rows) - x_at_rows(p.left, rows), nan=-1))
            for p in pairs
        ]
        pairs[int(np.argmax(widest))].ego = True
    return pairs


def summarize(records, bands: tuple[float, ...] = (50, 150)) -> dict[str, dict]:
    """Found-rate and lateral error per local-gauge band (px), i.e. far / mid / near."""
    g = np.array([r["gauge_px"] for r in records], float)
    L = np.array([r["off_left"] for r in records], float)
    R = np.array([r["off_right"] for r in records], float)
    edges = (0, *bands, np.inf)
    sel = {"all": np.ones(len(g), bool)}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel[f"gauge {lo:.0f}-{hi:.0f}px"] = (g >= lo) & (g < hi)
    out = {}
    for name, m in sel.items():
        off = np.stack([L[m], R[m]], 1)
        rel = np.abs(off / g[m, None])
        ok = np.isfinite(rel)
        if not ok.any():
            continue
        both = ok.all(1)
        dg = (off[both, 1] - off[both, 0]) / g[m][both]  # gauge error -> metric scale error
        out[name] = {
            "rows": int(m.sum()),
            "found": float(ok.mean()),
            "both_found": float(both.mean()),
            "median_err_px": float(np.median(np.abs(off[ok]))),
            "median_err_mm": float(np.median(rel[ok]) * CENTER_SPACING_MM),
            "p90_err_mm": float(np.percentile(rel[ok], 90) * CENTER_SPACING_MM),
            "gauge_bias_pct": float(np.median(dg) * 100) if both.any() else float("nan"),
        }
    return out
