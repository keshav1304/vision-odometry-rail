"""Summarize ground-truth (INS) speed for every OSDaR23 sequence on disk and plot it.

    uv run python scripts/gt_speed.py

Also cross-checks INS velocity against speed derived from consecutive GNSS positions.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from railvo.data.osdar23 import OSDaR23Sequence
from railvo.paths import get_path

SLEEPER_SPACING_M = 0.6
EARTH_R_M = 6_371_000.0


def position_speed(lat: np.ndarray, lon: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Speed from consecutive lat/lon fixes (equirectangular approx; fine over meters)."""
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    dn = np.diff(lat_r) * EARTH_R_M
    de = np.diff(lon_r) * EARTH_R_M * np.cos(lat_r[:-1])
    return np.hypot(dn, de) / np.diff(t)


def main() -> None:
    root = get_path("osdar23")
    seqs = sorted(p.parent for p in root.glob("*/*_labels.json"))
    fig, ax = plt.subplots(figsize=(10, 5))
    header = (
        f"{'sequence':<28}{'frames':>7}{'dur s':>7}{'min':>7}{'mean':>7}{'max':>7}"
        f"{'km/h':>7}{'m/frame':>9}{'sleepers/frame':>16}{'pos-chk':>9}"
    )
    print(header + "\n" + "-" * len(header))
    for p in seqs:
        seq = OSDaR23Sequence(p)
        rows = [seq.load_inspva(f) for f in seq.frame_ids]
        t = np.array([float(r["timestamp"]) for r in rows])
        v = np.array([np.hypot(r["north_velocity"], r["east_velocity"]) for r in rows])
        lat = np.array([r["latitude"] for r in rows])
        lon = np.array([r["longitude"] for r in rows])
        v_pos = position_speed(lat, lon, t)
        # mean abs difference between INS velocity and position-derived speed (m/s)
        chk = np.mean(np.abs(v_pos - 0.5 * (v[1:] + v[:-1])))
        dt = np.median(np.diff(t))
        disp = v.mean() * dt
        print(
            f"{seq.name:<28}{len(t):>7}{t[-1] - t[0]:>7.1f}{v.min():>7.2f}{v.mean():>7.2f}"
            f"{v.max():>7.2f}{v.mean() * 3.6:>7.1f}{disp:>9.2f}{disp / SLEEPER_SPACING_M:>16.1f}"
            f"{chk:>9.3f}"
        )
        ax.plot(t - t[0], v * 3.6, marker=".", label=seq.name)
    alias = 0.5 * SLEEPER_SPACING_M / 0.1 * 3.6
    ax.axhline(
        alias, ls="--", c="k", lw=1, label=f"sleeper aliasing limit @10 Hz ({alias:.0f} km/h)"
    )
    ax.set(xlabel="time in sequence (s)", ylabel="speed (km/h)", title="OSDaR23 ground-truth speed")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    dst = get_path("outputs") / "gt_speed.png"
    fig.savefig(dst, dpi=120, bbox_inches="tight")
    print(f"\nspeeds in m/s; pos-chk = mean |INS speed - GNSS-position speed| (m/s)\n-> {dst}")


if __name__ == "__main__":
    main()
