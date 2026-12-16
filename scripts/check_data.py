"""Verify dataset layout and report what's there: sequences, sensors, frame counts, capture rates.

Discovery-based on purpose: it doesn't assume a fixed OSDaR23 layout. It reports what it finds,
so the loaders in src/railvo/data can be written against the real structure.
"""

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from railvo.paths import get_path

SLEEPER_SPACING_M = 0.6
TS_RE = re.compile(r"^(\d+)_(\d{9,}(?:\.\d+)?)$")  # e.g. 012_1631441453.299504000


def _rate_from_filenames(files: list[Path]) -> str:
    ts = sorted(float(m.group(2)) for f in files if (m := TS_RE.match(f.stem)))
    if len(ts) < 2:
        return "rate: n/a (no timestamps in filenames)"
    dts = [b - a for a, b in zip(ts, ts[1:], strict=False) if b > a]
    if not dts:
        return "rate: n/a"
    med = statistics.median(dts)
    alias_mps = 0.5 * SLEEPER_SPACING_M / med
    return (
        f"median dt {med * 1000:.1f} ms (~{1 / med:.1f} Hz), span {ts[-1] - ts[0]:.1f} s; "
        f"aliasing limit ~{alias_mps:.1f} m/s ({alias_mps * 3.6:.0f} km/h)"
    )


def _summarize_openlabel(path: Path) -> list[str]:
    with open(path) as f:
        doc = json.load(f)
    ol = doc.get("openlabel", doc)
    lines = [f"  labels: {path.name} (top-level keys: {sorted(ol)})"]
    streams = ol.get("streams", {})
    if streams:
        types = Counter(s.get("type", "?") for s in streams.values())
        lines.append(f"  streams ({len(streams)}): {dict(types)} -> {sorted(streams)}")
        sample = next(iter(streams.values()))
        lines.append(f"  stream fields: {sorted(sample)}")
        sp = sample.get("stream_properties", {})
        if sp:
            lines.append(f"  stream_properties keys: {sorted(sp)}")
    cs = ol.get("coordinate_systems", {})
    if cs:
        lines.append(f"  coordinate_systems ({len(cs)}): {sorted(cs)}")
    frames = ol.get("frames", {})
    if frames:
        k0 = next(iter(frames))
        lines.append(f"  frames: {len(frames)}; frame[{k0}] keys: {sorted(frames[k0])}")
        fp = frames[k0].get("frame_properties", {})
        if fp:
            lines.append(f"  frame_properties: {json.dumps(fp)[:300]}")
    return lines


def check_osdar23(root: Path) -> bool:
    print(f"\n=== OSDaR23 @ {root}")
    label_files = sorted(root.rglob("*_labels.json"))
    if not label_files:
        print("  no sequences found (expected <seq>/<seq>_labels.json). See data/README.md")
        return False
    for lf in label_files:
        seq = lf.parent
        print(f"\n- {seq.relative_to(root)}")
        try:
            print("\n".join(_summarize_openlabel(lf)))
        except Exception as e:  # noqa: BLE001
            print(f"  could not parse labels: {e}")
        for sensor in sorted(p for p in seq.iterdir() if p.is_dir()):
            files = sorted(p for p in sensor.iterdir() if p.is_file())
            exts = dict(Counter(p.suffix for p in files))
            rate = _rate_from_filenames(files)
            print(f"  {sensor.name:<22} {len(files):>4} files {exts}  {rate}")
            if files and sensor.name.startswith(("novatel", "gnss", "ins", "imu")):
                print(f"    sample file: {files[0].name}")
    return True


def check_railsem19(root: Path) -> bool:
    print(f"\n=== RailSem19 @ {root}")
    imgs = sorted(root.rglob("jpgs/**/*.jpg"))
    masks = sorted(root.rglob("uint8/**/*.png"))
    jsons = sorted(root.rglob("jsons/**/*.json"))
    cfg = next(iter(root.rglob("rs19-config.json")), None)
    print(f"  images {len(imgs)}, uint8 masks {len(masks)}, json annotations {len(jsons)}")
    if not imgs or not masks:
        print("  missing images or masks. See data/README.md")
        return False
    if cfg:
        labels = json.load(open(cfg)).get("labels", [])
        print(f"  classes ({len(labels)}): {[lab.get('name') for lab in labels]}")
    else:
        print("  rs19-config.json not found (class names unknown)")
    mask_by_stem = {m.stem: m for m in masks}
    unmatched = [i for i in imgs if i.stem not in mask_by_stem]
    print(f"  images without a mask: {len(unmatched)}")
    import cv2

    i0 = imgs[0]
    im, mk = cv2.imread(str(i0)), cv2.imread(str(mask_by_stem.get(i0.stem, "")), 0)
    if im is not None and mk is not None:
        import numpy as np

        ids = np.unique(mk).tolist()
        print(f"  sample {i0.stem}: image {im.shape}, mask {mk.shape}, ids {ids}")
        if im.shape[:2] != mk.shape:
            print("  WARNING: image/mask size mismatch")
            return False
    return True


if __name__ == "__main__":
    results = {
        "osdar23": check_osdar23(get_path("osdar23")),
        "railsem19": check_railsem19(get_path("railsem19")),
    }
    print("\nSummary:", ", ".join(f"{k}={'OK' if v else 'MISSING'}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)
