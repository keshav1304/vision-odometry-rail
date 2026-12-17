"""Check that RailSem19 and RAIL-BENCH are in place; report image counts and frame rates."""

import json
import re
import statistics
import sys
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


def check_railbench(root: Path) -> bool:
    print(f"\n=== RAIL-BENCH Odometry @ {root}")
    scenes = sorted(p for p in root.glob("scenes/*") if p.is_dir())
    for scene in scenes:
        files = sorted(scene.glob("*.png"))
        gt = (root / "gt_poses" / "train" / f"{scene.name}.parquet").exists()
        print(f"  {scene.name}: {len(files)} images, ground truth: {'yes' if gt else 'no'}")
        print(f"    {_rate_from_filenames(files)}")
    if not scenes:
        print("  no scenes found. See data/README.md")
    return bool(scenes)


if __name__ == "__main__":
    results = {
        "railsem19": check_railsem19(get_path("railsem19")),
        "railbench": check_railbench(get_path("railbench")),
    }
    print("\nSummary:", ", ".join(f"{k}={'OK' if v else 'MISSING'}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)
