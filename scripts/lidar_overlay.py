"""Project OSDaR23 LiDAR onto a camera image, colored by depth.

uv run python scripts/lidar_overlay.py 1_calibration_1.1 --camera rgb_highres_center
"""

import argparse

import cv2
import numpy as np

from railvo.data.osdar23 import OSDaR23Sequence
from railvo.paths import get_path
from railvo.viz.draw import colorize, draw_points, put_label, resize_max


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence")
    ap.add_argument("--camera", default="rgb_highres_center")
    ap.add_argument("--frame", type=int, default=None, help="default: first frame")
    ap.add_argument("--max-depth", type=float, default=80.0)
    ap.add_argument("--max-side", type=int, default=1920, help="output image size")
    args = ap.parse_args()

    seq = OSDaR23Sequence(get_path("osdar23") / args.sequence)
    fid = args.frame if args.frame is not None else seq.frame_ids[0]
    cam = seq.camera(args.camera)
    img = seq.load_image(fid, args.camera)
    pts = seq.load_lidar(fid)[["x", "y", "z"]].to_numpy()

    uv, depth, _ = cam.project(pts)
    order = np.argsort(-depth)  # far first, so near points are drawn on top
    uv, depth = uv[order], depth[order]
    radius = max(1, round(max(img.shape[:2]) / 900))
    out = draw_points(img, uv, colorize(depth, 2.0, args.max_depth), radius=radius)

    dt_ms = (seq.timestamp(fid, args.camera) - seq.timestamp(fid, "lidar")) * 1000
    label = f"{seq.name} f{fid} {args.camera}: {len(uv)}/{len(pts)} pts"
    label += f", cam-lidar dt {dt_ms:+.1f} ms"
    out = put_label(resize_max(out, args.max_side), label, scale=0.7, org=(15, 35))

    dst = get_path("outputs") / "lidar_overlay" / f"{seq.name}_{fid:03d}_{args.camera}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{label}\n-> {dst}")


if __name__ == "__main__":
    main()
