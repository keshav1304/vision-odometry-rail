"""Download selected RAIL-BENCH Odometry scenes without the full 140 GB archive.

uv run python scripts/download_railbench.py --scenes 11 12 18 21

Scenes 1-30 have ground-truth poses; 31-50 are the test split without them. Re-run to resume.
"""

import argparse
import shutil

from railvo.data.railbench import download_scene, download_small_files, remote_index
from railvo.paths import get_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    root = get_path("railbench")
    names = [f"scene_{n:02d}_{'train' if n <= 30 else 'test'}" for n in a.scenes]
    download_small_files(root)
    index = remote_index()
    need = sum(i.file_size for i in index if i.filename.split("/")[-2] in names)
    free = shutil.disk_usage(root).free
    size = f"{need / 1e9:.1f} GB in total; {free / 1e9:.0f} GB free"
    print(f"{len(names)} scenes, {size}", flush=True)
    if free - need < 10e9:
        raise SystemExit("would leave less than 10 GB free; stopping")
    for n in names:
        download_scene(root, n, index, a.workers)
    print("done: all files present, checksums verified on download")


if __name__ == "__main__":
    main()
