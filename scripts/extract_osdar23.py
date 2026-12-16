"""Extract only selected OSDaR23 sequences from the full tarball, in one streaming pass.

Usage:
    uv run python scripts/extract_osdar23.py 1_calibration_1.1 12_vegetation_steady_12.1 --dry-run
    uv run python scripts/extract_osdar23.py 1_calibration_1.1 12_vegetation_steady_12.1

A member is extracted if any path component equals a requested sequence name, so every copy of
that sequence comes out (raw sensors plus any preprocessed variants), unless --exclude filters it.
Sizes for --dry-run come from data/processed/osdar23_tar_index.tsv (built by the indexing pass).
"""

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from railvo.paths import get_path

INDEX = get_path("processed") / "osdar23_tar_index.tsv"


def wanted(name: str, seqs: set[str], excludes: list[str]) -> bool:
    parts = name.split("/")
    return any(p in seqs for p in parts) and not any(x in name for x in excludes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--tarball", type=Path, default=get_path("osdar23") / "osdar23.tar.gz")
    ap.add_argument("--dest", type=Path, default=get_path("osdar23"))
    ap.add_argument("--exclude", action="append", default=[], help="skip paths containing this")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="keep at least this much free")
    args = ap.parse_args()
    seqs = set(args.sequences)

    total = 0
    if INDEX.exists():
        for line in INDEX.read_text().splitlines():
            name, size, _ = line.split("\t")
            if wanted(name, seqs, args.exclude):
                total += int(size)
        free = shutil.disk_usage(args.dest).free
        print(f"selected: {total / 1e9:.2f} GB, free: {free / 1e9:.1f} GB")
        if total > free - args.min_free_gb * 1e9:
            print("Not enough disk space for this selection.")
            return 1
    else:
        print(f"(no index at {INDEX}; size unknown)")
    if args.dry_run:
        return 0

    cmd = ["pigz", "-dc", str(args.tarball)] if shutil.which("pigz") else None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 20) if cmd else None
    tf = (
        tarfile.open(fileobj=proc.stdout, mode="r|")
        if proc
        else tarfile.open(args.tarball, mode="r|gz")
    )
    n = done = 0
    for m in tf:
        if wanted(m.name, seqs, args.exclude):
            tf.extract(m, args.dest, filter="data")
            n += 1
            done += m.size
            if n % 500 == 0:
                print(f"  {n} files, {done / 1e9:.2f} GB", flush=True)
    print(f"extracted {n} files, {done / 1e9:.2f} GB into {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
