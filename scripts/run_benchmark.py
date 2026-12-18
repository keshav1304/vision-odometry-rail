"""Measure speed accuracy on the 22 camera A RAIL-BENCH scenes with ground truth.

Scenes 23-30 come from a camera that takes 4.6 images a second and are left out.

uv run python scripts/run_benchmark.py                  # every scene
uv run python scripts/run_benchmark.py --scenes 1 5 27

uv run python scripts/run_benchmark.py --again --scenes 6 8

Downloads one scene at a time and keeps only a JPEG copy. Re-run to resume.
Output: <outputs>/benchmark/benchmark.csv and one folder per scene.

The results in <outputs>/benchmark are from the frozen settings. `--again` measures scenes again
with the current code, from the saved rail masks and the JPEG copies, into
<outputs>/benchmark_fixed, so fixes are reported separately.
"""

import argparse

from railvo.benchmark import rerun_all, run_all
from railvo.data.railbench import download_small_files, remote_index
from railvo.device import get_device
from railvo.paths import get_path
from railvo.seg.evaluate import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, nargs="+", default=list(range(1, 23)))
    ap.add_argument("--run", default="b2_full")
    ap.add_argument("--width", type=int, default=1536, help="SegFormer input width")
    ap.add_argument("--again", action="store_true", help="re-measure with the current code")
    a = ap.parse_args()

    root, out = get_path("railbench"), get_path("outputs") / "benchmark"
    scenes = [f"scene_{n:02d}_train" for n in a.scenes]
    cols = ["scene", "verdict", "true_mean_kmh", "coverage", "rmse_kmh", "worst_kmh", "bias_kmh"]
    if a.again:
        fixed = get_path("outputs") / "benchmark_fixed"
        table = rerun_all(
            scenes,
            fixed,
            frozen=out,
            root=root,
            copies=get_path("processed") / "railbench_jpg",
            masks=f"masks_{a.run}_{a.width}.npz",
        )
        print(table.reindex(columns=cols).round(2).to_string(index=False))
        return
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model, _ = load_checkpoint(get_path("outputs") / "segformer" / a.run / "best.pt", device)
    download_small_files(root)
    table = run_all(
        scenes,
        out,
        root=root,
        index=remote_index(),
        model=model,
        device=device,
        width=a.width,
        run=a.run,
        copies=get_path("processed") / "railbench_jpg",
    )
    print(table.reindex(columns=cols).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
